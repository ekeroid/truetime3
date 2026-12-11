//! Continuous-time plants and an event-exact co-simulation loop.
//!
//! The kernel is a discrete-event system; between kernel events its analog
//! outputs are constant, so linear plants can be integrated *exactly*
//! (zero-order hold). This replaces Simulink's variable-step solver plus
//! zero-crossing detection for the common LTI case.

use crate::kernel::Kernel;

/// A continuous-time plant driven by piecewise-constant inputs.
pub trait Plant {
    /// Current outputs.
    fn output(&self) -> Vec<f64>;
    /// Advance `dt` seconds with constant input `u`.
    fn step(&mut self, u: &[f64], dt: f64);
}

/// State-space LTI plant `x' = A x + B u, y = C x` with exact ZOH stepping.
pub struct Lti {
    a: Vec<Vec<f64>>,
    b: Vec<Vec<f64>>,
    c: Vec<Vec<f64>>,
    pub x: Vec<f64>,
    cache_dt: f64,
    cache_phi: Vec<Vec<f64>>,
    cache_gam: Vec<Vec<f64>>,
}

impl Lti {
    pub fn new(a: Vec<Vec<f64>>, b: Vec<Vec<f64>>, c: Vec<Vec<f64>>) -> Self {
        let n = a.len();
        Lti {
            a,
            b,
            c,
            x: vec![0.0; n],
            cache_dt: f64::NAN,
            cache_phi: vec![],
            cache_gam: vec![],
        }
    }

    /// Strictly proper SISO transfer function num/den (coefficients in
    /// descending powers of s), in controllable canonical form.
    pub fn from_tf(num: &[f64], den: &[f64]) -> Self {
        let a0 = den[0];
        let den: Vec<f64> = den.iter().map(|d| d / a0).collect();
        let n = den.len() - 1;
        assert!(num.len() <= n, "transfer function must be strictly proper");
        let mut numv = vec![0.0; n];
        for (i, v) in num.iter().rev().enumerate() {
            numv[n - 1 - i] = v / a0;
        }
        let mut a = vec![vec![0.0; n]; n];
        for j in 0..n {
            a[0][j] = -den[j + 1];
        }
        for i in 1..n {
            a[i][i - 1] = 1.0;
        }
        let mut b = vec![vec![0.0]; n];
        b[0][0] = 1.0;
        let c = vec![numv];
        Lti::new(a, b, c)
    }

    fn discretize(&mut self, dt: f64) {
        if dt == self.cache_dt {
            return;
        }
        let n = self.a.len();
        let m = self.b[0].len();
        // exp([[A B];[0 0]] dt) = [[Phi Gamma];[0 I]]
        let k = n + m;
        let mut mm = vec![vec![0.0; k]; k];
        for i in 0..n {
            for j in 0..n {
                mm[i][j] = self.a[i][j] * dt;
            }
            for j in 0..m {
                mm[i][n + j] = self.b[i][j] * dt;
            }
        }
        let e = expm(&mm);
        self.cache_phi = (0..n).map(|i| e[i][..n].to_vec()).collect();
        self.cache_gam = (0..n).map(|i| e[i][n..].to_vec()).collect();
        self.cache_dt = dt;
    }
}

impl Plant for Lti {
    fn output(&self) -> Vec<f64> {
        self.c
            .iter()
            .map(|row| row.iter().zip(&self.x).map(|(c, x)| c * x).sum())
            .collect()
    }
    fn step(&mut self, u: &[f64], dt: f64) {
        if dt <= 0.0 {
            return;
        }
        self.discretize(dt);
        let n = self.x.len();
        let mut xn = vec![0.0; n];
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..n {
                s += self.cache_phi[i][j] * self.x[j];
            }
            for (j, uj) in u.iter().enumerate() {
                s += self.cache_gam[i][j] * uj;
            }
            xn[i] = s;
        }
        self.x = xn;
    }
}

/// Matrix exponential by scaling and squaring with a Taylor series.
pub fn expm(m: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let k = m.len();
    let norm = m
        .iter()
        .map(|r| r.iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let s = if norm > 0.5 {
        (norm / 0.5).log2().ceil() as i32
    } else {
        0
    };
    let scale = 2f64.powi(-s);
    let a: Vec<Vec<f64>> = m
        .iter()
        .map(|r| r.iter().map(|v| v * scale).collect())
        .collect();
    let mut result = identity(k);
    let mut term = identity(k);
    for i in 1..=20 {
        term = matmul(&term, &a);
        for r in term.iter_mut() {
            for v in r.iter_mut() {
                *v /= i as f64;
            }
        }
        for (rr, tr) in result.iter_mut().zip(&term) {
            for (v, t) in rr.iter_mut().zip(tr) {
                *v += t;
            }
        }
    }
    for _ in 0..s {
        result = matmul(&result, &result);
    }
    result
}

fn identity(k: usize) -> Vec<Vec<f64>> {
    (0..k)
        .map(|i| (0..k).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect()
}

fn matmul(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (n, m, p) = (a.len(), b.len(), b[0].len());
    let mut c = vec![vec![0.0; p]; n];
    for i in 0..n {
        for k in 0..m {
            let aik = a[i][k];
            for j in 0..p {
                c[i][j] += aik * b[k][j];
            }
        }
    }
    c
}

/// One recorded kernel event of a co-simulation.
#[derive(Clone, Debug)]
pub struct EventRecord {
    pub time: f64,
    pub outputs: Vec<f64>,
    pub schedule: Vec<f64>,
}

/// Wiring of a single-kernel loop: kernel input channels are filled with
/// the exogenous signals first (e.g. references), then the plant outputs.
/// Kernel analog outputs drive the plant inputs in order.
pub fn cosimulate<P: Plant>(
    kernel: &mut Kernel,
    plants: &mut [P],
    exogenous: &dyn Fn(f64) -> Vec<f64>,
    stop: f64,
) -> Result<Vec<EventRecord>, String> {
    let mut t = 0.0;
    let mut records = Vec::new();
    while t <= stop {
        let ext = exogenous(t);
        let mut ch = 1;
        for v in ext {
            kernel.set_input(ch, v);
            ch += 1;
        }
        for p in plants.iter() {
            for y in p.output() {
                kernel.set_input(ch, y);
                ch += 1;
            }
        }
        kernel.run(t)?;
        records.push(EventRecord {
            time: t,
            outputs: kernel.outputs().to_vec(),
            schedule: kernel.schedule_values(),
        });
        let tn = kernel.next_hit();
        if tn > stop + 1e-9 {
            break;
        }
        let u = kernel.outputs().to_vec();
        let mut k = 0;
        for p in plants.iter_mut() {
            let n_in = 1; // SISO plants in this helper
            p.step(&u[k..k + n_in], tn - t);
            k += n_in;
        }
        t = tn;
    }
    Ok(records)
}
