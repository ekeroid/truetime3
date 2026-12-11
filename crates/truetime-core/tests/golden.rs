//! Golden-trace tests: the Rust kernel must reproduce, event by event and
//! bit for bit, traces produced by the ORIGINAL TrueTime 2.0 C++ kernel
//! (see tools/oracle). Scenarios are the servo and threeservos examples.

use truetime_core::{cosimulate, CodeFn, Kernel, LogType, Plant, Policy, FINISHED};

/// DC servo 1000/(s(s+1)), exact ZOH, same arithmetic as the oracle.
#[derive(Default)]
struct Servo {
    y: f64,
    v: f64,
}
impl Plant for Servo {
    fn output(&self) -> Vec<f64> {
        vec![self.y]
    }
    fn step(&mut self, u: &[f64], dt: f64) {
        let e = (-dt).exp();
        let a = 1.0 - e;
        self.y += self.v * a + 1000.0 * u[0] * (dt - a);
        self.v = self.v * e + 1000.0 * u[0] * a;
    }
}

fn reference(t: f64) -> Vec<f64> {
    vec![if t % 1.0 < 0.5 { 1.0 } else { -1.0 }]
}

#[derive(Clone)]
struct Pid {
    u: f64,
    i_old: f64,
    d_old: f64,
    y_old: f64,
    t: f64,
    k: f64,
    ti: f64,
    td: f64,
    beta: f64,
    n: f64,
    h: f64,
    r_chan: usize,
    y_chan: usize,
    u_chan: usize,
    late: bool,
}

impl Pid {
    fn new(h: f64, y: usize, u: usize) -> Self {
        Pid {
            u: 0.0,
            i_old: 0.0,
            d_old: 0.0,
            y_old: 0.0,
            t: 0.0,
            k: 0.96,
            ti: 0.12,
            td: 0.049,
            beta: 0.5,
            n: 10.0,
            h,
            r_chan: 1,
            y_chan: y,
            u_chan: u,
            late: false,
        }
    }
    fn calc(&mut self, r: f64, y: f64) {
        let p = self.k * (self.beta * r - y);
        let i = self.i_old;
        let d = self.td / (self.n * self.h + self.td) * self.d_old
            + self.n * self.k * self.td / (self.n * self.h + self.td) * (self.y_old - y);
        self.u = p + i + d;
        self.i_old = self.i_old + self.k * self.h / self.ti * (r - y);
        self.d_old = d;
        self.y_old = y;
    }
}

fn pid_code1(mut d: Pid) -> CodeFn {
    Box::new(move |k: &mut Kernel, seg| match seg {
        1 => {
            let (r, y) = (k.analog_in(d.r_chan), k.analog_in(d.y_chan));
            d.calc(r, y);
            0.002
        }
        _ => {
            k.analog_out(d.u_chan, d.u);
            FINISHED
        }
    })
}

fn pid_code3(mut d: Pid) -> CodeFn {
    Box::new(move |k: &mut Kernel, seg| match seg {
        1 => {
            d.t = k.current_time();
            0.0
        }
        2 => {
            let (r, y) = (k.analog_in(d.r_chan), k.analog_in(d.y_chan));
            d.calc(r, y);
            0.002
        }
        3 => {
            k.analog_out(d.u_chan, d.u);
            d.t += d.h;
            k.sleep_until(d.t);
            0.0
        }
        _ => {
            k.set_next_segment(2);
            0.0
        }
    })
}

fn pid_code_skips(mut d: Pid) -> CodeFn {
    Box::new(move |k: &mut Kernel, seg| match seg {
        1 => {
            if d.late {
                d.late = false;
                return FINISHED;
            }
            let (r, y) = (k.analog_in(d.r_chan), k.analog_in(d.y_chan));
            d.calc(r, y);
            0.002
        }
        _ => {
            k.analog_out(d.u_chan, d.u);
            if k.current_time() > k.get_abs_deadline() {
                d.late = true;
            }
            FINISHED
        }
    })
}

fn build(scenario: &str, compat: bool) -> (Kernel, usize) {
    let three = scenario.starts_with("three_");
    let policy = match scenario {
        "three_dm" | "three_nonpreempt" | "three_multicore" => Policy::DeadlineMonotonic,
        s if s.starts_with("three_") => Policy::EarliestDeadlineFirst,
        _ => Policy::FixedPriority,
    };
    let cpus = if scenario == "three_multicore" { 2 } else { 1 };
    let mut k = Kernel::with_cpus(
        if three { 4 } else { 2 },
        if three { 3 } else { 1 },
        policy,
        cpus,
    );
    k.set_compat_truetime2(compat);
    match scenario {
        "servo1" | "servo1cs" => {
            if scenario == "servo1cs" {
                k.set_context_switch_overhead(0.0002);
            }
            k.create_periodic_task("pid_task", 0.0, 0.006, pid_code1(Pid::new(0.006, 2, 1)));
        }
        "servo3" => {
            k.create_task("pid_task", 0.006, pid_code3(Pid::new(0.006, 2, 1)));
            k.create_job("pid_task");
        }
        "servo4" => {
            k.create_handler(
                "timer_handler",
                1.0,
                Box::new(|k: &mut Kernel, seg| match seg {
                    1 => {
                        let y = k.analog_in(2);
                        k.try_post("Samples", Box::new(y));
                        k.create_job("pid_task");
                        0.0002
                    }
                    _ => FINISHED,
                }),
            );
            k.create_periodic_timer("timer", 0.0, 0.006, "timer_handler");
            k.create_mailbox("Samples", 10);
            let mut d = Pid::new(0.006, 2, 1);
            k.create_task(
                "pid_task",
                0.006,
                Box::new(move |k: &mut Kernel, seg| match seg {
                    1 => {
                        let r = k.analog_in(d.r_chan);
                        let y = *k.try_fetch("Samples").unwrap().downcast::<f64>().unwrap();
                        d.calc(r, y);
                        0.0018
                    }
                    _ => {
                        k.analog_out(d.u_chan, d.u);
                        FINISHED
                    }
                }),
            );
        }
        _ => {
            let periods = [0.006, 0.005, 0.004];
            let names = ["pid_task1", "pid_task2", "pid_task3"];
            for i in 0..3 {
                let d = Pid::new(periods[i], i + 2, i + 1);
                let code = if scenario == "three_edf_skip" {
                    pid_code_skips(d)
                } else {
                    pid_code1(d)
                };
                k.create_periodic_task(names[i], 0.0, periods[i], code);
                k.create_log(names[i], LogType::ResponseTime, 2000);
                k.create_log(names[i], LogType::ReleaseLatency, 2000);
                k.create_log(names[i], LogType::StartLatency, 2000);
            }
            if scenario == "three_nonpreempt" {
                k.non_preemptible("pid_task1");
            }
            if scenario == "three_multicore" {
                k.set_cpu_affinity("pid_task3", 2);
            }
            if scenario == "three_wcet" {
                k.create_handler(
                    "wcet_handler",
                    1.0,
                    Box::new(|k: &mut Kernel, _seg| {
                        let inv = k.get_invoker().unwrap_or("").to_string();
                        if let Some(task) = inv.strip_prefix("WCETtimer:") {
                            k.kill_job(task);
                        }
                        FINISHED
                    }),
                );
                k.set_wcet(0.0015, Some("pid_task2"));
                k.attach_wcet_handler("pid_task2", "wcet_handler");
            }
            if scenario == "three_edf_kill" {
                k.create_handler(
                    "dl_miss_handler",
                    1.0,
                    Box::new(|k: &mut Kernel, _seg| {
                        let inv = k.get_invoker().unwrap_or("").to_string();
                        if let Some(task) = inv.strip_prefix("DLtimer:") {
                            k.kill_job(task);
                        }
                        FINISHED
                    }),
                );
                for n in names {
                    k.attach_dl_handler(n, "dl_miss_handler");
                }
            }
        }
    }
    assert!(!k.has_error(), "init error: {:?}", k.take_error());
    (k, if three { 3 } else { 1 })
}

fn fmt_g(v: f64) -> String {
    // matches C's %g for the schedule values used here (x, x.5, x.25 ...)
    format!("{}", v)
}

fn run_and_compare(scenario: &str) {
    let golden = std::fs::read_to_string(format!(
        "{}/../../golden/{}.csv",
        env!("CARGO_MANIFEST_DIR"),
        scenario
    ))
    .expect("golden trace");
    let (mut k, n) = build(scenario, true);
    let mut plants: Vec<Servo> = (0..n).map(|_| Servo::default()).collect();
    let recs = cosimulate(&mut k, &mut plants, &reference, 2.0).expect("simulation");

    let lines: Vec<&str> = golden
        .lines()
        .skip(1)
        .filter(|l| !l.starts_with('#'))
        .collect();
    assert_eq!(
        lines.len(),
        recs.len(),
        "{scenario}: number of kernel events differs"
    );
    for (i, (line, rec)) in lines.iter().zip(&recs).enumerate() {
        let cols: Vec<&str> = line.split(',').collect();
        let t: f64 = cols[0].parse().unwrap();
        assert_eq!(
            t.to_bits(),
            rec.time.to_bits(),
            "{scenario} event {i}: time {t} vs {}",
            rec.time
        );
        for j in 0..n {
            let u: f64 = cols[1 + j].parse().unwrap();
            // The plant uses libm exp(), whose last bit differs between platforms
            // (bit-exact on Linux/glibc, where the golden traces were made).
            let tol = 1e-10 * u.abs().max(1.0);
            assert!(
                (u - rec.outputs[j]).abs() <= tol,
                "{scenario} event {i} t={t}: u{} {u} vs {}",
                j + 1,
                rec.outputs[j]
            );
        }
        let sched: Vec<String> = rec.schedule.iter().map(|v| fmt_g(*v)).collect();
        assert_eq!(
            cols[1 + n],
            sched.join(" "),
            "{scenario} event {i} t={t}: schedule"
        );
    }

    // Task logs
    for line in golden.lines().filter(|l| l.starts_with("#log")) {
        let cols: Vec<&str> = line.split(',').collect();
        let lt = LogType::from_number(cols[2].parse().unwrap()).unwrap();
        let want: Vec<f64> = cols[3..].iter().map(|c| c.parse().unwrap()).collect();
        let got = k.log_values(cols[1], lt).expect("log exists");
        assert_eq!(
            want.len(),
            got.len(),
            "{scenario}: log {} {:?} length",
            cols[1],
            lt
        );
        for (a, b) in want.iter().zip(got) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{scenario}: log {} {:?}",
                cols[1],
                lt
            );
        }
    }
}

#[test]
fn golden_servo1() {
    run_and_compare("servo1");
}
#[test]
fn golden_servo1_context_switch() {
    run_and_compare("servo1cs");
}
#[test]
fn golden_servo3_sleep_until() {
    run_and_compare("servo3");
}
#[test]
fn golden_servo4_handler_mailbox() {
    run_and_compare("servo4");
}
#[test]
fn golden_three_dm() {
    run_and_compare("three_dm");
}
#[test]
fn golden_three_edf() {
    run_and_compare("three_edf");
}
#[test]
fn golden_three_edf_kill() {
    run_and_compare("three_edf_kill");
}
#[test]
fn golden_three_edf_skip() {
    run_and_compare("three_edf_skip");
}

#[test]
fn golden_three_nonpreemptible() {
    run_and_compare("three_nonpreempt");
}
#[test]
fn golden_three_multicore() {
    run_and_compare("three_multicore");
}
#[test]
fn golden_three_wcet_overrun() {
    run_and_compare("three_wcet");
}
