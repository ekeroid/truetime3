//! Golden-trace tests: the Rust kernel must reproduce, event by event and
//! bit for bit, traces produced by the ORIGINAL TrueTime 2.0 C++ kernel
//! (see tools/oracle). Scenarios are the servo and threeservos examples.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use truetime_core::{
    cosimulate, CodeFn, EventRecord, Hook, Kernel, LogType, Plant, Policy, TriggerType, FINISHED,
};

thread_local! {
    /// Counters written by hooks and handlers (`#count` lines in the golden traces).
    static COUNTS: RefCell<BTreeMap<String, i32>> = RefCell::default();
}

fn count(name: &str) -> i32 {
    COUNTS.with(|c| {
        let mut c = c.borrow_mut();
        let n = c.entry(name.to_string()).or_insert(0);
        *n += 1;
        *n
    })
}

/// Piecewise-constant trigger input with edges at `times`.
struct EdgeSignal {
    times: Vec<f64>,
    levels: Vec<f64>,
}

impl EdgeSignal {
    fn value(&self, t: f64) -> f64 {
        let mut v = 0.0;
        for (&et, &l) in self.times.iter().zip(&self.levels) {
            if et > t {
                break;
            }
            v = l;
        }
        v
    }
    fn next(&self, t: f64) -> f64 {
        self.times
            .iter()
            .copied()
            .find(|&et| et > t)
            .unwrap_or(1e30)
    }
}

/// The trigger inputs of the `trigger` scenario (same edges as the oracle).
fn trigger_signals() -> Vec<EdgeSignal> {
    let mut s1 = EdgeSignal {
        times: vec![],
        levels: vec![],
    };
    for i in 0..=600 {
        s1.times.push(0.0005 + i as f64 * 0.004);
        s1.levels.push(if i % 2 == 1 { -1.0 } else { 1.0 });
    }
    let mut s2 = EdgeSignal {
        times: vec![],
        levels: vec![],
    };
    for i in 0..=700 {
        s2.times.push(i as f64 * 0.003);
        s2.levels.push(1.0);
        s2.times.push(i as f64 * 0.003 + 0.001);
        s2.levels.push(0.0);
    }
    vec![s1, s2]
}

/// Like `cosimulate`, plus the trigger inputs: at each instant the kernel
/// runs if it is due, then the triggers are fed (mdlZeroCrossings), and the
/// kernel runs again if that invoked an idle handler.
fn cosimulate_triggers(
    k: &mut Kernel,
    plants: &mut [Servo],
    trig: &[EdgeSignal],
    stop: f64,
) -> Vec<EventRecord> {
    let mut t = 0.0;
    let mut next_hit = 0.0;
    let mut recs = vec![];
    while t <= stop {
        k.set_input(1, reference(t)[0]);
        for (i, p) in plants.iter().enumerate() {
            k.set_input(i + 2, p.output()[0]);
        }
        let step = |k: &mut Kernel, recs: &mut Vec<EventRecord>| {
            k.run(t).expect("simulation");
            recs.push(EventRecord {
                time: t,
                outputs: k.outputs().to_vec(),
                schedule: k.schedule_values(),
            });
            k.next_hit()
        };
        if t >= next_hit {
            next_hit = step(k, &mut recs);
        }
        let values: Vec<f64> = trig.iter().map(|s| s.value(t)).collect();
        if k.update_triggers(t, &values) {
            next_hit = step(k, &mut recs);
        }
        let tn = trig.iter().map(|s| s.next(t)).fold(next_hit, f64::min);
        if tn > stop + 1e-9 {
            break;
        }
        let u = k.outputs().to_vec();
        for (i, p) in plants.iter_mut().enumerate() {
            p.step(&u[i..i + 1], tn - t);
        }
        t = tn;
    }
    recs
}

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

/// Enter monitor, work `crit` inside it (optionally a PID step), exit,
/// then work `tail` outside it.
fn crit_code(mon: &'static str, crit: f64, tail: f64, mut pid: Option<Pid>) -> CodeFn {
    Box::new(move |k: &mut Kernel, seg| match seg {
        1 => {
            k.enter_monitor(mon);
            0.0
        }
        2 => {
            if let Some(d) = &mut pid {
                let (r, y) = (k.analog_in(d.r_chan), k.analog_in(d.y_chan));
                d.calc(r, y);
            }
            crit
        }
        3 => {
            k.exit_monitor(mon);
            if let Some(d) = &pid {
                k.analog_out(d.u_chan, d.u);
            }
            if tail > 0.0 {
                tail
            } else {
                FINISHED
            }
        }
        _ => FINISHED,
    })
}

fn busy(c: f64) -> CodeFn {
    Box::new(move |_k: &mut Kernel, seg| if seg == 1 { c } else { FINISHED })
}

fn create_logs(k: &mut Kernel, task: &str) {
    k.create_log(task, LogType::ResponseTime, 2000);
    k.create_log(task, LogType::ReleaseLatency, 2000);
    k.create_log(task, LogType::StartLatency, 2000);
}

/// A PID controller whose every third job takes 3 ms instead of 2 ms.
fn var_pid_code(mut d: Pid) -> CodeFn {
    let mut job = 0;
    Box::new(move |k: &mut Kernel, seg| match seg {
        1 => {
            let (r, y) = (k.analog_in(d.r_chan), k.analog_in(d.y_chan));
            d.calc(r, y);
            job += 1;
            if job % 3 == 0 {
                0.003
            } else {
                0.002
            }
        }
        _ => {
            k.analog_out(d.u_chan, d.u);
            FINISHED
        }
    })
}

fn pid_code4(mut d: Pid) -> CodeFn {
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
    })
}

fn sampler_code() -> CodeFn {
    Box::new(|k: &mut Kernel, seg| match seg {
        1 => {
            let y = k.analog_in(2);
            k.try_post("Samples", Box::new(y));
            k.create_job("pid_task");
            0.0002
        }
        _ => FINISHED,
    })
}

/// Shared state of mon_event, protected by monitor "buf".
struct Buf {
    count: i32,
    logged: i32,
    sample: f64,
    y: f64,
    pid: Pid,
}

/// Phase 2 scenarios: monitors, events, semaphores, blocking mailboxes.
fn build_phase2(k: &mut Kernel, scenario: &str) {
    match scenario {
        "mon_pi" | "mon_pi_cs" => {
            if scenario == "mon_pi_cs" {
                k.set_context_switch_overhead(0.0001);
            }
            k.create_monitor("mutex");
            let pid = Pid::new(0.010, 2, 1);
            k.create_periodic_task(
                "ctrl",
                0.001,
                0.010,
                crit_code("mutex", 0.001, 0.0, Some(pid)),
            );
            k.set_priority(1.0, Some("ctrl"));
            k.create_periodic_task("medium", 0.0015, 0.010, busy(0.004));
            k.set_priority(2.0, Some("medium"));
            k.create_periodic_task("low", 0.0, 0.025, crit_code("mutex", 0.003, 0.0005, None));
            k.set_priority(3.0, Some("low"));
            create_logs(k, "ctrl");
            create_logs(k, "low");
        }
        "mon_multicore" => {
            k.create_monitor("mutex");
            let pid = Pid::new(0.010, 2, 1);
            k.create_periodic_task(
                "high",
                0.001,
                0.010,
                crit_code("mutex", 0.001, 0.0, Some(pid)),
            );
            k.set_priority(1.0, Some("high"));
            k.create_periodic_task("low", 0.0, 0.020, crit_code("mutex", 0.004, 0.0005, None));
            k.set_priority(3.0, Some("low"));
            k.set_cpu_affinity("low", 2);
            k.create_periodic_task("mid", 0.0005, 0.010, busy(0.003));
            k.set_priority(2.0, Some("mid"));
            k.set_cpu_affinity("mid", 2);
            create_logs(k, "high");
        }
        "mon_event" => {
            k.create_monitor("buf");
            k.create_event("nonempty", Some("buf"));
            k.create_event("tick", None);
            let buf = Rc::new(RefCell::new(Buf {
                count: 0,
                logged: 0,
                sample: 0.0,
                y: 0.0,
                pid: Pid::new(0.006, 2, 1),
            }));
            let b = buf.clone();
            k.create_periodic_task(
                "sampler",
                0.0,
                0.006,
                Box::new(move |k: &mut Kernel, seg| match seg {
                    1 => {
                        k.enter_monitor("buf");
                        0.0
                    }
                    2 => {
                        let mut b = b.borrow_mut();
                        b.sample = k.analog_in(2);
                        b.count += 1;
                        k.notify_all("nonempty");
                        0.0005
                    }
                    _ => {
                        k.exit_monitor("buf");
                        FINISHED
                    }
                }),
            );
            k.set_priority(2.0, Some("sampler"));
            let b = buf.clone();
            k.create_task(
                "ctrl",
                0.006,
                Box::new(move |k: &mut Kernel, seg| {
                    let mut b = b.borrow_mut();
                    match seg {
                        1 => {
                            k.enter_monitor("buf");
                            0.0
                        }
                        2 => {
                            if b.count == 0 {
                                k.wait("nonempty");
                                k.set_next_segment(2);
                                return 0.0;
                            }
                            b.y = b.sample;
                            b.count = 0;
                            0.0002
                        }
                        3 => {
                            k.exit_monitor("buf");
                            let (r, y) = (k.analog_in(1), b.y);
                            b.pid.calc(r, y);
                            0.0015
                        }
                        _ => {
                            k.analog_out(1, b.pid.u);
                            k.set_next_segment(1);
                            0.0
                        }
                    }
                }),
            );
            k.set_priority(1.0, Some("ctrl"));
            k.create_job("ctrl");
            let b = buf;
            k.create_task(
                "logger",
                0.006,
                Box::new(move |k: &mut Kernel, seg| match seg {
                    1 => {
                        k.enter_monitor("buf");
                        0.0
                    }
                    2 => {
                        k.wait("nonempty"); // always waits for the next sample
                        0.0
                    }
                    3 => {
                        b.borrow_mut().logged += 1;
                        k.exit_monitor("buf");
                        0.0003
                    }
                    _ => {
                        k.set_next_segment(1);
                        0.0
                    }
                }),
            );
            k.set_priority(3.0, Some("logger"));
            k.create_job("logger");
            k.create_task(
                "watcher",
                0.01,
                Box::new(|k: &mut Kernel, seg| match seg {
                    1 => {
                        k.wait("tick"); // free event
                        0.0
                    }
                    2 => 0.001,
                    _ => {
                        k.set_next_segment(1);
                        0.0
                    }
                }),
            );
            k.set_priority(4.0, Some("watcher"));
            k.create_job("watcher");
            k.create_handler(
                "tick_handler",
                1.0,
                Box::new(|k: &mut Kernel, seg| {
                    if seg == 1 {
                        k.notify("tick");
                        0.0001
                    } else {
                        FINISHED
                    }
                }),
            );
            k.create_periodic_timer("tick_timer", 0.0025, 0.01, "tick_handler");
            create_logs(k, "sampler");
        }
        "sem" => {
            k.create_semaphore("samples", 0, i32::MAX);
            k.create_semaphore("mutex", 1, 1);
            k.create_handler(
                "tick_handler",
                1.0,
                Box::new(|k: &mut Kernel, seg| {
                    if seg == 1 {
                        k.give("samples");
                        0.0001
                    } else {
                        FINISHED
                    }
                }),
            );
            k.create_periodic_timer("tick_timer", 0.0, 0.006, "tick_handler");
            let mut d = Pid::new(0.006, 2, 1);
            k.create_task(
                "ctrl",
                0.006,
                Box::new(move |k: &mut Kernel, seg| match seg {
                    1 => {
                        k.take("samples");
                        0.0
                    }
                    2 => {
                        let (r, y) = (k.analog_in(d.r_chan), k.analog_in(d.y_chan));
                        d.calc(r, y);
                        0.002
                    }
                    _ => {
                        k.analog_out(d.u_chan, d.u);
                        k.set_next_segment(1);
                        0.0
                    }
                }),
            );
            k.set_priority(1.0, Some("ctrl"));
            k.create_job("ctrl");
            // Take "mutex", work, give it back `gives` times (beyond maxval is a no-op)
            let mutex = |crit: f64, gives: usize| -> CodeFn {
                Box::new(move |k: &mut Kernel, seg| match seg {
                    1 => {
                        k.take("mutex");
                        0.0
                    }
                    2 => crit,
                    _ => {
                        for _ in 0..gives {
                            k.give("mutex");
                        }
                        FINISHED
                    }
                })
            };
            for (name, start, period, crit, gives, prio) in [
                ("a", 0.0005, 0.007, 0.002, 1, 2.0),
                ("b", 0.0, 0.011, 0.003, 2, 3.0),
                ("c", 0.0002, 0.013, 0.001, 1, 4.0),
            ] {
                k.create_periodic_task(name, start, period, mutex(crit, gives));
                k.set_priority(prio, Some(name));
            }
            for name in ["a", "b", "c"] {
                create_logs(k, name);
            }
        }
        "mbox" => {
            k.create_mailbox("samples", 2);
            k.create_mailbox("cmds", 1);
            k.create_handler(
                "sampler",
                1.0,
                Box::new(|k: &mut Kernel, seg| {
                    if seg > 1 {
                        return FINISHED;
                    }
                    let y = k.analog_in(2);
                    k.try_post("samples", Box::new(y)); // wakes a blocked reader
                    0.0002
                }),
            );
            k.create_periodic_timer("sample_timer", 0.0, 0.006, "sampler");
            k.create_handler(
                "drain",
                2.0,
                Box::new(|k: &mut Kernel, seg| {
                    if seg > 1 {
                        return FINISHED;
                    }
                    k.try_fetch("cmds"); // wakes a blocked writer
                    0.0001
                }),
            );
            k.create_periodic_timer("drain_timer", 0.003, 0.030, "drain");
            let mut d = Pid::new(0.006, 2, 1);
            k.create_task(
                "ctrl",
                0.006,
                Box::new(move |k: &mut Kernel, seg| match seg {
                    1 => {
                        k.fetch("samples");
                        0.0
                    }
                    2 => {
                        let y = *k.retrieve("samples").unwrap().downcast::<f64>().unwrap();
                        let r = k.analog_in(d.r_chan);
                        d.calc(r, y);
                        0.0018
                    }
                    _ => {
                        k.analog_out(d.u_chan, d.u);
                        k.set_next_segment(1);
                        0.0
                    }
                }),
            );
            k.set_priority(1.0, Some("ctrl"));
            k.create_job("ctrl");
            k.create_task(
                "logger",
                0.006,
                Box::new(|k: &mut Kernel, seg| match seg {
                    1 => {
                        k.fetch("cmds");
                        0.0
                    }
                    2 => {
                        k.retrieve("cmds");
                        0.007
                    }
                    _ => {
                        k.set_next_segment(1);
                        0.0
                    }
                }),
            );
            k.set_priority(3.0, Some("logger"));
            k.create_job("logger");
            // Sleeps 4 ms, then posts a counter, blocking while "cmds" is full
            let mut n = 0;
            k.create_task(
                "reporter",
                0.004,
                Box::new(move |k: &mut Kernel, seg| match seg {
                    1 => {
                        k.sleep(0.004);
                        0.0
                    }
                    2 => {
                        n += 1;
                        k.post("cmds", Box::new(n as f64));
                        0.0001
                    }
                    _ => {
                        k.set_next_segment(1);
                        0.0
                    }
                }),
            );
            k.set_priority(2.0, Some("reporter"));
            k.create_job("reporter");
        }
        "cbs_soft" | "cbs_hard" => {
            // examples/advanced_demos/hierarchical_sched/Compositional_Hierarchical_Scheduling,
            // plus a PID controller in a fourth server that sometimes overruns its budget
            let names = ["waste1", "waste2", "waste3", "waste4", "waste5"];
            let periods = [0.006, 0.012, 0.006, 0.012, 0.024];
            let servers = ["part1", "part1", "part2", "part2", "part3"];
            for i in 0..5 {
                k.create_periodic_task(names[i], 0.0, periods[i], busy(0.001));
            }
            for s in ["part1", "part2", "part3"] {
                k.create_cbs(s, 0.002, 0.006, false);
            }
            for i in 0..5 {
                k.attach_cbs(names[i], servers[i]);
            }
            k.create_periodic_task("ctrl", 0.0, 0.006, var_pid_code(Pid::new(0.006, 2, 1)));
            k.create_cbs("part4", 0.0025, 0.006, scenario == "cbs_hard");
            k.attach_cbs("ctrl", "part4");
            create_logs(k, "ctrl");
        }
        "tbs" => {
            // Two periodic jobs served by a total bandwidth server next to a PID loop
            k.create_periodic_task("ctrl", 0.0, 0.006, pid_code1(Pid::new(0.006, 2, 1)));
            k.create_tbs("server", 0.4);
            k.create_periodic_task("aper1", 0.001, 0.0035, busy(0.0008));
            k.set_wcet(0.0008, Some("aper1"));
            k.attach_tbs("aper1", "server");
            k.create_periodic_task("aper2", 0.0005, 0.005, busy(0.0006));
            k.set_wcet(0.0006, Some("aper2"));
            k.attach_tbs("aper2", "server");
            for t in ["ctrl", "aper1", "aper2"] {
                create_logs(k, t);
            }
        }
        "hooks" => {
            let periods = [0.010, 0.007, 0.006];
            let names = ["pid_task1", "pid_task2", "pid_task3"];
            for i in 0..3 {
                let d = Pid::new(periods[i], i + 2, i + 1);
                k.create_periodic_task(names[i], 0.0, periods[i], pid_code1(d));
                create_logs(k, names[i]);
            }
            k.set_priority(2.0, Some("pid_task2"));
            k.set_priority(1.0, Some("pid_task3"));
            // every other job of pid_task1 has the highest priority
            k.attach_hook(
                "pid_task1",
                Hook::Arrival,
                Box::new(|k: &mut Kernel, task: &str| {
                    k.default_hook(Hook::Arrival, task);
                    let n = count("arrival");
                    k.set_priority(if n % 2 == 1 { 0.5 } else { 4.0 }, Some(task));
                }),
            );
            for (kind, name) in [
                (Hook::Start, "start"),
                (Hook::Suspend, "suspend"),
                (Hook::Resume, "resume"),
            ] {
                k.attach_hook(
                    "pid_task2",
                    kind,
                    Box::new(move |k: &mut Kernel, task: &str| {
                        k.default_hook(kind, task);
                        count(name);
                    }),
                );
            }
            // no default finish hook: no response-time log
            k.attach_hook(
                "pid_task2",
                Hook::Finish,
                Box::new(|_k: &mut Kernel, _task: &str| {
                    count("finish");
                }),
            );
            k.attach_hook(
                "pid_task3",
                Hook::Release,
                Box::new(|k: &mut Kernel, task: &str| {
                    k.default_hook(Hook::Release, task);
                    count("release");
                }),
            );
        }
        "trigger" => {
            // Trigger 1 (both edges every 4 ms) samples for a PID task, as in servo4;
            // trigger 2 (a 1 ms pulse every 3 ms) runs a handler at most every 5 ms
            k.set_triggers(2, TriggerType::Either);
            k.create_mailbox("Samples", 10);
            k.create_handler("sampler", 1.0, sampler_code());
            k.attach_trigger_handler(1, "sampler", 0.0);
            k.create_task("pid_task", 0.004, pid_code4(Pid::new(0.004, 2, 1)));
            k.create_handler(
                "counter",
                2.0,
                Box::new(|_k: &mut Kernel, seg| {
                    if seg == 1 {
                        count("counter");
                        0.0003
                    } else {
                        FINISHED
                    }
                }),
            );
            k.attach_trigger_handler(2, "counter", 0.005);
            create_logs(k, "pid_task");
        }
        "clock_slow" | "clock_fast" | "clock_sync" => {
            // servo1 on a kernel whose clock has an offset and drifts
            match scenario {
                "clock_slow" => k.set_clock(0.0013, -0.01),
                "clock_fast" => k.set_clock(0.0, 0.01),
                _ => k.set_clock(0.0, 0.02),
            }
            k.create_periodic_task("pid_task", 0.0, 0.006, pid_code1(Pid::new(0.006, 2, 1)));
            create_logs(k, "pid_task");
            if scenario == "clock_sync" {
                // sets the local clock back by 1 ms every 50 ms
                k.create_handler(
                    "sync",
                    1.0,
                    Box::new(|k: &mut Kernel, seg| {
                        if seg > 1 {
                            return FINISHED;
                        }
                        let now = k.current_time();
                        k.set_current_time(now - 0.001);
                        0.0001
                    }),
                );
                k.create_periodic_timer("sync_timer", 0.05, 0.05, "sync");
            }
        }
        "dvs" => {
            k.create_periodic_task("pid_task", 0.0, 0.006, pid_code1(Pid::new(0.006, 2, 1)));
            create_logs(k, "pid_task");
            // toggles the CPU speed between half and full every 100 ms
            let mut n = 0;
            k.create_handler(
                "dvs",
                1.0,
                Box::new(move |k: &mut Kernel, seg| {
                    if seg > 1 {
                        return FINISHED;
                    }
                    n += 1;
                    k.set_cpu_scaling(if n % 2 == 1 { 0.5 } else { 1.0 });
                    0.0001
                }),
            );
            k.create_periodic_timer("dvs_timer", 0.0507, 0.1, "dvs");
        }
        "ttdisp" => {
            // After examples/advanced_demos/time_triggered_dispatcher: tasks 1-3 run in
            // the slots of an offline table (1 ms slots), waste3 under EDF in the free ones
            k.create_periodic_task("ctrl", 0.0, 0.006, pid_code1(Pid::new(0.006, 2, 1)));
            k.create_periodic_task("waste1", 0.0, 0.006, busy(0.001));
            k.create_periodic_task("waste2", 0.0, 0.008, busy(0.001));
            k.create_periodic_task("waste3", 0.0, 0.007, busy(0.002));
            k.create_time_triggered_dispatcher("Off_Sched", 0.001, &[1, 1, 2, 3, 0, 0]);
            for t in ["ctrl", "waste2", "waste3"] {
                create_logs(k, t);
            }
        }
        _ => panic!("unknown scenario {scenario}"),
    }
}

fn build(scenario: &str, compat: bool) -> (Kernel, usize) {
    if !scenario.starts_with("three_") && !scenario.starts_with("servo") {
        let cpus = if scenario == "mon_multicore" { 2 } else { 1 };
        let policy = if scenario.starts_with("cbs_") || scenario == "tbs" || scenario == "ttdisp" {
            Policy::EarliestDeadlineFirst
        } else {
            Policy::FixedPriority
        };
        let mut k = if scenario == "hooks" {
            Kernel::new(4, 3, policy)
        } else {
            Kernel::with_cpus(2, 1, policy, cpus)
        };
        k.set_compat_truetime2(compat);
        build_phase2(&mut k, scenario);
        assert!(!k.has_error(), "init error: {:?}", k.take_error());
        return (k, if scenario == "hooks" { 3 } else { 1 });
    }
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
    COUNTS.with(|c| c.borrow_mut().clear());
    let (mut k, n) = build(scenario, true);
    let mut plants: Vec<Servo> = (0..n).map(|_| Servo::default()).collect();
    let recs = if scenario == "trigger" {
        cosimulate_triggers(&mut k, &mut plants, &trigger_signals(), 2.0)
    } else {
        cosimulate(&mut k, &mut plants, &reference, 2.0).expect("simulation")
    };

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

    // Hook and handler counters
    for line in golden.lines().filter(|l| l.starts_with("#count")) {
        let cols: Vec<&str> = line.split(',').collect();
        let got = COUNTS.with(|c| c.borrow().get(cols[1]).copied().unwrap_or(0));
        assert_eq!(
            cols[2].parse::<i32>().unwrap(),
            got,
            "{scenario}: count {}",
            cols[1]
        );
    }

    // CBS counters
    for line in golden.lines().filter(|l| l.starts_with("#cbs")) {
        let cols: Vec<&str> = line.split(',').collect();
        let want: Vec<i32> = cols[2..].iter().map(|c| c.parse().unwrap()).collect();
        let got = vec![k.get_cbs_periods(cols[1]), k.get_cbs_overruns(cols[1])];
        assert_eq!(want, got, "{scenario}: CBS {} periods, overruns", cols[1]);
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

// Phase 2: monitors, events, semaphores and blocking mailboxes
#[test]
fn golden_monitor_priority_inheritance() {
    run_and_compare("mon_pi");
}
#[test]
fn golden_monitor_context_switch() {
    run_and_compare("mon_pi_cs");
}
#[test]
fn golden_monitor_multicore() {
    run_and_compare("mon_multicore");
}
#[test]
fn golden_monitor_events() {
    run_and_compare("mon_event");
}
#[test]
fn golden_semaphores() {
    run_and_compare("sem");
}
#[test]
fn golden_blocking_mailboxes() {
    run_and_compare("mbox");
}

// Phase 2: CBS and TBS servers
#[test]
fn golden_cbs_soft() {
    run_and_compare("cbs_soft");
}
#[test]
fn golden_cbs_hard() {
    run_and_compare("cbs_hard");
}
#[test]
fn golden_tbs() {
    run_and_compare("tbs");
}

// Phase 2: user hooks and external triggers
#[test]
fn golden_user_hooks() {
    run_and_compare("hooks");
}
#[test]
fn golden_external_triggers() {
    run_and_compare("trigger");
}

// Phase 2: clock offset and drift
#[test]
fn golden_clock_slow() {
    run_and_compare("clock_slow");
}
#[test]
fn golden_clock_fast() {
    run_and_compare("clock_fast");
}
#[test]
fn golden_clock_sync() {
    run_and_compare("clock_sync");
}
#[test]
fn golden_cpu_scaling_from_handler() {
    run_and_compare("dvs");
}

// Phase 2: time-triggered dispatcher
#[test]
fn golden_time_triggered_dispatcher() {
    run_and_compare("ttdisp");
}
