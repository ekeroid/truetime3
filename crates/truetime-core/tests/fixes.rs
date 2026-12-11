//! Behaviour where TrueTime 3 deliberately differs from TrueTime 2.0
//! (default mode). `set_compat_truetime2(true)` restores the original.

use std::cell::RefCell;
use std::rc::Rc;

use truetime_core::{CodeFn, Kernel, LogType, Policy, FINISHED};

fn run(k: &mut Kernel, stop: f64) {
    let mut t = 0.0;
    while t <= stop {
        let dt = k.run(t).expect("kernel error");
        t += dt;
    }
}

fn work(c: f64) -> CodeFn {
    Box::new(move |_k: &mut Kernel, seg| if seg == 1 { c } else { FINISHED })
}

/// Overloaded EDF task set (U = 2/6 + 2/5 + 2/4 = 1.23), as threeservos.
fn overloaded(compat: bool) -> Kernel {
    let mut k = Kernel::new(0, 0, Policy::EarliestDeadlineFirst);
    k.set_compat_truetime2(compat);
    for (name, p) in [("t1", 0.006), ("t2", 0.005), ("t3", 0.004)] {
        k.create_periodic_task(name, 0.0, p, work(0.002));
        k.create_log(name, LogType::ResponseTime, 1000);
        k.create_log(name, LogType::StartLatency, 1000);
        k.create_log(name, LogType::ExecTime, 1000);
    }
    k
}

#[test]
fn start_latency_log_is_bounded_by_response_time() {
    let mut k = overloaded(false);
    run(&mut k, 0.5);
    for name in ["t1", "t2", "t3"] {
        let start = k.log_values(name, LogType::StartLatency).unwrap().to_vec();
        let resp = k.log_values(name, LogType::ResponseTime).unwrap().to_vec();
        for (s, r) in start.iter().zip(&resp) {
            assert!(
                *s >= -1e-12 && *s <= r + 1e-12,
                "{name}: start latency {s} > response {r}"
            );
        }
    }
}

#[test]
fn start_latency_log_corrupted_in_truetime2_mode() {
    let mut k = overloaded(true);
    run(&mut k, 0.5);
    let bad = ["t1", "t2", "t3"].iter().any(|name| {
        let start = k.log_values(name, LogType::StartLatency).unwrap();
        let resp = k.log_values(name, LogType::ResponseTime).unwrap();
        start.iter().zip(resp).any(|(s, r)| *s > r + 1e-9)
    });
    assert!(
        bad,
        "expected TrueTime 2.0 start-latency log artefacts under overload"
    );
}

#[test]
fn exec_time_log_is_correct() {
    let mut k = overloaded(false);
    run(&mut k, 0.5);
    for name in ["t1", "t2", "t3"] {
        let e = k.log_values(name, LogType::ExecTime).unwrap();
        assert!(!e.is_empty());
        for v in e {
            assert!((v - 0.002).abs() < 1e-9, "{name}: exec time {v}");
        }
    }
}

#[test]
fn killed_job_restarts_from_segment_one() {
    for compat in [false, true] {
        let segs: Rc<RefCell<Vec<i32>>> = Rc::default();
        let s2 = segs.clone();
        let mut k = Kernel::new(0, 0, Policy::FixedPriority);
        k.set_compat_truetime2(compat);
        // A 3 ms job every 2 ms with a 2 ms deadline: every job overruns.
        k.create_periodic_task(
            "victim",
            0.0,
            0.002,
            Box::new(move |_k: &mut Kernel, seg| {
                s2.borrow_mut().push(seg);
                if seg == 1 {
                    0.003
                } else {
                    FINISHED
                }
            }),
        );
        k.set_priority(2.0, Some("victim"));
        k.create_handler(
            "dl",
            1.0,
            Box::new(|k: &mut Kernel, _| {
                let inv = k.get_invoker().unwrap().to_string();
                k.kill_job(inv.trim_start_matches("DLtimer:"));
                FINISHED
            }),
        );
        k.attach_dl_handler("victim", "dl");
        run(&mut k, 0.02);
        let segs = segs.borrow();
        let ones = segs.iter().filter(|&&s| s == 1).count();
        let twos = segs.iter().filter(|&&s| s == 2).count();
        if compat {
            // Original: the next job resumes at segment 2 of the killed job.
            assert!(
                twos > 0,
                "compat mode should reproduce the segment carry-over"
            );
        } else {
            assert_eq!(twos, 0, "no job should ever reach segment 2 ({segs:?})");
            assert!(ones >= 9, "every period should start a fresh job ({ones})");
        }
    }
}

#[test]
fn custom_priority_function() {
    // Larger period = higher priority (anti rate-monotonic)
    let order: Rc<RefCell<Vec<&'static str>>> = Rc::default();
    let mut k = Kernel::new(0, 0, Policy::Custom(Box::new(|u| -u.deadline)));
    for (name, p) in [("fast", 0.01), ("slow", 0.1)] {
        let o = order.clone();
        k.create_periodic_task(
            name,
            0.0,
            p,
            Box::new(move |_k: &mut Kernel, seg| {
                if seg == 1 {
                    o.borrow_mut().push(name);
                    0.001
                } else {
                    FINISHED
                }
            }),
        );
    }
    run(&mut k, 0.003);
    assert_eq!(order.borrow()[..2], ["slow", "fast"]);
}

#[test]
#[ignore]
fn bench_pure_rust() {
    let mut k = overloaded(false);
    let t0 = std::time::Instant::now();
    let mut t = 0.0;
    let mut n = 0u64;
    while t <= 100.0 {
        t += k.run(t).unwrap();
        n += 1;
    }
    println!(
        "pure Rust: 100 s simulated, {n} kernel events in {:?}",
        t0.elapsed()
    );
}
