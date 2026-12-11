//! Behaviour where TrueTime 3 deliberately differs from TrueTime 2.0
//! (default mode). `set_compat_truetime2(true)` restores the original.

use std::cell::RefCell;
use std::rc::Rc;

use truetime_core::{CodeFn, Kernel, LogType, Policy, TaskState, FINISHED};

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

// ---------------------------------------------------------------------
// Phase 2: monitors, events, semaphores and blocking mailboxes
// ---------------------------------------------------------------------

fn proc_index(k: &Kernel, name: &str) -> usize {
    k.procs().iter().position(|p| p.name == name).unwrap()
}

/// Times at which `name` entered `state`, from the schedule trace.
fn entered(k: &Kernel, name: &str, state: TaskState) -> Vec<f64> {
    let i = proc_index(k, name);
    k.trace()
        .iter()
        .filter(|e| e.proc == i && e.state == state)
        .map(|e| e.time)
        .collect()
}

/// Enter `mon`, work `crit` inside it, exit.
fn critical(mon: &'static str, crit: f64) -> CodeFn {
    Box::new(move |k: &mut Kernel, seg| match seg {
        1 => {
            k.enter_monitor(mon);
            0.0
        }
        2 => crit,
        3 => {
            k.exit_monitor(mon);
            FINISHED
        }
        _ => FINISHED,
    })
}

#[test]
fn blocking_charges_one_context_switch() {
    for compat in [false, true] {
        let mut k = Kernel::new(0, 0, Policy::FixedPriority);
        k.set_compat_truetime2(compat);
        k.set_context_switch_overhead(0.0001);
        k.create_monitor("m");
        k.create_periodic_task("low", 0.0, 1.0, critical("m", 0.003));
        k.set_priority(2.0, Some("low"));
        k.create_periodic_task("high", 0.001, 1.0, critical("m", 0.001));
        k.set_priority(1.0, Some("high"));
        run(&mut k, 0.01);
        // high is released at 0.001 (one switch for the release and one for
        // preempting low), starts at 0.0012 and blocks at once.
        let blocked = entered(&k, "high", TaskState::Waiting)[0];
        assert!((blocked - 0.0012).abs() < 1e-9, "blocked at {blocked}");
        let resumed = *entered(&k, "low", TaskState::Running)
            .iter()
            .find(|&&t| t > blocked)
            .unwrap();
        let switches = ((resumed - blocked) / 0.0001).round() as i32;
        // Original: the suspend hook runs in ttEnterMonitor and again in
        // runKernel, so two context switches are simulated.
        assert_eq!(switches, if compat { 2 } else { 1 }, "compat={compat}");
    }
}

#[test]
fn sleeping_charges_one_context_switch() {
    for compat in [false, true] {
        let mut k = Kernel::new(0, 0, Policy::FixedPriority);
        k.set_compat_truetime2(compat);
        k.set_context_switch_overhead(0.0001);
        k.create_task(
            "sleeper",
            1.0,
            Box::new(|k: &mut Kernel, seg| match seg {
                1 => {
                    k.sleep(0.005);
                    0.0
                }
                2 => 0.001,
                _ => FINISHED,
            }),
        );
        k.set_priority(1.0, Some("sleeper"));
        k.create_periodic_task("other", 0.0, 1.0, work(0.004));
        k.set_priority(2.0, Some("other"));
        k.create_job("sleeper");
        run(&mut k, 0.01);
        let slept = entered(&k, "sleeper", TaskState::Sleeping)[0];
        let other = entered(&k, "other", TaskState::Running)[0];
        let switches = ((other - slept) / 0.0001).round() as i32;
        assert_eq!(switches, if compat { 2 } else { 1 }, "compat={compat}");
    }
}

/// A reader blocked in `fetch`, woken by `try_post` from a handler that
/// keeps running afterwards; and a writer blocked in `post`, woken by
/// `try_fetch` from a handler.
fn woken_by_try(compat: bool, writer: bool) -> (TaskState, TaskState) {
    let mut k = Kernel::new(0, 0, Policy::FixedPriority);
    k.set_compat_truetime2(compat);
    k.create_mailbox("mb", 1);
    k.create_task(
        "t",
        1.0,
        Box::new(move |k: &mut Kernel, seg| match seg {
            1 => {
                if writer {
                    k.post("mb", Box::new(1.0));
                    k.post("mb", Box::new(2.0)); // full: blocks
                } else {
                    k.fetch("mb"); // empty: blocks
                }
                0.0
            }
            _ => FINISHED,
        }),
    );
    k.create_handler(
        "h",
        1.0,
        Box::new(move |k: &mut Kernel, seg| {
            if seg > 1 {
                return FINISHED;
            }
            if writer {
                k.try_fetch("mb");
            } else {
                k.try_post("mb", Box::new(1.0));
            }
            0.001
        }),
    );
    k.create_job("t");
    k.create_timer("wake", 0.002, "h");
    let t = proc_index(&k, "t");
    k.run(0.0).unwrap();
    let before = k.procs()[t].state;
    k.run(0.002).unwrap(); // h has woken t and runs for 1 ms more
    (before, k.procs()[t].state)
}

#[test]
fn try_post_and_try_fetch_make_woken_task_ready() {
    for writer in [false, true] {
        assert_eq!(
            woken_by_try(false, writer),
            (TaskState::Waiting, TaskState::Ready)
        );
        // Original: the woken task sits in the ready queue in state WAITING.
        assert_eq!(
            woken_by_try(true, writer),
            (TaskState::Waiting, TaskState::Waiting)
        );
    }
}

#[test]
fn priority_inheritance_across_cores() {
    for compat in [false, true] {
        let mut k = Kernel::with_cpus(0, 0, Policy::FixedPriority, 2);
        k.set_compat_truetime2(compat);
        k.create_monitor("m");
        k.create_periodic_task("high", 0.001, 1.0, critical("m", 0.001));
        k.set_priority(1.0, Some("high"));
        // low holds the monitor on core 2, behind mid
        k.create_periodic_task("low", 0.0, 1.0, critical("m", 0.004));
        k.set_priority(3.0, Some("low"));
        k.set_cpu_affinity("low", 2);
        k.create_periodic_task("mid", 0.0005, 1.0, work(0.003));
        k.set_priority(2.0, Some("mid"));
        k.set_cpu_affinity("mid", 2);
        run(&mut k, 0.01);
        let resumed = entered(&k, "low", TaskState::Running)[1];
        // With inheritance low preempts mid as soon as high blocks at 0.001.
        // Original: low's place in core 2's ready queue is not updated, so it
        // waits for mid to finish at 0.0035.
        let want = if compat { 0.0035 } else { 0.001 };
        assert!((resumed - want).abs() < 1e-9, "compat={compat}: {resumed}");
    }
}

// ---------------------------------------------------------------------
// Phase 2: CBS and TBS servers
// ---------------------------------------------------------------------

#[test]
fn throttled_hard_cbs_task_sleeps() {
    for compat in [false, true] {
        let mut k = Kernel::new(0, 0, Policy::EarliestDeadlineFirst);
        k.set_compat_truetime2(compat);
        k.create_periodic_task("t", 0.0, 0.010, work(0.003));
        k.create_cbs("server", 0.001, 0.010, true);
        k.attach_cbs("t", "server");
        let t = proc_index(&k, "t");
        k.run(0.0).unwrap();
        k.run(0.001).unwrap(); // budget exhausted: t sleeps until 0.010
                               // Original: the throttled task stays READY while it sleeps.
        let want = if compat {
            TaskState::Ready
        } else {
            TaskState::Sleeping
        };
        assert_eq!(k.procs()[t].state, want, "compat={compat}");
        run(&mut k, 0.05);
        // one overload per period, ended at 0.01, 0.02, ..., 0.05
        assert_eq!(k.get_cbs_overruns("server"), 5);
    }
}

#[test]
fn tbs_deadline_is_assigned_once_per_job() {
    for compat in [false, true] {
        let mut k = Kernel::new(0, 0, Policy::EarliestDeadlineFirst);
        k.set_compat_truetime2(compat);
        k.create_tbs("server", 0.5);
        for (name, c) in [("a", 0.002), ("b", 0.001)] {
            k.create_task(name, 1.0, work(c));
            k.set_wcet(c, Some(name));
            k.attach_tbs(name, "server");
        }
        k.create_job("a");
        k.create_job_at("b", 0.001);
        k.run(0.0).unwrap();
        assert_eq!(k.get_abs_deadline_of("a"), 0.004); // 0 + 0.002/0.5
        k.run(0.001).unwrap(); // b arrives while a is still running
        assert_eq!(
            k.get_abs_deadline_of("b"),
            if compat { 0.010 } else { 0.006 }
        );
        // Original: a's deadline is pushed back as well, to 0.004 + 0.002/0.5.
        assert_eq!(
            k.get_abs_deadline_of("a"),
            if compat { 0.008 } else { 0.004 }
        );
    }
}

#[test]
fn tbs_handler_runs_on_the_server_core() {
    for compat in [false, true] {
        let mut k = Kernel::with_cpus(0, 0, Policy::EarliestDeadlineFirst, 2);
        k.set_compat_truetime2(compat);
        // A non-preemptible task on core 2, and a TBS job with an earlier
        // deadline (0.001 + 0.001/0.5) arriving there while it runs
        k.create_periodic_task("np", 0.0, 0.02, work(0.004));
        k.set_cpu_affinity("np", 2);
        k.non_preemptible("np");
        k.create_log("np", LogType::ResponseTime, 10);
        k.create_tbs("server", 0.5);
        k.create_task("srv", 1.0, work(0.001));
        k.set_cpu_affinity("srv", 2);
        k.set_wcet(0.001, Some("srv"));
        k.attach_tbs("srv", "server");
        k.create_job_at("srv", 0.001);
        run(&mut k, 0.01);
        let resp = k.log_values("np", LogType::ResponseTime).unwrap()[0];
        // Original: the TBS handler always runs on core 1. It re-sorts core 2's
        // ready queue while checking core 1's running task for
        // non-preemptibility, so "srv" preempts "np".
        let want = if compat { 0.005 } else { 0.004 };
        assert!((resp - want).abs() < 1e-9, "compat={compat}: {resp}");
    }
}

// ---------------------------------------------------------------------
// Phase 2: external triggers
// ---------------------------------------------------------------------

#[test]
fn first_trigger_edge_is_accepted() {
    for compat in [false, true] {
        let hits: Rc<RefCell<Vec<f64>>> = Rc::default();
        let h2 = hits.clone();
        let mut k = Kernel::new(0, 0, Policy::FixedPriority);
        k.set_compat_truetime2(compat);
        k.set_triggers(1, truetime_core::TriggerType::Rising);
        k.create_handler(
            "h",
            1.0,
            Box::new(move |k: &mut Kernel, _| {
                h2.borrow_mut().push(k.current_time());
                FINISHED
            }),
        );
        k.attach_trigger_handler(1, "h", 0.005);
        // rising edges every 2 ms from t = 0.001
        for i in 0..10 {
            let t = 0.001 + 0.001 * i as f64;
            let level = if i % 2 == 0 { 1.0 } else { 0.0 };
            if k.update_triggers(t, &[level]) {
                k.run(t).unwrap();
            }
        }
        // Original: prevHit is uninitialized (0 in the oracle), so an edge
        // before the minimum interval has passed since t = 0 is ignored, and
        // the 5 ms spacing starts from the edge at 0.005 instead.
        let want = if compat {
            vec![0.005]
        } else {
            vec![0.001, 0.007]
        };
        let got: Vec<f64> = hits
            .borrow()
            .iter()
            .map(|t| (t * 1e6).round() / 1e6)
            .collect();
        assert_eq!(got, want, "compat={compat}");
    }
}

// ---------------------------------------------------------------------
// Phase 2: clock offset and drift
// ---------------------------------------------------------------------

/// Run with the kernel's own next-hit times; returns the number of runs.
fn run_clocked(k: &mut Kernel, stop: f64) -> usize {
    let (mut t, mut n) = (0.0, 0);
    while t <= stop {
        k.run(t).expect("kernel error");
        t = k.next_hit();
        n += 1;
    }
    n
}

#[test]
fn execution_time_is_not_scaled_by_clock_drift() {
    for drift in [-0.01, 0.01] {
        for compat in [false, true] {
            let mut k = Kernel::new(0, 0, Policy::FixedPriority);
            k.set_compat_truetime2(compat);
            k.set_clock(0.0, drift);
            k.create_periodic_task("t", 0.0, 0.006, work(0.002));
            k.create_log("t", LogType::ResponseTime, 10);
            let runs = run_clocked(&mut k, 0.0115);
            let resp = k.log_values("t", LogType::ResponseTime).unwrap()[0];
            if !compat {
                // two jobs: release and finish of each
                assert_eq!(runs, 4, "drift={drift}");
                assert!((resp - 0.002).abs() < 1e-15, "drift={drift}: {resp}");
            } else if drift < 0.0 {
                // Original: a slow clock makes segments end late (2 ms / 0.99).
                assert!((resp - 0.002 / 0.99).abs() < 1e-15, "{resp}");
            } else {
                // Original: a fast clock wakes the kernel repeatedly before the
                // segment ends.
                assert!(runs > 8, "runs={runs}");
            }
        }
    }
}

#[test]
fn set_current_time_shifts_local_clock_only() {
    let mut k = Kernel::new(0, 0, Policy::FixedPriority);
    let seen: Rc<RefCell<Vec<f64>>> = Rc::default();
    let s2 = seen.clone();
    k.create_periodic_task(
        "t",
        0.0,
        0.01,
        Box::new(move |k: &mut Kernel, seg| {
            if seg == 1 {
                let now = k.current_time();
                s2.borrow_mut().push((now * 1e9).round() / 1e9);
                if (now - 0.02).abs() < 1e-9 {
                    let old = k.set_current_time(0.025); // the clock jumps 5 ms ahead
                    assert_eq!(old, now);
                }
                0.001
            } else {
                FINISHED
            }
        }),
    );
    run_clocked(&mut k, 0.036);
    // Jobs are released on the local clock: 0, 0.01, 0.02, then 0.03, 0.04
    assert_eq!(*seen.borrow(), [0.0, 0.01, 0.02, 0.03, 0.04]);
    // which after the jump is simulation time 0.025, 0.035 (the trace uses
    // simulation time)
    let starts: Vec<f64> = entered(&k, "t", TaskState::Running)
        .iter()
        .map(|t| (t * 1e9).round() / 1e9)
        .collect();
    assert_eq!(starts, [0.0, 0.01, 0.02, 0.025, 0.035]);
}

// ---------------------------------------------------------------------
// Phase 2: time-triggered dispatcher
// ---------------------------------------------------------------------

#[test]
fn dispatcher_slot_numbers_beyond_single_precision() {
    for compat in [false, true] {
        let mut k = Kernel::new(0, 0, Policy::FixedPriority);
        k.set_compat_truetime2(compat);
        // 1 s slots, and a clock that starts at slot 2^24 + 1 (an odd slot)
        k.set_clock(16_777_217.0, 0.0);
        k.create_task("a", 10.0, work(0.5));
        k.create_task("b", 10.0, work(0.5));
        k.create_time_triggered_dispatcher("d", 1.0, &[1, 2]);
        k.create_job("a");
        k.create_job("b");
        run_clocked(&mut k, 0.1);
        // Slot 2^24 + 1 belongs to task 2 ("b"). Original: (float) rounds the
        // slot number to 2^24, so task 1 runs instead.
        let first = if compat { "a" } else { "b" };
        assert_eq!(
            entered(&k, first, TaskState::Running),
            [0.0],
            "compat={compat}"
        );
    }
}
