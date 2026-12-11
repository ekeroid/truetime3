"""The Python API must reproduce the golden traces of the original
TrueTime 2.0 kernel (golden/*.csv, produced by tools/oracle).

Kernel event times, schedules and timing logs must match bit for bit.
Control signals are compared with a tight tolerance only, because the
plant here is integrated with a generic matrix exponential rather than the
oracle's closed-form servo solution.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import truetime as tt

GOLDEN = Path(__file__).resolve().parent.parent / "golden"


def pid_data(h, y, u):
    return SimpleNamespace(u=0.0, Iold=0.0, Dold=0.0, yold=0.0, t=0.0, K=0.96, Ti=0.12, Td=0.049,
                           beta=0.5, N=10.0, h=h, rChan=1, yChan=y, uChan=u, late=False)


def pidcalc(d, r, y):
    P = d.K * (d.beta * r - y)
    I = d.Iold
    D = d.Td / (d.N * d.h + d.Td) * d.Dold + d.N * d.K * d.Td / (d.N * d.h + d.Td) * (d.yold - y)
    d.u = P + I + D
    d.Iold = d.Iold + d.K * d.h / d.Ti * (r - y)
    d.Dold = D
    d.yold = y


# classic segment-style code functions, as in the TrueTime examples
def pid_code1(k, seg, d):
    if seg == 1:
        pidcalc(d, k.analog_in(d.rChan), k.analog_in(d.yChan))
        return 0.002
    k.analog_out(d.uChan, d.u)
    return tt.FINISHED


def pid_code3(k, seg, d):
    if seg == 1:
        d.t = k.current_time()
        return 0.0
    if seg == 2:
        pidcalc(d, k.analog_in(d.rChan), k.analog_in(d.yChan))
        return 0.002
    if seg == 3:
        k.analog_out(d.uChan, d.u)
        d.t += d.h
        k.sleep_until(d.t)
        return 0.0
    k.set_next_segment(2)
    return 0.0


# the same controller in generator style
def pid_job(k, d):
    pidcalc(d, k.analog_in(d.rChan), k.analog_in(d.yChan))
    yield 0.002
    k.analog_out(d.uChan, d.u)


def pid_loop(k, d):  # implementation 3 as an endless generator
    d.t = k.current_time()
    yield 0.0
    while True:
        pidcalc(d, k.analog_in(d.rChan), k.analog_in(d.yChan))
        yield 0.002
        k.analog_out(d.uChan, d.u)
        d.t += d.h
        k.sleep_until(d.t)
        yield 0.0
        yield 0.0  # the original's 4th segment (ttSetNextSegment) costs one kernel pass


def pid_skips(k, seg, d):
    if seg == 1:
        if d.late:
            d.late = False
            return tt.FINISHED
        pidcalc(d, k.analog_in(d.rChan), k.analog_in(d.yChan))
        return 0.002
    k.analog_out(d.uChan, d.u)
    if k.current_time() > k.get_abs_deadline():
        d.late = True
    return tt.FINISHED


def kill_from_invoker(prefix):
    def code(k, seg, _):
        inv = k.get_invoker() or ""
        if inv.startswith(prefix):
            k.kill_job(inv[len(prefix):])
        return tt.FINISHED
    return code


# ---------------------------------------------------------------- Phase 2
# Monitors, events, semaphores and blocking mailboxes (same as tools/oracle)

def crit_code(mon, crit, tail=0.0, pid=None):
    """Enter monitor, work `crit` inside it (optionally a PID step), exit, work `tail`."""
    def code(k, seg, _):
        if seg == 1:
            k.enter_monitor(mon)
            return 0.0
        if seg == 2:
            if pid:
                pidcalc(pid, k.analog_in(pid.rChan), k.analog_in(pid.yChan))
            return crit
        if seg == 3:
            k.exit_monitor(mon)
            if pid:
                k.analog_out(pid.uChan, pid.u)
            return tail if tail > 0 else tt.FINISHED
        return tt.FINISHED
    return code


def crit_job(mon, crit, tail=0.0, pid=None):
    """crit_code as a generator."""
    def job(k, _):
        k.enter_monitor(mon)
        yield 0.0
        if pid:
            pidcalc(pid, k.analog_in(pid.rChan), k.analog_in(pid.yChan))
        yield crit
        k.exit_monitor(mon)
        if pid:
            k.analog_out(pid.uChan, pid.u)
        if tail > 0:
            yield tail
    return job


def busy(c):
    return lambda k, seg, _: c if seg == 1 else tt.FINISHED


def create_logs(k, task):
    for lt in (tt.RESPONSE_TIME, tt.RELEASE_LATENCY, tt.START_LATENCY):
        k.create_log(task, lt, 2000)


def build_phase2(k, scenario, gen):
    crit = crit_job if gen else crit_code
    if scenario in ("mon_pi", "mon_pi_cs"):
        k.create_monitor("mutex")
        k.create_periodic_task("ctrl", 0.001, 0.010, crit("mutex", 0.001, pid=pid_data(0.010, 2, 1)))
        k.set_priority(1, "ctrl")
        k.create_periodic_task("medium", 0.0015, 0.010, busy(0.004))
        k.set_priority(2, "medium")
        k.create_periodic_task("low", 0.0, 0.025, crit("mutex", 0.003, 0.0005))
        k.set_priority(3, "low")
        create_logs(k, "ctrl")
        create_logs(k, "low")
    elif scenario == "mon_multicore":
        k.create_monitor("mutex")
        k.create_periodic_task("high", 0.001, 0.010, crit("mutex", 0.001, pid=pid_data(0.010, 2, 1)))
        k.set_priority(1, "high")
        k.create_periodic_task("low", 0.0, 0.020, crit("mutex", 0.004, 0.0005))
        k.set_priority(3, "low")
        k.set_cpu_affinity("low", 2)
        k.create_periodic_task("mid", 0.0005, 0.010, busy(0.003))
        k.set_priority(2, "mid")
        k.set_cpu_affinity("mid", 2)
        create_logs(k, "high")
    elif scenario == "mon_event":
        b = SimpleNamespace(count=0, logged=0, sample=0.0, y=0.0, pid=pid_data(0.006, 2, 1))
        k.create_monitor("buf")
        k.create_event("nonempty", "buf")
        k.create_event("tick")

        def sampler(k, seg, _):
            if seg == 1:
                k.enter_monitor("buf")
                return 0.0
            if seg == 2:
                b.sample = k.analog_in(2)
                b.count += 1
                k.notify_all("nonempty")
                return 0.0005
            k.exit_monitor("buf")
            return tt.FINISHED

        def ctrl(k, seg, _):
            if seg == 1:
                k.enter_monitor("buf")
                return 0.0
            if seg == 2:
                if b.count == 0:
                    k.wait("nonempty")
                    k.set_next_segment(2)
                    return 0.0
                b.y, b.count = b.sample, 0
                return 0.0002
            if seg == 3:
                k.exit_monitor("buf")
                pidcalc(b.pid, k.analog_in(1), b.y)
                return 0.0015
            k.analog_out(1, b.pid.u)
            k.set_next_segment(1)
            return 0.0

        def ctrl_loop(k, _):
            while True:
                k.enter_monitor("buf")
                yield 0.0
                while b.count == 0:
                    k.wait("nonempty")  # releases the monitor until notified
                    yield 0.0
                b.y, b.count = b.sample, 0
                yield 0.0002
                k.exit_monitor("buf")
                pidcalc(b.pid, k.analog_in(1), b.y)
                yield 0.0015
                k.analog_out(1, b.pid.u)
                yield 0.0

        def logger(k, seg, _):
            if seg == 1:
                k.enter_monitor("buf")
                return 0.0
            if seg == 2:
                k.wait("nonempty")  # always waits for the next sample
                return 0.0
            if seg == 3:
                b.logged += 1
                k.exit_monitor("buf")
                return 0.0003
            k.set_next_segment(1)
            return 0.0

        def watcher(k, seg, _):
            if seg == 1:
                k.wait("tick")  # free event
                return 0.0
            if seg == 2:
                return 0.001
            k.set_next_segment(1)
            return 0.0

        def tick(k, seg, _):
            if seg == 1:
                k.notify("tick")
                return 0.0001
            return tt.FINISHED

        k.create_periodic_task("sampler", 0.0, 0.006, sampler)
        k.set_priority(2, "sampler")
        k.create_task("ctrl", 0.006, ctrl_loop if gen else ctrl)
        k.set_priority(1, "ctrl")
        k.create_job("ctrl")
        k.create_task("logger", 0.006, logger)
        k.set_priority(3, "logger")
        k.create_job("logger")
        k.create_task("watcher", 0.01, watcher)
        k.set_priority(4, "watcher")
        k.create_job("watcher")
        k.create_handler("tick_handler", 1, tick)
        k.create_periodic_timer("tick_timer", 0.0025, 0.01, "tick_handler")
        create_logs(k, "sampler")
    elif scenario == "sem":
        k.create_semaphore("samples", 0)
        k.create_semaphore("mutex", 1, 1)

        def tick(k, seg, _):
            if seg == 1:
                k.give("samples")
                return 0.0001
            return tt.FINISHED

        def ctrl(k, seg, d):
            if seg == 1:
                k.take("samples")
                return 0.0
            if seg == 2:
                pidcalc(d, k.analog_in(d.rChan), k.analog_in(d.yChan))
                return 0.002
            k.analog_out(d.uChan, d.u)
            k.set_next_segment(1)
            return 0.0

        def ctrl_loop(k, d):
            while True:
                k.take("samples")
                yield 0.0
                pidcalc(d, k.analog_in(d.rChan), k.analog_in(d.yChan))
                yield 0.002
                k.analog_out(d.uChan, d.u)
                yield 0.0

        def mutex(crit, gives):
            def job(k, _):
                k.take("mutex")
                yield 0.0
                yield crit
                for _ in range(gives):  # beyond maxval is a no-op
                    k.give("mutex")
            return job

        k.create_handler("tick_handler", 1, tick)
        k.create_periodic_timer("tick_timer", 0.0, 0.006, "tick_handler")
        k.create_task("ctrl", 0.006, ctrl_loop if gen else ctrl, pid_data(0.006, 2, 1))
        k.set_priority(1, "ctrl")
        k.create_job("ctrl")
        for name, start, period, c, gives, prio in [("a", 0.0005, 0.007, 0.002, 1, 2),
                                                    ("b", 0.0, 0.011, 0.003, 2, 3),
                                                    ("c", 0.0002, 0.013, 0.001, 1, 4)]:
            k.create_periodic_task(name, start, period, mutex(c, gives))
            k.set_priority(prio, name)
        for name in "abc":
            create_logs(k, name)
    elif scenario == "mbox":
        k.create_mailbox("samples", 2)
        k.create_mailbox("cmds", 1)

        def sampler(k, seg, _):
            if seg > 1:
                return tt.FINISHED
            k.try_post("samples", k.analog_in(2))  # wakes a blocked reader
            return 0.0002

        def drain(k, seg, _):
            if seg > 1:
                return tt.FINISHED
            k.try_fetch("cmds")  # wakes a blocked writer
            return 0.0001

        def ctrl(k, seg, d):
            if seg == 1:
                k.fetch("samples")
                return 0.0
            if seg == 2:
                pidcalc(d, k.analog_in(d.rChan), k.retrieve("samples"))
                return 0.0018
            k.analog_out(d.uChan, d.u)
            k.set_next_segment(1)
            return 0.0

        def ctrl_loop(k, d):
            while True:
                k.fetch("samples")
                yield 0.0
                pidcalc(d, k.analog_in(d.rChan), k.retrieve("samples"))
                yield 0.0018
                k.analog_out(d.uChan, d.u)
                yield 0.0

        def logger(k, _):
            while True:
                k.fetch("cmds")
                yield 0.0
                k.retrieve("cmds")
                yield 0.007
                yield 0.0

        def reporter(k, d):  # sleeps 4 ms, then posts a counter, blocking while full
            while True:
                k.sleep(0.004)
                yield 0.0
                d.n += 1
                k.post("cmds", d.n)
                yield 0.0001
                yield 0.0

        k.create_handler("sampler", 1, sampler)
        k.create_periodic_timer("sample_timer", 0.0, 0.006, "sampler")
        k.create_handler("drain", 2, drain)
        k.create_periodic_timer("drain_timer", 0.003, 0.030, "drain")
        k.create_task("ctrl", 0.006, ctrl_loop if gen else ctrl, pid_data(0.006, 2, 1))
        k.set_priority(1, "ctrl")
        k.create_job("ctrl")
        k.create_task("logger", 0.006, logger)
        k.set_priority(3, "logger")
        k.create_job("logger")
        k.create_task("reporter", 0.004, reporter, SimpleNamespace(n=0))
        k.set_priority(2, "reporter")
        k.create_job("reporter")
    elif scenario in ("cbs_soft", "cbs_hard"):
        # examples/advanced_demos/hierarchical_sched/Compositional_Hierarchical_Scheduling,
        # plus a PID controller in a fourth server that sometimes overruns its budget
        def waste(k, d):
            yield 0.001

        def var_pid(k, d):  # every third job takes 3 ms instead of 2 ms
            pidcalc(d, k.analog_in(d.rChan), k.analog_in(d.yChan))
            d.job += 1
            yield 0.003 if d.job % 3 == 0 else 0.002
            k.analog_out(d.uChan, d.u)

        servers = {"waste1": "part1", "waste2": "part1", "waste3": "part2", "waste4": "part2",
                   "waste5": "part3"}
        for name, period in zip(servers, [0.006, 0.012, 0.006, 0.012, 0.024]):
            k.create_periodic_task(name, 0.0, period, waste if gen else busy(0.001))
        for name in ("part1", "part2", "part3"):
            k.create_cbs(name, 0.002, 0.006)
        for task, server in servers.items():
            k.attach_cbs(task, server)
        d = pid_data(0.006, 2, 1)
        d.job = 0
        k.create_periodic_task("ctrl", 0.0, 0.006, var_pid, d)
        k.create_cbs("part4", 0.0025, 0.006, hard=scenario == "cbs_hard")
        k.attach_cbs("ctrl", "part4")
        create_logs(k, "ctrl")
    elif scenario == "tbs":
        k.create_periodic_task("ctrl", 0.0, 0.006, pid_job if gen else pid_code1, pid_data(0.006, 2, 1))
        k.create_tbs("server", 0.4)
        for name, start, period, c in [("aper1", 0.001, 0.0035, 0.0008), ("aper2", 0.0005, 0.005, 0.0006)]:
            k.create_periodic_task(name, start, period, busy(c))
            k.set_wcet(c, name)
            k.attach_tbs(name, "server")
        for name in ("ctrl", "aper1", "aper2"):
            create_logs(k, name)
    elif scenario == "hooks":
        counts = k.counts = {}

        def count(name):
            counts[name] = counts.get(name, 0) + 1
            return counts[name]

        for i, period in enumerate([0.010, 0.007, 0.006]):
            name = f"pid_task{i + 1}"
            k.create_periodic_task(name, 0.0, period, pid_job if gen else pid_code1,
                                   pid_data(period, i + 2, i + 1))
            create_logs(k, name)
        k.set_priority(2, "pid_task2")
        k.set_priority(1, "pid_task3")

        def alternating(k, task):  # every other job has the highest priority
            k.default_hook(tt.ARRIVAL, task)
            k.set_priority(0.5 if count("arrival") % 2 else 4.0, task)

        def counting(kind, name):
            def hook(k, task):
                k.default_hook(kind, task)
                count(name)
            return hook

        k.attach_hook("pid_task1", tt.ARRIVAL, alternating)
        k.attach_hook("pid_task2", tt.START, counting(tt.START, "start"))
        k.attach_hook("pid_task2", "suspend", counting(tt.SUSPEND, "suspend"))
        k.attach_hook("pid_task2", tt.RESUME, counting(tt.RESUME, "resume"))
        k.attach_hook("pid_task2", tt.FINISH, lambda k, task: count("finish"))  # no response log
        k.attach_hook("pid_task3", tt.RELEASE, counting(tt.RELEASE, "release"))
    elif scenario == "trigger":
        counts = k.counts = {"counter": 0}
        k.create_mailbox("Samples", 10)

        def sampler(k, seg, _):
            if seg == 1:
                k.try_post("Samples", k.analog_in(2))
                k.create_job("pid_task")
                return 0.0002
            return tt.FINISHED

        def pid4(k, seg, d):
            if seg == 1:
                pidcalc(d, k.analog_in(d.rChan), k.try_fetch("Samples"))
                return 0.0018
            k.analog_out(d.uChan, d.u)
            return tt.FINISHED

        def counter(k, seg, _):
            if seg == 1:
                counts["counter"] += 1
                return 0.0003
            return tt.FINISHED

        k.create_handler("sampler", 1, sampler)
        k.attach_trigger_handler(1, "sampler")
        k.create_task("pid_task", 0.004, pid4, pid_data(0.004, 2, 1))
        k.create_handler("counter", 2, counter)
        k.attach_trigger_handler(2, "counter", min_interval=0.005)
        create_logs(k, "pid_task")
    elif scenario.startswith("clock_"):
        # servo1 on a kernel whose clock has an offset and drifts
        k.create_periodic_task("pid_task", 0.0, 0.006, pid_job if gen else pid_code1, pid_data(0.006, 2, 1))
        create_logs(k, "pid_task")
        if scenario == "clock_sync":
            def sync(k, seg, _):  # sets the local clock back by 1 ms every 50 ms
                if seg > 1:
                    return tt.FINISHED
                k.current_time(k.current_time() - 0.001)
                return 0.0001
            k.create_handler("sync", 1, sync)
            k.create_periodic_timer("sync_timer", 0.05, 0.05, "sync")
    elif scenario == "dvs":
        k.create_periodic_task("pid_task", 0.0, 0.006, pid_job if gen else pid_code1, pid_data(0.006, 2, 1))
        create_logs(k, "pid_task")
        state = {"n": 0}

        def dvs(k, seg, _):  # toggles the CPU speed between half and full every 100 ms
            if seg > 1:
                return tt.FINISHED
            state["n"] += 1
            k.set_cpu_scaling(0.5 if state["n"] % 2 else 1.0)
            return 0.0001

        k.create_handler("dvs", 1, dvs)
        k.create_periodic_timer("dvs_timer", 0.0507, 0.1, "dvs")
    elif scenario == "ttdisp":
        # After examples/advanced_demos/time_triggered_dispatcher: tasks 1-3 run in
        # the slots of an offline table (1 ms slots), waste3 under EDF in the free ones
        k.create_periodic_task("ctrl", 0.0, 0.006, pid_job if gen else pid_code1, pid_data(0.006, 2, 1))
        k.create_periodic_task("waste1", 0.0, 0.006, busy(0.001))
        k.create_periodic_task("waste2", 0.0, 0.008, busy(0.001))
        k.create_periodic_task("waste3", 0.0, 0.007, busy(0.002))
        k.create_time_triggered_dispatcher("Off_Sched", 0.001, [1, 1, 2, 3, 0, 0])
        for name in ("ctrl", "waste2", "waste3"):
            create_logs(k, name)
    else:
        raise ValueError(scenario)


CLOCKS = {"clock_slow": (0.0013, -0.01), "clock_fast": (0.0, 0.01), "clock_sync": (0.0, 0.02)}


def trigger_sources():
    """Trigger inputs of the `trigger` scenario: both edges of a 4 ms square
    wave from 0.5 ms, and a 1 ms pulse every 3 ms (same edges as the oracle)."""
    s1 = tt.piecewise([0.0005 + i * 0.004 for i in range(601)], [-1.0 if i % 2 else 1.0 for i in range(601)])
    t2, v2 = [], []
    for i in range(701):
        t2 += [i * 0.003, i * 0.003 + 0.001]
        v2 += [1.0, 0.0]
    return s1, tt.piecewise(t2, v2)


PHASE2 = ["mon_pi", "mon_pi_cs", "mon_multicore", "mon_event", "sem", "mbox", "cbs_soft", "cbs_hard",
          "tbs", "hooks", "trigger", "clock_slow", "clock_fast", "clock_sync",
          "dvs", "ttdisp"]


def build(scenario, style="classic"):
    if scenario in PHASE2:
        n = 3 if scenario == "hooks" else 1
        k = tt.Kernel(n + 1, n, "EDF" if scenario.startswith(("cbs", "tbs", "ttdisp")) else "FP",
                      cpus=2 if scenario == "mon_multicore" else 1,
                      context_switch=0.0001 if scenario == "mon_pi_cs" else 0.0,
                      compat_truetime2=True,
                      triggers=2 if scenario == "trigger" else 0, trigger_type="either",
                      clock_offset=CLOCKS.get(scenario, (0, 0))[0],
                      clock_drift=CLOCKS.get(scenario, (0, 0))[1])
        build_phase2(k, scenario, style == "generator")
        sim = tt.Simulation()
        sim.connect(tt.square_wave(1.0), k.input(1), name="r")
        for i in range(n):
            plant = tt.LTIPlant.from_tf([1000], [1, 1, 0], name=f"servo{i + 1}")
            sim.connect(plant.output(1), k.input(i + 2))
            sim.connect(k.output(i + 1), plant.input(1))
        if scenario == "trigger":
            s1, s2 = trigger_sources()
            sim.connect(s1, k.trigger(1), name="trig1")
            sim.connect(s2, k.trigger(2), name="trig2")
        return k, sim
    three = scenario.startswith("three_")
    policy = "DM" if scenario in ("three_dm", "three_nonpreempt", "three_multicore") else (
        "EDF" if three else "FP")
    k = tt.Kernel(4 if three else 2, 3 if three else 1, policy,
                  cpus=2 if scenario == "three_multicore" else 1,
                  context_switch=0.0002 if scenario == "servo1cs" else 0.0,
                  compat_truetime2=True)
    plants = [tt.LTIPlant.from_tf([1000], [1, 1, 0], name=f"servo{i + 1}") for i in range(3 if three else 1)]
    gen = style == "generator"
    if scenario in ("servo1", "servo1cs"):
        k.create_periodic_task("pid_task", 0.0, 0.006, pid_job if gen else pid_code1, pid_data(0.006, 2, 1))
    elif scenario == "servo3":
        k.create_task("pid_task", 0.006, pid_loop if gen else pid_code3, pid_data(0.006, 2, 1))
        k.create_job("pid_task")
    elif scenario == "servo4":
        def sampler(k, seg, d):
            if seg == 1:
                k.try_post("Samples", k.analog_in(2))
                k.create_job("pid_task")
                return 0.0002
            return tt.FINISHED

        def pid4(k, seg, d):
            if seg == 1:
                pidcalc(d, k.analog_in(d.rChan), k.try_fetch("Samples"))
                return 0.0018
            k.analog_out(d.uChan, d.u)
            return tt.FINISHED

        k.create_handler("timer_handler", 1, sampler)
        k.create_periodic_timer("timer", 0.0, 0.006, "timer_handler")
        k.create_mailbox("Samples", 10)
        k.create_task("pid_task", 0.006, pid4, pid_data(0.006, 2, 1))
    else:
        periods = [0.006, 0.005, 0.004]
        for i in range(3):
            code = pid_skips if scenario == "three_edf_skip" else (pid_job if gen else pid_code1)
            name = f"pid_task{i + 1}"
            k.create_periodic_task(name, 0.0, periods[i], code, pid_data(periods[i], i + 2, i + 1))
            for lt in (tt.RESPONSE_TIME, tt.RELEASE_LATENCY, tt.START_LATENCY):
                k.create_log(name, lt, 2000)
        if scenario == "three_nonpreempt":
            k.non_preemptible("pid_task1")
        if scenario == "three_multicore":
            k.set_cpu_affinity("pid_task3", 2)
        if scenario == "three_edf_kill":
            k.create_handler("dl_miss_handler", 1, kill_from_invoker("DLtimer:"))
            for i in range(3):
                k.attach_dl_handler(f"pid_task{i + 1}", "dl_miss_handler")
        if scenario == "three_wcet":
            k.create_handler("wcet_handler", 1, kill_from_invoker("WCETtimer:"))
            k.set_wcet(0.0015, "pid_task2")
            k.attach_wcet_handler("pid_task2", "wcet_handler")

    sim = tt.Simulation()
    sim.connect(tt.square_wave(1.0), k.input(1), name="r")
    for i, p in enumerate(plants):
        sim.connect(p.output(1), k.input(i + 2))
        sim.connect(k.output(i + 1), p.input(1))
    return k, sim


def load(scenario):
    rows, logs, cbs, counts = [], {}, {}, {}
    for line in (GOLDEN / f"{scenario}.csv").read_text().splitlines()[1:]:
        cols = line.split(",")
        if line.startswith("#log"):
            logs[(cols[1], int(cols[2]))] = [float(c) for c in cols[3:]]
        elif line.startswith("#cbs"):
            cbs[cols[1]] = [int(c) for c in cols[2:]]
        elif line.startswith("#count"):
            counts[cols[1]] = int(cols[2])
        else:
            rows.append(cols)
    return rows, logs, cbs, counts


SCENARIOS = ["servo1", "servo1cs", "servo3", "servo4", "three_dm", "three_edf", "three_edf_kill",
             "three_edf_skip", "three_nonpreempt", "three_multicore", "three_wcet"] + PHASE2


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_golden(scenario):
    rows, logs, cbs, counts = load(scenario)
    k, sim = build(scenario)
    res = sim.run(2.0, log_interval=0)
    ev = res.kernel_events["kernel"]
    # the oracle also stops at the last event <= 2.0
    assert len(ev) == len(rows), f"{len(ev)} events vs {len(rows)}"
    n = len(rows[0]) - 2
    for i, (row, e) in enumerate(zip(rows, ev)):
        assert float(row[0]) == e.time, f"event {i}"
        np.testing.assert_allclose(e.outputs, [float(c) for c in row[1:1 + n]], rtol=1e-7, atol=1e-8,
                                   err_msg=f"event {i} t={e.time}")
        assert row[-1] == " ".join(f"{v:g}" for v in e.schedule), f"event {i} t={e.time}"
    for (task, lt), want in logs.items():
        assert k.log_values(task, lt) == want, f"log {task} {lt}"
    for name, want in cbs.items():
        assert [k.get_cbs_periods(name), k.get_cbs_overruns(name)] == want, f"CBS {name}"
    for name, want in counts.items():
        assert k.counts.get(name, 0) == want, f"count {name}"


@pytest.mark.parametrize("scenario", ["servo1", "servo1cs", "servo3", "three_dm", "three_edf"] + PHASE2)
def test_golden_generator_style(scenario):
    """Generator-style code functions give the identical schedule."""
    rows = load(scenario)[0]
    k, sim = build(scenario, style="generator")
    ev = sim.run(2.0, log_interval=0).kernel_events["kernel"]
    assert [float(r[0]) for r in rows] == [e.time for e in ev]
    assert [r[-1] for r in rows] == [" ".join(f"{v:g}" for v in e.schedule) for e in ev]
