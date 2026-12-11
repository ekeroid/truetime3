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


def build(scenario, style="classic"):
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
    rows, logs = [], {}
    for line in (GOLDEN / f"{scenario}.csv").read_text().splitlines()[1:]:
        cols = line.split(",")
        if line.startswith("#log"):
            logs[(cols[1], int(cols[2]))] = [float(c) for c in cols[3:]]
        else:
            rows.append(cols)
    return rows, logs


SCENARIOS = ["servo1", "servo1cs", "servo3", "servo4", "three_dm", "three_edf", "three_edf_kill",
             "three_edf_skip", "three_nonpreempt", "three_multicore", "three_wcet"]


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_golden(scenario):
    rows, logs = load(scenario)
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


@pytest.mark.parametrize("scenario", ["servo1", "servo1cs", "servo3", "three_dm", "three_edf"])
def test_golden_generator_style(scenario):
    """Generator-style code functions give the identical schedule."""
    rows, _ = load(scenario)
    k, sim = build(scenario, style="generator")
    ev = sim.run(2.0, log_interval=0).kernel_events["kernel"]
    assert [float(r[0]) for r in rows] == [e.time for e in ev]
    assert [r[-1] for r in rows] == [" ".join(f"{v:g}" for v in e.schedule) for e in ev]
