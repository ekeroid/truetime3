"""API behaviour beyond the golden traces."""

import json

import numpy as np
import pytest

import truetime as tt


def test_exception_in_code_function_propagates():
    k = tt.Kernel(0, 1)

    def bad(k, seg, d):
        raise ZeroDivisionError("boom in task")

    k.create_periodic_task("t", 0, 0.01, bad)
    with pytest.raises(ZeroDivisionError, match="boom in task"):
        k.run(0.0)


def test_kernel_error_raises_runtime_error():
    k = tt.Kernel(1, 1)

    def code(k, seg, d):
        k.analog_out(5, 1.0)  # no such channel
        return tt.FINISHED

    k.create_periodic_task("t", 0, 0.01, code)
    with pytest.raises(RuntimeError, match="out of bounds"):
        k.run(0.0)


def test_setup_errors_raise_immediately():
    k = tt.Kernel(0, 0)
    k.create_task("a", 0.01, lambda k, s, d: tt.FINISHED)
    with pytest.raises(RuntimeError, match="not unique"):
        k.create_task("a", 0.01, lambda k, s, d: tt.FINISHED)
    with pytest.raises(ValueError):
        tt.Kernel(0, 0, policy="LIFO")


def test_custom_priority_callable():
    order = []

    def job(name):
        def g(k, d):
            order.append(name)
            yield 0.001
        return g

    # longest period first (anti rate-monotonic)
    k = tt.Kernel(0, 0, policy=lambda task: -task.deadline)
    k.create_periodic_task("fast", 0, 0.01, job("fast"))
    k.create_periodic_task("slow", 0, 0.1, job("slow"))
    t = 0.0
    while t < 0.003:
        t += k.run(t)
    assert order[:2] == ["slow", "fast"]


def test_ode_plant_matches_lti_plant():
    def build(plant):
        k = tt.Kernel(2, 1)

        def pid(k, d):
            d["u"] = 0.5 * (k.analog_in(1) - k.analog_in(2))
            yield 0.001
            k.analog_out(1, d["u"])

        k.create_periodic_task("ctl", 0, 0.01, pid, {"u": 0.0})
        sim = tt.Simulation()
        sim.connect(tt.step(0.0), k.input(1), name="r")
        sim.connect(plant.output(1), k.input(2))
        sim.connect(k.output(1), plant.input(1))
        return sim.run(1.0, log_interval=0.01)

    lti = build(tt.LTIPlant.from_tf([10], [1, 2, 0], name="p"))
    ode = build(tt.ODEPlant(lambda t, x, u: [x[1], -2 * x[1] + 10 * u[0]], lambda t, x: [x[0]],
                            [0.0, 0.0], name="p"))
    np.testing.assert_allclose(lti["p.y"], ode["p.y"], atol=1e-6)


def test_transfer_function_normalisation():
    a = tt.LTIPlant.from_tf([2], [2, 4, 0])
    b = tt.LTIPlant.from_tf([1], [1, 2, 0])
    for p in (a, b):
        p.step(np.array([1.0]), 0.0, 0.5)
    np.testing.assert_allclose(a.outputs(0.5), b.outputs(0.5))


def test_perfetto_export(tmp_path):
    k = tt.Kernel(0, 0)
    k.create_periodic_task("t", 0, 0.01, lambda k, s, d: 0.002 if s == 1 else tt.FINISHED)
    t = 0.0
    while t < 0.05:
        t += k.run(t)
    path = tt.to_perfetto(k, str(tmp_path / "t.json"), stop=0.05)
    ev = json.load(open(path))["traceEvents"]
    runs = [e for e in ev if e.get("name") == "running"]
    assert len(runs) == 5 and all(abs(e["dur"] - 2000) < 1e-6 for e in runs)


def test_multiple_kernels_in_one_simulation():
    """Two kernels: a sensor node forwards samples, a controller node acts."""
    sensor = tt.Kernel(1, 1, name="sensor")
    ctrl = tt.Kernel(1, 1, name="ctrl")

    def sample(k, d):
        yield 0.0005
        k.analog_out(1, k.analog_in(1))

    def act(k, d):
        y = k.analog_in(1)
        yield 0.001
        k.analog_out(1, -2.0 * y)

    sensor.create_periodic_task("s", 0, 0.01, sample)
    ctrl.create_periodic_task("c", 0.002, 0.01, act)
    plant = tt.LTIPlant.from_tf([1], [1, -1], name="unstable")
    plant.x[:] = 1.0
    sim = tt.Simulation()
    sim.connect(plant.output(1), sensor.input(1))
    sim.connect(sensor.output(1), ctrl.input(1))
    sim.connect(ctrl.output(1), plant.input(1))
    res = sim.run(3.0)
    assert abs(res["unstable.y"][-1]) < 0.05


def run_until(k, stop):
    t = 0.0
    while t <= stop:
        t += k.run(t)


def test_blocking_mailbox_passes_python_objects():
    got = []
    k = tt.Kernel(0, 0)
    k.create_mailbox("mb", 1)

    def producer(k, d):
        for i in range(3):
            k.post("mb", {"seq": i})  # blocks while the mailbox is full
            yield 0.001

    def consumer(k, d):
        while True:
            k.fetch("mb")  # blocks while the mailbox is empty
            yield 0.0
            got.append((k.current_time(), k.retrieve("mb")))
            yield 0.002

    k.create_task("producer", 1.0, producer)
    k.set_priority(1, "producer")
    k.create_task("consumer", 1.0, consumer)
    k.set_priority(2, "consumer")
    k.create_job("producer")
    k.create_job("consumer")
    run_until(k, 0.02)
    assert [m["seq"] for _, m in got] == [0, 1, 2]


def test_semaphore_and_event_from_handler():
    log = []
    k = tt.Kernel(0, 0)
    k.create_semaphore("s", 0)
    k.create_event("e")

    def waiter(k, d):
        while True:
            k.take("s")
            yield 0.0
            k.wait("e")
            yield 0.0
            log.append(round(k.current_time(), 6))
            yield 0.0005

    def handler(k, seg, d):
        if seg == 1:
            k.give("s")
            k.notify_all("e")  # nobody waits on e yet: no effect
            return 0.0001
        return tt.FINISHED

    def notifier(k, seg, d):
        if seg == 1:
            k.notify("e")
            return 0.0001
        return tt.FINISHED

    k.create_task("waiter", 1.0, waiter)
    k.create_job("waiter")
    k.create_handler("h", 1, handler)
    k.create_handler("n", 2, notifier)
    k.create_timer("t1", 0.001, "h")
    k.create_timer("t2", 0.003, "n")
    run_until(k, 0.01)
    assert log == [0.0031]


def test_monitor_errors():
    k = tt.Kernel(0, 0)
    k.create_monitor("m")
    with pytest.raises(RuntimeError, match="not unique"):
        k.create_monitor("m")
    with pytest.raises(RuntimeError, match="Non-existent monitor"):
        k.create_event("e", "nope")

    def bad(k, seg, d):
        k.exit_monitor("m")  # not holding it
        return tt.FINISHED

    k.create_periodic_task("t", 0, 0.01, bad)
    with pytest.raises(RuntimeError, match="not holding monitor 'm'"):
        k.run(0.0)


def test_blocking_call_from_handler_is_an_error():
    k = tt.Kernel(0, 0)
    k.create_semaphore("s", 0)

    def h(k, seg, d):
        k.take("s")
        return tt.FINISHED

    k.create_handler("h", 1, h)
    k.create_timer("t", 0.0, "h")
    with pytest.raises(RuntimeError, match="ttTake: No running user task"):
        k.run(0.0)


def test_kernel_output_triggers_another_kernel():
    """An analog output of one kernel as the trigger input of another."""
    a = tt.Kernel(0, 1, name="a")

    def toggler(k, d):
        d.v = -d.v
        k.analog_out(1, d.v)
        yield 0.001

    from types import SimpleNamespace
    a.create_periodic_task("toggle", 0.002, 0.005, toggler, SimpleNamespace(v=-1.0))
    b = tt.Kernel(0, 0, name="b", triggers=1, trigger_type="either")
    hits = []

    def handler(k, seg, d):
        hits.append((round(k.current_time(), 9), k.get_invoker()))
        return tt.FINISHED

    b.create_handler("h", 1, handler)
    b.attach_trigger_handler(1, "h")
    sim = tt.Simulation()
    sim.connect(a.output(1), b.trigger(1))
    sim.run(0.02, log_interval=0)
    assert hits == [(t, "trigger:1") for t in (0.002, 0.007, 0.012, 0.017)]


def test_piecewise_trigger_with_minimum_interval():
    k = tt.Kernel(0, 0, triggers=1)  # rising edges
    hits = []
    k.create_handler("h", 1, lambda k, seg, d: hits.append(round(k.current_time(), 9)) or tt.FINISHED)
    k.attach_trigger_handler(1, "h", min_interval=0.003)
    sim = tt.Simulation()
    edges = [0.001 * i for i in range(1, 11)]
    sim.connect(tt.piecewise(edges, [1.0, 0.0] * 5), k.trigger(1))
    sim.run(0.012, log_interval=0)
    # rising edges at 1, 3, 5, 7, 9 ms; at least 3 ms apart
    assert hits == [0.001, 0.005, 0.009]


def test_hooks_replace_and_extend_defaults():
    k = tt.Kernel(0, 0)
    seen = []
    k.create_periodic_task("t", 0.0, 0.01, lambda k, seg, d: 0.002 if seg == 1 else tt.FINISHED)
    k.create_log("t", tt.RESPONSE_TIME, 10)

    def start(k, task):
        k.default_hook(tt.START, task)
        seen.append(("start", task, round(k.current_time(), 9)))

    k.attach_hook("t", tt.START, start)
    k.attach_hook("t", "finish", lambda k, task: seen.append(("finish", task)))
    t = 0.0
    while t < 0.025:
        t += k.run(t)
    assert seen[:2] == [("start", "t", 0.0), ("finish", "t")]
    assert k.log_values("t", tt.RESPONSE_TIME) == []  # the default finish hook never ran


def test_exception_in_hook_propagates():
    k = tt.Kernel(0, 0)
    k.create_periodic_task("t", 0.0, 0.01, lambda k, seg, d: tt.FINISHED)

    def bad(k, task):
        raise KeyError("boom in hook")

    k.attach_hook("t", tt.ARRIVAL, bad)
    with pytest.raises(KeyError, match="boom in hook"):
        k.run(0.0)


def test_hook_and_trigger_errors():
    k = tt.Kernel(0, 0, triggers=1)
    with pytest.raises(ValueError):
        k.attach_hook("t", "teardown", lambda k, t: None)
    with pytest.raises(RuntimeError, match="Non-existent task"):
        k.attach_hook("nope", tt.START, lambda k, t: None)
    with pytest.raises(RuntimeError, match="out of bounds"):
        k.attach_trigger_handler(2, "h")
    with pytest.raises(ValueError, match="trigger 2 out of range"):
        k.trigger(2)
    with pytest.raises(ValueError):
        tt.Kernel(0, 0, triggers=1, trigger_type="sideways")
