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
