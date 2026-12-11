"""Event-exact co-simulation of kernels and continuous-time plants.

Replaces the Simulink diagram. Time advances from kernel event to kernel
event (plus optional logging instants, and the edges of trigger sources
that announce them with ``next_change``). Kernel outputs are held constant
between events, so linear plants are integrated exactly (zero-order hold)
and nonlinear plants with an adaptive ODE solver over each interval.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import bisect
import math

import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp

from .kernel import Kernel, Port


class Plant:
    """Base class for continuous-time plants. Ports are 1-based."""

    name: str = "plant"
    n_inputs: int = 1
    n_outputs: int = 1

    def input(self, i: int = 1) -> Port:
        if not 1 <= i <= self.n_inputs:
            raise ValueError(f"{self.name}: input {i} out of range")
        return Port(self, i, "in")

    def output(self, i: int = 1) -> Port:
        if not 1 <= i <= self.n_outputs:
            raise ValueError(f"{self.name}: output {i} out of range")
        return Port(self, i, "out")

    def outputs(self, t: float) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def step(self, u: np.ndarray, t: float, dt: float) -> None:  # pragma: no cover
        raise NotImplementedError


class LTIPlant(Plant):
    """Strictly proper state-space plant x' = Ax + Bu, y = Cx (exact ZOH)."""

    def __init__(self, A, B, C, x0=None, name: str = "plant"):
        self.A = np.atleast_2d(np.asarray(A, dtype=float))
        self.B = np.asarray(B, dtype=float).reshape(self.A.shape[0], -1)
        self.C = np.asarray(C, dtype=float).reshape(-1, self.A.shape[0])
        self.x = np.zeros(self.A.shape[0]) if x0 is None else np.asarray(x0, dtype=float).copy()
        self.name = name
        self.n_inputs = self.B.shape[1]
        self.n_outputs = self.C.shape[0]
        self._cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    @classmethod
    def from_tf(cls, num: Sequence[float], den: Sequence[float], name: str = "plant") -> "LTIPlant":
        """SISO transfer function num(s)/den(s) (descending powers of s)."""
        den = np.asarray(den, dtype=float)
        num = np.asarray(num, dtype=float)
        n = len(den) - 1
        if len(num) > n:
            raise ValueError("transfer function must be strictly proper")
        a0 = den[0]
        den = den / a0
        num = np.concatenate([np.zeros(n - len(num)), num]) / a0
        A = np.zeros((n, n))
        A[0, :] = -den[1:]
        A[1:, :-1] = np.eye(n - 1)
        B = np.zeros((n, 1))
        B[0, 0] = 1.0
        C = num.reshape(1, n)
        return cls(A, B, C, name=name)

    def _disc(self, dt: float):
        hit = self._cache.get(dt)
        if hit is None:
            n, m = self.B.shape
            M = np.zeros((n + m, n + m))
            M[:n, :n] = self.A * dt
            M[:n, n:] = self.B * dt
            E = expm(M)
            hit = (E[:n, :n], E[:n, n:])
            if len(self._cache) > 256:
                self._cache.clear()
            self._cache[dt] = hit
        return hit

    def outputs(self, t: float) -> np.ndarray:
        return self.C @ self.x

    def step(self, u: np.ndarray, t: float, dt: float) -> None:
        if dt > 0:
            Phi, Gam = self._disc(dt)
            self.x = Phi @ self.x + Gam @ u


class ODEPlant(Plant):
    """Nonlinear plant x' = f(t, x, u), y = g(t, x), integrated with
    ``scipy.integrate.solve_ivp`` between events."""

    def __init__(self, f: Callable, g: Callable, x0, n_inputs: int = 1, n_outputs: int = 1,
                 name: str = "plant", method: str = "RK45", rtol: float = 1e-8, atol: float = 1e-10):
        self.f, self.g = f, g
        self.x = np.asarray(x0, dtype=float).copy()
        self.n_inputs, self.n_outputs, self.name = n_inputs, n_outputs, name
        self.method, self.rtol, self.atol = method, rtol, atol

    def outputs(self, t: float) -> np.ndarray:
        return np.atleast_1d(np.asarray(self.g(t, self.x), dtype=float))

    def step(self, u: np.ndarray, t: float, dt: float) -> None:
        if dt <= 0:
            return
        sol = solve_ivp(lambda tt, x: self.f(tt, x, u), (t, t + dt), self.x,
                        method=self.method, rtol=self.rtol, atol=self.atol)
        if not sol.success:
            raise RuntimeError(f"{self.name}: ODE solver failed at t={t}: {sol.message}")
        self.x = sol.y[:, -1]


# ---------------------------------------------------------------- signals

# Sources may define ``next_change(t)``, the first time after ``t`` at which
# their value jumps. The simulation then stops exactly there, which matters
# for kernel trigger inputs: their edges invoke handlers at that instant.

def square_wave(frequency: float = 1.0, amplitude: float = 1.0, offset: float = 0.0) -> Callable[[float], float]:
    """Simulink-style square wave starting high."""
    def f(t: float) -> float:
        return offset + (amplitude if (t * frequency) % 1.0 < 0.5 else -amplitude)
    f.__name__ = "square"
    f.next_change = lambda t: (math.floor(t * frequency * 2.0) + 1) / (2.0 * frequency)
    return f


def piecewise(times: Sequence[float], values: Sequence[float], initial: float = 0.0) -> Callable[[float], float]:
    """A piecewise-constant signal: ``values[i]`` from ``times[i]`` on (sorted
    times), ``initial`` before the first. Useful as a trigger input."""
    times = [float(x) for x in times]
    values = [float(x) for x in values]
    if len(times) != len(values):
        raise ValueError("times and values must have the same length")

    def f(t: float) -> float:
        i = bisect.bisect_right(times, t)
        return values[i - 1] if i > 0 else initial

    def next_change(t: float) -> float:
        i = bisect.bisect_right(times, t)
        return times[i] if i < len(times) else math.inf

    f.__name__ = "piecewise"
    f.next_change = next_change
    return f


def step(time: float = 0.0, before: float = 0.0, after: float = 1.0) -> Callable[[float], float]:
    def f(t: float) -> float:
        return after if t >= time else before
    f.__name__ = "step"
    f.next_change = lambda t: time if t < time else math.inf
    return f


def constant(value: float) -> Callable[[float], float]:
    def f(t: float) -> float:
        return value
    f.__name__ = "constant"
    return f


# ------------------------------------------------------------- simulation

@dataclass
class KernelEvent:
    time: float
    outputs: list[float]
    schedule: list[float]


@dataclass
class Result:
    """Simulation result. ``t`` and every signal array share one time base;
    kernel outputs are piecewise constant (plot with ``drawstyle='steps-post'``)."""

    t: np.ndarray
    signals: dict[str, np.ndarray]
    kernel_events: dict[str, list[KernelEvent]] = field(default_factory=dict)
    kernels: dict[str, Kernel] = field(default_factory=dict)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.signals[name]

    def keys(self):
        return self.signals.keys()


class Simulation:
    """A block diagram of kernels, plants and signal sources.

    Example::

        sim = Simulation()
        sim.connect(square_wave(1.0), k.input(1))
        sim.connect(servo.output(1), k.input(2))
        sim.connect(k.output(1), servo.input(1))
        res = sim.run(2.0)
    """

    def __init__(self):
        self.kernels: list[Kernel] = []
        self.plants: list[Plant] = []
        self._links: list[tuple[Any, Port]] = []
        self._probes: dict[str, Any] = {}

    def _add(self, obj: Any) -> None:
        if isinstance(obj, Kernel):
            if obj not in self.kernels:
                names = {k.name for k in self.kernels}
                if obj.name in names:
                    raise ValueError(f"duplicate kernel name {obj.name!r}")
                self.kernels.append(obj)
        elif isinstance(obj, Plant):
            if obj not in self.plants:
                if obj.name in {p.name for p in self.plants}:
                    raise ValueError(f"duplicate plant name {obj.name!r}")
                self.plants.append(obj)

    def add(self, *objs: Any) -> None:
        for o in objs:
            self._add(o)

    def connect(self, src: Any, dst: Port, name: str | None = None) -> None:
        """Connect a source (output port, callable f(t) or constant) to an input
        port, or to a kernel trigger input (``kernel.trigger(i)``)."""
        if not isinstance(dst, Port) or dst.direction not in ("in", "trigger"):
            raise TypeError("destination must be an input port, e.g. kernel.input(1)")
        if isinstance(src, Port):
            if src.direction != "out":
                raise TypeError("source must be an output port, e.g. plant.output(1)")
            self._add(src.owner)
        elif isinstance(src, (int, float)):
            src = constant(float(src))
        elif not callable(src):
            raise TypeError("source must be an output port, a callable f(t) or a number")
        else:
            self.probe(name or getattr(src, "__name__", "signal"), src)
        if any(d == dst for _, d in self._links):
            raise ValueError(f"{dst} is already connected")
        self._add(dst.owner)
        self._links.append((src, dst))

    def probe(self, name: str, src: Any) -> None:
        """Record an extra signal (port or callable) in the result."""
        base, i = name, 2
        while name in self._probes and self._probes[name] is not src:
            name, i = f"{base}{i}", i + 1
        self._probes[name] = src

    # ---------------------------------------------------------------- run
    def _value(self, src: Any, t: float, cache: dict) -> float:
        if isinstance(src, Port):
            o = src.owner
            if isinstance(o, Kernel):
                return o.outputs[src.index - 1]
            if o not in cache:
                cache[o] = o.outputs(t)
            return float(cache[o][src.index - 1])
        return float(src(t))

    def run(self, stop: float, log_interval: float | None = None) -> Result:
        """Simulate from 0 to ``stop`` seconds.

        ``log_interval`` adds evenly spaced logging instants (default
        ``stop/2000``); use 0 to log at kernel events only.
        """
        if log_interval is None:
            log_interval = stop / 2000.0
        to_kernel = [(s, d) for s, d in self._links
                     if isinstance(d.owner, Kernel) and d.direction == "in"]
        to_trigger = [(s, d) for s, d in self._links if d.direction == "trigger"]
        triggered = [k for k in self.kernels if k.n_triggers > 0]
        to_plant = [(s, d) for s, d in self._links if isinstance(d.owner, Plant)]
        next_hit = {id(k): 0.0 for k in self.kernels}
        events: dict[str, list[KernelEvent]] = {k.name: [] for k in self.kernels}
        plant_u = {id(p): np.zeros(p.n_inputs) for p in self.plants}

        names: list[str] = []
        for p in self.plants:
            names += [f"{p.name}.y{i}" if p.n_outputs > 1 else f"{p.name}.y" for i in range(1, p.n_outputs + 1)]
        for k in self.kernels:
            names += [f"{k.name}.u{i}" for i in range(1, k.n_outputs + 1)]
        names += list(self._probes)
        rows: list[list[float]] = []
        times: list[float] = []

        t = 0.0
        next_log = 0.0
        while True:
            cache: dict = {}
            # 1. kernel inputs (sampled now)
            for s, d in to_kernel:
                d.owner.set_input(d.index, self._value(s, t, cache))
            # 2. run kernels that are due
            for k in self.kernels:
                if t >= next_hit[id(k)]:
                    dt = k.run(t)
                    next_hit[id(k)] = t + dt
                    events[k.name].append(KernelEvent(t, list(k.outputs), k.schedule_values()))
            # 2b. trigger inputs (as mdlZeroCrossings): an edge that invokes an
            # idle handler makes the kernel run again now
            for k in triggered:
                vals = [0.0] * k.n_triggers
                for s, d in to_trigger:
                    if d.owner is k:
                        vals[d.index - 1] = self._value(s, t, cache)
                if k.update_triggers(t, vals):
                    dt = k.run(t)
                    next_hit[id(k)] = t + dt
                    events[k.name].append(KernelEvent(t, list(k.outputs), k.schedule_values()))
            # 3. plant inputs (held until next instant)
            for s, d in to_plant:
                plant_u[id(d.owner)][d.index - 1] = self._value(s, t, cache)
            # 4. record
            row: list[float] = []
            for p in self.plants:
                if p not in cache:
                    cache[p] = p.outputs(t)
                row += list(np.asarray(cache[p], dtype=float))
            for k in self.kernels:
                row += list(k.outputs)
            row += [self._value(s, t, cache) for s in self._probes.values()]
            times.append(t)
            rows.append(row)
            # 5. next instant
            if t >= stop:
                break
            if log_interval > 0:
                while next_log <= t:
                    next_log += log_interval
            changes = [s.next_change(t) for s, _ in to_trigger if hasattr(s, "next_change")]
            tn = min([stop] + list(next_hit.values()) + changes +
                     ([next_log] if log_interval > 0 else []))
            if tn > stop:
                tn = stop
            for p in self.plants:
                p.step(plant_u[id(p)], t, tn - t)
            t = tn

        data = np.asarray(rows, dtype=float).reshape(len(rows), len(names))
        return Result(t=np.asarray(times), signals={n: data[:, i] for i, n in enumerate(names)},
                      kernel_events=events, kernels={k.name: k for k in self.kernels})
