"""User-facing kernel API.

Code functions can be written in two styles:

Classic TrueTime style -- a function of (kernel, segment, data) that returns
the execution time of the segment, or ``FINISHED`` (-1) when the job is done::

    def pid_code(k, seg, d):
        if seg == 1:
            d.calc(k.analog_in(1), k.analog_in(2))
            return 0.002
        k.analog_out(1, d.u)
        return FINISHED

Generator style -- a generator function of (kernel, data); each ``yield``
consumes CPU time, and returning ends the job::

    def pid_job(k, d):
        d.calc(k.analog_in(1), k.analog_in(2))
        yield 0.002
        k.analog_out(1, d.u)

Blocking primitives (``enter_monitor``, ``wait``, ``take``, ``fetch``, ``post``)
take effect at the end of the segment: call them last in a segment, or right
before a ``yield``. The task continues with the next segment once it is woken.

Channel numbers and CPU numbers are 1-based, as in TrueTime.
"""

from __future__ import annotations

import inspect
import weakref
from dataclasses import dataclass
from typing import Any, Callable

from ._core import FINISHED, KernelCore


@dataclass(frozen=True)
class Port:
    owner: Any
    index: int
    direction: str  # "in" or "out"

    def __repr__(self) -> str:
        return f"<{getattr(self.owner, 'name', self.owner)}.{self.direction}{self.index}>"


class Kernel(KernelCore):
    """A TrueTime real-time kernel block.

    Parameters
    ----------
    inputs, outputs:
        Number of analog input and output channels.
    policy:
        ``"FP"`` (fixed priority), ``"DM"`` (deadline monotonic), ``"EDF"``,
        or a callable ``f(task_info) -> float`` (smaller = higher priority).
    cpus:
        Number of CPU cores.
    context_switch:
        Context-switch overhead in seconds (second argument of ttInitKernel).
    compat_truetime2:
        Reproduce TrueTime 2.0 behaviour bug-for-bug where TrueTime 3 has
        fixed defects (used for validation against the original).
    triggers, trigger_type:
        Number of external trigger inputs (connect them to ``k.trigger(i)``)
        and the edges that invoke their handlers: ``"rising"``, ``"falling"``
        or ``"either"``.
    clock_offset, clock_drift:
        The kernel's local clock reads ``t * (1 + clock_drift) + clock_offset``
        at simulation time ``t``. Timers, periods, deadlines and
        ``current_time()`` follow the local clock; execution times, logs and
        schedule traces use simulation time.
    """

    def __new__(cls, inputs: int = 0, outputs: int = 0, policy: Any = "FP", cpus: int = 1,
                name: str = "kernel", **_: Any):
        return super().__new__(cls, inputs, outputs, policy, cpus, name)

    def __init__(self, inputs: int = 0, outputs: int = 0, policy: Any = "FP", cpus: int = 1,
                 name: str = "kernel", context_switch: float = 0.0, compat_truetime2: bool = False,
                 triggers: int = 0, trigger_type: str = "rising", clock_offset: float = 0.0,
                 clock_drift: float = 0.0):
        if clock_offset != 0.0 or clock_drift != 0.0:
            self.set_clock(clock_offset, clock_drift)
        if triggers > 0:
            self.set_triggers(triggers, trigger_type)
        if context_switch > 0:
            self.set_context_switch_overhead(context_switch)
        if compat_truetime2:
            self.set_compat_truetime2(True)

    # ---------------------------------------------------------------- ports
    def input(self, ch: int) -> Port:
        """Analog input channel ``ch`` (1-based) as a connectable port."""
        if not 1 <= ch <= self.n_inputs:
            raise ValueError(f"{self.name}: input channel {ch} out of range 1..{self.n_inputs}")
        return Port(self, ch, "in")

    def output(self, ch: int) -> Port:
        """Analog output channel ``ch`` (1-based) as a connectable port."""
        if not 1 <= ch <= self.n_outputs:
            raise ValueError(f"{self.name}: output channel {ch} out of range 1..{self.n_outputs}")
        return Port(self, ch, "out")

    def trigger(self, i: int) -> Port:
        """External trigger input ``i`` (1-based) as a connectable port."""
        if not 1 <= i <= self.n_triggers:
            raise ValueError(f"{self.name}: trigger {i} out of range 1..{self.n_triggers}")
        return Port(self, i, "trigger")

    # ------------------------------------------------------- code functions
    def _wrap(self, code: Callable, data: Any) -> Callable[[int], float]:
        kref = weakref.ref(self)
        if inspect.isgeneratorfunction(code):
            gen = None

            def seg_fn(seg: int) -> float:
                nonlocal gen
                if seg == 1 or gen is None:  # a new job starts at segment 1
                    if gen is not None:
                        gen.close()
                    gen = code(kref(), data)
                try:
                    return float(next(gen))
                except StopIteration:
                    gen = None
                    return FINISHED

            return seg_fn

        nparams = len(inspect.signature(code).parameters)
        if nparams == 2:  # code(k, seg) without data
            return lambda seg: float(code(kref(), seg))
        return lambda seg: float(code(kref(), seg, data))

    def create_task(self, name: str, deadline: float, code: Callable, data: Any = None) -> None:
        """Aperiodic task (``ttCreateTask``); release jobs with ``create_job``."""
        self._create_task(name, -1.0, -1.0, deadline, self._wrap(code, data))

    def create_periodic_task(self, name: str, start: float, period: float, code: Callable,
                             data: Any = None, deadline: float | None = None) -> None:
        """Periodic task (``ttCreatePeriodicTask``); deadline defaults to the period."""
        self._create_task(name, start, period, period if deadline is None else deadline,
                          self._wrap(code, data))

    def create_handler(self, name: str, priority: float, code: Callable, data: Any = None) -> None:
        """Interrupt handler (``ttCreateHandler``); lower value = higher priority."""
        self._create_handler(name, priority, self._wrap(code, data))

    def attach_hook(self, task: str, kind: Any, hook: Callable) -> None:
        """Replace a kernel hook of ``task`` (``ttAttachHook``).

        ``kind`` is ``tt.ARRIVAL``, ``RELEASE``, ``START``, ``SUSPEND``,
        ``RESUME`` or ``FINISH`` (or its name). ``hook(k, task_name)`` runs
        instead of the kernel's hook; call ``k.default_hook(kind, task_name)``
        from it to keep the default behaviour.
        """
        kref = weakref.ref(self)
        self._attach_hook(task, kind, lambda name: hook(kref(), name))

    def __repr__(self) -> str:
        return f"<truetime.Kernel {self.name!r} tasks={self.schedule_names()}>"
