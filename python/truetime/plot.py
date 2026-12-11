"""Matplotlib helpers: TrueTime-style schedule plots."""

from __future__ import annotations

from typing import Any

import numpy as np

_LEVEL = {"idle": 0.0, "waiting": 0.125, "ready": 0.25, "running": 0.5}


def schedule_segments(kernel: Any, stop: float | None = None) -> dict[str, list[tuple[float, float, str]]]:
    """Per task/handler: list of (start, end, state) intervals."""
    names = kernel.schedule_names()
    trace = kernel.trace()
    end = stop if stop is not None else (trace[-1][0] if trace else 0.0)
    out: dict[str, list[tuple[float, float, str]]] = {n: [] for n in names}
    current: dict[str, tuple[float, str]] = {n: (0.0, "idle") for n in names}
    for t, name, state in trace:
        if name not in current:
            continue
        t0, s0 = current[name]
        if t > t0:
            out[name].append((t0, t, s0))
        current[name] = (t, state)
    for name, (t0, s0) in current.items():
        if end > t0:
            out[name].append((t0, end, s0))
    return out


def plot_schedule(kernel: Any, ax: Any = None, stop: float | None = None, xlim: tuple | None = None,
                  title: str | None = None) -> Any:
    """Schedule plot in the TrueTime style: for each task, high = running,
    medium = ready (preempted), low = idle. Handlers are drawn dashed."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 0.6 + 0.55 * max(1, len(kernel.schedule_names()))))
    segs = schedule_segments(kernel, stop)
    handlers = set(kernel.handler_names())
    names = kernel.schedule_names()
    for i, name in enumerate(names):
        base = i + 1
        xs, ys = [], []
        for t0, t1, s in segs[name]:
            xs += [t0, t1]
            ys += [base + _LEVEL[s]] * 2
        if not xs:
            continue
        color = f"C{i % 10}"
        ax.plot(xs, ys, color=color, lw=1.2, ls="--" if name in handlers else "-")
        for t0, t1, s in segs[name]:
            if s == "running":
                ax.fill_between([t0, t1], base, base + 0.5, color=color, alpha=0.35, lw=0)
    ax.set_yticks([i + 1.25 for i in range(len(names))])
    ax.set_yticklabels(names)
    ax.set_ylim(0.7, len(names) + 0.8)
    ax.set_xlabel("time [s]")
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_title(title or f"Schedule: {kernel.name} (high = running, medium = ready, low = idle)",
                 fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    return ax


def plot_signals(res: Any, names: list[str], ax: Any = None, steps: tuple[str, ...] = ()) -> Any:
    """Plot recorded signals; names in ``steps`` (or kernel outputs) are drawn as steps."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))
    for n in names:
        is_step = n in steps or any(n.startswith(k + ".u") for k in res.kernels)
        ax.plot(res.t, res[n], label=n, drawstyle="steps-post" if is_step else "default")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_xlabel("time [s]")
    return ax
