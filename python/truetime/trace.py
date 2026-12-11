"""Export schedules to the Chrome/Perfetto trace format.

Open the resulting JSON in https://ui.perfetto.dev (or chrome://tracing)
to zoom through millions of scheduling events.
"""

from __future__ import annotations

import json
from typing import Any, Iterable

from .plot import schedule_segments


def to_perfetto(kernels: Any | Iterable[Any], path: str, stop: float | None = None) -> str:
    """Write the schedules of one or more kernels to ``path`` (JSON)."""
    if hasattr(kernels, "trace"):
        kernels = [kernels]
    events: list[dict] = []
    for pid, k in enumerate(kernels, start=1):
        events.append({"ph": "M", "name": "process_name", "pid": pid, "args": {"name": k.name}})
        handlers = set(k.handler_names())
        for tid, (name, segs) in enumerate(schedule_segments(k, stop).items(), start=1):
            kind = "handler" if name in handlers else "task"
            events.append({"ph": "M", "name": "thread_name", "pid": pid, "tid": tid,
                           "args": {"name": f"{name} ({kind})"}})
            for t0, t1, state in segs:
                if state == "idle":
                    continue
                events.append({"ph": "X", "name": state, "cat": kind, "pid": pid, "tid": tid,
                               "ts": t0 * 1e6, "dur": (t1 - t0) * 1e6})
    with open(path, "w") as f:
        json.dump({"traceEvents": events, "displayTimeUnit": "ms"}, f)
    return path
