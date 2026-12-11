"""TrueTime 3 -- co-simulation of real-time kernels and control loops.

A MATLAB-free successor to TrueTime 2.0 (Cervin, Henriksson, Ohlin,
Lund University). The real-time kernel is a faithful Rust port of the
original C++ kernel; task code is written in Python.
"""

from ._core import FINISHED, TIME_RESOLUTION, TaskInfo, __version__
from .kernel import Kernel, Port
from .sim import (LTIPlant, ODEPlant, Plant, Result, Simulation, constant, piecewise, square_wave,
                  step)
from .trace import to_perfetto

#: Log types for Kernel.create_log (same numbering as ttCreateLog)
RESPONSE_TIME, RELEASE_LATENCY, START_LATENCY, EXEC_TIME = 1, 2, 3, 4
#: Hooks for Kernel.attach_hook (same numbering as ttAttachHook)
ARRIVAL, RELEASE, START, SUSPEND, RESUME, FINISH = 0, 1, 2, 3, 4, 5

__all__ = [
    "FINISHED", "TIME_RESOLUTION", "TaskInfo", "__version__",
    "Kernel", "Port", "Plant", "LTIPlant", "ODEPlant", "Simulation", "Result",
    "square_wave", "step", "constant", "piecewise", "to_perfetto",
    "RESPONSE_TIME", "RELEASE_LATENCY", "START_LATENCY", "EXEC_TIME",
    "ARRIVAL", "RELEASE", "START", "SUSPEND", "RESUME", "FINISH",
]
