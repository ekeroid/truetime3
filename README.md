# TrueTime 3

A MATLAB-free successor to **TrueTime 2.0** by Anton Cervin, Dan Henriksson and
Martin Ohlin (Department of Automatic Control, Lund University). See
[AUTHORS.md](AUTHORS.md) for full credits and how to cite TrueTime. TrueTime 3 co-simulates real-time kernels,
networks (planned) and continuous plant dynamics, so you can study how task
scheduling, execution times and communication delays affect control performance.

| TrueTime 2.0 | TrueTime 3 |
|---|---|
| Simulink S-function + C++ MEX | Rust simulation core (`truetime-core`) |
| Code functions in M-files or C++ | Code functions in Python (classic segments or generators) or Rust |
| Simulink diagram, ode45 + zero crossings | `truetime.Simulation`: event-exact loop, exact ZOH for LTI plants, SciPy for nonlinear plants |
| Schedule scope | Matplotlib schedule plots and Perfetto traces |

**Status: Phase 1 (kernel).** The kernel is a line-by-line port of TrueTime 2.0's
`runKernel` and is verified to reproduce traces from the original C++ kernel *bit for bit*.
See [docs/ROADMAP.md](docs/ROADMAP.md).

## Quick start

```bash
pip install maturin
maturin develop --release        # builds the Rust core and installs `truetime`
python examples/servo.py 1g      # writes servo_impl1g.png and a Perfetto trace
python examples/threeservos.py   # DM vs EDF under overload
```

```python
import truetime as tt

def pid_job(k, d):                       # one job of a periodic PID task
    d.calc(k.analog_in(1), k.analog_in(2))
    yield 0.002                          # consume 2 ms of CPU time
    k.analog_out(1, d.u)

k = tt.Kernel(inputs=2, outputs=1, policy="FP")
k.create_periodic_task("pid_task", 0.0, 0.006, pid_job, pid_data)

servo = tt.LTIPlant.from_tf([1000], [1, 1, 0], name="servo")
sim = tt.Simulation()
sim.connect(tt.square_wave(1.0), k.input(1), name="r")
sim.connect(servo.output(1), k.input(2))
sim.connect(k.output(1), servo.input(1))
res = sim.run(2.0)                       # res.t, res["servo.y"], res["kernel.u1"]
tt.plot.plot_schedule(k)
tt.to_perfetto(k, "servo.trace.json")    # open in https://ui.perfetto.dev
```

Classic TrueTime code functions work too. Write `def code(k, seg, data)` and
return the execution time, or `tt.FINISHED`. [docs/MIGRATION.md](docs/MIGRATION.md)
maps every `tt*` primitive to its new name.

## What's in Phase 1

- Fixed-priority, deadline-monotonic, EDF and custom (Python callable) scheduling
- Multicore kernels, CPU affinity and CPU scaling
- Periodic and aperiodic tasks, interrupt handlers, one-shot and periodic timers
- `create_job`, `kill_job`, `sleep_until`, `set_next_segment`
- Mailboxes (`try_post` and `try_fetch`)
- Deadline and WCET overrun handlers
- Non-preemptible tasks and context-switch overhead
- Task logs: response time, release latency, start latency and execution time
- Getters and setters for priority, deadline, period, WCET and budget
- A co-simulation of any number of kernels, LTI plants and ODE plants

## Validation against the original

`tools/oracle` compiles the **unmodified TrueTime 2.0 kernel sources** against a small MEX
shim, so no MATLAB is needed. It runs the servo and threeservos examples in 11 scenarios:

- FP, DM and EDF scheduling
- `sleep_until` loops
- a handler with a mailbox
- context-switch overhead
- deadline-miss kill, skip-next and WCET-overrun handling
- non-preemptive tasks
- two cores

It writes golden traces to `golden/`. The Rust tests (`cargo test`) require identical
event times, schedules and task logs, down to the last bit. Control signals are also bit-exact on Linux; other platforms' `exp()` can differ in the last bit, so they are compared to within 1e-10. The
Python tests (`pytest`) check the same traces through the Python API in both code styles.

```bash
TRUETIME2_DIR=/path/to/truetime-2.0 tools/oracle/build.sh   # regenerate golden/
cargo test --release && pytest
```

### Behaviour that differs from TrueTime 2.0

The port found three places where TrueTime 2.0 appears to be wrong. TrueTime 3 fixes them
by default. `Kernel(..., compat_truetime2=True)` restores the original behaviour, and the
golden tests use that mode.

1. **Start-latency log.** The start and suspend hooks keep their execution-time bookkeeping
   in `logs[EXECTIMELOG-1]`, which is the start-latency log. The finish hook then reads
   `logs[EXECTIMELOG]`. Under overload or preemption this corrupts the start-latency log:
   entries can exceed the response time, or equal the absolute time. The execution-time log
   is also never set up correctly.
2. **`ttKillJob`** does not reset `nextSegment`, so the next job of a killed task resumes at
   the killed job's next segment. It also keeps the old `arrival`, so a queued job inherits
   the deadline that just expired, and it leaves the task state unchanged. In the
   threeservos "kill late jobs" setup this changes the schedule substantially.
3. **Expired one-shot timers** are removed from `timerList` by *name*, then the expired
   object is deleted. When two timers share a name, for example a `ttCreateJob(task, time)`
   timer next to a periodic task's own timer, this drops the wrong list entry and leaves a
   dangling pointer. In Rust the expired timer is removed directly. This one cannot change
   simulation results, so it has no compatibility switch.

## Layout

```
crates/truetime-core   Rust kernel, logs, LTI plant, co-simulation helper (+ golden tests)
crates/truetime-py     PyO3 bindings (truetime._core)
python/truetime        Python API: Kernel, Simulation, plants, plots, Perfetto export
examples/              servo.py, threeservos.py
tests/                 pytest: golden traces through Python, API tests
tools/oracle           TrueTime 2.0 oracle (MEX shim + driver) and build script
golden/                golden traces from the original kernel
```

## Credits and citation

TrueTime was created at the Department of Automatic Control, Lund University, by its
developers Martin Hast, Martin Ohlin, Dan Henriksson, Anton Cervin and Johan Eker. The
TrueTime 2.0 Reference Manual is by Anton Cervin, Dan Henriksson and Martin Ohlin. The
main TrueTime publication is by Anton Cervin, Dan Henriksson, Bo Lincoln, Johan Eker and
Karl-Erik Årzén (IEEE Control Systems Magazine, 2003); please cite it when you use this
software. See [AUTHORS.md](AUTHORS.md).

## License

MIT, see [LICENSE](LICENSE). The kernel is a port of TrueTime 2.0 (Copyright (c) 2016
Lund University; Anton Cervin, Dan Henriksson, Martin Ohlin), which is distributed under
GPL-3.0-or-later. Releasing this port under MIT assumes the agreement of the TrueTime 2.0
copyright holders.

`tools/oracle` compiles the original TrueTime 2.0 sources, which you supply. The original
sources remain under the GPL and are not included in this repository.
