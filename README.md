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

**Status: Phase 2 (completing the kernel), in progress.** The kernel is a line-by-line port
of TrueTime 2.0's `runKernel` and is verified to reproduce traces from the original C++ kernel
*bit for bit*.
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

## What's in Phase 2 so far

- Monitors with priority inheritance (`enter_monitor`, `exit_monitor`)
- Events, free or bound to a monitor (`wait`, `notify`, `notify_all`)
- Counting and binary semaphores (`take`, `give`)
- Blocking mailboxes (`fetch`, `post`, `retrieve`); `try_post` and `try_fetch` now wake
  blocked readers and writers
- Constant bandwidth servers, soft and hard (`create_cbs`, `attach_cbs`), and total
  bandwidth servers (`create_tbs`, `attach_tbs`), for EDF scheduling
- User hooks (`attach_hook`, `default_hook`) that replace or extend the kernel's
  arrival, release, start, suspend, resume and finish hooks
- External triggers: `Kernel(..., triggers=n, trigger_type="rising")`, connect any
  source to `k.trigger(i)` and attach a handler with `attach_trigger_handler`. Sources
  that announce their jumps (`tt.piecewise`, `tt.step`, `tt.square_wave`, kernel outputs)
  trigger at the exact edge time; other signals are sampled at the simulation instants
- Clock offset and drift (`Kernel(..., clock_offset=, clock_drift=)`), and setting the
  clock from a task with `k.current_time(new_time)`. Timers, periods and deadlines follow
  the kernel's local clock, while logs and schedule traces stay in simulation time. Drivers
  should advance to `k.next_hit` (the Python `Simulation` does)
- Time-triggered dispatch from an offline slot table (`create_time_triggered_dispatcher`)

A blocking call ends the code segment, as in TrueTime: the task resumes with the next
segment (or the next `yield`) once it is woken.

## Validation against the original

`tools/oracle` compiles the **unmodified TrueTime 2.0 kernel sources** against a small MEX
shim, so no MATLAB is needed. It runs the servo and threeservos examples, and servo
loops built around the Phase 2 primitives, in 27 scenarios:

- FP, DM and EDF scheduling
- `sleep_until` loops
- a handler with a mailbox
- context-switch overhead
- deadline-miss kill, skip-next and WCET-overrun handling
- non-preemptive tasks
- two cores
- priority inheritance in a monitor (with and without context-switch overhead, and with
  the monitor holder on the other core): `mon_pi`, `mon_pi_cs`, `mon_multicore`
- a producer/consumer with a monitor and condition variable, and a free event:
  `mon_event`
- a counting semaphore given by a timer handler, and a binary semaphore as a mutex: `sem`
- blocking `fetch`/`post`/`retrieve`, woken by `try_post`/`try_fetch` from handlers: `mbox`
- the compositional hierarchical scheduling demo (`examples/advanced_demos`) with soft and
  hard CBS, plus a controller that overruns its server budget: `cbs_soft`, `cbs_hard`
- two jobs served by a TBS next to a control loop: `tbs`
- user hooks that replace, extend or skip the default hooks: `hooks`
- two external trigger inputs (both edges, and a minimum interval): `trigger`
- a control loop on a slow clock with an offset, a fast clock, and a drifting clock that a
  handler sets back with `ttCurrentTime(newTime)`: `clock_slow`, `clock_fast`, `clock_sync`
- CPU speed changes from a handler (`cpuscaling`, as for DVS): `dvs`
- the time-triggered dispatcher demo (`examples/advanced_demos`) with a controller in the
  table and an EDF task in the free slots: `ttdisp`

It writes golden traces to `golden/`. The Rust tests (`cargo test`) require identical
event times, schedules and task logs, down to the last bit. Control signals are also bit-exact on Linux; other platforms' `exp()` can differ in the last bit, so they are compared to within 1e-10. The
Python tests (`pytest`) check the same traces through the Python API in both code styles.

```bash
TRUETIME2_DIR=/path/to/truetime-2.0 tools/oracle/build.sh   # regenerate golden/
cargo test --release && pytest
```

### Behaviour that differs from TrueTime 2.0

The port found these places where TrueTime 2.0 appears to be wrong. TrueTime 3 fixes them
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
4. **Suspend hook runs twice when a task suspends itself.** `ttSleepUntil`, `ttSleep` and
   the blocking primitives (`ttEnterMonitor`, `ttWait`, `ttTake`, `ttFetch`, `ttPost`) call
   the suspend hook, and `runKernel` calls it again when it switches to the next task. With
   a context-switch overhead, every sleep or block therefore costs two context switches.
   TrueTime 3 runs the hook once.
5. **`ttTryPost` and `ttTryFetch` wake a blocked task without making it READY.** The
   woken reader or writer is moved to the ready queue but stays in state WAITING until it
   runs, so the schedule shows it as waiting. `ttPost` and `ttFetch` set READY correctly.
6. **Priority inheritance across cores.** `ttEnterMonitor` raises the holder's priority
   but only re-sorts the ready queue of the *calling* CPU. A holder bound to another core
   keeps its old place in its own ready queue, so a medium-priority task there can still
   delay it. TrueTime 3 re-sorts the holder's own ready queue.
7. **Hard CBS throttling leaves tasks READY.** When a hard CBS runs out of budget, its
   tasks are moved to the time queue until the server deadline, but their state stays
   READY, so the schedule shows them as ready while they are suspended. TrueTime 3 marks
   them as sleeping.
8. **TBS deadlines are reassigned.** The TBS handler gives a new deadline to every job of
   the server in the ready queue whose release time is *not after* now
   (`release - now <= 1e-11`, without an absolute value), not only to the job that just
   arrived. Each arrival therefore pushes back the deadlines of the jobs still waiting, and
   the server's last deadline grows too fast. TrueTime 3 only assigns a deadline to jobs
   released now.
9. **TBS handler on the wrong core.** `ttAttachTBS` never sets the affinity of the TBS
   handler (`ttAttachCBS` does for the CBS handlers), so on a multicore kernel it always
   runs on the first core. It re-sorts the server core's ready queue while checking the
   first core's running task for non-preemptibility, so a non-preemptible task on the
   server core can be preempted. TrueTime 3 runs the handler on the server's core.
10. **Minimum trigger interval.** The `Trigger` constructor does not initialize `prevHit`,
    so the first edge of a trigger with a minimum interval is compared with an undefined
    time. The oracle zero-fills it, so in compatibility mode edges are ignored until the
    minimum interval has passed since t = 0. TrueTime 3 always accepts the first edge.
11. **Execution time on a drifting clock.** Segments execute in simulation time (the
    kernel counts down the elapsed simulation time), but the next kernel invocation is
    computed as if the remaining execution time were local time,
    `nextHit = (time + timestep - offset) / drift`. With a slow clock every segment ends
    late (by 1 % at a drift of -0.01); with a fast clock the kernel is invoked again and
    again before the segment ends, and the segment ends about 1e-13 s early. TrueTime 3
    converts only timer wake-ups to simulation time.
12. **Time-triggered slot numbers.** The dispatcher computes the slot number as
    `(int)((float)(time / slotLength))`. Single precision cannot represent slot numbers
    above 2^24 (4.7 hours of 1 ms slots), so later slots are taken from the wrong table
    entry. TrueTime 3 rounds in double precision.

Some simplifications of TrueTime 2.0 are kept as they are, since they are design choices
rather than defects: a job of a time-triggered task released in another task's slot runs
at once (with the highest priority) until the next slot boundary; priority inheritance is
not transitive; `exit_monitor` drops all
inherited priority even when the task still holds another monitor; a task moved from an
event to its monitor's queue by `notify` does not raise the holder's priority; and the
monitor of a killed job stays held.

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
