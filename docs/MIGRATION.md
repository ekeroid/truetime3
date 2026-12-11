# From TrueTime 2.0 to TrueTime 3

## Concepts

| TrueTime 2.0 | TrueTime 3 (Python) |
|---|---|
| Kernel block + init function | `k = tt.Kernel(inputs, outputs, policy, cpus=..., context_switch=...)`, then create tasks |
| `ttInitKernel('prioFP' / 'prioDM' / 'prioEDF')` | `policy="FP"` / `"DM"` / `"EDF"`, or a callable `f(task) -> float` |
| `ttSetNumberOfCPUs(n)` | `Kernel(..., cpus=n)` |
| Code function `[exectime, data] = f(seg, data)` | `def f(k, seg, data): ... return exectime`. `data` is mutable, so nothing has to be returned |
| `exectime = -1` | `return tt.FINISHED`, or let a generator end |
| Simulink wiring | `sim.connect(source, k.input(ch))`, `sim.connect(k.output(ch), plant.input(1))` |
| Transfer Fcn block | `tt.LTIPlant.from_tf(num, den)` or `tt.LTIPlant(A, B, C)` |
| Nonlinear Simulink subsystem | `tt.ODEPlant(f, g, x0)` |
| Schedule scope | `tt.plot.plot_schedule(k)` and `tt.to_perfetto(k, "x.json")` |
| Logs written to the workspace | `k.log_values(task, tt.RESPONSE_TIME)` |

Channels and CPU numbers are 1-based, as in TrueTime.

## Primitives

| TrueTime 2.0 | TrueTime 3 |
|---|---|
| `ttCreateTask(name, deadline, code, data)` | `k.create_task(name, deadline, code, data)` |
| `ttCreatePeriodicTask(name, start, period, code, data)` | `k.create_periodic_task(name, start, period, code, data)` |
| `ttCreateHandler(name, prio, code, data)` | `k.create_handler(name, prio, code, data)` |
| `ttCreateTimer` / `ttCreatePeriodicTimer` / `ttRemoveTimer` | `k.create_timer` / `k.create_periodic_timer(name, start, period, handler)` / `k.remove_timer` |
| `ttCreateMailbox` / `ttTryPost` / `ttTryFetch` | `k.create_mailbox` / `k.try_post` / `k.try_fetch` (any Python object) |
| `ttCreateJob(task[, time])` / `ttKillJob` | `k.create_job(task, time=None)` / `k.kill_job` |
| `ttSleepUntil` / `ttSleep` / `ttSetNextSegment` | `k.sleep_until` / `k.sleep` / `k.set_next_segment` |
| `ttAnalogIn` / `ttAnalogOut` | `k.analog_in(ch)` / `k.analog_out(ch, v)` |
| `ttCurrentTime` / `ttGetInvoker` | `k.current_time()` / `k.get_invoker()` |
| `ttCurrentTime(newTime)` | `k.current_time(new_time)` (returns the previous time) |
| Clock offset and drift of the kernel block | `Kernel(..., clock_offset=0.0, clock_drift=0.0)` |
| `ttSetKernelParameter('cpuscaling', s)` | `k.set_cpu_scaling(s)` |
| `ttAttachDLHandler` / `ttAttachWCETHandler` | `k.attach_dl_handler` / `k.attach_wcet_handler` |
| `ttNonPreemptible` / `ttNoSchedule` / `ttSetCPUAffinity` | `k.non_preemptible` / `k.no_schedule` / `k.set_cpu_affinity` |
| `ttCreateLog(task, type, var, size)` | `k.create_log(task, type, size)` |
| `ttGet/SetPriority, Deadline, AbsDeadline, Period, WCET, Budget`, `ttGetRelease/Arrival/CPUTime` | `k.get_*` / `k.set_*(value, task=None)`. Without `task`, they act on the running task |
| `ttCreateMonitor` / `ttEnterMonitor` / `ttExitMonitor` | `k.create_monitor(name)` / `k.enter_monitor(name)` / `k.exit_monitor(name)` |
| `ttCreateEvent(name)` / `ttCreateEvent(name, monitor)` | `k.create_event(name)` / `k.create_event(name, monitor)` |
| `ttWait` / `ttNotify` / `ttNotifyAll` | `k.wait(event)` / `k.notify(event)` / `k.notify_all(event)` |
| `ttCreateSemaphore(name, init[, max])` / `ttTake` / `ttGive` | `k.create_semaphore(name, initval=0, maxval=None)` / `k.take(name)` / `k.give(name)` |
| `ttFetch` / `ttPost` / `ttRetrieve` | `k.fetch(mailbox)` / `k.post(mailbox, msg)` / `k.retrieve(mailbox)` (any Python object) |
| `ttCreateCBS(name, Qs, Ts[, type])` / `ttAttachCBS(task, cbs)` | `k.create_cbs(name, budget, period, hard=False)` / `k.attach_cbs(task, cbs)` |
| `ttSetCBSParameters` / `ttGetCBSBudget` / `ttGetCBSPeriod` | `k.set_cbs_parameters(cbs, budget, period)` / `k.get_cbs_budget(cbs)` / `k.get_cbs_period(cbs)` |
| `ttGetCBSPeriods` / `ttGetCBSOverruns` | `k.get_cbs_periods(cbs)` / `k.get_cbs_overruns(cbs)` |
| `ttCreateTBS(name, Us)` / `ttAttachTBS(task, tbs)` | `k.create_tbs(name, utilization)` / `k.attach_tbs(task, tbs)` (set the task's WCET first) |
| `ttCreateTimeTriggeredDispatcher(name, slot, table)` / `ttAttachTimeTriggeredDispatcher` | `k.create_time_triggered_dispatcher(name, slot_length, table)` / `k.attach_time_triggered_dispatcher(task, name)` (table entries are task numbers in creation order, 0 for a free slot) |
| `ttAttachHook(task, ID, hook)` | `k.attach_hook(task, tt.START, hook)` with `hook(k, task_name)`; IDs `tt.ARRIVAL`, `RELEASE`, `START`, `SUSPEND`, `RESUME`, `FINISH` (or their names) |
| `rtsys->default_start(task)` etc. in a hook | `k.default_hook(tt.START, task_name)` |
| Trigger inputs and trigger type of the kernel block | `Kernel(..., triggers=n, trigger_type="rising" / "falling" / "either")`, then `sim.connect(source, k.trigger(i))` |
| `ttAttachTriggerHandler(nbr, handler[, minint])` | `k.attach_trigger_handler(nbr, handler, min_interval=0.0)` |

## Clocks

A kernel with a clock offset or drift reads `t * (1 + clock_drift) + clock_offset` at
simulation time `t`. Timers, periods, deadlines and `current_time()` use this local time;
execution times, logs and schedule plots use simulation time. If you drive a kernel
yourself instead of with `Simulation`, run it next at `k.next_hit` rather than at
`t + k.run(t)` (they are the same without offset or drift).

## External triggers

The kernel block's trigger port was checked by Simulink at every major time step. In
TrueTime 3 the `Simulation` feeds the trigger inputs at every simulation instant, and a
source that defines `next_change(t)` adds its jumps as instants. `tt.piecewise(times,
values)`, `tt.step` and `tt.square_wave` do, and kernel outputs only change at kernel
events anyway, so their edges invoke the handler at the exact time. A continuous plant
output that crosses zero is detected at the next instant (use `log_interval` to bound the
delay). Without a `Simulation`, call `k.update_triggers(t, values)` yourself and run the
kernel at `t` when it returns True.

## Blocking primitives

`enter_monitor`, `wait`, `take`, `fetch` and `post` may block. As in TrueTime, the rest of
the segment's code still runs at once; the segment's execution time is consumed after
the task is woken, and then the next segment runs. Call a blocking primitive last in its
segment. In generator style, that means right before a `yield`:

```python
def consumer(k, d):
    while True:
        k.fetch("samples")         # blocks while the mailbox is empty
        yield 0.0
        y = k.retrieve("samples")  # the fetched message
        ...
        yield 0.002
```

Blocking primitives can only be called from tasks. `notify`, `notify_all`, `give`,
`try_post` and `try_fetch` also work from interrupt handlers.

## Not yet available (see ROADMAP)

- Slot shifting (`ttEnableSlotShifting`, `ttSetTaskCriticality`)
- `ttCallBlockSystem` (call any Python function instead)
- Network blocks, wireless and battery
