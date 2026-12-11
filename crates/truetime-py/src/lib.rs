//! Python bindings (`truetime._core`). The pure-Python package `truetime`
//! builds the user-facing API on top of `KernelCore`.

use std::cell::{Cell, RefCell, UnsafeCell};
use std::rc::Rc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use truetime_core as core;
use truetime_core::{CodeFn, Hook, HookFn, LogType, Policy, TaskState, TriggerType};

thread_local! {
    /// The kernel whose code function is currently executing, as handed to
    /// the code function by `runKernel`. Primitive calls made from Python
    /// during that time go through this pointer (a reborrow of the live
    /// `&mut Kernel`), so no second independent mutable borrow is created.
    static ACTIVE: Cell<*mut core::Kernel> = const { Cell::new(std::ptr::null_mut()) };
}

type ErrSlot = Rc<RefCell<Option<PyErr>>>;

/// Low-level kernel. Use `truetime.Kernel` instead.
#[pyclass(subclass, unsendable, weakref, module = "truetime._core")]
pub struct KernelCore {
    inner: Box<UnsafeCell<core::Kernel>>,
    err: ErrSlot,
    in_run: Cell<bool>,
}

fn state_name(s: TaskState) -> &'static str {
    match s {
        TaskState::Sleeping => "idle",
        TaskState::Ready => "ready",
        TaskState::Running => "running",
        TaskState::Waiting => "waiting",
    }
}

fn hook_kind(kind: &Bound<'_, PyAny>) -> PyResult<Hook> {
    let h = if let Ok(n) = kind.extract::<i32>() {
        Hook::from_number(n)
    } else {
        match kind.extract::<String>()?.to_ascii_lowercase().as_str() {
            "arrival" => Some(Hook::Arrival),
            "release" => Some(Hook::Release),
            "start" => Some(Hook::Start),
            "suspend" => Some(Hook::Suspend),
            "resume" => Some(Hook::Resume),
            "finish" => Some(Hook::Finish),
            _ => None,
        }
    };
    h.ok_or_else(|| {
        PyValueError::new_err(
            "hook must be ARRIVAL, RELEASE, START, SUSPEND, RESUME or FINISH (0..5)",
        )
    })
}

fn log_type(n: i32) -> PyResult<LogType> {
    LogType::from_number(n).ok_or_else(|| PyValueError::new_err("log type must be 1..4"))
}

/// Read-only view of a task passed to custom priority functions.
#[pyclass(frozen, module = "truetime._core")]
pub struct TaskInfo {
    #[pyo3(get)]
    priority: f64,
    #[pyo3(get)]
    deadline: f64,
    #[pyo3(get)]
    abs_deadline: f64,
    #[pyo3(get)]
    release: f64,
    #[pyo3(get)]
    arrival: f64,
    #[pyo3(get)]
    wcet: f64,
    #[pyo3(get)]
    budget: f64,
    #[pyo3(get)]
    id: usize,
}

impl KernelCore {
    #[allow(clippy::mut_from_ref)]
    fn k(&self) -> &mut core::Kernel {
        let own = self.inner.get();
        let active = ACTIVE.with(|a| a.get());
        // SAFETY: single-threaded (unsendable). Outside run(), nobody else
        // holds a reference. Inside run(), we go through the pointer that
        // runKernel handed to the executing code function.
        unsafe {
            if active == own {
                &mut *active
            } else {
                &mut *own
            }
        }
    }

    /// Raise any error recorded by a primitive called from Python.
    fn check(&self) -> PyResult<()> {
        if self.in_run.get() {
            // inside a code function: let run() report it with context
            if self.k().has_error() {
                return Err(PyRuntimeError::new_err(self.k().take_error().unwrap()));
            }
            return Ok(());
        }
        match self.k().take_error() {
            Some(e) => Err(PyRuntimeError::new_err(e)),
            None => Ok(()),
        }
    }

    fn make_code(&self, f: Py<PyAny>) -> CodeFn {
        let err = self.err.clone();
        Box::new(move |k: &mut core::Kernel, seg: i32| -> f64 {
            let prev = ACTIVE.with(|a| a.replace(k as *mut core::Kernel));
            let res =
                Python::attach(|py| f.bind(py).call1((seg,)).and_then(|r| r.extract::<f64>()));
            ACTIVE.with(|a| a.set(prev));
            match res {
                Ok(v) => v,
                Err(e) => {
                    let msg = Python::attach(|py| e.to_string() + &traceback(py, &e));
                    *err.borrow_mut() = Some(e);
                    // make runKernel abort; the message is used if the PyErr is lost
                    k.set_error(msg);
                    core::FINISHED
                }
            }
        })
    }

    fn make_hook(&self, f: Py<PyAny>) -> HookFn {
        let err = self.err.clone();
        Box::new(move |k: &mut core::Kernel, task: &str| {
            let prev = ACTIVE.with(|a| a.replace(k as *mut core::Kernel));
            let res = Python::attach(|py| f.bind(py).call1((task,)).map(|_| ()));
            ACTIVE.with(|a| a.set(prev));
            if let Err(e) = res {
                let msg = Python::attach(|py| e.to_string() + &traceback(py, &e));
                *err.borrow_mut() = Some(e);
                k.set_error(format!("{msg}\nIn hook of task '{task}'"));
            }
        })
    }

    fn task(&self, task: Option<&str>) -> Option<String> {
        task.map(|s| s.to_string())
    }
}

fn traceback(py: Python<'_>, e: &PyErr) -> String {
    e.traceback(py)
        .and_then(|tb| tb.format().ok())
        .map(|s| format!("\n{s}"))
        .unwrap_or_default()
}

#[pymethods]
impl KernelCore {
    #[new]
    #[pyo3(signature = (inputs=0, outputs=0, policy=None, cpus=1, name="kernel"))]
    fn new(
        inputs: usize,
        outputs: usize,
        policy: Option<&Bound<'_, PyAny>>,
        cpus: usize,
        name: &str,
    ) -> PyResult<Self> {
        if !(1..=64).contains(&cpus) {
            return Err(PyValueError::new_err("cpus must be between 1 and 64"));
        }
        let pol = match policy {
            None => Policy::FixedPriority,
            Some(p) => {
                if let Ok(s) = p.extract::<String>() {
                    match s.to_ascii_uppercase().trim_start_matches("PRIO") {
                        "FP" | "RM" => Policy::FixedPriority,
                        "DM" => Policy::DeadlineMonotonic,
                        "EDF" => Policy::EarliestDeadlineFirst,
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "unknown policy '{s}' (use 'FP', 'DM', 'EDF' or a callable)"
                            )))
                        }
                    }
                } else if p.is_callable() {
                    let f: Py<PyAny> = p.clone().unbind();
                    Policy::Custom(Box::new(move |u: &core::kernel::UserTask| {
                        Python::attach(|py| {
                            let info = TaskInfo {
                                priority: u.priority,
                                deadline: u.deadline,
                                abs_deadline: u.abs_deadline,
                                release: u.release,
                                arrival: u.arrival,
                                wcet: u.wcet,
                                budget: u.budget,
                                id: u.id,
                            };
                            match f.bind(py).call1((info,)).and_then(|r| r.extract::<f64>()) {
                                Ok(v) => v,
                                Err(e) => {
                                    e.print(py);
                                    f64::INFINITY
                                }
                            }
                        })
                    }))
                } else {
                    return Err(PyValueError::new_err(
                        "policy must be a string or a callable",
                    ));
                }
            }
        };
        let mut k = core::Kernel::with_cpus(inputs, outputs, pol, cpus);
        k.name = name.to_string();
        Ok(KernelCore {
            inner: Box::new(UnsafeCell::new(k)),
            err: Rc::default(),
            in_run: Cell::new(false),
        })
    }

    // ---------------- driver interface ----------------

    /// Run the kernel at time t; returns the time until the next event.
    fn run(&self, t: f64) -> PyResult<f64> {
        if self.in_run.get() {
            return Err(PyRuntimeError::new_err(
                "Kernel.run() called from inside a code function",
            ));
        }
        self.in_run.set(true);
        let r = self.k().run(t);
        self.in_run.set(false);
        match r {
            Ok(dt) => Ok(dt),
            Err(msg) => match self.err.borrow_mut().take() {
                Some(e) => Err(e),
                None => Err(PyRuntimeError::new_err(msg)),
            },
        }
    }

    fn set_input(&self, ch: usize, value: f64) -> PyResult<()> {
        if ch < 1 || ch > self.k().inputs_mut().len() {
            return Err(PyValueError::new_err("input channel out of range"));
        }
        self.k().set_input(ch, value);
        Ok(())
    }
    #[getter]
    fn outputs(&self) -> Vec<f64> {
        self.k().outputs().to_vec()
    }
    #[getter]
    fn n_inputs(&self) -> usize {
        self.k().inputs_mut().len()
    }
    #[getter]
    fn n_outputs(&self) -> usize {
        self.k().outputs().len()
    }
    #[getter]
    fn name(&self) -> String {
        self.k().name.clone()
    }
    #[getter]
    fn time(&self) -> f64 {
        self.k().time()
    }
    /// Names of tasks and handlers in schedule-plot order.
    fn schedule_names(&self) -> Vec<String> {
        let k = self.k();
        k.schedule_order()
            .iter()
            .map(|&i| k.procs()[i].name.clone())
            .collect()
    }
    fn schedule_values(&self) -> Vec<f64> {
        self.k().schedule_values()
    }
    /// Schedule trace: list of (time, name, state) state changes.
    fn trace(&self) -> Vec<(f64, String, &'static str)> {
        let k = self.k();
        k.trace()
            .iter()
            .map(|e| (e.time, k.procs()[e.proc].name.clone(), state_name(e.state)))
            .collect()
    }
    /// Names of handlers (to tell them apart from tasks in plots).
    fn handler_names(&self) -> Vec<String> {
        self.k()
            .procs()
            .iter()
            .filter(|p| p.is_handler())
            .map(|p| p.name.clone())
            .collect()
    }
    fn set_compat_truetime2(&self, on: bool) {
        self.k().set_compat_truetime2(on);
    }
    fn set_context_switch_overhead(&self, t: f64) -> PyResult<()> {
        self.k().set_context_switch_overhead(t);
        self.check()
    }
    fn set_cpu_scaling(&self, s: f64) {
        self.k().set_cpu_scaling(s);
    }

    // ---------------- creation (code = callable(seg) -> float) ----------------

    #[pyo3(signature = (name, start, period, deadline, code))]
    fn _create_task(
        &self,
        name: &str,
        start: f64,
        period: f64,
        deadline: f64,
        code: Py<PyAny>,
    ) -> PyResult<()> {
        let c = self.make_code(code);
        self.k().create_task_full(name, start, period, deadline, c);
        self.check()
    }
    fn _create_handler(&self, name: &str, priority: f64, code: Py<PyAny>) -> PyResult<()> {
        let c = self.make_code(code);
        self.k().create_handler(name, priority, c);
        self.check()
    }
    #[pyo3(signature = (name, start, period, handler))]
    fn create_periodic_timer(
        &self,
        name: &str,
        start: f64,
        period: f64,
        handler: &str,
    ) -> PyResult<()> {
        self.k().create_periodic_timer(name, start, period, handler);
        self.check()
    }
    fn create_timer(&self, name: &str, time: f64, handler: &str) -> PyResult<()> {
        self.k().create_timer(name, time, handler);
        self.check()
    }
    fn remove_timer(&self, name: &str) -> PyResult<()> {
        self.k().remove_timer(name);
        self.check()
    }
    #[pyo3(signature = (name, size=usize::MAX))]
    fn create_mailbox(&self, name: &str, size: usize) -> PyResult<()> {
        self.k().create_mailbox(name, size);
        self.check()
    }
    /// Attach a task log: 1 response time, 2 release latency, 3 start latency, 4 execution time.
    #[pyo3(signature = (task, log_type, size=10000))]
    fn create_log(&self, task: &str, log_type: i32, size: usize) -> PyResult<()> {
        self.k().create_log(task, crate::log_type(log_type)?, size);
        self.check()
    }
    fn log_values(&self, task: &str, log_type: i32) -> PyResult<Vec<f64>> {
        Ok(self
            .k()
            .log_values(task, crate::log_type(log_type)?)
            .map(|v| v.to_vec())
            .unwrap_or_default())
    }
    fn attach_dl_handler(&self, task: &str, handler: &str) -> PyResult<()> {
        self.k().attach_dl_handler(task, handler);
        self.check()
    }
    fn attach_wcet_handler(&self, task: &str, handler: &str) -> PyResult<()> {
        self.k().attach_wcet_handler(task, handler);
        self.check()
    }
    fn non_preemptible(&self, name: &str) -> PyResult<()> {
        self.k().non_preemptible(name);
        self.check()
    }
    fn no_schedule(&self, name: &str) -> PyResult<()> {
        self.k().no_schedule(name);
        self.check()
    }
    fn set_cpu_affinity(&self, task: &str, cpu: usize) -> PyResult<()> {
        self.k().set_cpu_affinity(task, cpu);
        self.check()
    }

    // ---------------- real-time primitives ----------------

    /// `ttCurrentTime()`, or with `new_time` `ttCurrentTime(newTime)`: set the
    /// kernel clock and return the previous time.
    #[pyo3(signature = (new_time=None))]
    fn current_time(&self, new_time: Option<f64>) -> f64 {
        match new_time {
            Some(t) => self.k().set_current_time(t),
            None => self.k().current_time(),
        }
    }
    /// Clock offset and drift: local time = t * (1 + drift) + offset.
    fn set_clock(&self, offset: f64, drift: f64) {
        self.k().set_clock(offset, drift);
    }
    /// Simulation time at which the kernel must run next.
    #[getter]
    fn next_hit(&self) -> f64 {
        self.k().next_hit()
    }
    fn analog_in(&self, ch: usize) -> PyResult<f64> {
        let v = self.k().analog_in(ch);
        self.check().map(|_| v)
    }
    fn analog_out(&self, ch: usize, value: f64) -> PyResult<()> {
        self.k().analog_out(ch, value);
        self.check()
    }
    #[pyo3(signature = (task, time=None))]
    fn create_job(&self, task: &str, time: Option<f64>) -> PyResult<()> {
        match time {
            Some(t) => self.k().create_job_at(task, t),
            None => self.k().create_job(task),
        }
        self.check()
    }
    fn kill_job(&self, task: &str) -> PyResult<()> {
        self.k().kill_job(task);
        self.check()
    }
    fn sleep_until(&self, t: f64) -> PyResult<()> {
        self.k().sleep_until(t);
        self.check()
    }
    fn sleep(&self, d: f64) -> PyResult<()> {
        self.k().sleep(d);
        self.check()
    }
    fn set_next_segment(&self, seg: i32) -> PyResult<()> {
        self.k().set_next_segment(seg);
        self.check()
    }
    fn try_post(&self, mailbox: &str, msg: Py<PyAny>) -> PyResult<bool> {
        let ok = self.k().try_post(mailbox, Box::new(msg));
        self.check().map(|_| ok)
    }
    fn try_fetch(&self, py: Python<'_>, mailbox: &str) -> PyResult<Py<PyAny>> {
        let m = self.k().try_fetch(mailbox);
        self.check()?;
        Ok(match m {
            Some(b) => match b.downcast::<Py<PyAny>>() {
                Ok(p) => *p,
                Err(_) => py.None(),
            },
            None => py.None(),
        })
    }
    fn fetch(&self, mailbox: &str) -> PyResult<()> {
        self.k().fetch(mailbox);
        self.check()
    }
    fn post(&self, mailbox: &str, msg: Py<PyAny>) -> PyResult<()> {
        self.k().post(mailbox, Box::new(msg));
        self.check()
    }
    fn retrieve(&self, py: Python<'_>, mailbox: &str) -> PyResult<Py<PyAny>> {
        let m = self.k().retrieve(mailbox);
        self.check()?;
        Ok(match m {
            Some(b) => match b.downcast::<Py<PyAny>>() {
                Ok(p) => *p,
                Err(_) => py.None(),
            },
            None => py.None(),
        })
    }

    // ---------------- monitors, events and semaphores ----------------

    fn create_monitor(&self, name: &str) -> PyResult<()> {
        self.k().create_monitor(name);
        self.check()
    }
    fn enter_monitor(&self, name: &str) -> PyResult<()> {
        self.k().enter_monitor(name);
        self.check()
    }
    fn exit_monitor(&self, name: &str) -> PyResult<()> {
        self.k().exit_monitor(name);
        self.check()
    }
    /// A free event, or with `monitor` an event bound to that monitor.
    #[pyo3(signature = (name, monitor=None))]
    fn create_event(&self, name: &str, monitor: Option<&str>) -> PyResult<()> {
        self.k().create_event(name, monitor);
        self.check()
    }
    fn wait(&self, event: &str) -> PyResult<()> {
        self.k().wait(event);
        self.check()
    }
    fn notify(&self, event: &str) -> PyResult<()> {
        self.k().notify(event);
        self.check()
    }
    fn notify_all(&self, event: &str) -> PyResult<()> {
        self.k().notify_all(event);
        self.check()
    }
    /// A counting semaphore; `maxval=1` makes it binary.
    #[pyo3(signature = (name, initval=0, maxval=None))]
    fn create_semaphore(&self, name: &str, initval: i32, maxval: Option<i32>) -> PyResult<()> {
        self.k()
            .create_semaphore(name, initval, maxval.unwrap_or(i32::MAX));
        self.check()
    }
    fn take(&self, semaphore: &str) -> PyResult<()> {
        self.k().take(semaphore);
        self.check()
    }
    fn give(&self, semaphore: &str) -> PyResult<()> {
        self.k().give(semaphore);
        self.check()
    }

    // ---------------- CBS and TBS servers ----------------

    /// A constant bandwidth server: `budget` seconds per `period`. A hard
    /// server suspends its tasks when the budget is exhausted.
    #[pyo3(signature = (name, budget, period, hard=false))]
    fn create_cbs(&self, name: &str, budget: f64, period: f64, hard: bool) -> PyResult<()> {
        self.k().create_cbs(name, budget, period, hard);
        self.check()
    }
    fn attach_cbs(&self, task: &str, cbs: &str) -> PyResult<()> {
        self.k().attach_cbs(task, cbs);
        self.check()
    }
    fn set_cbs_parameters(&self, cbs: &str, budget: f64, period: f64) -> PyResult<()> {
        self.k().set_cbs_parameters(cbs, budget, period);
        self.check()
    }
    fn get_cbs_budget(&self, cbs: &str) -> PyResult<f64> {
        let v = self.k().get_cbs_budget(cbs);
        self.check().map(|_| v)
    }
    fn get_cbs_period(&self, cbs: &str) -> PyResult<f64> {
        let v = self.k().get_cbs_period(cbs);
        self.check().map(|_| v)
    }
    fn get_cbs_periods(&self, cbs: &str) -> PyResult<i32> {
        let v = self.k().get_cbs_periods(cbs);
        self.check().map(|_| v)
    }
    fn get_cbs_overruns(&self, cbs: &str) -> PyResult<i32> {
        let v = self.k().get_cbs_overruns(cbs);
        self.check().map(|_| v)
    }
    /// A total bandwidth server with the given utilization.
    fn create_tbs(&self, name: &str, utilization: f64) -> PyResult<()> {
        self.k().create_tbs(name, utilization);
        self.check()
    }
    fn attach_tbs(&self, task: &str, tbs: &str) -> PyResult<()> {
        self.k().attach_tbs(task, tbs);
        self.check()
    }

    // ---------------- time-triggered dispatcher ----------------

    /// Run the tasks with the identifiers in `table` (1-based creation
    /// order; 0 = free slot) one slot of `slot_length` each, cyclically.
    fn create_time_triggered_dispatcher(
        &self,
        name: &str,
        slot_length: f64,
        table: Vec<i32>,
    ) -> PyResult<()> {
        self.k()
            .create_time_triggered_dispatcher(name, slot_length, &table);
        self.check()
    }
    fn attach_time_triggered_dispatcher(&self, task: &str, dispatcher: &str) -> PyResult<()> {
        self.k().attach_time_triggered_dispatcher(task, dispatcher);
        self.check()
    }

    // ---------------- user hooks and external triggers ----------------

    fn _attach_hook(&self, task: &str, kind: &Bound<'_, PyAny>, hook: Py<PyAny>) -> PyResult<()> {
        let kind = hook_kind(kind)?;
        let h = self.make_hook(hook);
        self.k().attach_hook(task, kind, h);
        self.check()
    }
    /// Run the kernel's default hook for `task` (e.g. from a user hook).
    fn default_hook(&self, kind: &Bound<'_, PyAny>, task: &str) -> PyResult<()> {
        let kind = hook_kind(kind)?;
        self.k().default_hook(kind, task);
        self.check()
    }
    /// Number of trigger inputs and the edges that fire them
    /// ("rising", "falling" or "either").
    #[pyo3(signature = (n, trigger_type="rising"))]
    fn set_triggers(&self, n: usize, trigger_type: &str) -> PyResult<()> {
        let kind = match trigger_type.to_ascii_lowercase().as_str() {
            "rising" => TriggerType::Rising,
            "falling" => TriggerType::Falling,
            "either" | "both" => TriggerType::Either,
            _ => {
                return Err(PyValueError::new_err(
                    "trigger_type must be 'rising', 'falling' or 'either'",
                ))
            }
        };
        self.k().set_triggers(n, kind);
        Ok(())
    }
    #[getter]
    fn n_triggers(&self) -> usize {
        self.k().n_triggers()
    }
    #[pyo3(signature = (number, handler, min_interval=0.0))]
    fn attach_trigger_handler(
        &self,
        number: usize,
        handler: &str,
        min_interval: f64,
    ) -> PyResult<()> {
        self.k()
            .attach_trigger_handler(number, handler, min_interval);
        self.check()
    }
    /// Feed the trigger inputs at time t; returns True if the kernel must
    /// run at t (an idle handler was invoked).
    fn update_triggers(&self, t: f64, values: Vec<f64>) -> PyResult<bool> {
        if values.len() != self.k().n_triggers() {
            return Err(PyValueError::new_err(format!(
                "expected {} trigger values",
                self.k().n_triggers()
            )));
        }
        let r = self.k().update_triggers(t, &values);
        self.check().map(|_| r)
    }

    fn get_invoker(&self) -> Option<String> {
        self.k().get_invoker().map(|s| s.to_string())
    }
    fn get_invoker_timestamp(&self) -> Option<f64> {
        self.k().get_invoker_timestamp()
    }
    fn current_task(&self) -> Option<String> {
        self.k().current_task().map(|s| s.to_string())
    }
    #[pyo3(signature = (task=None))]
    fn get_abs_deadline(&self, task: Option<&str>) -> f64 {
        match task {
            Some(t) => self.k().get_abs_deadline_of(t),
            None => self.k().get_abs_deadline(),
        }
    }
    #[pyo3(signature = (task=None))]
    fn get_release(&self, task: Option<&str>) -> PyResult<f64> {
        let v = self.k().get_release(self.task(task).as_deref());
        self.check().map(|_| v)
    }
    #[pyo3(signature = (task=None))]
    fn get_arrival(&self, task: Option<&str>) -> PyResult<f64> {
        let v = self.k().get_arrival(self.task(task).as_deref());
        self.check().map(|_| v)
    }
    #[pyo3(signature = (task=None))]
    fn get_deadline(&self, task: Option<&str>) -> PyResult<f64> {
        let v = self.k().get_deadline(self.task(task).as_deref());
        self.check().map(|_| v)
    }
    #[pyo3(signature = (task=None))]
    fn get_priority(&self, task: Option<&str>) -> PyResult<f64> {
        let v = self.k().get_priority(self.task(task).as_deref());
        self.check().map(|_| v)
    }
    #[pyo3(signature = (task=None))]
    fn get_period(&self, task: Option<&str>) -> PyResult<f64> {
        let v = self.k().get_period(self.task(task).as_deref());
        self.check().map(|_| v)
    }
    #[pyo3(signature = (task=None))]
    fn get_budget(&self, task: Option<&str>) -> PyResult<f64> {
        let v = self.k().get_budget(self.task(task).as_deref());
        self.check().map(|_| v)
    }
    #[pyo3(signature = (task=None))]
    fn get_cpu_time(&self, task: Option<&str>) -> PyResult<f64> {
        let v = self.k().get_cpu_time(self.task(task).as_deref());
        self.check().map(|_| v)
    }
    #[pyo3(signature = (prio, task=None))]
    fn set_priority(&self, prio: f64, task: Option<&str>) -> PyResult<()> {
        self.k().set_priority(prio, self.task(task).as_deref());
        self.check()
    }
    #[pyo3(signature = (dl, task=None))]
    fn set_deadline(&self, dl: f64, task: Option<&str>) -> PyResult<()> {
        self.k().set_deadline(dl, self.task(task).as_deref());
        self.check()
    }
    #[pyo3(signature = (t, task=None))]
    fn set_abs_deadline(&self, t: f64, task: Option<&str>) -> PyResult<()> {
        self.k().set_abs_deadline(t, self.task(task).as_deref());
        self.check()
    }
    #[pyo3(signature = (period, task=None))]
    fn set_period(&self, period: f64, task: Option<&str>) -> PyResult<()> {
        self.k().set_period(period, self.task(task).as_deref());
        self.check()
    }
    #[pyo3(signature = (wcet, task=None))]
    fn set_wcet(&self, wcet: f64, task: Option<&str>) -> PyResult<()> {
        self.k().set_wcet(wcet, self.task(task).as_deref());
        self.check()
    }
    #[pyo3(signature = (budget, task=None))]
    fn set_budget(&self, budget: f64, task: Option<&str>) -> PyResult<()> {
        self.k().set_budget(budget, self.task(task).as_deref());
        self.check()
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<KernelCore>()?;
    m.add_class::<TaskInfo>()?;
    m.add("FINISHED", core::FINISHED)?;
    m.add("TIME_RESOLUTION", core::TIME_RESOLUTION)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
