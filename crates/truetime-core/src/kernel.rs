//! The real-time kernel: a faithful port of `runKernel` and the kernel
//! primitives of TrueTime 2.0 (ttkernel.cpp and friends).
//!
//! Semantics intentionally mirror the original, including the insertion-
//! sorted queues (ties are broken FIFO), the 1e-12 s time resolution, the
//! segment-based code functions and the default hooks. Deviations from the
//! original are marked with `FIX:` comments.

use std::any::Any;
use std::collections::VecDeque;

use crate::log::{Log, LogType};

/// Maximum timing precision (same as TrueTime 2.0).
pub const TIME_RESOLUTION: f64 = 1.0e-12;
/// Time step returned when no event is pending.
pub const MAX_TIMESTEP: f64 = 1000.0;
/// Maximum number of kernel iterations at one time instant.
pub const MAX_ITER: usize = 1000;
/// Execution time returned by a code segment to finish the job.
pub const FINISHED: f64 = -1.0;

/// A mailbox message.
pub type Message = Box<dyn Any>;

/// A code function: called with the kernel and the segment number (1-based),
/// returns the execution time of the segment, or a negative value
/// ([`FINISHED`]) when the job is done.
pub type CodeFn = Box<dyn FnMut(&mut Kernel, i32) -> f64>;

/// A user hook (`ttAttachHook`): called with the kernel and the task name.
pub type HookFn = Box<dyn FnMut(&mut Kernel, &str)>;

/// The task hooks that [`Kernel::attach_hook`] can replace (same numbering
/// as TrueTime's ARRIVAL ... FINISH).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hook {
    Arrival = 0,
    Release = 1,
    Start = 2,
    Suspend = 3,
    Resume = 4,
    Finish = 5,
}

impl Hook {
    pub fn from_number(n: i32) -> Option<Self> {
        match n {
            0 => Some(Self::Arrival),
            1 => Some(Self::Release),
            2 => Some(Self::Start),
            3 => Some(Self::Suspend),
            4 => Some(Self::Resume),
            5 => Some(Self::Finish),
            _ => None,
        }
    }
}

/// Which edges of the external trigger inputs invoke their handlers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriggerType {
    Rising = 1,
    Falling = 2,
    Either = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TriggerState {
    Zero,
    Negative,
    Positive,
}

struct Trigger {
    handler: Option<usize>,
    min_interval: f64,
    /// Time of the last accepted edge (`None` before the first one).
    prev_hit: Option<f64>,
    name: String,
    state: TriggerState,
    old_input: f64,
}

/// Custom priority function (smaller value = higher priority).
pub type PrioFn = Box<dyn Fn(&UserTask) -> f64>;

/// Scheduling policy, i.e. the priority function of the kernel.
pub enum Policy {
    /// Fixed priority (`prioFP`): the task priority.
    FixedPriority,
    /// Deadline monotonic (`prioDM`): the relative deadline.
    DeadlineMonotonic,
    /// Earliest deadline first (`prioEDF`): the absolute deadline.
    EarliestDeadlineFirst,
    /// User-defined priority function.
    Custom(PrioFn),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskState {
    Sleeping,
    Ready,
    Running,
    Waiting,
}

/// A node that can live in a kernel queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Node {
    Proc(usize),
    Timer(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ListId {
    TimeQ,
    ReadyQ(usize),
    /// Waiting queue of a monitor (sorted by priority).
    MonitorQ(usize),
    /// Waiting queue of an event (sorted by priority).
    EventQ(usize),
    /// Waiting queue of a semaphore (FIFO).
    SemaphoreQ(usize),
    /// Tasks blocked in `fetch` on a mailbox (FIFO).
    ReaderQ(usize),
    /// Tasks blocked in `post` on a mailbox (FIFO).
    WriterQ(usize),
    /// Scratch queue for re-sorting a ready queue (sorted by priority).
    TmpQ,
    /// Jobs of a time-triggered dispatcher waiting for their slot (FIFO).
    DispatcherQ(usize),
}

/// Which implementation a task hook uses (`ttAttachCBS`, `ttAttachTBS`
/// and `ttAttachHook` replace the default kernel hooks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HookImpl {
    Default,
    Cbs,
    Tbs,
    /// Index into `Kernel::user_hooks`.
    User(usize),
}

#[derive(Clone, Copy, Debug)]
struct Hooks {
    arrival: HookImpl,
    release: HookImpl,
    start: HookImpl,
    suspend: HookImpl,
    resume: HookImpl,
    finish: HookImpl,
    runkernel: HookImpl,
}

impl Default for Hooks {
    fn default() -> Self {
        Hooks {
            arrival: HookImpl::Default,
            release: HookImpl::Default,
            start: HookImpl::Default,
            suspend: HookImpl::Default,
            resume: HookImpl::Default,
            finish: HookImpl::Default,
            runkernel: HookImpl::Default,
        }
    }
}

struct Invocation {
    timestamp: f64,
    invoker: String,
}

/// User-task specific state.
pub struct UserTask {
    pub priority: f64,
    pub wcet: f64,
    pub deadline: f64,
    pub abs_deadline: f64,
    pub arrival: f64,
    pub release: f64,
    pub budget: f64,
    /// 1-based task identifier (creation order).
    pub id: usize,
    pub display: bool,
    prio_raised: bool,
    temp_prio: f64,
    activation_timer: Option<usize>,
    dl_timer: Option<usize>,
    wcet_timer: Option<usize>,
    logs: [Option<Log>; 4],
    exec_log_start: f64,
    exec_log_acc: f64,
    cbs: Option<usize>,
    tbs: Option<usize>,
    ttdisp: Option<usize>,
    hooks: Hooks,
}

/// Interrupt-handler specific state.
pub struct Handler {
    pub priority: f64,
    pub display: bool,
    invoker: String,
    timestamp: f64,
}

enum ProcKind {
    User(UserTask),
    Handler(Handler),
}

/// A task or interrupt handler (the `Task` base class in TrueTime).
pub struct Proc {
    pub name: String,
    exec_time: f64,
    pub cpu_time: f64,
    segment: i32,
    next_segment: i32,
    nonpreemptible: bool,
    affinity: usize,
    code: Option<CodeFn>,
    nbr_invocations: i32,
    pending: VecDeque<Invocation>,
    /// Message being handed over by a blocking `fetch` or `post`.
    mb_data: Option<Message>,
    pub state: TaskState,
    list: Option<ListId>,
    kind: ProcKind,
}

impl Proc {
    fn new(name: &str, code: Option<CodeFn>, kind: ProcKind) -> Self {
        Proc {
            name: name.to_string(),
            exec_time: 0.0,
            cpu_time: 0.0,
            segment: 0,
            next_segment: 1,
            nonpreemptible: false,
            affinity: 0,
            code,
            nbr_invocations: 0,
            pending: VecDeque::new(),
            mb_data: None,
            state: TaskState::Sleeping,
            list: None,
            kind,
        }
    }
    fn user(&self) -> Option<&UserTask> {
        match &self.kind {
            ProcKind::User(u) => Some(u),
            _ => None,
        }
    }
    fn user_mut(&mut self) -> Option<&mut UserTask> {
        match &mut self.kind {
            ProcKind::User(u) => Some(u),
            _ => None,
        }
    }
    fn handler(&self) -> Option<&Handler> {
        match &self.kind {
            ProcKind::Handler(h) => Some(h),
            _ => None,
        }
    }
    pub fn is_user_task(&self) -> bool {
        matches!(self.kind, ProcKind::User(_))
    }
    pub fn is_handler(&self) -> bool {
        matches!(self.kind, ProcKind::Handler(_))
    }
    pub fn display(&self) -> bool {
        match &self.kind {
            ProcKind::User(u) => u.display,
            ProcKind::Handler(h) => h.display,
        }
    }
}

struct Timer {
    name: String,
    time: f64,
    target: usize,
    periodic: bool,
    overrun: bool,
    period: f64,
    list: Option<ListId>,
    alive: bool,
}

struct Mailbox {
    name: String,
    max_size: usize,
    buffer: VecDeque<Message>,
    reader_q: Vec<Node>,
    writer_q: Vec<Node>,
}

struct Monitor {
    name: String,
    held_by: Option<usize>,
    waiting_q: Vec<Node>,
}

struct Event {
    name: String,
    /// The monitor of a monitor event; `None` for a free event.
    monitor: Option<usize>,
    waiting_q: Vec<Node>,
}

struct Semaphore {
    name: String,
    value: i32,
    max_value: i32,
    waiting_q: Vec<Node>,
}

/// A constant bandwidth server (cbs.h).
struct Cbs {
    name: String,
    hard: bool,
    qs: f64,
    ts: f64,
    ds: f64,
    cs: f64,
    nbr_jobs: i32,
    overloaded: bool,
    cbs_timer: usize,
    overload_timer: Option<usize>,
    overload_end_time: f64,
    nbr_periods: i32,
    nbr_overruns: i32,
    affinity: Option<usize>,
}

/// A time-triggered dispatcher (timetriggereddispatcher.h).
struct TtDispatcher {
    name: String,
    slot_length: f64,
    affinity: Option<usize>,
    /// Task identifier per slot (0 = free slot).
    table: Vec<i32>,
    tmp_q: Vec<Node>,
    slot_timer: usize,
}

/// A total bandwidth server (tbs.h).
struct Tbs {
    name: String,
    us: f64,
    last_deadline: f64,
    affinity: Option<usize>,
    tbs_timer: usize,
}

/// One schedule-trace entry: at simulation time `time`, process `proc`
/// entered `state`.
#[derive(Clone, Debug)]
pub struct TraceEvent {
    pub time: f64,
    pub proc: usize,
    pub state: TaskState,
}

/// The TrueTime kernel (the `RTsys` structure plus `runKernel`).
pub struct Kernel {
    pub name: String,
    policy: Policy,
    /// Local time of the kernel clock (`rtsys->time`).
    time: f64,
    prev_hit: f64,
    /// Local time = simulation time * clock_drift + clock_offset.
    clock_offset: f64,
    clock_drift: f64,
    /// Simulation time of the next invocation (`rtsys->nextHit`).
    next_hit: f64,
    /// Simulation time of the current invocation.
    sim_time: f64,
    init_phase: bool,
    error: Option<String>,

    inputs: Vec<f64>,
    outputs: Vec<f64>,

    nbr_of_cpus: usize,
    current_cpu: usize,
    cpu_scaling: f64,
    running: Option<usize>,
    runnings: Vec<Option<usize>>,
    running_user: Vec<Option<usize>>,
    ready_qs: Vec<Vec<Node>>,
    time_q: Vec<Node>,

    procs: Vec<Proc>,
    tasks: Vec<usize>,
    handlers: Vec<usize>,
    timers: Vec<Timer>,
    mailboxes: Vec<Mailbox>,
    monitors: Vec<Monitor>,
    events: Vec<Event>,
    semaphores: Vec<Semaphore>,
    cbss: Vec<Cbs>,
    tbss: Vec<Tbs>,
    ttdisps: Vec<TtDispatcher>,
    tmp_q: Vec<Node>,
    user_hooks: Vec<Option<HookFn>>,
    triggers: Vec<Trigger>,
    trigger_type: TriggerType,

    context_switch_time: f64,
    context_sim_time: f64,
    kernel_handler: Option<usize>,

    compat_tt2: bool,
    trace_enabled: bool,
    trace: Vec<TraceEvent>,
    last_states: Vec<TaskState>,
}

macro_rules! fail {
    ($k:expr, $($arg:tt)*) => {{
        $k.error = Some(format!($($arg)*));
    }};
}

impl Kernel {
    // ------------------------------------------------------------------
    // Construction (ttInitKernel / block mask parameters)
    // ------------------------------------------------------------------

    /// Create a kernel with `n_inputs` analog inputs and `n_outputs`
    /// analog outputs (`ttInitKernel`).
    pub fn new(n_inputs: usize, n_outputs: usize, policy: Policy) -> Self {
        Self::with_cpus(n_inputs, n_outputs, policy, 1)
    }

    /// Like [`Kernel::new`] with several CPU cores (`ttSetNumberOfCPUs`).
    pub fn with_cpus(n_inputs: usize, n_outputs: usize, policy: Policy, cpus: usize) -> Self {
        assert!((1..=64).contains(&cpus), "number of CPUs must be 1..64");
        Kernel {
            name: String::from("kernel"),
            policy,
            time: 0.0,
            prev_hit: 0.0,
            clock_offset: 0.0,
            clock_drift: 1.0,
            next_hit: 0.0,
            sim_time: 0.0,
            init_phase: true,
            error: None,
            inputs: vec![0.0; n_inputs],
            outputs: vec![0.0; n_outputs],
            nbr_of_cpus: cpus,
            current_cpu: 0,
            cpu_scaling: 1.0,
            running: None,
            runnings: vec![None; cpus],
            running_user: vec![None; cpus],
            ready_qs: vec![Vec::new(); cpus],
            time_q: Vec::new(),
            procs: Vec::new(),
            tasks: Vec::new(),
            handlers: Vec::new(),
            timers: Vec::new(),
            mailboxes: Vec::new(),
            monitors: Vec::new(),
            events: Vec::new(),
            semaphores: Vec::new(),
            cbss: Vec::new(),
            tbss: Vec::new(),
            ttdisps: Vec::new(),
            tmp_q: Vec::new(),
            user_hooks: Vec::new(),
            triggers: Vec::new(),
            trigger_type: TriggerType::Rising,
            context_switch_time: 0.0,
            context_sim_time: 0.0,
            kernel_handler: None,
            compat_tt2: false,
            trace_enabled: true,
            trace: Vec::new(),
            last_states: Vec::new(),
        }
    }

    /// Simulate context-switch overhead (second argument of `ttInitKernel`).
    pub fn set_context_switch_overhead(&mut self, overhead: f64) {
        if overhead < 0.0 {
            fail!(self, "ttInitKernel: Invalid context switch overhead!");
            return;
        }
        if overhead > TIME_RESOLUTION && self.kernel_handler.is_none() {
            self.context_switch_time = overhead;
            let code: CodeFn = Box::new(|k: &mut Kernel, seg: i32| {
                if seg == 1 {
                    k.context_sim_time
                } else {
                    FINISHED
                }
            });
            let mut p = Proc::new(
                "CShandler",
                Some(code),
                ProcKind::Handler(Handler {
                    priority: -2000.0,
                    display: true,
                    invoker: String::new(),
                    timestamp: 0.0,
                }),
            );
            p.nonpreemptible = true;
            let idx = self.procs.len();
            self.procs.push(p);
            self.handlers.push(idx);
            self.kernel_handler = Some(idx);
        } else if overhead > TIME_RESOLUTION {
            self.context_switch_time = overhead;
        }
    }

    /// Scale the CPU speed (used for dynamic voltage scaling).
    pub fn set_cpu_scaling(&mut self, s: f64) {
        self.cpu_scaling = s;
    }

    /// Bug-for-bug compatibility with TrueTime 2.0 where the original
    /// behaviour is believed to be a defect (see `FIX:` comments). Used to
    /// validate the port against golden traces from the original kernel.
    pub fn set_compat_truetime2(&mut self, on: bool) {
        self.compat_tt2 = on;
    }

    pub fn enable_trace(&mut self, on: bool) {
        self.trace_enabled = on;
    }

    // ------------------------------------------------------------------
    // Driver interface (what the Simulink S-function did)
    // ------------------------------------------------------------------

    /// Set an analog input value (1-based channel), as the plant side does.
    pub fn set_input(&mut self, ch: usize, value: f64) {
        self.inputs[ch - 1] = value;
    }
    pub fn inputs_mut(&mut self) -> &mut [f64] {
        &mut self.inputs
    }
    pub fn outputs(&self) -> &[f64] {
        &self.outputs
    }
    pub fn time(&self) -> f64 {
        self.time
    }
    pub fn take_error(&mut self) -> Option<String> {
        self.error.take()
    }
    /// Flag an error (e.g. from a foreign code function); the current
    /// `run` call returns it.
    pub fn set_error(&mut self, msg: String) {
        self.error = Some(msg);
    }
    pub fn has_error(&self) -> bool {
        self.error.is_some()
    }
    pub fn trace(&self) -> &[TraceEvent] {
        &self.trace
    }
    pub fn procs(&self) -> &[Proc] {
        &self.procs
    }
    /// Indices into [`Kernel::procs`] in schedule-plot order: user tasks in
    /// creation order followed by handlers (as in mdlOutputs).
    pub fn schedule_order(&self) -> Vec<usize> {
        self.tasks
            .iter()
            .chain(self.handlers.iter())
            .copied()
            .filter(|&i| self.procs[i].display())
            .collect()
    }

    /// Schedule-plot values as the kernel block's schedule output port
    /// (index + 1, plus 0.5 running / 0.25 ready / 0.125 waiting).
    pub fn schedule_values(&self) -> Vec<f64> {
        self.schedule_order()
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let base = (i + 1) as f64;
                base + match self.procs[p].state {
                    TaskState::Running => 0.5,
                    TaskState::Ready => 0.25,
                    TaskState::Waiting if self.procs[p].is_user_task() => 0.125,
                    _ => 0.0,
                }
            })
            .collect()
    }

    /// Run the kernel at simulation time `t` (the original `runKernel`).
    /// Returns the time until the kernel must be invoked again, on the
    /// kernel's clock; [`Kernel::next_hit`] gives the simulation time of
    /// that invocation. Without clock offset or drift it is `t` plus the
    /// returned value.
    pub fn run(&mut self, t: f64) -> Result<f64, String> {
        if self.init_phase {
            self.init_phase = false;
            self.last_states = self.procs.iter().map(|p| p.state).collect();
        }
        self.sim_time = t;
        self.time = self.local_time(t);
        let (timestep, timer_step, exec_step) = self.run_kernel(t);
        if let Some(e) = self.error.take() {
            return Err(e);
        }
        let to_sim = |k: &Kernel, step: f64| (k.time + step - k.clock_offset) / k.clock_drift;
        self.next_hit = if self.compat_tt2 {
            to_sim(self, timestep)
        } else {
            // FIX: execution time is counted down in simulation time, but
            // TrueTime 2.0 converts the remaining execution time as if it were
            // local time. With a slow clock segments end late; with a fast one
            // the kernel is invoked repeatedly before the segment ends.
            to_sim(self, timer_step).min(t + exec_step)
        };
        if self.trace_enabled {
            self.record_trace();
        }
        Ok(timestep)
    }

    /// Simulation time at which the kernel must run next (after [`Kernel::run`]
    /// or [`Kernel::update_triggers`]).
    pub fn next_hit(&self) -> f64 {
        self.next_hit
    }

    /// Clock offset and drift (block mask parameters): the local time is
    /// `t * (1 + drift) + offset` at simulation time `t`. Timers, periods,
    /// deadlines and `current_time` use local time; execution times and logs
    /// use simulation time.
    pub fn set_clock(&mut self, offset: f64, drift: f64) {
        self.clock_offset = offset;
        self.clock_drift = drift + 1.0;
    }

    fn local_time(&self, t: f64) -> f64 {
        t * self.clock_drift + self.clock_offset
    }

    /// Simulation time of the current local time (`simtime2time`), used by logs.
    fn log_time(&self) -> f64 {
        (self.time - self.clock_offset) / self.clock_drift
    }

    fn record_trace(&mut self) {
        self.last_states
            .resize(self.procs.len(), TaskState::Sleeping);
        for (i, p) in self.procs.iter().enumerate() {
            if p.state != self.last_states[i] {
                self.trace.push(TraceEvent {
                    time: self.sim_time,
                    proc: i,
                    state: p.state,
                });
                self.last_states[i] = p.state;
            } else if self.trace.is_empty()
                && self.sim_time == 0.0
                && p.state != TaskState::Sleeping
            {
                self.trace.push(TraceEvent {
                    time: 0.0,
                    proc: i,
                    state: p.state,
                });
            }
        }
    }

    /// Returns the timestep and its two parts: until the first node of the
    /// time queue (local time) and until a running segment ends.
    fn run_kernel(&mut self, external_time: f64) -> (f64, f64, f64) {
        let mut time_elapsed = external_time - self.prev_hit;
        self.prev_hit = external_time;

        let mut timestep = 0.0;
        let (mut timer_step, mut exec_step) = (MAX_TIMESTEP, f64::INFINITY);
        let mut niter = 0;

        while timestep < TIME_RESOLUTION {
            niter += 1;
            if niter == MAX_ITER {
                fail!(
                    self,
                    "Fatal kernel error: maximum number of iterations reached!"
                );
                return (0.0, 0.0, 0.0);
            }

            // For each CPU, count down execution time for the current task
            for i in 0..self.nbr_of_cpus {
                self.current_cpu = i;
                self.running = self.runnings[i];
                let Some(ti) = self.running else { continue };

                if self.procs[ti].state == TaskState::Running {
                    self.procs[ti].state = TaskState::Ready;
                }
                let duration = time_elapsed * self.cpu_scaling;
                self.procs[ti].exec_time -= duration;
                self.procs[ti].cpu_time += duration;
                if self.procs[ti].is_user_task() {
                    self.hook_runkernel(ti, duration);
                }

                if self.procs[ti].exec_time / self.cpu_scaling < TIME_RESOLUTION {
                    // Execute next segment
                    let p = &mut self.procs[ti];
                    p.segment = p.next_segment;
                    p.next_segment += 1;
                    let seg = p.segment;
                    let mut code = p.code.take().expect("code function re-entered");
                    let et = code(self, seg);
                    self.procs[ti].code = Some(code);
                    self.procs[ti].exec_time = et;
                    if let Some(e) = &self.error {
                        self.error = Some(format!(
                            "{e}\nIn task ==> '{}', code segment {seg}",
                            self.procs[ti].name
                        ));
                        return (0.0, 0.0, 0.0);
                    }

                    if self.procs[ti].exec_time < 0.0 {
                        // Negative execution time = task is finished
                        let p = &mut self.procs[ti];
                        p.exec_time = 0.0;
                        p.segment = 0;
                        p.next_segment = 1;
                        if p.state == TaskState::Ready {
                            self.remove(Node::Proc(ti));
                            self.procs[ti].state = TaskState::Sleeping;
                        } else {
                            fail!(
                                self,
                                "Finished task '{}' not in ReadyQ.",
                                self.procs[ti].name
                            );
                            return (0.0, 0.0, 0.0);
                        }
                        self.runnings[i] = None;
                        self.running = None;
                        if self.procs[ti].is_user_task() {
                            self.hook_finish(ti);
                            self.running_user[i] = None;
                        }
                        self.procs[ti].nbr_invocations -= 1;
                        if self.procs[ti].nbr_invocations > 0 {
                            // Queued invocations: release the next one
                            let inv = self.procs[ti]
                                .pending
                                .pop_front()
                                .expect("pending invocation");
                            if self.procs[ti].is_user_task() {
                                let now = self.time;
                                let u = self.procs[ti].user_mut().unwrap();
                                u.arrival = inv.timestamp;
                                u.release = now;
                                self.hook_release(ti);
                            }
                            let aff = self.procs[ti].affinity;
                            self.move_to_list(Node::Proc(ti), ListId::ReadyQ(aff));
                            self.procs[ti].state = TaskState::Ready;
                            if let ProcKind::Handler(h) = &mut self.procs[ti].kind {
                                h.invoker = inv.invoker;
                                h.timestamp = inv.timestamp;
                            }
                        }
                    }
                }
            }

            // Check time queue for possible releases and expired timers
            let mut cursor = self.time_q.first().copied();
            while let Some(node) = cursor {
                if self.wakeup_time(node) - self.time >= TIME_RESOLUTION {
                    break; // timeQ is sorted by time
                }
                let pos = self.time_q.iter().position(|&n| n == node).unwrap();
                let next = self.time_q.get(pos + 1).copied();

                match node {
                    Node::Timer(tm) => {
                        let (target, name) = (self.timers[tm].target, self.timers[tm].name.clone());
                        self.invoke_task(target, &name);
                        if self.timers[tm].periodic {
                            self.timers[tm].time += self.timers[tm].period;
                            self.move_to_list(Node::Timer(tm), ListId::TimeQ);
                        } else {
                            self.remove(Node::Timer(tm));
                            if !self.timers[tm].overrun {
                                // FIX: the original deletes the first timer
                                // with the same *name* from timerList; we delete
                                // the expired timer itself.
                                self.timers[tm].alive = false;
                            }
                        }
                    }
                    Node::Proc(p) if self.procs[p].is_user_task() => {
                        let aff = self.procs[p].affinity;
                        self.move_to_list(node, ListId::ReadyQ(aff));
                        self.procs[p].state = TaskState::Ready;
                    }
                    Node::Proc(_) => {
                        fail!(self, "Fatal kernel error: interrupt handler in TimeQ!");
                        return (0.0, 0.0, 0.0);
                    }
                }
                cursor = next.filter(|n| self.list_of(*n) == Some(ListId::TimeQ));
            }

            // For each core, determine the task with highest priority
            for i in 0..self.nbr_of_cpus {
                self.current_cpu = i;
                let newrunning = self.ready_qs[i].first().map(|n| self.proc_of(*n));
                if let Some(old) = self.runnings[i] {
                    if Some(old) != newrunning && self.procs[old].is_user_task() {
                        // FIX: a task that suspended itself (sleep_until or a
                        // blocking primitive) has already run its suspend hook.
                        // TrueTime 2.0 runs it a second time here, which
                        // charges the context-switch overhead twice.
                        let suspended_itself = matches!(
                            self.procs[old].state,
                            TaskState::Waiting | TaskState::Sleeping
                        );
                        if self.compat_tt2 || !suspended_itself {
                            self.hook_suspend(old);
                        }
                    }
                }
                if let Some(nr) = newrunning {
                    if Some(nr) != self.runnings[i] && self.procs[nr].is_user_task() {
                        if self.procs[nr].segment == 0 {
                            self.procs[nr].segment = 1;
                            self.hook_start(nr);
                        } else {
                            self.hook_resume(nr);
                        }
                        self.running_user[i] = Some(nr);
                    }
                }
                // hooks may have released handlers
                self.runnings[i] = self.ready_qs[i].first().map(|n| self.proc_of(*n));
                if let Some(r) = self.runnings[i] {
                    self.procs[r].state = TaskState::Running;
                }
            }

            // Determine next invocation of kernel
            timestep = MAX_TIMESTEP;
            if let Some(&first) = self.time_q.first() {
                timestep = self.wakeup_time(first) - self.time;
            }
            timer_step = timestep;
            exec_step = f64::INFINITY;
            for i in 0..self.nbr_of_cpus {
                if let Some(r) = self.runnings[i] {
                    let comp = self.procs[r].exec_time / self.cpu_scaling;
                    timestep = if timestep < comp { timestep } else { comp };
                    exec_step = exec_step.min(comp);
                }
            }
            time_elapsed = 0.0;
        }
        (timestep, timer_step, exec_step)
    }

    // ------------------------------------------------------------------
    // Queues
    // ------------------------------------------------------------------

    fn proc_of(&self, n: Node) -> usize {
        match n {
            Node::Proc(p) => p,
            Node::Timer(_) => panic!("timer in ready queue"),
        }
    }

    fn list_of(&self, n: Node) -> Option<ListId> {
        match n {
            Node::Proc(p) => self.procs[p].list,
            Node::Timer(t) => self.timers[t].list,
        }
    }

    fn set_list(&mut self, n: Node, l: Option<ListId>) {
        match n {
            Node::Proc(p) => self.procs[p].list = l,
            Node::Timer(t) => self.timers[t].list = l,
        }
    }

    fn list_mut(&mut self, l: ListId) -> &mut Vec<Node> {
        match l {
            ListId::TimeQ => &mut self.time_q,
            ListId::ReadyQ(c) => &mut self.ready_qs[c],
            ListId::MonitorQ(i) => &mut self.monitors[i].waiting_q,
            ListId::EventQ(i) => &mut self.events[i].waiting_q,
            ListId::SemaphoreQ(i) => &mut self.semaphores[i].waiting_q,
            ListId::ReaderQ(i) => &mut self.mailboxes[i].reader_q,
            ListId::WriterQ(i) => &mut self.mailboxes[i].writer_q,
            ListId::TmpQ => &mut self.tmp_q,
            ListId::DispatcherQ(i) => &mut self.ttdisps[i].tmp_q,
        }
    }

    fn list_ref(&self, l: ListId) -> &Vec<Node> {
        match l {
            ListId::TimeQ => &self.time_q,
            ListId::ReadyQ(c) => &self.ready_qs[c],
            ListId::MonitorQ(i) => &self.monitors[i].waiting_q,
            ListId::EventQ(i) => &self.events[i].waiting_q,
            ListId::SemaphoreQ(i) => &self.semaphores[i].waiting_q,
            ListId::ReaderQ(i) => &self.mailboxes[i].reader_q,
            ListId::WriterQ(i) => &self.mailboxes[i].writer_q,
            ListId::TmpQ => &self.tmp_q,
            ListId::DispatcherQ(i) => &self.ttdisps[i].tmp_q,
        }
    }

    fn remove(&mut self, n: Node) {
        if let Some(l) = self.list_of(n) {
            let v = self.list_mut(l);
            if let Some(pos) = v.iter().position(|&x| x == n) {
                v.remove(pos);
            }
            self.set_list(n, None);
        }
    }

    fn move_to_list(&mut self, n: Node, l: ListId) {
        self.remove(n);
        self.insert_sorted(l, n);
    }

    /// Insertion sort from the tail, exactly like List::insertSorted:
    /// the new node is placed after the last node it does not beat.
    /// Lists without a compare function are FIFO.
    fn insert_sorted(&mut self, l: ListId, n: Node) {
        if matches!(
            l,
            ListId::SemaphoreQ(_)
                | ListId::ReaderQ(_)
                | ListId::WriterQ(_)
                | ListId::DispatcherQ(_)
        ) {
            self.list_mut(l).push(n);
            self.set_list(n, Some(l));
            return;
        }
        let len = self.list_ref(l).len();
        let mut pos = 0;
        for p in (0..len).rev() {
            let other = self.list_ref(l)[p];
            let beats = match l {
                ListId::TimeQ => self.wakeup_time(n) < self.wakeup_time(other),
                _ => self.prio_cmp(n, other),
            };
            if !beats {
                pos = p + 1;
                break;
            }
        }
        self.list_mut(l).insert(pos, n);
        self.set_list(n, Some(l));
    }

    fn wakeup_time(&self, n: Node) -> f64 {
        match n {
            Node::Timer(t) => self.timers[t].time,
            Node::Proc(p) => match &self.procs[p].kind {
                ProcKind::User(u) => u.release,
                ProcKind::Handler(_) => 0.0,
            },
        }
    }

    fn prio_value(&self, u: &UserTask) -> f64 {
        if u.prio_raised {
            return u.temp_prio;
        }
        self.prio_fcn(u)
    }

    /// The priority function of the policy (`rtsys->prioFcn`), ignoring
    /// any priority raised by inheritance.
    fn prio_fcn(&self, u: &UserTask) -> f64 {
        // A task of a time-triggered dispatcher has the highest priority in
        // its slot; a task served by a CBS inherits the server deadline (EDF)
        match &self.policy {
            Policy::FixedPriority if u.ttdisp.is_some() => 0.0,
            Policy::FixedPriority => u.priority,
            Policy::DeadlineMonotonic if u.ttdisp.is_some() => 0.0,
            Policy::DeadlineMonotonic => u.deadline,
            Policy::EarliestDeadlineFirst => match (u.cbs, u.ttdisp) {
                (Some(c), _) => self.cbss[c].ds,
                (None, Some(_)) => 0.0,
                (None, None) => u.abs_deadline,
            },
            Policy::Custom(f) => f(u),
        }
    }

    /// prioCmp: true if `n1` has strictly higher priority than `n2`.
    fn prio_cmp(&self, n1: Node, n2: Node) -> bool {
        let (p1, p2) = (self.proc_of(n1), self.proc_of(n2));
        let (t1, t2) = (&self.procs[p1], &self.procs[p2]);
        match (&t1.kind, &t2.kind) {
            (ProcKind::Handler(_), ProcKind::User(_)) => true,
            (ProcKind::User(_), ProcKind::Handler(_)) => false,
            (ProcKind::User(u1), ProcKind::User(u2)) => {
                if self.running_user[self.current_cpu] == Some(p2) && t2.nonpreemptible {
                    return false;
                }
                self.prio_value(u1) < self.prio_value(u2)
            }
            (ProcKind::Handler(h1), ProcKind::Handler(h2)) => {
                if t2.state == TaskState::Running && t2.nonpreemptible {
                    return false;
                }
                h1.priority < h2.priority
            }
        }
    }

    // ------------------------------------------------------------------
    // Invocation and default hooks
    // ------------------------------------------------------------------

    fn invoke_task(&mut self, p: usize, invoker: &str) {
        let now = self.time;
        if self.procs[p].is_user_task() {
            self.hook_arrival(p);
            if self.procs[p].nbr_invocations == 0 {
                let u = self.procs[p].user_mut().unwrap();
                u.arrival = now;
                u.release = now;
                self.hook_release(p);
                let aff = self.procs[p].affinity;
                self.move_to_list(Node::Proc(p), ListId::ReadyQ(aff));
                self.procs[p].state = TaskState::Ready;
            } else {
                self.procs[p].pending.push_back(Invocation {
                    timestamp: now,
                    invoker: invoker.to_string(),
                });
            }
        } else if self.procs[p].nbr_invocations == 0 {
            if let ProcKind::Handler(h) = &mut self.procs[p].kind {
                h.timestamp = now;
                h.invoker = invoker.to_string();
            }
            let aff = self.procs[p].affinity;
            self.move_to_list(Node::Proc(p), ListId::ReadyQ(aff));
            self.procs[p].state = TaskState::Ready;
        } else {
            self.procs[p].pending.push_back(Invocation {
                timestamp: now,
                invoker: invoker.to_string(),
            });
        }
        self.procs[p].nbr_invocations += 1;
    }

    fn invoke_context_switch(&mut self) {
        if self.context_switch_time > TIME_RESOLUTION {
            self.context_sim_time = self.context_switch_time;
            if let Some(h) = self.kernel_handler {
                self.invoke_task(h, "");
            }
        }
    }

    fn with_log<F: FnOnce(&mut Log, f64)>(&mut self, p: usize, lt: LogType, f: F) {
        let now = self.log_time();
        if let Some(u) = self.procs[p].user_mut() {
            if let Some(log) = &mut u.logs[lt as usize] {
                f(log, now);
            }
        }
    }

    fn hooks(&self, p: usize) -> Hooks {
        self.procs[p].user().unwrap().hooks
    }

    fn call_user_hook(&mut self, i: usize, p: usize) {
        let Some(mut f) = self.user_hooks[i].take() else {
            fail!(
                self,
                "Hook of task '{}' called recursively",
                self.procs[p].name
            );
            return;
        };
        let name = self.procs[p].name.clone();
        f(self, &name);
        self.user_hooks[i] = Some(f);
    }

    fn hook_runkernel(&mut self, p: usize, duration: f64) {
        match self.hooks(p).runkernel {
            HookImpl::Cbs => self.cbs_runkernel(p, duration),
            _ => self.default_runkernel(p, duration),
        }
    }
    fn hook_arrival(&mut self, p: usize) {
        match self.hooks(p).arrival {
            HookImpl::Cbs => self.cbs_arrival(p),
            HookImpl::Tbs => self.tbs_arrival(p),
            HookImpl::User(i) => self.call_user_hook(i, p),
            HookImpl::Default => self.default_arrival(p),
        }
    }
    fn hook_release(&mut self, p: usize) {
        match self.hooks(p).release {
            HookImpl::User(i) => self.call_user_hook(i, p),
            _ => self.default_release(p),
        }
    }
    fn hook_start(&mut self, p: usize) {
        match self.hooks(p).start {
            HookImpl::Cbs => self.cbs_start(p),
            HookImpl::User(i) => self.call_user_hook(i, p),
            _ => self.default_start(p),
        }
    }
    fn hook_suspend(&mut self, p: usize) {
        match self.hooks(p).suspend {
            HookImpl::Cbs => self.cbs_suspend(p),
            HookImpl::User(i) => self.call_user_hook(i, p),
            _ => self.default_suspend(p),
        }
    }
    fn hook_resume(&mut self, p: usize) {
        match self.hooks(p).resume {
            HookImpl::Cbs => self.cbs_resume(p),
            HookImpl::User(i) => self.call_user_hook(i, p),
            _ => self.default_resume(p),
        }
    }
    fn hook_finish(&mut self, p: usize) {
        match self.hooks(p).finish {
            HookImpl::Cbs => self.cbs_finish(p),
            HookImpl::User(i) => self.call_user_hook(i, p),
            _ => self.default_finish(p),
        }
    }

    fn default_runkernel(&mut self, p: usize, duration: f64) {
        self.procs[p].user_mut().unwrap().budget -= duration;
    }

    fn default_arrival(&mut self, p: usize) {
        self.with_log(p, LogType::ResponseTime, |l, t| l.start(t));
        self.with_log(p, LogType::ReleaseLatency, |l, t| l.start(t));
        self.with_log(p, LogType::StartLatency, |l, t| l.start(t));
    }

    fn default_release(&mut self, p: usize) {
        let u = self.procs[p].user_mut().unwrap();
        u.abs_deadline = u.arrival + u.deadline;
        u.budget = u.wcet;
        let (dl_timer, abs_dl) = (u.dl_timer, u.abs_deadline);
        self.invoke_context_switch();
        if let Some(tm) = dl_timer {
            self.timers[tm].time = abs_dl;
            self.move_to_list(Node::Timer(tm), ListId::TimeQ);
        }
        self.with_log(p, LogType::ReleaseLatency, |l, t| l.stop(t));
    }

    fn default_start(&mut self, p: usize) {
        let (now, log_now) = (self.time, self.log_time());
        let u = self.procs[p].user_mut().unwrap();
        let (wt, budget) = (u.wcet_timer, u.budget);
        // FIX: TrueTime 2.0 keeps the execution-time bookkeeping of the
        // start/suspend hooks in logs[EXECTIMELOG-1] (the start-latency log),
        // but reads it from logs[EXECTIMELOG] in the finish hook. This both
        // corrupts the start-latency log (when a job arrives before the
        // previous one has started, or when a job is preempted) and breaks
        // the execution-time log. We keep it in the task itself.
        u.exec_log_acc = 0.0;
        u.exec_log_start = log_now;
        if let Some(tm) = wt {
            if budget > TIME_RESOLUTION {
                self.timers[tm].time = now + budget;
                self.move_to_list(Node::Timer(tm), ListId::TimeQ);
            }
        }
        self.with_log(p, LogType::StartLatency, |l, t| l.stop(t));
        if self.compat_tt2 {
            self.with_log(p, LogType::StartLatency, |l, t| l.compat_exec_start(t));
        }
    }

    fn default_suspend(&mut self, p: usize) {
        let now = self.log_time();
        let u = self.procs[p].user_mut().unwrap();
        u.exec_log_acc += now - u.exec_log_start;
        u.exec_log_start = now;
        if let Some(tm) = u.wcet_timer {
            self.remove(Node::Timer(tm));
        }
        self.invoke_context_switch();
        if self.compat_tt2 {
            self.with_log(p, LogType::StartLatency, |l, t| l.compat_exec_suspend(t));
        }
    }

    fn default_resume(&mut self, p: usize) {
        let (now, log_now) = (self.time, self.log_time());
        let u = self.procs[p].user_mut().unwrap();
        u.exec_log_start = log_now;
        let (wt, budget) = (u.wcet_timer, u.budget);
        if let Some(tm) = wt {
            if budget > TIME_RESOLUTION {
                self.timers[tm].time = now + budget;
                self.move_to_list(Node::Timer(tm), ListId::TimeQ);
            }
        }
    }

    fn default_finish(&mut self, p: usize) {
        let now = self.log_time();
        let cs = self.context_switch_time;
        let u = self.procs[p].user_mut().unwrap();
        let (dl, wt) = (u.dl_timer, u.wcet_timer);
        let exectime = u.exec_log_acc + (now + cs - u.exec_log_start);
        if let Some(tm) = dl {
            self.remove(Node::Timer(tm));
        }
        if let Some(tm) = wt {
            self.remove(Node::Timer(tm));
        }
        self.invoke_context_switch();
        self.with_log(p, LogType::ResponseTime, |l, t| l.stop(t));
        self.with_log(p, LogType::ExecTime, |l, _| l.write(exectime));
    }

    // ------------------------------------------------------------------
    // CBS and TBS hooks (cbshooks.cpp, tbshooks.cpp)
    // ------------------------------------------------------------------

    fn cbs_of(&self, p: usize) -> usize {
        self.procs[p].user().unwrap().cbs.unwrap()
    }

    /// Put a task to sleep until `time` (CBS throttling).
    fn cbs_throttle(&mut self, p: usize, time: f64) {
        self.procs[p].user_mut().unwrap().release = time;
        self.move_to_list(Node::Proc(p), ListId::TimeQ);
        if !self.compat_tt2 {
            // FIX: TrueTime 2.0 leaves a throttled task in state READY (or
            // RUNNING) while it sleeps in the time queue, so the schedule
            // shows it as ready.
            self.procs[p].state = TaskState::Sleeping;
        }
    }

    fn cbs_runkernel(&mut self, p: usize, duration: f64) {
        self.default_runkernel(p, duration);
        let c = self.cbs_of(p);
        self.cbss[c].cs -= duration;
    }

    fn cbs_arrival(&mut self, p: usize) {
        self.default_arrival(p);
        let now = self.time;
        let c = self.cbs_of(p);
        let cbs = &mut self.cbss[c];
        // Is the server idle?
        if cbs.nbr_jobs == 0 {
            // "Reset" the server if c_s >= (d_s - r)*U_s
            if cbs.cs * cbs.ts >= (cbs.ds - now) * cbs.qs {
                cbs.ds = now + cbs.ts;
                cbs.cs = cbs.qs;
                cbs.nbr_periods += 1;
            }
        }
        cbs.nbr_jobs += 1;
    }

    fn cbs_start(&mut self, p: usize) {
        let c = self.cbs_of(p);
        if self.cbss[c].hard && self.cbss[c].overloaded {
            // The CBS is overloaded, so the task cannot start: undo the
            // start and put the task to sleep
            self.procs[p].segment = 0;
            let t = self.cbss[c].overload_end_time;
            self.cbs_throttle(p, t);
        } else {
            self.default_start(p);
            let tm = self.cbss[c].cbs_timer;
            self.timers[tm].time = self.time + self.cbss[c].cs;
            self.move_to_list(Node::Timer(tm), ListId::TimeQ);
        }
    }

    fn cbs_suspend(&mut self, p: usize) {
        self.default_suspend(p);
        let tm = self.cbss[self.cbs_of(p)].cbs_timer;
        self.remove(Node::Timer(tm));
    }

    fn cbs_resume(&mut self, p: usize) {
        let c = self.cbs_of(p);
        if self.cbss[c].hard && self.cbss[c].overloaded {
            let t = self.cbss[c].overload_end_time;
            self.cbs_throttle(p, t);
        } else {
            self.default_resume(p);
            let now = self.time;
            let cbs = &mut self.cbss[c];
            // Check the validity of the CBS deadline and update it if necessary
            if now >= cbs.ds {
                cbs.ds = now + cbs.ts;
                cbs.cs = cbs.qs;
                cbs.nbr_periods += 1;
            }
            let (tm, cs) = (cbs.cbs_timer, cbs.cs);
            self.timers[tm].time = now + cs;
            self.move_to_list(Node::Timer(tm), ListId::TimeQ);
        }
    }

    fn cbs_finish(&mut self, p: usize) {
        self.default_finish(p);
        let c = self.cbs_of(p);
        let tm = self.cbss[c].cbs_timer;
        self.remove(Node::Timer(tm));
        self.cbss[c].nbr_jobs -= 1;
    }

    fn tbs_arrival(&mut self, p: usize) {
        self.default_arrival(p);
        // The TBS handler assigns the deadline once the job is in the ready queue
        let tm = self.tbss[self.procs[p].user().unwrap().tbs.unwrap()].tbs_timer;
        self.timers[tm].time = self.time;
        self.move_to_list(Node::Timer(tm), ListId::TimeQ);
    }

    /// Re-sort the tasks in a ready queue that satisfy `pred` (via tmpQ).
    fn resort_ready_q(&mut self, cpu: usize, pred: impl Fn(&UserTask) -> bool) {
        for n in self.ready_qs[cpu].clone() {
            if self.procs[self.proc_of(n)].user().is_some_and(&pred) {
                self.move_to_list(n, ListId::TmpQ);
            }
        }
        for n in self.tmp_q.clone() {
            self.move_to_list(n, ListId::ReadyQ(cpu));
        }
    }

    /// CBS budget handler, invoked when the server budget is exhausted.
    fn cbs_budget_code(&mut self, c: usize) -> f64 {
        let aff = self.cbss[c].affinity.unwrap_or(0);
        if !self.cbss[c].hard {
            // Soft CBS: postpone the deadline and recharge the budget. This
            // changes the priority of all tasks of the server.
            let cbs = &mut self.cbss[c];
            cbs.ds += cbs.ts;
            cbs.cs = cbs.qs;
            cbs.nbr_overruns += 1;
            self.resort_ready_q(aff, |u| u.cbs == Some(c));
        } else {
            // Hard CBS: post the overload timer, and put all tasks of the
            // server to sleep until the server deadline
            let cbs = &mut self.cbss[c];
            cbs.overloaded = true;
            cbs.overload_end_time = cbs.ds;
            let (tm, ds) = (cbs.overload_timer.unwrap(), cbs.ds);
            self.timers[tm].time = ds;
            self.move_to_list(Node::Timer(tm), ListId::TimeQ);
            for n in self.ready_qs[aff].clone() {
                let p = self.proc_of(n);
                if self.procs[p].user().is_some_and(|u| u.cbs == Some(c)) {
                    self.cbs_throttle(p, ds);
                }
            }
            let cbs = &mut self.cbss[c];
            cbs.ds += cbs.ts;
            cbs.nbr_periods += 1;
        }
        FINISHED
    }

    /// Hard CBS overload reset handler.
    fn cbs_overload_reset_code(&mut self, c: usize) -> f64 {
        let cbs = &mut self.cbss[c];
        cbs.cs = cbs.qs;
        cbs.overloaded = false;
        cbs.nbr_overruns += 1;
        FINISHED
    }

    /// TBS handler, invoked when a job of the server arrives: assigns
    /// deadlines to newly released jobs and re-sorts the ready queue.
    fn tbs_code(&mut self, b: usize) -> f64 {
        let aff = self.tbss[b].affinity.unwrap_or(0);
        let now = self.time;
        // `0.00000000001f` in the original
        let eps = 1e-11_f32 as f64;
        for n in self.ready_qs[aff].clone() {
            let p = self.proc_of(n);
            let Some(u) = self.procs[p].user() else {
                continue;
            };
            // FIX: TrueTime 2.0 tests `release - now <= eps`, which also holds
            // for every job of the server released earlier and still in the
            // ready queue. Those jobs get a new, later deadline each time
            // another job arrives. Only jobs released now get a deadline.
            let released_now = if self.compat_tt2 {
                u.release - now <= eps
            } else {
                (u.release - now).abs() <= eps
            };
            if u.tbs == Some(b) && released_now {
                let tbs = &self.tbss[b];
                let d = tbs.last_deadline.max(now) + u.wcet / tbs.us;
                self.procs[p].user_mut().unwrap().abs_deadline = d;
                self.tbss[b].last_deadline = d;
            }
        }
        self.resort_ready_q(aff, |u| u.tbs == Some(b));
        FINISHED
    }

    /// A hidden, non-preemptible kernel handler (CBS and TBS servers).
    fn add_server_handler(&mut self, name: &str, code: CodeFn) -> usize {
        let mut p = Proc::new(
            name,
            Some(code),
            ProcKind::Handler(Handler {
                priority: -1000.0,
                display: false,
                invoker: String::new(),
                timestamp: 0.0,
            }),
        );
        p.nonpreemptible = true;
        self.procs.push(p);
        self.procs.len() - 1
    }

    // ------------------------------------------------------------------
    // Lookup helpers
    // ------------------------------------------------------------------

    fn find_task(&self, name: &str) -> Option<usize> {
        self.tasks
            .iter()
            .copied()
            .find(|&i| self.procs[i].name == name)
    }
    fn find_handler(&self, name: &str) -> Option<usize> {
        self.handlers
            .iter()
            .copied()
            .find(|&i| self.procs[i].name == name)
    }
    fn find_timer(&self, name: &str) -> Option<usize> {
        self.timers.iter().position(|t| t.alive && t.name == name)
    }
    fn find_mailbox(&self, name: &str) -> Option<usize> {
        self.mailboxes.iter().position(|m| m.name == name)
    }
    fn find_monitor(&self, name: &str) -> Option<usize> {
        self.monitors.iter().position(|m| m.name == name)
    }
    fn find_event(&self, name: &str) -> Option<usize> {
        self.events.iter().position(|e| e.name == name)
    }
    fn find_semaphore(&self, name: &str) -> Option<usize> {
        self.semaphores.iter().position(|s| s.name == name)
    }
    fn find_cbs(&self, name: &str) -> Option<usize> {
        self.cbss.iter().position(|c| c.name == name)
    }
    fn find_tbs(&self, name: &str) -> Option<usize> {
        self.tbss.iter().position(|b| b.name == name)
    }
    fn cbs_or_fail(&mut self, name: &str, what: &str) -> Option<usize> {
        let c = self.find_cbs(name);
        if c.is_none() {
            fail!(self, "{what}: Non-existent CBS '{name}'");
        }
        c
    }
    fn running_user_task(&mut self, what: &str) -> Option<usize> {
        match self.running {
            Some(r) if self.procs[r].is_user_task() => Some(r),
            _ => {
                fail!(self, "{what}: No running user task!");
                None
            }
        }
    }
    fn task_or_fail(&mut self, name: &str, what: &str) -> Option<usize> {
        let t = self.find_task(name);
        if t.is_none() {
            fail!(self, "{what}: Non-existent task '{name}'");
        }
        t
    }

    fn add_timer(
        &mut self,
        name: String,
        time: f64,
        target: usize,
        period: f64,
        overrun: bool,
    ) -> usize {
        let idx = self.timers.len();
        self.timers.push(Timer {
            name,
            time,
            target,
            periodic: period > 0.0,
            overrun,
            period,
            list: None,
            alive: true,
        });
        idx
    }

    // ------------------------------------------------------------------
    // Creation primitives
    // ------------------------------------------------------------------

    /// `ttCreateTask` (aperiodic) / `ttCreatePeriodicTask` when
    /// `start >= 0`. A `period > 0` makes the task periodic.
    pub fn create_task_full(
        &mut self,
        name: &str,
        start: f64,
        period: f64,
        deadline: f64,
        code: CodeFn,
    ) -> bool {
        if name.is_empty() {
            fail!(
                self,
                "ttCreate(Periodic)Task: Name should be a non-empty string!"
            );
            return false;
        }
        if self.find_task(name).is_some() {
            fail!(
                self,
                "ttCreate(Periodic)Task: Name of task not unique! Task not created!"
            );
            return false;
        }
        let id = self.tasks.len() + 1;
        let u = UserTask {
            priority: 0.0,
            wcet: deadline,
            deadline,
            abs_deadline: deadline,
            arrival: 0.0,
            release: 0.0,
            budget: deadline,
            id,
            display: true,
            prio_raised: false,
            temp_prio: 0.0,
            activation_timer: None,
            dl_timer: None,
            wcet_timer: None,
            logs: [None, None, None, None],
            exec_log_start: 0.0,
            exec_log_acc: 0.0,
            cbs: None,
            tbs: None,
            ttdisp: None,
            hooks: Hooks::default(),
        };
        let idx = self.procs.len();
        self.procs
            .push(Proc::new(name, Some(code), ProcKind::User(u)));
        self.tasks.push(idx);
        if start >= 0.0 {
            let periodic = period > 0.0;
            let tm = self.add_timer(
                format!("tasktimer:{name}"),
                start,
                idx,
                if periodic { period } else { 0.0 },
                false,
            );
            if periodic {
                self.procs[idx].user_mut().unwrap().activation_timer = Some(tm);
            }
            self.move_to_list(Node::Timer(tm), ListId::TimeQ);
        }
        true
    }

    /// `ttCreateTask(name, deadline, code)`: an aperiodic task.
    pub fn create_task(&mut self, name: &str, deadline: f64, code: CodeFn) -> bool {
        self.create_task_full(name, -1.0, -1.0, deadline, code)
    }

    /// `ttCreatePeriodicTask(name, start, period, code)`: deadline = period.
    pub fn create_periodic_task(
        &mut self,
        name: &str,
        start: f64,
        period: f64,
        code: CodeFn,
    ) -> bool {
        self.create_task_full(name, start, period, period, code)
    }

    /// `ttCreateHandler`.
    pub fn create_handler(&mut self, name: &str, priority: f64, code: CodeFn) -> bool {
        if name.is_empty() || self.find_handler(name).is_some() {
            fail!(
                self,
                "ttCreateHandler: Name empty or not unique! Handler not created!"
            );
            return false;
        }
        let idx = self.procs.len();
        self.procs.push(Proc::new(
            name,
            Some(code),
            ProcKind::Handler(Handler {
                priority,
                display: true,
                invoker: String::new(),
                timestamp: 0.0,
            }),
        ));
        self.handlers.push(idx);
        true
    }

    /// `ttCreatePeriodicTimer` (period > 0) / `ttCreateTimer` (period <= 0).
    pub fn create_periodic_timer(&mut self, name: &str, start: f64, period: f64, handler: &str) {
        if start - self.time < -TIME_RESOLUTION {
            eprintln!("Warning: ttCreate(Periodic)Timer: Can't create timer backwards in time! Timer not created.");
            return;
        }
        if name.is_empty() {
            fail!(
                self,
                "ttCreate(Periodic)Timer: Name empty! Timer not created!"
            );
            return;
        }
        if self.find_timer(name).is_some() {
            fail!(
                self,
                "ttCreate(Periodic)Timer: Name of timer not unique! Timer not created!"
            );
            return;
        }
        let Some(h) = self.find_handler(handler) else {
            fail!(
                self,
                "ttCreate(Periodic)Timer: Non-existent interrupt handler '{handler}'!"
            );
            return;
        };
        let tm = self.add_timer(name.to_string(), start, h, period, false);
        self.move_to_list(Node::Timer(tm), ListId::TimeQ);
    }

    /// `ttCreateTimer`: one-shot timer.
    pub fn create_timer(&mut self, name: &str, time: f64, handler: &str) {
        self.create_periodic_timer(name, time, -1.0, handler);
    }

    /// `ttRemoveTimer`.
    pub fn remove_timer(&mut self, name: &str) {
        if let Some(tm) = self.find_timer(name) {
            self.remove(Node::Timer(tm));
            self.timers[tm].alive = false;
        } else {
            fail!(self, "ttRemoveTimer: Non-existent timer '{name}'!");
        }
    }

    /// `ttCreateMailbox`.
    pub fn create_mailbox(&mut self, name: &str, max_size: usize) {
        if name.is_empty() || max_size < 1 || self.find_mailbox(name).is_some() {
            fail!(self, "ttCreateMailbox: Name empty/not unique or size < 1!");
            return;
        }
        self.mailboxes.push(Mailbox {
            name: name.to_string(),
            max_size,
            buffer: VecDeque::new(),
            reader_q: Vec::new(),
            writer_q: Vec::new(),
        });
    }

    /// `ttCreateLog(task, logtype, ...)`: attach an execution log to a task.
    pub fn create_log(&mut self, task: &str, log_type: LogType, size: usize) {
        if !self.init_phase {
            fail!(self, "ttCreateLog: Only allowed in the init function!");
            return;
        }
        let Some(t) = self.task_or_fail(task, "ttCreateLog") else {
            return;
        };
        let u = self.procs[t].user_mut().unwrap();
        if u.logs[log_type as usize].is_none() {
            u.logs[log_type as usize] = Some(Log::new(size));
        }
    }

    /// Values of a task log (seconds).
    pub fn log_values(&self, task: &str, log_type: LogType) -> Option<&[f64]> {
        let t = self.find_task(task)?;
        self.procs[t].user()?.logs[log_type as usize]
            .as_ref()
            .map(|l| l.values())
    }

    fn attach_overrun_handler(&mut self, task: &str, handler: &str, dl: bool) {
        let what = if dl {
            "ttAttachDLHandler"
        } else {
            "ttAttachWCETHandler"
        };
        let Some(t) = self.task_or_fail(task, what) else {
            return;
        };
        let u = self.procs[t].user().unwrap();
        if (dl && u.dl_timer.is_some()) || (!dl && u.wcet_timer.is_some()) {
            fail!(
                self,
                "{what}: A handler is already attached to task '{task}'"
            );
            return;
        }
        let Some(h) = self.find_handler(handler) else {
            fail!(self, "{what}: Non-existent handler '{handler}'");
            return;
        };
        let prefix = if dl { "DLtimer" } else { "WCETtimer" };
        let tm = self.add_timer(format!("{prefix}:{task}"), 0.0, h, -1.0, true);
        let u = self.procs[t].user_mut().unwrap();
        if dl {
            u.dl_timer = Some(tm)
        } else {
            u.wcet_timer = Some(tm)
        }
    }

    /// `ttAttachDLHandler`: invoke `handler` when the task misses a deadline.
    pub fn attach_dl_handler(&mut self, task: &str, handler: &str) {
        self.attach_overrun_handler(task, handler, true);
    }

    /// `ttAttachWCETHandler`: invoke `handler` when a job exceeds its WCET.
    pub fn attach_wcet_handler(&mut self, task: &str, handler: &str) {
        self.attach_overrun_handler(task, handler, false);
    }

    /// `ttNonPreemptible`.
    pub fn non_preemptible(&mut self, name: &str) {
        match self.find_task(name).or_else(|| self.find_handler(name)) {
            Some(p) => self.procs[p].nonpreemptible = true,
            None => fail!(self, "ttNonPreemptible: Non-existent task '{name}'"),
        }
    }

    /// `ttNoSchedule`: hide a task or handler from the schedule plot.
    pub fn no_schedule(&mut self, name: &str) {
        match self.find_task(name).or_else(|| self.find_handler(name)) {
            Some(p) => match &mut self.procs[p].kind {
                ProcKind::User(u) => u.display = false,
                ProcKind::Handler(h) => h.display = false,
            },
            None => fail!(self, "ttNoSchedule: Non-existent task or handler '{name}'"),
        }
    }

    /// `ttSetCPUAffinity` (1-based CPU number).
    pub fn set_cpu_affinity(&mut self, task: &str, cpu: usize) {
        let Some(t) = self.task_or_fail(task, "ttSetCPUAffinity") else {
            return;
        };
        if cpu >= 1 && cpu <= self.nbr_of_cpus {
            self.procs[t].affinity = cpu - 1;
        } else {
            fail!(self, "ttSetCPUAffinity: CPU number out of range");
        }
    }

    // ------------------------------------------------------------------
    // Real-time primitives (called from code functions)
    // ------------------------------------------------------------------

    /// `ttCurrentTime`.
    pub fn current_time(&self) -> f64 {
        if self.time > TIME_RESOLUTION {
            self.time
        } else {
            0.0
        }
    }

    /// `ttCurrentTime(newTime)`: set the kernel clock to `new_time` (by
    /// changing its offset). Returns the previous time.
    pub fn set_current_time(&mut self, new_time: f64) -> f64 {
        let old = self.time;
        self.clock_offset = self.clock_offset + new_time - self.time;
        self.time = new_time;
        old
    }

    /// `ttAnalogIn` (1-based channel).
    pub fn analog_in(&mut self, ch: usize) -> f64 {
        if ch < 1 || ch > self.inputs.len() {
            fail!(
                self,
                "Error using ==> ttAnalogIn\nInput channel out of bounds."
            );
            return 0.0;
        }
        self.inputs[ch - 1]
    }

    /// `ttAnalogOut` (1-based channel).
    pub fn analog_out(&mut self, ch: usize, value: f64) {
        if ch < 1 || ch > self.outputs.len() {
            fail!(
                self,
                "Error using ==> ttAnalogOut\nOutput channel out of bounds."
            );
            return;
        }
        self.outputs[ch - 1] = value;
    }

    /// `ttCreateJob(task)`: release a job now (at time 0 during init).
    pub fn create_job(&mut self, task: &str) {
        let Some(t) = self.task_or_fail(task, "ttCreateJob") else {
            return;
        };
        if self.init_phase {
            self.create_job_at(task, 0.0);
        } else {
            self.invoke_task(t, "");
        }
    }

    /// `ttCreateJob(task, time)`: release a job at an absolute time.
    pub fn create_job_at(&mut self, task: &str, time: f64) {
        let Some(t) = self.task_or_fail(task, "ttCreateJob") else {
            return;
        };
        if time <= self.time - TIME_RESOLUTION {
            fail!(self, "ttCreateJob: Cannot create job backwards in time!");
            return;
        }
        let tm = self.add_timer(format!("tasktimer:{task}"), time, t, 0.0, false);
        self.move_to_list(Node::Timer(tm), ListId::TimeQ);
    }

    /// `ttKillJob`.
    pub fn kill_job(&mut self, task: &str) {
        let Some(t) = self.task_or_fail(task, "ttKillJob") else {
            return;
        };
        if self.procs[t].nbr_invocations == 0 {
            fail!(self, "ttKillJob: No job to kill for task '{task}'!");
            return;
        }
        if Some(t) == self.running {
            fail!(self, "ttKillJob: Can not kill myself while running!");
            return;
        }
        let compat = self.compat_tt2;
        self.procs[t].exec_time = 0.0;
        self.procs[t].segment = 0;
        if !compat {
            // FIX: TrueTime 2.0 does not reset nextSegment here, so the next
            // job resumes at the killed job's next segment.
            self.procs[t].next_segment = 1;
        }
        self.remove(Node::Proc(t));
        if !compat {
            // FIX: TrueTime 2.0 leaves the state unchanged (e.g. READY).
            self.procs[t].state = TaskState::Sleeping;
        }
        self.hook_finish(t);
        self.procs[t].nbr_invocations -= 1;
        if self.procs[t].nbr_invocations > 0 {
            let inv = self.procs[t].pending.pop_front().unwrap();
            let aff = self.procs[t].affinity;
            self.move_to_list(Node::Proc(t), ListId::ReadyQ(aff));
            if !compat {
                self.procs[t].state = TaskState::Ready;
                // FIX: TrueTime 2.0 leaves `arrival` at the killed job's
                // arrival, so the new job inherits the old absolute deadline.
                self.procs[t].user_mut().unwrap().arrival = inv.timestamp;
            }
            self.procs[t].user_mut().unwrap().release = inv.timestamp;
            self.hook_release(t);
        }
        if !compat {
            for cpu in 0..self.nbr_of_cpus {
                if self.running_user[cpu] == Some(t) {
                    self.running_user[cpu] = None;
                }
            }
        }
    }

    /// `ttSleepUntil`.
    pub fn sleep_until(&mut self, time: f64) {
        let Some(r) = self.running else {
            fail!(self, "ttSleep(Until): No running task!");
            return;
        };
        if self.procs[r].is_handler() {
            fail!(
                self,
                "ttSleep(Until): Cannot be called from interrupt handler!"
            );
            return;
        }
        if time <= self.time {
            return;
        }
        self.procs[r].user_mut().unwrap().release = time;
        self.move_to_list(Node::Proc(r), ListId::TimeQ);
        self.procs[r].state = TaskState::Sleeping;
        self.hook_suspend(r);
    }

    /// `ttSleep`.
    pub fn sleep(&mut self, duration: f64) {
        self.sleep_until(self.time + duration);
    }

    /// `ttSetNextSegment`.
    pub fn set_next_segment(&mut self, seg: i32) {
        if seg <= 0 {
            fail!(self, "ttSetNextSegment: next segment must be > 0!");
            return;
        }
        if let Some(r) = self.running {
            self.procs[r].next_segment = seg;
        }
    }

    /// `ttTryPost`: returns false if the mailbox is full.
    pub fn try_post(&mut self, mailbox: &str, msg: Message) -> bool {
        let Some(m) = self.find_mailbox(mailbox) else {
            fail!(self, "ttTryPost: Non-existent mailbox '{mailbox}'!");
            return false;
        };
        let mb = &mut self.mailboxes[m];
        if mb.buffer.len() == mb.max_size {
            return false;
        }
        mb.buffer.push_back(msg);
        // release first waiting reader, if any
        if let Some(&first) = self.mailboxes[m].reader_q.first() {
            let t = self.proc_of(first);
            self.procs[t].mb_data = self.mailboxes[m].buffer.pop_front();
            let aff = self.procs[t].affinity;
            self.move_to_list(first, ListId::ReadyQ(aff));
            if !self.compat_tt2 {
                // FIX: TrueTime 2.0 leaves the woken reader in state WAITING
                // while it sits in the ready queue (ttPost sets READY).
                self.procs[t].state = TaskState::Ready;
            }
        }
        true
    }

    /// `ttTryFetch`: returns None if the mailbox is empty.
    pub fn try_fetch(&mut self, mailbox: &str) -> Option<Message> {
        let Some(m) = self.find_mailbox(mailbox) else {
            fail!(self, "ttTryFetch: Non-existent mailbox '{mailbox}'");
            return None;
        };
        let msg = self.mailboxes[m].buffer.pop_front()?;
        // release first waiting writer, if any
        self.release_writer(m, false);
        Some(msg)
    }

    /// Move the message of the first blocked writer into the buffer and
    /// make the writer ready (the tail of ttFetch and ttTryFetch).
    fn release_writer(&mut self, m: usize, set_ready: bool) {
        if let Some(&first) = self.mailboxes[m].writer_q.first() {
            let w = self.proc_of(first);
            if let Some(msg) = self.procs[w].mb_data.take() {
                self.mailboxes[m].buffer.push_back(msg);
            }
            let aff = self.procs[w].affinity;
            self.move_to_list(first, ListId::ReadyQ(aff));
            // FIX: ttTryFetch in TrueTime 2.0 leaves the woken writer in
            // state WAITING while it sits in the ready queue (ttFetch sets READY).
            if set_ready || !self.compat_tt2 {
                self.procs[w].state = TaskState::Ready;
            }
        }
    }

    /// `ttFetch`: fetch a message, blocking while the mailbox is empty.
    /// Get the message with [`Kernel::retrieve`] in a later segment.
    pub fn fetch(&mut self, mailbox: &str) {
        let Some(m) = self.find_mailbox(mailbox) else {
            fail!(self, "ttFetch: Non-existent mailbox '{mailbox}'");
            return;
        };
        let Some(t) = self.running_user_task("ttFetch") else {
            return;
        };
        if self.procs[t].mb_data.is_some() {
            fail!(
                self,
                "ttFetch: Previously fetched message was not retrieved!"
            );
            return;
        }
        if self.mailboxes[m].buffer.is_empty() {
            // block the fetching task
            self.move_to_list(Node::Proc(t), ListId::ReaderQ(m));
            self.procs[t].state = TaskState::Waiting;
            self.hook_suspend(t);
        } else {
            self.procs[t].mb_data = self.mailboxes[m].buffer.pop_front();
        }
        // release first waiting writer, if any
        self.release_writer(m, true);
    }

    /// `ttPost`: post a message, blocking while the mailbox is full.
    pub fn post(&mut self, mailbox: &str, msg: Message) {
        let Some(m) = self.find_mailbox(mailbox) else {
            fail!(self, "ttPost: Non-existent mailbox '{mailbox}'!");
            return;
        };
        let Some(t) = self.running_user_task("ttPost") else {
            return;
        };
        if self.mailboxes[m].buffer.len() == self.mailboxes[m].max_size {
            // block the posting task, keeping the message in the task
            self.move_to_list(Node::Proc(t), ListId::WriterQ(m));
            self.procs[t].state = TaskState::Waiting;
            self.hook_suspend(t);
            self.procs[t].mb_data = Some(msg);
        } else {
            self.mailboxes[m].buffer.push_back(msg);
            // release first waiting reader, if any
            if let Some(&first) = self.mailboxes[m].reader_q.first() {
                let r = self.proc_of(first);
                self.procs[r].mb_data = self.mailboxes[m].buffer.pop_front();
                let aff = self.procs[r].affinity;
                self.move_to_list(first, ListId::ReadyQ(aff));
                self.procs[r].state = TaskState::Ready;
            }
        }
    }

    /// `ttRetrieve`: the message obtained by the last [`Kernel::fetch`].
    pub fn retrieve(&mut self, mailbox: &str) -> Option<Message> {
        if self.find_mailbox(mailbox).is_none() {
            fail!(self, "ttRetrieve: Non-existent mailbox '{mailbox}'");
            return None;
        }
        let t = self.running_user_task("ttRetrieve")?;
        self.procs[t].mb_data.take()
    }

    // ------------------------------------------------------------------
    // Monitors, events and semaphores
    // ------------------------------------------------------------------

    /// `ttCreateMonitor`.
    pub fn create_monitor(&mut self, name: &str) {
        if name.is_empty() {
            fail!(self, "ttCreateMonitor: Name should be a non-empty string!");
            return;
        }
        if self.find_monitor(name).is_some() {
            fail!(self, "ttCreateMonitor: Name of monitor not unique!");
            return;
        }
        self.monitors.push(Monitor {
            name: name.to_string(),
            held_by: None,
            waiting_q: Vec::new(),
        });
    }

    /// `ttEnterMonitor`: blocks while another task holds the monitor. The
    /// holder inherits the priority of the blocked task if it is higher.
    pub fn enter_monitor(&mut self, name: &str) {
        let Some(m) = self.find_monitor(name) else {
            fail!(self, "ttEnterMonitor: Non-existent monitor '{name}'!");
            return;
        };
        let Some(t) = self.running_user_task("ttEnterMonitor") else {
            return;
        };
        let Some(h) = self.monitors[m].held_by else {
            self.monitors[m].held_by = Some(t);
            return;
        };
        self.move_to_list(Node::Proc(t), ListId::MonitorQ(m));
        self.procs[t].state = TaskState::Waiting;
        self.hook_suspend(t);
        // Priority inheritance
        let holder = self.procs[h].user().unwrap();
        let blocker_prio = if holder.prio_raised {
            holder.temp_prio
        } else {
            self.prio_fcn(holder)
        };
        let blocked_prio = self.prio_fcn(self.procs[t].user().unwrap());
        if blocker_prio > blocked_prio {
            // blocked by a lower-priority task
            let holder = self.procs[h].user_mut().unwrap();
            holder.temp_prio = blocked_prio;
            holder.prio_raised = true;
            // FIX: TrueTime 2.0 only reshuffles the ready queue of the current
            // CPU, so a holder bound to another core keeps its old place in
            // its own ready queue.
            let q = if self.compat_tt2 {
                ListId::ReadyQ(self.current_cpu)
            } else {
                ListId::ReadyQ(self.procs[h].affinity)
            };
            if self.procs[h].list == Some(q) {
                self.move_to_list(Node::Proc(h), q);
                self.procs[h].state = TaskState::Ready;
            }
        }
    }

    /// `ttExitMonitor`: the first waiting task (if any) gets the monitor.
    pub fn exit_monitor(&mut self, name: &str) {
        let Some(m) = self.find_monitor(name) else {
            fail!(self, "ttExitMonitor: Non-existent monitor '{name}'!");
            return;
        };
        let Some(t) = self.running_user_task("ttExitMonitor") else {
            return;
        };
        if self.monitors[m].held_by != Some(t) {
            fail!(
                self,
                "ttExitMonitor: Task '{}' not holding monitor '{name}'!",
                self.procs[t].name
            );
            return;
        }
        // Priority inheritance, reset
        let u = self.procs[t].user_mut().unwrap();
        u.temp_prio = 0.0;
        u.prio_raised = false;
        let q = ListId::ReadyQ(self.current_cpu);
        if self.procs[t].list == Some(q) {
            self.move_to_list(Node::Proc(t), q);
            self.procs[t].state = TaskState::Ready;
        }
        self.monitors[m].held_by = None;
        // Move first waiting task to readyQ
        if let Some(&first) = self.monitors[m].waiting_q.first() {
            let w = self.proc_of(first);
            let aff = self.procs[w].affinity;
            self.move_to_list(first, ListId::ReadyQ(aff));
            self.procs[w].state = TaskState::Ready;
            self.monitors[m].held_by = Some(w);
        }
    }

    /// `ttCreateEvent(name)` (a free event, `monitor = None`) or
    /// `ttCreateEvent(name, monitor)` (an event bound to a monitor).
    pub fn create_event(&mut self, name: &str, monitor: Option<&str>) {
        let mon = match monitor {
            Some(mname) => match self.find_monitor(mname) {
                Some(m) => Some(m),
                None => {
                    fail!(self, "ttCreateEvent: Non-existent monitor '{mname}'!");
                    return;
                }
            },
            None => None,
        };
        if name.is_empty() {
            fail!(self, "ttCreateEvent: Name should be a non-empty string!");
            return;
        }
        if self.find_event(name).is_some() {
            fail!(self, "ttCreateEvent: Name of event not unique!");
            return;
        }
        self.events.push(Event {
            name: name.to_string(),
            monitor: mon,
            waiting_q: Vec::new(),
        });
    }

    /// `ttWait`: wait for an event. Waiting on a monitor event releases the
    /// monitor; the task holds it again when it is notified and resumes.
    pub fn wait(&mut self, event: &str) {
        let Some(e) = self.find_event(event) else {
            fail!(self, "ttWait: Non-existent event '{event}'!");
            return;
        };
        let Some(t) = self.running_user_task("ttWait") else {
            return;
        };
        self.move_to_list(Node::Proc(t), ListId::EventQ(e));
        self.procs[t].state = TaskState::Waiting;
        self.hook_suspend(t);
        if let Some(m) = self.events[e].monitor {
            let mname = self.monitors[m].name.clone();
            self.exit_monitor(&mname);
        }
    }

    /// Where a notified task goes: the ready queue (free event) or the
    /// waiting queue of the event's monitor.
    fn notify_task(&mut self, e: usize, n: Node) {
        let t = self.proc_of(n);
        let (q, state) = match self.events[e].monitor {
            None => (ListId::ReadyQ(self.procs[t].affinity), TaskState::Ready),
            Some(m) => (ListId::MonitorQ(m), TaskState::Waiting),
        };
        self.procs[t].state = state;
        self.move_to_list(n, q);
    }

    /// `ttNotify`: wake the highest-priority task waiting for the event.
    pub fn notify(&mut self, event: &str) {
        let Some(e) = self.find_event(event) else {
            fail!(self, "ttNotify: Non-existent event '{event}'!");
            return;
        };
        if let Some(&first) = self.events[e].waiting_q.first() {
            self.notify_task(e, first);
        }
    }

    /// `ttNotifyAll`: wake all tasks waiting for the event.
    pub fn notify_all(&mut self, event: &str) {
        let Some(e) = self.find_event(event) else {
            fail!(self, "ttNotifyAll: Non-existent event '{event}'!");
            return;
        };
        for n in self.events[e].waiting_q.clone() {
            self.notify_task(e, n);
        }
    }

    /// `ttCreateSemaphore(name, initval[, maxval])`. Use `i32::MAX` for no
    /// upper bound; `max_value = 1` makes a binary semaphore.
    pub fn create_semaphore(&mut self, name: &str, init_value: i32, max_value: i32) {
        if name.is_empty() {
            fail!(
                self,
                "ttCreateSemaphore: Name should be a non-empty string!"
            );
            return;
        }
        if self.find_semaphore(name).is_some() {
            fail!(self, "ttCreateSemaphore: Name of semaphore not unique!");
            return;
        }
        self.semaphores.push(Semaphore {
            name: name.to_string(),
            value: init_value,
            max_value,
            waiting_q: Vec::new(),
        });
    }

    /// `ttTake`: blocks (FIFO) while the semaphore value is not positive.
    pub fn take(&mut self, semaphore: &str) {
        let Some(s) = self.find_semaphore(semaphore) else {
            fail!(self, "ttTake: Non-existent semaphore '{semaphore}'!");
            return;
        };
        let Some(t) = self.running_user_task("ttTake") else {
            return;
        };
        self.semaphores[s].value -= 1;
        if self.semaphores[s].value < 0 {
            self.move_to_list(Node::Proc(t), ListId::SemaphoreQ(s));
            self.procs[t].state = TaskState::Waiting;
            self.hook_suspend(t);
        }
    }

    /// `ttGive`: no effect if the semaphore is already at its maximum value.
    pub fn give(&mut self, semaphore: &str) {
        let Some(s) = self.find_semaphore(semaphore) else {
            fail!(self, "ttGive: Non-existent semaphore '{semaphore}'!");
            return;
        };
        let sem = &mut self.semaphores[s];
        if sem.value >= sem.max_value {
            return;
        }
        sem.value += 1;
        if sem.value <= 0 {
            // Move first waiting task to readyQ
            if let Some(&first) = self.semaphores[s].waiting_q.first() {
                let t = self.proc_of(first);
                let aff = self.procs[t].affinity;
                self.move_to_list(first, ListId::ReadyQ(aff));
                self.procs[t].state = TaskState::Ready;
            }
        }
    }

    /// `ttGetInvoker`: what invoked the running handler (None for tasks).
    pub fn get_invoker(&self) -> Option<&str> {
        self.running
            .and_then(|r| self.procs[r].handler())
            .map(|h| h.invoker.as_str())
    }

    /// Timestamp of the invocation of the running handler.
    pub fn get_invoker_timestamp(&self) -> Option<f64> {
        self.running
            .and_then(|r| self.procs[r].handler())
            .map(|h| h.timestamp)
    }

    /// Name of the running task or handler (`ttCurrentTask`-like).
    pub fn current_task(&self) -> Option<&str> {
        self.running.map(|r| self.procs[r].name.as_str())
    }

    /// `ttGetAbsDeadline()` for the running task.
    pub fn get_abs_deadline(&self) -> f64 {
        self.running
            .and_then(|r| self.procs[r].user())
            .map(|u| u.abs_deadline)
            .unwrap_or(0.0)
    }

    /// `ttGetAbsDeadline(task)`.
    pub fn get_abs_deadline_of(&self, task: &str) -> f64 {
        match self.find_task(task) {
            Some(t) if self.procs[t].nbr_invocations > 0 => {
                self.procs[t].user().unwrap().abs_deadline
            }
            _ => 0.0,
        }
    }

    fn user_of(&mut self, task: Option<&str>, what: &str) -> Option<usize> {
        match task {
            Some(n) => self.task_or_fail(n, what),
            None => self.running_user_task(what),
        }
    }

    /// `ttGetRelease`.
    pub fn get_release(&mut self, task: Option<&str>) -> f64 {
        self.user_of(task, "ttGetRelease")
            .map(|t| self.procs[t].user().unwrap().release)
            .unwrap_or(0.0)
    }
    /// `ttGetArrival`.
    pub fn get_arrival(&mut self, task: Option<&str>) -> f64 {
        self.user_of(task, "ttGetArrival")
            .map(|t| self.procs[t].user().unwrap().arrival)
            .unwrap_or(0.0)
    }
    /// `ttGetDeadline`.
    pub fn get_deadline(&mut self, task: Option<&str>) -> f64 {
        self.user_of(task, "ttGetDeadline")
            .map(|t| self.procs[t].user().unwrap().deadline)
            .unwrap_or(0.0)
    }
    /// `ttGetPriority`.
    pub fn get_priority(&mut self, task: Option<&str>) -> f64 {
        self.user_of(task, "ttGetPriority")
            .map(|t| self.procs[t].user().unwrap().priority)
            .unwrap_or(0.0)
    }
    /// `ttGetBudget`.
    pub fn get_budget(&mut self, task: Option<&str>) -> f64 {
        self.user_of(task, "ttGetBudget")
            .map(|t| self.procs[t].user().unwrap().budget)
            .unwrap_or(0.0)
    }
    /// `ttGetCPUTime`.
    pub fn get_cpu_time(&mut self, task: Option<&str>) -> f64 {
        self.user_of(task, "ttGetCPUTime")
            .map(|t| self.procs[t].cpu_time)
            .unwrap_or(0.0)
    }
    /// `ttGetPeriod`.
    pub fn get_period(&mut self, task: Option<&str>) -> f64 {
        let Some(t) = self.user_of(task, "ttGetPeriod") else {
            return 0.0;
        };
        match self.procs[t].user().unwrap().activation_timer {
            Some(tm) => self.timers[tm].period,
            None => {
                fail!(self, "ttGetPeriod: Task is not periodic!");
                0.0
            }
        }
    }

    fn requeue_if_ready(&mut self, t: usize) {
        let aff = self.procs[t].affinity;
        if self.procs[t].list == Some(ListId::ReadyQ(aff)) {
            self.move_to_list(Node::Proc(t), ListId::ReadyQ(aff));
        }
    }

    /// `ttSetPriority`.
    pub fn set_priority(&mut self, prio: f64, task: Option<&str>) {
        let Some(t) = self.user_of(task, "ttSetPriority") else {
            return;
        };
        if prio < TIME_RESOLUTION {
            fail!(self, "ttSetPriority: Priority must be positive!");
            return;
        }
        self.procs[t].user_mut().unwrap().priority = prio;
        self.requeue_if_ready(t);
    }

    /// `ttSetDeadline`.
    pub fn set_deadline(&mut self, dl: f64, task: Option<&str>) {
        let Some(t) = self.user_of(task, "ttSetDeadline") else {
            return;
        };
        let u = self.procs[t].user_mut().unwrap();
        u.deadline = dl;
        u.abs_deadline = u.release + dl;
        self.requeue_if_ready(t);
    }

    /// `ttSetAbsDeadline`.
    pub fn set_abs_deadline(&mut self, time: f64, task: Option<&str>) {
        let Some(t) = self.user_of(task, "ttSetAbsDeadline") else {
            return;
        };
        if self.procs[t].nbr_invocations == 0 {
            fail!(self, "ttSetAbsDeadline: No active job!");
            return;
        }
        let u = self.procs[t].user_mut().unwrap();
        u.abs_deadline = time;
        if let Some(tm) = u.dl_timer {
            if self.timers[tm].list == Some(ListId::TimeQ) {
                self.remove(Node::Timer(tm));
                self.timers[tm].time = time;
                self.move_to_list(Node::Timer(tm), ListId::TimeQ);
            }
        }
        self.requeue_if_ready(t);
    }

    /// `ttSetPeriod`.
    pub fn set_period(&mut self, period: f64, task: Option<&str>) {
        let Some(t) = self.user_of(task, "ttSetPeriod") else {
            return;
        };
        match self.procs[t].user().unwrap().activation_timer {
            Some(tm) => self.timers[tm].period = period,
            None => fail!(self, "ttSetPeriod: Task is not periodic!"),
        }
    }

    /// `ttSetWCET`.
    pub fn set_wcet(&mut self, wcet: f64, task: Option<&str>) {
        if let Some(t) = self.user_of(task, "ttSetWCET") {
            self.procs[t].user_mut().unwrap().wcet = wcet;
        }
    }

    /// `ttSetBudget`.
    pub fn set_budget(&mut self, budget: f64, task: Option<&str>) {
        let Some(t) = self.user_of(task, "ttSetBudget") else {
            return;
        };
        if budget < -TIME_RESOLUTION || self.procs[t].nbr_invocations == 0 {
            fail!(self, "ttSetBudget: Negative budget or no active job!");
            return;
        }
        self.procs[t].user_mut().unwrap().budget = budget;
    }

    // ------------------------------------------------------------------
    // CBS and TBS servers
    // ------------------------------------------------------------------

    /// `ttCreateCBS(name, Qs, Ts, type)`: a constant bandwidth server with
    /// budget `qs` per period `ts`. A soft server postpones its deadline when
    /// the budget is exhausted; a hard server (`hard = true`) suspends its
    /// tasks until the deadline. Use with EDF scheduling.
    pub fn create_cbs(&mut self, name: &str, qs: f64, ts: f64, hard: bool) {
        if name.is_empty() {
            fail!(self, "ttCreateCBS: Name should be a non-empty string!");
            return;
        }
        if self.find_cbs(name).is_some() {
            fail!(self, "ttCreateCBS: Name of CBS not unique!");
            return;
        }
        let c = self.cbss.len();
        // Budget handler and timer
        let h = self.add_server_handler(
            "cbsoverrunhandler",
            Box::new(move |k: &mut Kernel, _| k.cbs_budget_code(c)),
        );
        let cbs_timer = self.add_timer("cbsoverruntimer".into(), 0.0, h, -1.0, true);
        // Overload reset handler and timer (hard CBS only)
        let overload_timer = hard.then(|| {
            let h = self.add_server_handler(
                "cbsreactivationhandler",
                Box::new(move |k: &mut Kernel, _| k.cbs_overload_reset_code(c)),
            );
            self.add_timer("cbsreactivationtimer".into(), 0.0, h, -1.0, true)
        });
        self.cbss.push(Cbs {
            name: name.to_string(),
            hard,
            qs,
            ts,
            ds: 0.0,
            cs: qs,
            nbr_jobs: 0,
            overloaded: false,
            cbs_timer,
            overload_timer,
            overload_end_time: 0.0,
            nbr_periods: 0,
            nbr_overruns: 0,
            affinity: None,
        });
    }

    /// `ttAttachCBS`: serve `task` by the CBS `cbs`.
    pub fn attach_cbs(&mut self, task: &str, cbs: &str) {
        let Some(t) = self.task_or_fail(task, "ttAttachCBS") else {
            return;
        };
        let Some(c) = self.cbs_or_fail(cbs, "ttAttachCBS") else {
            return;
        };
        let aff = self.procs[t].affinity;
        self.procs[t].user_mut().unwrap().cbs = Some(c);
        match self.cbss[c].affinity {
            Some(a) if a != aff => {
                fail!(
                    self,
                    "ttAttachCBS: CBS '{cbs}' already has affinity to core {a}"
                );
                return;
            }
            _ => {
                self.cbss[c].affinity = Some(aff);
                let mut timers = vec![self.cbss[c].cbs_timer];
                timers.extend(self.cbss[c].overload_timer);
                for tm in timers {
                    let h = self.timers[tm].target;
                    self.procs[h].affinity = aff;
                }
            }
        }
        let hooks = &mut self.procs[t].user_mut().unwrap().hooks;
        hooks.arrival = HookImpl::Cbs;
        hooks.start = HookImpl::Cbs;
        hooks.suspend = HookImpl::Cbs;
        hooks.resume = HookImpl::Cbs;
        hooks.finish = HookImpl::Cbs;
        hooks.runkernel = HookImpl::Cbs;
    }

    /// `ttSetCBSParameters`.
    pub fn set_cbs_parameters(&mut self, cbs: &str, qs: f64, ts: f64) {
        if let Some(c) = self.cbs_or_fail(cbs, "ttSetCBSParameters") {
            self.cbss[c].qs = qs;
            self.cbss[c].ts = ts;
        }
    }

    /// `ttGetCBSBudget`: the budget Qs of the server.
    pub fn get_cbs_budget(&mut self, cbs: &str) -> f64 {
        self.cbs_or_fail(cbs, "ttGetCBSBudget")
            .map(|c| self.cbss[c].qs)
            .unwrap_or(0.0)
    }

    /// `ttGetCBSPeriod`: the period Ts of the server.
    pub fn get_cbs_period(&mut self, cbs: &str) -> f64 {
        self.cbs_or_fail(cbs, "ttGetCBSPeriod")
            .map(|c| self.cbss[c].ts)
            .unwrap_or(0.0)
    }

    /// `ttGetCBSPeriods`: number of server periods begun.
    pub fn get_cbs_periods(&mut self, cbs: &str) -> i32 {
        self.cbs_or_fail(cbs, "ttGetCBSPeriods")
            .map(|c| self.cbss[c].nbr_periods)
            .unwrap_or(0)
    }

    /// `ttGetCBSOverruns`: number of times the budget was exhausted.
    pub fn get_cbs_overruns(&mut self, cbs: &str) -> i32 {
        self.cbs_or_fail(cbs, "ttGetCBSOverruns")
            .map(|c| self.cbss[c].nbr_overruns)
            .unwrap_or(0)
    }

    /// `ttCreateTBS(name, Us)`: a total bandwidth server of utilization `us`.
    pub fn create_tbs(&mut self, name: &str, us: f64) {
        if name.is_empty() {
            fail!(self, "ttCreateTBS: Name should be a non-empty string!");
            return;
        }
        if self.find_tbs(name).is_some() {
            fail!(self, "ttCreateTBS: Name of TBS not unique!");
            return;
        }
        let b = self.tbss.len();
        let h = self.add_server_handler(
            "tbsoverrunhandler",
            Box::new(move |k: &mut Kernel, _| k.tbs_code(b)),
        );
        let tbs_timer = self.add_timer("tbsoverruntimer".into(), 0.0, h, -1.0, true);
        self.tbss.push(Tbs {
            name: name.to_string(),
            us,
            last_deadline: 0.0,
            affinity: None,
            tbs_timer,
        });
    }

    /// `ttAttachTBS`: serve `task` by the TBS `tbs`. Each job gets the
    /// deadline max(previous deadline, arrival) + WCET / Us, so the task
    /// needs a WCET (`set_wcet`).
    pub fn attach_tbs(&mut self, task: &str, tbs: &str) {
        let Some(t) = self.task_or_fail(task, "ttAttachTBS") else {
            return;
        };
        let Some(b) = self.find_tbs(tbs) else {
            fail!(self, "ttAttachTBS: Non-existent TBS '{tbs}'");
            return;
        };
        let u = self.procs[t].user().unwrap();
        if u.wcet == u.deadline {
            // WCET not defined: it defaults to the deadline
            fail!(
                self,
                "ttAttachTBS: Worst-case execution time for task {task} not specified"
            );
            return;
        }
        let aff = self.procs[t].affinity;
        self.procs[t].user_mut().unwrap().tbs = Some(b);
        match self.tbss[b].affinity {
            Some(a) if a != aff => {
                fail!(
                    self,
                    "ttAttachTBS: TBS '{tbs}' already has affinity to core {a}"
                );
                return;
            }
            _ => {
                self.tbss[b].affinity = Some(aff);
                if !self.compat_tt2 {
                    // FIX: TrueTime 2.0 never sets the affinity of the TBS
                    // handler, so it always runs on the first core and
                    // preempts the task running there.
                    let h = self.timers[self.tbss[b].tbs_timer].target;
                    self.procs[h].affinity = aff;
                }
            }
        }
        self.procs[t].user_mut().unwrap().hooks.arrival = HookImpl::Tbs;
    }

    // ------------------------------------------------------------------
    // User hooks
    // ------------------------------------------------------------------

    /// `ttAttachHook`: replace a hook of `task` by `hook`, which is called
    /// with the kernel and the task name. The kernel's own hook is not run
    /// unless `hook` calls [`Kernel::default_hook`]. (As in TrueTime, the
    /// run-kernel hook cannot be replaced.)
    pub fn attach_hook(&mut self, task: &str, kind: Hook, hook: HookFn) {
        let Some(t) = self.task_or_fail(task, "ttAttachHook") else {
            return;
        };
        let i = self.user_hooks.len();
        self.user_hooks.push(Some(hook));
        let hooks = &mut self.procs[t].user_mut().unwrap().hooks;
        let slot = match kind {
            Hook::Arrival => &mut hooks.arrival,
            Hook::Release => &mut hooks.release,
            Hook::Start => &mut hooks.start,
            Hook::Suspend => &mut hooks.suspend,
            Hook::Resume => &mut hooks.resume,
            Hook::Finish => &mut hooks.finish,
        };
        *slot = HookImpl::User(i);
    }

    /// Run the kernel's default hook for `task` (`rtsys->default_*` in
    /// TrueTime), e.g. from a user hook that extends it.
    pub fn default_hook(&mut self, kind: Hook, task: &str) {
        let Some(t) = self.task_or_fail(task, "default_hook") else {
            return;
        };
        match kind {
            Hook::Arrival => self.default_arrival(t),
            Hook::Release => self.default_release(t),
            Hook::Start => self.default_start(t),
            Hook::Suspend => self.default_suspend(t),
            Hook::Resume => self.default_resume(t),
            Hook::Finish => self.default_finish(t),
        }
    }

    // ------------------------------------------------------------------
    // External triggers
    // ------------------------------------------------------------------

    /// Number of external trigger inputs and which edges they react to
    /// (block mask parameters of the TrueTime kernel block).
    pub fn set_triggers(&mut self, n: usize, kind: TriggerType) {
        self.triggers = (1..=n)
            .map(|i| Trigger {
                handler: None,
                min_interval: 0.0,
                prev_hit: None,
                name: format!("trigger:{i}"),
                state: TriggerState::Zero,
                old_input: 0.0,
            })
            .collect();
        self.trigger_type = kind;
    }

    pub fn n_triggers(&self) -> usize {
        self.triggers.len()
    }

    /// `ttAttachTriggerHandler(number, handler, minimumInterval)`: invoke
    /// `handler` on edges of trigger input `number` (1-based), at most once
    /// per `min_interval` seconds.
    pub fn attach_trigger_handler(&mut self, number: usize, handler: &str, min_interval: f64) {
        if number < 1 || number > self.triggers.len() {
            fail!(
                self,
                "ttAttachTriggerHandler: trigger number out of bounds!"
            );
            return;
        }
        if self.triggers[number - 1].handler.is_some() {
            fail!(
                self,
                "ttAttachTriggerHandler: A handler is already attached to trigger {number}!"
            );
            return;
        }
        let Some(h) = self.find_handler(handler) else {
            fail!(
                self,
                "ttAttachTriggerHandler: Non-existent interrupt handler '{handler}'!"
            );
            return;
        };
        let trig = &mut self.triggers[number - 1];
        trig.min_interval = min_interval;
        trig.handler = Some(h);
    }

    /// Feed the trigger inputs at time `t` (what `mdlZeroCrossings` did).
    /// Edges invoke the attached handlers. Returns true if the kernel must
    /// run at `t`, because a handler that was idle has been invoked.
    pub fn update_triggers(&mut self, t: f64, values: &[f64]) -> bool {
        self.time = self.local_time(t);
        let mut run_now = false;
        for i in 0..self.triggers.len() {
            let Some(h) = self.triggers[i].handler else {
                continue;
            };
            let input = values.get(i).copied().unwrap_or(0.0);
            let trig = &mut self.triggers[i];
            let old = trig.old_input;
            let mut event = 0;
            match trig.state {
                TriggerState::Zero => {
                    if input > 0.0 {
                        trig.state = TriggerState::Positive;
                        event = TriggerType::Rising as i32;
                    } else if input < 0.0 {
                        trig.state = TriggerState::Negative;
                        event = TriggerType::Falling as i32;
                    }
                }
                TriggerState::Negative => {
                    if (input > 0.0 && old <= 0.0) || (input == 0.0 && old < 0.0) {
                        trig.state = TriggerState::Positive;
                        event = TriggerType::Rising as i32;
                    }
                }
                TriggerState::Positive => {
                    if (input < 0.0 && old >= 0.0) || (input == 0.0 && old > 0.0) {
                        trig.state = TriggerState::Negative;
                        event = TriggerType::Falling as i32;
                    }
                }
            }
            if event & self.trigger_type as i32 != 0 {
                // FIX: TrueTime 2.0 never initializes `prevHit`, so the first
                // edge is compared with an undefined time. Compat mode uses 0
                // (zeroed memory); otherwise the first edge is always accepted.
                let prev = trig.prev_hit.unwrap_or(if self.compat_tt2 {
                    0.0
                } else {
                    f64::NEG_INFINITY
                });
                if trig.min_interval <= 0.0 || self.time - prev >= trig.min_interval {
                    let name = trig.name.clone();
                    self.invoke_task(h, &name);
                    if self.procs[h].nbr_invocations == 1 {
                        run_now = true;
                        self.next_hit = t;
                    }
                    self.triggers[i].prev_hit = Some(self.time);
                }
            }
            self.triggers[i].old_input = input;
        }
        run_now
    }

    // ------------------------------------------------------------------
    // Time-triggered dispatcher
    // ------------------------------------------------------------------

    /// Dispatcher handler, run at every slot boundary: only the task of the
    /// current slot stays in the ready queue.
    fn tt_dispatch_code(&mut self, d: usize) -> f64 {
        let aff = self.ttdisps[d].affinity.unwrap_or(0);
        let n = self.ttdisps[d].table.len();
        let x = self.time / self.ttdisps[d].slot_length;
        let slot = if self.compat_tt2 {
            // `(int)((float)(time/slotLength)) % size` in the original
            ((x as f32) as i32 as usize) % n
        } else {
            // FIX: the single-precision cast cannot represent slot numbers
            // above 2^24 (4.7 hours of 1 ms slots), so later slots are
            // dispatched from the wrong table entry.
            (x.round() as usize) % n
        };
        // Remove all tasks of the dispatcher from the ready queue
        for node in self.ready_qs[aff].clone() {
            let p = self.proc_of(node);
            if self.procs[p].user().is_some_and(|u| u.ttdisp == Some(d)) {
                self.move_to_list(node, ListId::DispatcherQ(d));
            }
        }
        let id = self.ttdisps[d].table[slot];
        if id > 0 {
            // Select the task of this slot, if it has a job
            let pick = self.ttdisps[d]
                .tmp_q
                .iter()
                .copied()
                .find(|&node| self.procs[self.proc_of(node)].user().unwrap().id == id as usize);
            if let Some(node) = pick {
                self.move_to_list(node, ListId::ReadyQ(aff));
            }
        }
        // Schedule dispatcher timer for next slot
        let tm = self.ttdisps[d].slot_timer;
        self.timers[tm].time = self.time + self.ttdisps[d].slot_length;
        self.move_to_list(Node::Timer(tm), ListId::TimeQ);
        FINISHED
    }

    /// `ttCreateTimeTriggeredDispatcher(name, slotLength, table)`: run the
    /// tasks named by their identifiers (1-based creation order) in `table`,
    /// one slot of `slot_length` each, cyclically; 0 is a free slot. The
    /// tasks in the table are attached to the dispatcher.
    pub fn create_time_triggered_dispatcher(
        &mut self,
        name: &str,
        slot_length: f64,
        table: &[i32],
    ) {
        let what = "ttCreateTimeTriggeredDispatcher";
        if name.is_empty() {
            fail!(self, "{what}: Name should be a non-empty string!");
            return;
        }
        if self.ttdisps.iter().any(|d| d.name == name) {
            fail!(
                self,
                "{what}: Name of TimeTriggeredDispatcher Object not unique!"
            );
            return;
        }
        if table.is_empty() {
            fail!(self, "{what}: The scheduling table is empty!");
            return;
        }
        // Check for invalid task identifiers
        for &id in table {
            if id > 0 && id as usize > self.tasks.len() {
                fail!(self, "Task identifier {id} not found!");
                return;
            } else if id < 0 {
                fail!(
                    self,
                    "Task identifiers must be greater than 0. No negative integers allowed."
                );
                return;
            }
        }
        let d = self.ttdisps.len();
        let h = self.add_server_handler(
            "ttdispatcher",
            Box::new(move |k: &mut Kernel, _| k.tt_dispatch_code(d)),
        );
        let slot_timer = self.add_timer("ttdispatcher".into(), 0.0, h, slot_length, true);
        self.ttdisps.push(TtDispatcher {
            name: name.to_string(),
            slot_length,
            affinity: None,
            table: table.to_vec(),
            tmp_q: Vec::new(),
            slot_timer,
        });
        self.move_to_list(Node::Timer(slot_timer), ListId::TimeQ);
        // Attach the tasks in the table to the dispatcher
        for t in self.tasks.clone() {
            let id = self.procs[t].user().unwrap().id as i32;
            if table.contains(&id) {
                let tname = self.procs[t].name.clone();
                self.attach_time_triggered_dispatcher(&tname, name);
            }
        }
        // Make sure that other dispatchers on the same core do not overlap
        let aff = self.ttdisps[d].affinity;
        for (i, other) in self.ttdisps.iter().enumerate() {
            if i == d || other.affinity != aff {
                continue;
            }
            let msg = if other.table.len() != table.len() {
                "All TTDispatchers must have same scheduling table lengths!"
            } else if (other.slot_length - slot_length).abs() > 1e-10_f32 as f64 {
                "All TTDispatchers must have same slot lengths."
            } else if other.table.iter().zip(table).any(|(&a, &b)| a > 0 && b > 0) {
                "Two tasks can not execute on a single processor at the same time."
            } else {
                continue;
            };
            fail!(self, "{msg}");
            return;
        }
    }

    /// `ttAttachTimeTriggeredDispatcher` (done by
    /// [`Kernel::create_time_triggered_dispatcher`] for the tasks in its table).
    pub fn attach_time_triggered_dispatcher(&mut self, task: &str, dispatcher: &str) {
        let what = "ttAttachTimeTriggeredDispatcher";
        let Some(t) = self.task_or_fail(task, what) else {
            return;
        };
        if self.procs[t].user().unwrap().hooks.arrival != HookImpl::Default {
            fail!(
                self,
                "{what}: Unable to attach task {task} to {dispatcher} time-triggered dispatcher. It is already attached to some scheduler/dispatcher!"
            );
            return;
        }
        let Some(d) = self.ttdisps.iter().position(|x| x.name == dispatcher) else {
            fail!(
                self,
                "{what}: Non-existent time-triggered dispatcher '{dispatcher}'"
            );
            return;
        };
        let aff = self.procs[t].affinity;
        match self.ttdisps[d].affinity {
            Some(a) if a != aff => {
                fail!(
                    self,
                    "{what}: Time-triggered dispatcher class '{dispatcher}' already has affinity to core {a}"
                );
                return;
            }
            _ => {
                self.ttdisps[d].affinity = Some(aff);
                let h = self.timers[self.ttdisps[d].slot_timer].target;
                self.procs[h].affinity = aff;
            }
        }
        self.procs[t].user_mut().unwrap().ttdisp = Some(d);
    }
}
