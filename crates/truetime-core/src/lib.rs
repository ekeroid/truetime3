//! # truetime-core
//!
//! Simulation core of TrueTime 3: co-simulation of real-time kernels,
//! (later) networks, and continuous plant dynamics, without MATLAB.
//!
//! The kernel is a faithful port of the TrueTime 2.0 real-time kernel
//! (`runKernel`) with fixed-priority, deadline-monotonic, EDF and custom
//! scheduling, multicore, interrupt handlers, timers, mailboxes, overrun
//! handlers, context-switch overhead and task logs (Phase 1), plus
//! monitors with priority inheritance, events, semaphores, blocking
//! mailboxes, CBS and TBS servers, a time-triggered dispatcher, user
//! hooks, external triggers, and clock offset and drift (Phase 2).

pub mod kernel;
pub mod log;
pub mod plant;

pub use kernel::{
    CodeFn, Hook, HookFn, Kernel, Message, Policy, TaskState, TraceEvent, TriggerType, FINISHED,
    TIME_RESOLUTION,
};
pub use log::LogType;
pub use plant::{cosimulate, EventRecord, Lti, Plant};
