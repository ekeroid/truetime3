//! Task execution logs (`ttCreateLog`).

/// The four built-in task logs of TrueTime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogType {
    /// Finish time minus arrival time.
    ResponseTime = 0,
    /// Release time minus arrival time.
    ReleaseLatency = 1,
    /// Start time minus arrival time.
    StartLatency = 2,
    /// Execution time of each job (including one context switch).
    ExecTime = 3,
}

impl LogType {
    /// From TrueTime's 1-based log type number.
    pub fn from_number(n: i32) -> Option<Self> {
        match n {
            1 => Some(Self::ResponseTime),
            2 => Some(Self::ReleaseLatency),
            3 => Some(Self::StartLatency),
            4 => Some(Self::ExecTime),
            _ => None,
        }
    }
}

/// A bounded log, same bookkeeping as TrueTime's `Log` class.
#[derive(Clone, Debug)]
pub struct Log {
    vals: Vec<f64>,
    entries: usize,
    temp_index: usize,
    temp: f64,
}

impl Log {
    pub fn new(size: usize) -> Self {
        Log {
            vals: vec![0.0; size],
            entries: 0,
            temp_index: 0,
            temp: 0.0,
        }
    }
    pub(crate) fn start(&mut self, now: f64) {
        if self.temp_index < self.vals.len() {
            self.vals[self.temp_index] = now;
            self.temp_index += 1;
        }
    }
    pub(crate) fn stop(&mut self, now: f64) {
        if self.entries < self.vals.len() {
            self.vals[self.entries] = now - self.vals[self.entries];
            self.entries += 1;
        }
    }
    pub(crate) fn write(&mut self, value: f64) {
        if self.entries < self.vals.len() {
            self.vals[self.entries] = value;
            self.entries += 1;
        }
    }
    /// TrueTime 2.0 compatibility: the start hook's execution-time
    /// bookkeeping, which the original applies to the start-latency log.
    pub(crate) fn compat_exec_start(&mut self, now: f64) {
        if self.entries < self.vals.len() {
            self.vals[self.entries] = 0.0;
            self.temp = now;
        }
    }
    /// TrueTime 2.0 compatibility: the suspend hook's counterpart.
    pub(crate) fn compat_exec_suspend(&mut self, now: f64) {
        if self.entries < self.vals.len() {
            self.vals[self.entries] += now - self.temp;
            self.temp = now;
        }
    }
    /// The completed log entries.
    pub fn values(&self) -> &[f64] {
        &self.vals[..self.entries]
    }
}
