// TrueTime 2.0 "oracle": runs the ORIGINAL TrueTime 2.0 C++ kernel
// (runKernel + kernel primitives, unmodified) without MATLAB/Simulink,
// driven by an idealised event-exact co-simulation loop. Produces golden
// traces that the new implementation must reproduce.
//
// Build:  TRUETIME2_DIR=... tools/oracle/build.sh   (also regenerates golden/)
// Usage:  ./oracle <scenario> <stoptime>  > trace.csv

#define S_FUNCTION_NAME oracle
#include "ttkernel_core.cpp"

#include <algorithm>
#include <cmath>
#include <new>
#include <string>

// ------------------------------------------------------------------
// Scenario code (ported from examples/servo and examples/threeservos)
// ------------------------------------------------------------------

struct TaskData {
  double u, Iold, Dold, yold, t;
  double K, Ti, Td, beta, N, h;
  int rChan, yChan, uChan;
  bool late;
};

static void pidcalc(TaskData *d, double r, double y) {
  double P = d->K * (d->beta * r - y);
  double I = d->Iold;
  double D = d->Td / (d->N * d->h + d->Td) * d->Dold +
             d->N * d->K * d->Td / (d->N * d->h + d->Td) * (d->yold - y);
  d->u = P + I + D;
  d->Iold = d->Iold + d->K * d->h / d->Ti * (r - y);
  d->Dold = D;
  d->yold = y;
}

static TaskData *newData(double h, int y, int u) {
  TaskData *d = new TaskData;
  d->K = 0.96; d->Ti = 0.12; d->Td = 0.049; d->beta = 0.5; d->N = 10.0; d->h = h;
  d->u = 0; d->t = 0; d->Iold = 0; d->Dold = 0; d->yold = 0;
  d->rChan = 1; d->yChan = y; d->uChan = u; d->late = false;
  return d;
}

double pid_code1(int seg, void *data) {
  TaskData *d = (TaskData *)data;
  switch (seg) {
  case 1: pidcalc(d, ttAnalogIn(d->rChan), ttAnalogIn(d->yChan)); return 0.002;
  default: ttAnalogOut(d->uChan, d->u); return FINISHED;
  }
}

double pid_code3(int seg, void *data) {
  TaskData *d = (TaskData *)data;
  switch (seg) {
  case 1: d->t = ttCurrentTime(); return 0.0;
  case 2: pidcalc(d, ttAnalogIn(d->rChan), ttAnalogIn(d->yChan)); return 0.002;
  case 3: ttAnalogOut(d->uChan, d->u); d->t += d->h; ttSleepUntil(d->t); return 0.0;
  default: ttSetNextSegment(2); return 0.0;
  }
}

double pid_code4(int seg, void *data) {
  TaskData *d = (TaskData *)data;
  switch (seg) {
  case 1: {
    double r = ttAnalogIn(d->rChan);
    double *y = (double *)ttTryFetch("Samples");
    pidcalc(d, r, *y);
    delete y;
    return 0.0018;
  }
  default: ttAnalogOut(d->uChan, d->u); return FINISHED;
  }
}

double sampler_code(int seg, void *data) {
  int *ch = (int *)data;
  switch (seg) {
  case 1:
    ttTryPost("Samples", new double(ttAnalogIn(*ch)));
    ttCreateJob("pid_task");
    return 0.0002;
  default: return FINISHED;
  }
}

double pid_code_skips(int seg, void *data) {
  TaskData *d = (TaskData *)data;
  switch (seg) {
  case 1:
    if (d->late) { d->late = false; return FINISHED; }
    pidcalc(d, ttAnalogIn(d->rChan), ttAnalogIn(d->yChan));
    return 0.002;
  default:
    ttAnalogOut(d->uChan, d->u);
    if (ttCurrentTime() > ttGetAbsDeadline()) d->late = true;
    return FINISHED;
  }
}

double dl_miss_code(int seg, void *data) {
  char task[MAXCHARS];
  if (sscanf(ttGetInvoker(), "DLtimer:%s", task)) ttKillJob(task);
  return FINISHED;
}

double pid_code(int seg, void *data);
static std::string scenario;
double wcet_code(int seg, void *data) {
  char task[MAXCHARS];
  if (sscanf(ttGetInvoker(), "WCETtimer:%s", task)) ttKillJob(task);
  return FINISHED;
}
static int nplants = 1;

// ------------------------------------------------------------------
// Phase 2 scenarios: monitors, events, semaphores, blocking mailboxes
// ------------------------------------------------------------------

// Enter monitor, work `crit` inside it (optionally a PID step), exit,
// then work `tail` outside it.
struct CritData { const char *mon; double crit, tail; TaskData *pid; };

double crit_code(int seg, void *data) {
  CritData *d = (CritData *)data;
  switch (seg) {
  case 1: ttEnterMonitor(d->mon); return 0.0;
  case 2:
    if (d->pid) pidcalc(d->pid, ttAnalogIn(d->pid->rChan), ttAnalogIn(d->pid->yChan));
    return d->crit;
  case 3:
    ttExitMonitor(d->mon);
    if (d->pid) ttAnalogOut(d->pid->uChan, d->pid->u);
    return d->tail > 0.0 ? d->tail : FINISHED;
  default: return FINISHED;
  }
}

double busy_code(int seg, void *data) { return seg == 1 ? *(double *)data : FINISHED; }

// Shared state of mon_event, protected by monitor "buf"
struct BufData { int count, logged; double sample, y; TaskData *pid; };
static BufData buf = {0, 0, 0.0, 0.0, NULL};

double ev_sampler_code(int seg, void *) {
  switch (seg) {
  case 1: ttEnterMonitor("buf"); return 0.0;
  case 2: buf.sample = ttAnalogIn(2); buf.count++; ttNotifyAll("nonempty"); return 0.0005;
  default: ttExitMonitor("buf"); return FINISHED;
  }
}

double ev_ctrl_code(int seg, void *) {
  switch (seg) {
  case 1: ttEnterMonitor("buf"); return 0.0;
  case 2:
    if (buf.count == 0) { ttWait((char *)"nonempty"); ttSetNextSegment(2); return 0.0; }
    buf.y = buf.sample; buf.count = 0;
    return 0.0002;
  case 3: ttExitMonitor("buf"); pidcalc(buf.pid, ttAnalogIn(1), buf.y); return 0.0015;
  default: ttAnalogOut(1, buf.pid->u); ttSetNextSegment(1); return 0.0;
  }
}

double ev_logger_code(int seg, void *) {
  switch (seg) {
  case 1: ttEnterMonitor("buf"); return 0.0;
  case 2: ttWait((char *)"nonempty"); return 0.0;  // always waits for the next sample
  case 3: buf.logged++; ttExitMonitor("buf"); return 0.0003;
  default: ttSetNextSegment(1); return 0.0;
  }
}

double ev_watcher_code(int seg, void *) {
  switch (seg) {
  case 1: ttWait((char *)"tick"); return 0.0;  // free event
  case 2: return 0.001;
  default: ttSetNextSegment(1); return 0.0;
  }
}

double tick_notify_code(int seg, void *) { return seg == 1 ? (ttNotify("tick"), 0.0001) : FINISHED; }

// Semaphores
double tick_give_code(int seg, void *) { return seg == 1 ? (ttGive("samples"), 0.0001) : FINISHED; }

double sem_ctrl_code(int seg, void *data) {
  TaskData *d = (TaskData *)data;
  switch (seg) {
  case 1: ttTake("samples"); return 0.0;
  case 2: pidcalc(d, ttAnalogIn(d->rChan), ttAnalogIn(d->yChan)); return 0.002;
  default: ttAnalogOut(d->uChan, d->u); ttSetNextSegment(1); return 0.0;
  }
}

// Take "mutex", work, give it back `gives` times (beyond maxval is a no-op)
struct MutexData { double crit; int gives; };
double sem_mutex_code(int seg, void *data) {
  MutexData *d = (MutexData *)data;
  switch (seg) {
  case 1: ttTake("mutex"); return 0.0;
  case 2: return d->crit;
  default: for (int i = 0; i < d->gives; i++) ttGive("mutex"); return FINISHED;
  }
}

// Blocking mailboxes
double mb_sampler_code(int seg, void *) {
  if (seg > 1) return FINISHED;
  double *y = new double(ttAnalogIn(2));
  if (!ttTryPost("samples", y)) delete y;  // wakes a blocked reader
  return 0.0002;
}

double mb_drain_code(int seg, void *) {
  if (seg > 1) return FINISHED;
  delete (double *)ttTryFetch("cmds");  // wakes a blocked writer
  return 0.0001;
}

double mb_ctrl_code(int seg, void *data) {
  TaskData *d = (TaskData *)data;
  switch (seg) {
  case 1: ttFetch("samples"); return 0.0;
  case 2: {
    double *y = (double *)ttRetrieve("samples");
    pidcalc(d, ttAnalogIn(d->rChan), *y);
    delete y;
    return 0.0018;
  }
  default: ttAnalogOut(d->uChan, d->u); ttSetNextSegment(1); return 0.0;
  }
}

// Sleeps 4 ms, then posts a counter, blocking while "cmds" is full
double mb_reporter_code(int seg, void *data) {
  int *n = (int *)data;
  switch (seg) {
  case 1: ttSleep(0.004); return 0.0;
  case 2: ttPost("cmds", new double(++*n)); return 0.0001;
  default: ttSetNextSegment(1); return 0.0;
  }
}

double mb_logger_code(int seg, void *) {
  switch (seg) {
  case 1: ttFetch("cmds"); return 0.0;
  case 2: delete (double *)ttRetrieve("cmds"); return 0.007;
  default: ttSetNextSegment(1); return 0.0;
  }
}

// CBS/TBS: a PID controller whose every third job takes 3 ms instead of 2 ms
struct VarData { TaskData *pid; int job; };
double var_pid_code(int seg, void *data) {
  VarData *d = (VarData *)data;
  switch (seg) {
  case 1:
    pidcalc(d->pid, ttAnalogIn(d->pid->rChan), ttAnalogIn(d->pid->yChan));
    return (d->job++ % 3 == 2) ? 0.003 : 0.002;
  default: ttAnalogOut(d->pid->uChan, d->pid->u); return FINISHED;
  }
}

// User hooks (ttAttachHook): replace kernel hooks, optionally calling the default
static int nArrival = 0, nRelease = 0, nStart = 0, nSuspend = 0, nResume = 0, nFinish = 0;
void arrival_alternating(UserTask *t) {  // every other job has the highest priority
  rtsys->default_arrival(t);
  nArrival++;
  ttSetPriority((nArrival % 2) ? 0.5 : 4.0, t->name);
}
void release_counting(UserTask *t) { rtsys->default_release(t); nRelease++; }
void start_counting(UserTask *t) { rtsys->default_start(t); nStart++; }
void suspend_counting(UserTask *t) { rtsys->default_suspend(t); nSuspend++; }
void resume_counting(UserTask *t) { rtsys->default_resume(t); nResume++; }
void finish_only_counting(UserTask *) { nFinish++; }  // no default: no response-time log

// External triggers: piecewise-constant inputs with edges at t0 + i*h
struct EdgeSignal {
  std::vector<double> times, levels;
  double value(double t) const {
    double v = 0.0;
    for (size_t i = 0; i < times.size() && times[i] <= t; i++) v = levels[i];
    return v;
  }
  double next(double t) const {
    for (size_t i = 0; i < times.size(); i++) if (times[i] > t) return times[i];
    return 1e30;
  }
};
static std::vector<EdgeSignal> trigSignals;
static int nCounter = 0;
double counter_code(int seg, void *) { return seg == 1 ? (nCounter++, 0.0003) : FINISHED; }

// Clock: a handler that sets the local clock back by 1 ms (ttCurrentTime(newTime))
double clock_sync_code(int seg, void *) {
  if (seg > 1) return FINISHED;
  ttCurrentTime(ttCurrentTime() - 0.001);
  return 0.0001;
}

// DVS: a handler that toggles the CPU speed between full and half
static int nDvs = 0;
double dvs_code(int seg, void *) {
  if (seg > 1) return FINISHED;
  // ttSetKernelParameter("cpuscaling", v) (not part of the C++ kernel API)
  rtsys->cpuScaling = (++nDvs % 2) ? 0.5 : 1.0;
  return 0.0001;
}

static void createLogs(const char *task) {
  ttCreateLog(task, 1, "resp", 2000);
  ttCreateLog(task, 2, "rel", 2000);
  ttCreateLog(task, 3, "start", 2000);
}

static bool initPhase2() {
  if (scenario == "mon_pi" || scenario == "mon_pi_cs") {
    // Priority inversion: "low" holds the monitor that "ctrl" needs while
    // "medium" would preempt it; priority inheritance lets "low" finish first.
    if (scenario == "mon_pi_cs") ttInitKernel(prioFP, 0.0001); else ttInitKernel(prioFP);
    ttCreateMonitor("mutex");
    ttCreatePeriodicTask("ctrl", 0.001, 0.010, crit_code, new CritData{"mutex", 0.001, 0.0, newData(0.010, 2, 1)});
    ttSetPriority(1, "ctrl");
    ttCreatePeriodicTask("medium", 0.0015, 0.010, busy_code, new double(0.004));
    ttSetPriority(2, "medium");
    ttCreatePeriodicTask("low", 0.0, 0.025, crit_code, new CritData{"mutex", 0.003, 0.0005, NULL});
    ttSetPriority(3, "low");
    createLogs("ctrl");
    createLogs("low");
  } else if (scenario == "mon_multicore") {
    // The monitor holder runs on the other core, behind a medium-priority task
    ttSetNumberOfCPUs(2);
    ttInitKernel(prioFP);
    ttCreateMonitor("mutex");
    ttCreatePeriodicTask("high", 0.001, 0.010, crit_code, new CritData{"mutex", 0.001, 0.0, newData(0.010, 2, 1)});
    ttSetPriority(1, "high");
    ttCreatePeriodicTask("low", 0.0, 0.020, crit_code, new CritData{"mutex", 0.004, 0.0005, NULL});
    ttSetPriority(3, "low");
    ttSetCPUAffinity("low", 2);
    ttCreatePeriodicTask("mid", 0.0005, 0.010, busy_code, new double(0.003));
    ttSetPriority(2, "mid");
    ttSetCPUAffinity("mid", 2);
    createLogs("high");
  } else if (scenario == "mon_event") {
    // Producer/consumer through a monitor with a condition variable, plus a free event
    ttInitKernel(prioFP);
    ttCreateMonitor("buf");
    ttCreateEvent("nonempty", "buf");
    ttCreateEvent("tick");
    buf.pid = newData(0.006, 2, 1);
    ttCreatePeriodicTask("sampler", 0.0, 0.006, ev_sampler_code, NULL);
    ttSetPriority(2, "sampler");
    ttCreateTask("ctrl", 0.006, ev_ctrl_code, NULL);
    ttSetPriority(1, "ctrl");
    ttCreateJob("ctrl");
    ttCreateTask("logger", 0.006, ev_logger_code, NULL);
    ttSetPriority(3, "logger");
    ttCreateJob("logger");
    ttCreateTask("watcher", 0.01, ev_watcher_code, NULL);
    ttSetPriority(4, "watcher");
    ttCreateJob("watcher");
    ttCreateHandler("tick_handler", 1, tick_notify_code);
    ttCreatePeriodicTimer("tick_timer", 0.0025, 0.01, "tick_handler");
    createLogs("sampler");
  } else if (scenario == "sem") {
    // A counting semaphore given by a timer handler, and a binary semaphore as a mutex
    ttInitKernel(prioFP);
    ttCreateSemaphore("samples", 0);
    ttCreateSemaphore("mutex", 1, 1);
    ttCreateHandler("tick_handler", 1, tick_give_code);
    ttCreatePeriodicTimer("tick_timer", 0.0, 0.006, "tick_handler");
    ttCreateTask("ctrl", 0.006, sem_ctrl_code, newData(0.006, 2, 1));
    ttSetPriority(1, "ctrl");
    ttCreateJob("ctrl");
    ttCreatePeriodicTask("a", 0.0005, 0.007, sem_mutex_code, new MutexData{0.002, 1});
    ttSetPriority(2, "a");
    ttCreatePeriodicTask("b", 0.0, 0.011, sem_mutex_code, new MutexData{0.003, 2});
    ttSetPriority(3, "b");
    ttCreatePeriodicTask("c", 0.0002, 0.013, sem_mutex_code, new MutexData{0.001, 1});
    ttSetPriority(4, "c");
    createLogs("a");
    createLogs("b");
    createLogs("c");
  } else if (scenario == "mbox") {
    // Blocking ttFetch/ttPost/ttRetrieve; ttTryPost and ttTryFetch from handlers wake them
    ttInitKernel(prioFP);
    ttCreateMailbox("samples", 2);
    ttCreateMailbox("cmds", 1);
    ttCreateHandler("sampler", 1, mb_sampler_code);
    ttCreatePeriodicTimer("sample_timer", 0.0, 0.006, "sampler");
    ttCreateHandler("drain", 2, mb_drain_code);
    ttCreatePeriodicTimer("drain_timer", 0.003, 0.030, "drain");
    ttCreateTask("ctrl", 0.006, mb_ctrl_code, newData(0.006, 2, 1));
    ttSetPriority(1, "ctrl");
    ttCreateJob("ctrl");
    ttCreateTask("logger", 0.006, mb_logger_code, NULL);
    ttSetPriority(3, "logger");
    ttCreateJob("logger");
    ttCreateTask("reporter", 0.004, mb_reporter_code, new int(0));
    ttSetPriority(2, "reporter");
    ttCreateJob("reporter");
  } else if (scenario == "hooks") {
    nplants = 3;
    ttInitKernel(prioFP);
    const double periods[] = {0.010, 0.007, 0.006};
    const char *names[] = {"pid_task1", "pid_task2", "pid_task3"};
    for (int i = 0; i < 3; i++) {
      ttCreatePeriodicTask(names[i], 0.0, periods[i], pid_code1, newData(periods[i], i + 2, i + 1));
      createLogs(names[i]);
    }
    ttSetPriority(2, "pid_task2");
    ttSetPriority(1, "pid_task3");
    ttAttachHook((char *)"pid_task1", ARRIVAL, arrival_alternating);
    ttAttachHook((char *)"pid_task2", START, start_counting);
    ttAttachHook((char *)"pid_task2", SUSPEND, suspend_counting);
    ttAttachHook((char *)"pid_task2", RESUME, resume_counting);
    ttAttachHook((char *)"pid_task2", FINISH, finish_only_counting);
    ttAttachHook((char *)"pid_task3", RELEASE, release_counting);
  } else if (scenario == "trigger") {
    // Trigger 1 (both edges every 4 ms) samples for a PID task, as in servo4;
    // trigger 2 (a 1 ms pulse every 3 ms) runs a handler at most every 5 ms
    ttInitKernel(prioFP);
    static int chan2 = 2;
    ttCreateMailbox("Samples", 10);
    ttCreateHandler("sampler", 1, sampler_code, &chan2);
    ttAttachTriggerHandler(1, "sampler");
    ttCreateTask("pid_task", 0.004, pid_code4, newData(0.004, 2, 1));
    ttCreateHandler("counter", 2, counter_code);
    ttAttachTriggerHandler(2, "counter", 0.005);
    createLogs("pid_task");
  } else if (scenario == "clock_slow" || scenario == "clock_fast" || scenario == "clock_sync") {
    // servo1 on a kernel whose clock has an offset and drifts
    ttInitKernel(prioFP);
    ttCreatePeriodicTask("pid_task", 0.0, 0.006, pid_code1, newData(0.006, 2, 1));
    createLogs("pid_task");
    if (scenario == "clock_sync") {
      ttCreateHandler("sync", 1, clock_sync_code);
      ttCreatePeriodicTimer("sync_timer", 0.05, 0.05, "sync");
    }
  } else if (scenario == "dvs") {
    ttInitKernel(prioFP);
    ttCreatePeriodicTask("pid_task", 0.0, 0.006, pid_code1, newData(0.006, 2, 1));
    createLogs("pid_task");
    ttCreateHandler("dvs", 1, dvs_code);
    ttCreatePeriodicTimer("dvs_timer", 0.0507, 0.1, "dvs");
  } else if (scenario == "ttdisp") {
    // After examples/advanced_demos/time_triggered_dispatcher: tasks 1-3 run in
    // the slots of an offline table (1 ms slots), waste3 under EDF in the free ones
    ttInitKernel(prioEDF);
    ttCreatePeriodicTask("ctrl", 0.0, 0.006, pid_code1, newData(0.006, 2, 1));
    ttCreatePeriodicTask("waste1", 0.0, 0.006, busy_code, new double(0.001));
    ttCreatePeriodicTask("waste2", 0.0, 0.008, busy_code, new double(0.001));
    ttCreatePeriodicTask("waste3", 0.0, 0.007, busy_code, new double(0.002));
    double tseq[] = {1, 1, 2, 3, 0, 0};
    ttCreateTimeTriggeredDispatcher("Off_Sched", 0.001, tseq, 6);
    createLogs("ctrl");
    createLogs("waste2");
    createLogs("waste3");
  } else if (scenario == "cbs_soft" || scenario == "cbs_hard") {
    // examples/advanced_demos/hierarchical_sched/Compositional_Hierarchical_Scheduling,
    // plus a PID controller in a fourth server that sometimes overruns its budget
    ttInitKernel(prioEDF);
    const char *names[] = {"waste1", "waste2", "waste3", "waste4", "waste5"};
    const double periods[] = {0.006, 0.012, 0.006, 0.012, 0.024};
    const char *servers[] = {"part1", "part1", "part2", "part2", "part3"};
    for (int i = 0; i < 5; i++) ttCreatePeriodicTask(names[i], 0.0, periods[i], busy_code, new double(0.001));
    ttCreateCBS("part1", 0.002, 0.006);
    ttCreateCBS("part2", 0.002, 0.006);
    ttCreateCBS("part3", 0.002, 0.006);
    for (int i = 0; i < 5; i++) ttAttachCBS(names[i], servers[i]);
    ttCreatePeriodicTask("ctrl", 0.0, 0.006, var_pid_code, new VarData{newData(0.006, 2, 1), 0});
    ttCreateCBS("part4", 0.0025, 0.006, scenario == "cbs_hard" ? 1 : 0);
    ttAttachCBS("ctrl", "part4");
    createLogs("ctrl");
  } else if (scenario == "tbs") {
    // Two periodic jobs served by a total bandwidth server next to a PID loop
    ttInitKernel(prioEDF);
    ttCreatePeriodicTask("ctrl", 0.0, 0.006, pid_code1, newData(0.006, 2, 1));
    ttCreateTBS("server", 0.4);
    ttCreatePeriodicTask("aper1", 0.001, 0.0035, busy_code, new double(0.0008));
    ttSetWCET(0.0008, "aper1");
    ttAttachTBS("aper1", "server");
    ttCreatePeriodicTask("aper2", 0.0005, 0.005, busy_code, new double(0.0006));
    ttSetWCET(0.0006, "aper2");
    ttAttachTBS("aper2", "server");
    createLogs("ctrl");
    createLogs("aper1");
    createLogs("aper2");
  } else {
    return false;
  }
  return true;
}

void init() {
  static int chan2 = 2;
  if (initPhase2()) return;
  if (scenario == "servo1" || scenario == "servo1cs") {
    if (scenario == "servo1cs") ttInitKernel(prioFP, 0.0002); else ttInitKernel(prioFP);
    ttCreatePeriodicTask("pid_task", 0.0, 0.006, pid_code1, newData(0.006, 2, 1));
  } else if (scenario == "servo3") {
    ttInitKernel(prioFP);
    ttCreateTask("pid_task", 0.006, pid_code3, newData(0.006, 2, 1));
    ttCreateJob("pid_task");
  } else if (scenario == "servo4") {
    ttInitKernel(prioFP);
    ttCreateHandler("timer_handler", 1, sampler_code, &chan2);
    ttCreatePeriodicTimer("timer", 0.0, 0.006, "timer_handler");
    ttCreateMailbox("Samples", 10);
    ttCreateTask("pid_task", 0.006, pid_code4, newData(0.006, 2, 1));
  } else if (scenario.rfind("three_", 0) == 0) {
    nplants = 3;
    double (*code)(int, void *) = pid_code;
    if (scenario == "three_multicore") ttSetNumberOfCPUs(2);
    if (scenario == "three_dm" || scenario == "three_nonpreempt" || scenario == "three_multicore") ttInitKernel(prioDM);
    else ttInitKernel(prioEDF);
    if (scenario == "three_edf_skip") code = pid_code_skips;
    const double periods[] = {0.006, 0.005, 0.004};
    const char *names[] = {"pid_task1", "pid_task2", "pid_task3"};
    for (int i = 0; i < 3; i++) {
      ttCreatePeriodicTask(names[i], 0.0, periods[i], code, newData(periods[i], i + 2, i + 1));
      ttCreateLog(names[i], 1, "resp", 2000);   // response time
      ttCreateLog(names[i], 2, "rel", 2000);    // release latency
      ttCreateLog(names[i], 3, "start", 2000);  // start latency
    }
    if (scenario == "three_nonpreempt") ttNonPreemptible("pid_task1");
    if (scenario == "three_multicore") ttSetCPUAffinity("pid_task3", 2);
    if (scenario == "three_wcet") {
      ttCreateHandler("wcet_handler", 1, wcet_code);
      ttSetWCET(0.0015, "pid_task2");
      ttAttachWCETHandler("pid_task2", "wcet_handler");
    }
    if (scenario == "three_edf_kill") {
      ttCreateHandler("dl_miss_handler", 1, dl_miss_code);
      for (int i = 0; i < 3; i++) ttAttachDLHandler(names[i], "dl_miss_handler");
    }
  } else {
    fprintf(stderr, "unknown scenario %s\n", scenario.c_str());
    exit(1);
  }
}
void cleanup() {}

// pid_code is pid_code1 under its threeservos name
double pid_code(int seg, void *data) { return pid_code1(seg, data); }

// ------------------------------------------------------------------
// Plant: DC servo G(s) = 1000/(s(s+1)), exact ZOH integration
// ------------------------------------------------------------------
struct Servo { double y = 0, v = 0; };
static void servoStep(Servo &s, double u, double dt) {
  double e = std::exp(-dt), a = 1.0 - e;
  s.y += s.v * a + 1000.0 * u * (dt - a);
  s.v = s.v * e + 1000.0 * u * a;
}
static double reference(double t) { return std::fmod(t, 1.0) < 0.5 ? 1.0 : -1.0; }

// Schedule value per task, as computed in mdlOutputs (single CPU)
static void scheduleValues(std::vector<double> &s) {
  s.clear();
  int i = 0;
  for (DataNode *dn = (DataNode *)rtsys->taskList->getFirst(); dn; dn = (DataNode *)dn->getNext()) {
    UserTask *t = (UserTask *)dn->data;
    double v = i + 1;
    if (t->state == RUNNING) v += 0.5; else if (t->state == READY) v += 0.25; else if (t->state == WAITING) v += 0.125;
    s.push_back(v); i++;
  }
  for (DataNode *dn = (DataNode *)rtsys->handlerList->getFirst(); dn; dn = (DataNode *)dn->getNext()) {
    InterruptHandler *h = (InterruptHandler *)dn->data;
    double v = i + 1;
    if (h->state == RUNNING) v += 0.5; else if (h->state == READY) v += 0.25;
    s.push_back(v); i++;
  }
}

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: oracle <scenario> <stoptime>\n"); return 1; }
  scenario = argv[1];
  double stop = atof(argv[2]);

  // --- emulate mdlInitializeSizes (C++ kernel path) ---
  rtsys = new RTsys;
  rtsys->contextSwitchCode = contextSwitchCode;
  rtsys->timeCmp = timeCmp; rtsys->prioCmp = prioCmp;
  rtsys->default_arrival = default_arrival; rtsys->default_release = default_release;
  rtsys->default_start = default_start; rtsys->default_suspend = default_suspend;
  rtsys->default_resume = default_resume; rtsys->default_finish = default_finish;
  rtsys->default_runkernel = default_runkernel;
  rtsys->prioFP = prioFP; rtsys->prioEDF = prioEDF; rtsys->prioDM = prioDM;
  rtsys->taskList = new List("TaskList", NULL);
  rtsys->handlerList = new List("HandlerList", NULL);
  rtsys->timerList = new List("TimerList", NULL);
  rtsys->monitorList = new List("MonitorList", NULL);
  rtsys->eventList = new List("EventList", NULL);
  rtsys->mailboxList = new List("MailboxList", NULL);
  rtsys->semaphoreList = new List("SemaphoreList", NULL);
  rtsys->logList = new List("LogList", NULL);
  rtsys->cbsList = new List("CBSList", NULL);
  rtsys->tbsList = new List("TBSList", NULL);
  rtsys->ttdispList = new List("TimeTriggeredDispatcherList", NULL);
  rtsys->slotShiftList = new List("SlotShiftList", NULL);

  // Plants are decided by the scenario; allocate generously
  rtsys->nbrOfInputs = 4; rtsys->inputs = new double[4]();
  rtsys->nbrOfOutputs = 3; rtsys->outputs = new double[3]();
  // Block mask: number and type of triggers. The trigger array is zero-filled,
  // since Trigger's constructor leaves prevHit uninitialized.
  int ntrig = 0;
  if (scenario == "trigger") {
    ntrig = 2;
    rtsys->trigType = EITHER;
    EdgeSignal s1, s2;
    for (int i = 0; i <= 600; i++) { s1.times.push_back(0.0005 + i * 0.004); s1.levels.push_back(i % 2 ? -1.0 : 1.0); }
    for (int i = 0; i <= 700; i++) {
      s2.times.push_back(i * 0.003); s2.levels.push_back(1.0);
      s2.times.push_back(i * 0.003 + 0.001); s2.levels.push_back(0.0);
    }
    trigSignals.push_back(s1);
    trigSignals.push_back(s2);
  }
  rtsys->nbrOfTriggers = ntrig;
  // Block mask: clock offset and drift ([offset drift], drift relative to 1)
  if (scenario == "clock_slow") { rtsys->clockOffset = 0.0013; rtsys->clockDrift = -0.01 + 1.0; }
  if (scenario == "clock_fast") { rtsys->clockOffset = 0.0; rtsys->clockDrift = 0.01 + 1.0; }
  if (scenario == "clock_sync") { rtsys->clockOffset = 0.0; rtsys->clockDrift = 0.02 + 1.0; }
  void *trigMem = calloc(ntrig + 1, sizeof(Trigger));
  rtsys->triggers = new (trigMem) Trigger[ntrig];
  rtsys->oldtriggerinputs = new double[ntrig + 1]();

  init();
  if (rtsys->error) { fprintf(stderr, "init error: %s\n", errbuf); return 1; }
  rtsys->init_phase = false;

  std::vector<Servo> plants(nplants);
  std::vector<double> sched;

  // --- idealised event-exact co-simulation loop ---
  double t = 0.0;
  rtsys->nextHit = 0.0;
  printf("t");
  for (int i = 0; i < nplants; i++) printf(",u%d", i + 1);
  printf(",sched\n");
  // runKernel at t, as mdlOutputs, and print one trace row
  // (The kernel runs when t >= nextHit, comparing simulation times. mdlOutputs
  // compares (time - offset)/drift instead, which only differs by rounding.)
  auto kernelStep = [&](double t) -> bool {
    double timestep = runKernel(t);
    if (rtsys->error) { fprintf(stderr, "kernel error at %g: %s\n", t, errbuf); return false; }
    rtsys->nextHit = (rtsys->time + timestep - rtsys->clockOffset) / rtsys->clockDrift;
    printf("%.17g", t);
    for (int i = 0; i < nplants; i++) printf(",%.17g", rtsys->outputs[i]);
    scheduleValues(sched);
    printf(",");
    for (size_t k = 0; k < sched.size(); k++) printf("%s%g", k ? " " : "", sched[k]);
    printf("\n");
    return true;
  };
  while (t <= stop) {
    rtsys->inputs[0] = reference(t);
    for (int i = 0; i < nplants; i++) rtsys->inputs[i + 1] = plants[i].y;
    rtsys->time = t * rtsys->clockDrift + rtsys->clockOffset;  // local clock, as in mdlOutputs
    if (t >= rtsys->nextHit && !kernelStep(t)) return 1;
    // Trigger part of mdlZeroCrossings: an invoked idle handler makes the
    // kernel run again at once (nextHit = now)
    for (int i = 0; i < ntrig; i++) {
      Trigger *trig = &rtsys->triggers[i];
      if (trig->handler == NULL) continue;
      double input = trigSignals[i].value(t);
      double oldinput = rtsys->oldtriggerinputs[i];
      int event = 0;
      switch (trig->state) {
      case ZERO:
        if (input > 0.0) { trig->state = POSITIVE; event = RISING; }
        else if (input < 0.0) { trig->state = NEGATIVE; event = FALLING; }
        break;
      case NEGATIVE:
        if ((input > 0.0 && oldinput <= 0.0) || (input == 0.0 && oldinput < 0.0)) { trig->state = POSITIVE; event = RISING; }
        break;
      case POSITIVE:
        if ((input < 0.0 && oldinput >= 0.0) || (input == 0.0 && oldinput > 0.0)) { trig->state = NEGATIVE; event = FALLING; }
        break;
      }
      if (event & rtsys->trigType) {
        if (trig->minimumInterval <= 0.0 || rtsys->time - trig->prevHit >= trig->minimumInterval) {
          invoke_task(trig->handler, trig->trigName);
          if (trig->handler->nbrInvocations == 1) rtsys->nextHit = t;
          trig->prevHit = rtsys->time;
        }
      }
      rtsys->oldtriggerinputs[i] = input;
    }
    if (ntrig > 0 && t >= rtsys->nextHit && !kernelStep(t)) return 1;

    double tn = rtsys->nextHit;
    for (int i = 0; i < ntrig; i++) tn = std::min(tn, trigSignals[i].next(t));
    if (tn > stop + 1e-9) break;
    for (int i = 0; i < nplants; i++) servoStep(plants[i], rtsys->outputs[i], tn - t);
    t = tn;
  }
  // Dump task logs (response time, release latency, start latency)
  for (DataNode *dn = (DataNode *)rtsys->taskList->getFirst(); dn; dn = (DataNode *)dn->getNext()) {
    UserTask *task = (UserTask *)dn->data;
    for (int j = 0; j < 3; j++) {
      Log *log = task->logs[j];
      if (!log) continue;
      printf("#log,%s,%d", task->name, j + 1);
      for (int n = 0; n < log->entries; n++) printf(",%.17g", log->vals[n]);
      printf("\n");
    }
  }
  // Hook and trigger counters
  if (scenario == "hooks")
    printf("#count,arrival,%d\n#count,release,%d\n#count,start,%d\n#count,suspend,%d\n#count,resume,%d\n#count,finish,%d\n",
           nArrival, nRelease, nStart, nSuspend, nResume, nFinish);
  if (scenario == "trigger") printf("#count,counter,%d\n", nCounter);
  // CBS counters: periods, overruns
  for (DataNode *dn = (DataNode *)rtsys->cbsList->getFirst(); dn; dn = (DataNode *)dn->getNext()) {
    CBS *cbs = (CBS *)dn->data;
    printf("#cbs,%s,%d,%d\n", cbs->name, ttGetCBSPeriods(cbs->name), ttGetCBSOverruns(cbs->name));
  }
  return 0;
}
