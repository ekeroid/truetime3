# Roadmap

Every phase ports one part of TrueTime 2.0, extends the oracle with scenarios for it, and
holds the new code to the golden traces before any new features are added.

## Phase 1: kernel (done)

- `runKernel` port: FP, DM, EDF, custom scheduling and multicore
- Handlers, timers, mailboxes (try-variants), overrun handlers, context switches and logs
- Python API with classic and generator code functions, plus the co-simulation loop
  and LTI and ODE plants
- An oracle built from the original sources, with 11 golden scenarios checked bit for bit
- Fixes, with a compatibility mode, for three TrueTime 2.0 defects

## Phase 2: complete the kernel (in progress)

- Monitors (with priority inheritance), events, semaphores, and blocking mailbox operations
  (done: oracle scenarios `mon_pi`, `mon_pi_cs`, `mon_multicore`, `mon_event`, `sem`, `mbox`)
- CBS and TBS servers (done: `cbs_soft`, `cbs_hard`, `tbs`), time-triggered dispatcher
  (done: `ttdisp`) and slot shifting (`cbs.h`, `slotshifting.cpp`; not started)
- User hooks (`ttAttachHook`) and external triggers (rising and falling edges into handlers)
  (done: `hooks`, `trigger`)
- Clock offset and drift, `ttCurrentTime(new)`, and CPU scaling and DVS from tasks
  (done: `clock_slow`, `clock_fast`, `clock_sync`, `dvs`)
- Oracle scenarios: `examples/advanced_demos`

## Phase 3: networks (ttnetwork.cpp, ttwnetwork.cpp)

- Event-driven network engine shared by kernels: CSMA/CD (Ethernet), CSMA/AMP (CAN),
  round robin, FDMA, TDMA, switched Ethernet, FlexRay and PROFINET
- Wireless: 802.11b and 802.15.4 with path loss, Rayleigh fading and AODV routing
  (examples/AODV)
- `send_msg` and `get_msg` with network handlers, and network parameters per node
- Battery model and energy consumption
- Oracle: run the network S-function code the same way as the kernel

## Phase 4: ecosystem

- FMI 3.0: import plant FMUs with FMPy, and export a kernel as an FMU (C ABI) for
  OpenModelica, Dymola or Simulink
- PyPI wheels (Linux, macOS, Windows) through cibuildwheel, and documentation with
  rendered examples
- Teaching notebooks: servo, threeservos, networked control, the soccer robots and
  the wireless examples
- Performance work: integer-nanosecond time base (optional), and batch runs for
  Monte Carlo jitter studies, with Jitterbug comparisons
