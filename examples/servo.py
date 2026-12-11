"""PID control of a DC servo -- the classic TrueTime servo example.

The servo G(s) = 1000/(s(s+1)) is controlled by a PID task with period 6 ms
and 2 ms execution time. Four implementations, as in TrueTime 2.0:

  1  periodic task (classic segment style)
  1g periodic task written as a generator
  3  aperiodic task that loops with sleep_until
  4  timer handler samples, posts to a mailbox and triggers the task

Run:  python examples/servo.py [implementation]
"""

import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import truetime as tt
import truetime.plot


def pid_data(h=0.006):
    return SimpleNamespace(K=0.96, Ti=0.12, Td=0.049, beta=0.5, N=10.0, h=h,
                           u=0.0, Iold=0.0, Dold=0.0, yold=0.0, t=0.0)


def pidcalc(d, r, y):
    P = d.K * (d.beta * r - y)
    I = d.Iold
    D = d.Td / (d.N * d.h + d.Td) * d.Dold + d.N * d.K * d.Td / (d.N * d.h + d.Td) * (d.yold - y)
    d.u = P + I + D
    d.Iold += d.K * d.h / d.Ti * (r - y)
    d.Dold = D
    d.yold = y


# Implementation 1: classic TrueTime code function, one branch per segment
def pid_code1(k, seg, d):
    if seg == 1:
        pidcalc(d, k.analog_in(1), k.analog_in(2))
        return 0.002
    k.analog_out(1, d.u)
    return tt.FINISHED


# Implementation 1g: the same as a generator -- each yield consumes CPU time
def pid_job(k, d):
    pidcalc(d, k.analog_in(1), k.analog_in(2))
    yield 0.002
    k.analog_out(1, d.u)


# Implementation 3: one never-ending job that sleeps between samples
def pid_loop(k, d):
    d.t = k.current_time()
    while True:
        pidcalc(d, k.analog_in(1), k.analog_in(2))
        yield 0.002
        k.analog_out(1, d.u)
        d.t += d.h
        k.sleep_until(d.t)
        yield 0


# Implementation 4: sampling handler + mailbox + task
def sampler(k, d):
    k.try_post("Samples", k.analog_in(2))
    k.create_job("pid_task")
    yield 0.0002


def pid_from_mailbox(k, d):
    pidcalc(d, k.analog_in(1), k.try_fetch("Samples"))
    yield 0.0018
    k.analog_out(1, d.u)


def build(impl="1"):
    k = tt.Kernel(inputs=2, outputs=1, policy="FP", name="controller")
    if impl == "1":
        k.create_periodic_task("pid_task", 0.0, 0.006, pid_code1, pid_data())
    elif impl == "1g":
        k.create_periodic_task("pid_task", 0.0, 0.006, pid_job, pid_data())
    elif impl == "3":
        k.create_task("pid_task", 0.006, pid_loop, pid_data())
        k.create_job("pid_task")
    elif impl == "4":
        k.create_handler("timer_handler", 1, sampler)
        k.create_periodic_timer("timer", 0.0, 0.006, "timer_handler")
        k.create_mailbox("Samples", 10)
        k.create_task("pid_task", 0.006, pid_from_mailbox, pid_data())
    else:
        raise SystemExit(f"unknown implementation {impl}")

    servo = tt.LTIPlant.from_tf([1000], [1, 1, 0], name="servo")
    sim = tt.Simulation()
    sim.connect(tt.square_wave(frequency=1.0), k.input(1), name="r")
    sim.connect(servo.output(1), k.input(2))
    sim.connect(k.output(1), servo.input(1))
    return k, sim


def main(impl="1", out="servo.png"):
    k, sim = build(impl)
    res = sim.run(2.0)

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), gridspec_kw={"height_ratios": [2, 1.4, 1.2]})
    axes[0].plot(res.t, res["r"], "k--", lw=1, label="reference r")
    axes[0].plot(res.t, res["servo.y"], lw=1.5, label="servo output y")
    axes[0].set_ylim(-1.4, 1.6)
    axes[0].legend(loc="upper right", ncol=2, fontsize=8)
    axes[0].set_title(f"DC servo with PID task (implementation {impl})")
    axes[0].grid(alpha=0.3)
    axes[1].plot(res.t, res["controller.u1"], drawstyle="steps-post", color="C2", label="control u")
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.3)
    tt.plot.plot_schedule(k, ax=axes[2], stop=2.0, xlim=(0, 0.05))
    axes[2].set_title("Schedule, first 50 ms (high = running, medium = ready, low = idle)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    tt.to_perfetto(k, out.replace(".png", ".trace.json"), stop=2.0)
    print(f"wrote {out} and {out.replace('.png', '.trace.json')}")
    return res


if __name__ == "__main__":
    impl = sys.argv[1] if len(sys.argv) > 1 else "1"
    main(impl, f"servo_impl{impl}.png")
