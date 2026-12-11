"""Task scheduling and control -- the TrueTime threeservos example.

Three PID tasks (periods 6, 5 and 4 ms, 2 ms execution time each) share one
CPU and control three DC servos. The CPU is overloaded (U = 1.23), and the
scheduling policy decides which loops survive:

  DM   pid_task1 (longest deadline) misses every deadline; its loop is unstable.
  EDF  all tasks miss deadlines after a transient, but all loops stay stable.

Run:  python examples/threeservos.py
"""

from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import truetime as tt
import truetime.plot

PERIODS = [0.006, 0.005, 0.004]


def pid_job(k, d):
    r, y = k.analog_in(1), k.analog_in(d.ychan)
    P = d.K * (d.beta * r - y)
    D = d.ad * d.Dold + d.bd * (d.yold - y)
    d.u = P + d.Iold + D
    d.Iold += d.K * d.h / d.Ti * (r - y)
    d.Dold, d.yold = D, y
    yield 0.002
    k.analog_out(d.uchan, d.u)


def build(policy):
    k = tt.Kernel(inputs=4, outputs=3, policy=policy, name=policy)
    sim = tt.Simulation()
    sim.connect(tt.square_wave(1.0), k.input(1), name="r")
    for i, h in enumerate(PERIODS):
        K, Ti, Td, N = 0.96, 0.12, 0.049, 10.0
        d = SimpleNamespace(K=K, Ti=Ti, beta=0.5, h=h, ad=Td / (N * h + Td), bd=N * K * Td / (N * h + Td),
                            u=0.0, Iold=0.0, Dold=0.0, yold=0.0, ychan=i + 2, uchan=i + 1)
        name = f"pid_task{i + 1}"
        k.create_periodic_task(name, 0.0, h, pid_job, d)
        k.create_log(name, tt.RESPONSE_TIME, 5000)
        servo = tt.LTIPlant.from_tf([1000], [1, 1, 0], name=f"servo{i + 1}")
        sim.connect(servo.output(1), k.input(i + 2))
        sim.connect(k.output(i + 1), servo.input(1))
    return k, sim


def main(out="threeservos.png"):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), gridspec_kw={"height_ratios": [1.6, 1.2]})
    for col, policy in enumerate(["DM", "EDF"]):
        k, sim = build(policy)
        res = sim.run(1.0)
        ax = axes[0, col]
        ax.plot(res.t, res["r"], "k--", lw=1, label="r")
        for i in range(3):
            ax.plot(res.t, res[f"servo{i + 1}.y"], lw=1.2, label=f"y{i + 1} (h = {PERIODS[i] * 1000:g} ms)")
        ax.set_ylim(-3, 3)
        ax.set_title(f"{policy} scheduling, U = 1.23")
        ax.legend(loc="lower left", fontsize=8)
        ax.grid(alpha=0.3)
        tt.plot.plot_schedule(k, ax=axes[1, col], stop=1.0, xlim=(0, 0.06))
        axes[1, col].set_title(f"{policy} schedule, first 60 ms", fontsize=10)
        for i in range(3):
            rt = k.log_values(f"pid_task{i + 1}", tt.RESPONSE_TIME)
            late = sum(r > PERIODS[i] + 1e-12 for r in rt)
            print(f"{policy}: pid_task{i + 1}: {len(rt)} jobs finished, {late} missed deadline, "
                  f"max response {max(rt) * 1000 if rt else float('nan'):.1f} ms")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
