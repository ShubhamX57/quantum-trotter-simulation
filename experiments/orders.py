"""Experiment 7: first vs second vs fourth order, and observable vs worst-case error.

Run from the repository root:
    python experiments/orders.py          # about 30 s

Outputs (in experiments/results/):
    orders_convergence.csv   operator error vs r for orders 1, 2, 4
    orders_cost.csv          minimum steps and RZZ gates to reach eps, per order
    orders_trajectory.csv    m_z(t) exact and Trotter, with errors, per order
    orders.png               four panels (see README)

Gate counts use merged half-steps for orders 2 and 4.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from quantum_trotter import exact_propagator, operator_error, tfim_hamiltonian, trotter_propagator
from quantum_trotter.experiments import loglog_slope, trajectory
from quantum_trotter.resources import empirical_steps, gate_count

RESULTS = Path(__file__).parent / "results"
ORDERS = (1, 2, 4)
COLOURS = {1: "#257de0", 2: "#f47230", 4: "#00b894"}
FIT_RANGE = {1: (16, 1024), 2: (16, 1024), 4: (2, 32)}  # stay above the rounding floor


def save_csv(rows: list[dict], name: str) -> None:
    with open(RESULTS / name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--t-cost", type=float, default=4.0, help="simulation time for the cost panel")
    p.add_argument("--dt", type=float, default=0.25, help="step size for the trajectory panels")
    p.add_argument("--t-max", type=float, default=10.0, help="length of the trajectory")
    args = p.parse_args()
    n, J, h = args.n, 1.0, 1.0

    # (a) convergence in r at t = 1
    U = exact_propagator(tfim_hamiltonian(n, J, h), 1.0)
    conv = [
        {
            "order": o,
            "r": int(r),
            "error": operator_error(trotter_propagator(n, J, h, 1.0, int(r), o), U),
        }
        for o in ORDERS
        for r in 2 ** np.arange(0, 11)
    ]

    # (b) cost to reach eps at t = t_cost
    epss = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
    cost = []
    for eps in epss:
        for o in ORDERS:
            if o == 1 and eps < 1e-4:
                continue  # r runs to ~10^6: skip, the trend is already clear
            r = empirical_steps(n, J, h, args.t_cost, eps, o)
            cost.append({"eps": eps, "order": o, "r": r, "rzz": gate_count(n, r, o, o > 1)["rzz"]})

    # (c, d) magnetisation quench from |0...0>
    n_steps = round(args.t_max / args.dt)
    traj = {o: trajectory(n, J, h, args.dt, n_steps, o) for o in ORDERS}
    traj_rows = [
        {
            "order": o,
            "t": float(d["t"][k]),
            "m_exact": float(d["m_exact"][k]),
            "m_trotter": float(d["m_trotter"][k]),
            "obs_error": float(d["obs_error"][k]),
            "op_error": float(d["op_error"][k]),
        }
        for o, d in traj.items()
        for k in range(len(d["t"]))
    ]

    RESULTS.mkdir(parents=True, exist_ok=True)
    save_csv(conv, "orders_convergence.csv")
    save_csv(cost, "orders_cost.csv")
    save_csv(traj_rows, "orders_trajectory.csv")

    print(f"N={n}, J=h=1")
    print("(a) fitted slope of operator error vs r at t = 1:")
    for o in ORDERS:
        lo, hi = FIT_RANGE[o]
        sel = [x for x in conv if x["order"] == o and lo <= x["r"] <= hi]
        print(f"  order {o}: {loglog_slope([x['r'] for x in sel], [x['error'] for x in sel]):+.3f}")
    print(f"(b) RZZ gates to reach operator-norm error eps at t = {args.t_cost}:")
    print(f"  {'eps':>7} " + " ".join(f"{'order ' + str(o):>10}" for o in ORDERS) + "   cheapest")
    for eps in epss:
        sel = {x["order"]: x["rzz"] for x in cost if x["eps"] == eps}
        cells = " ".join(f"{sel.get(o, '-'):>10}" for o in ORDERS)
        print(f"  {eps:>7.0e} {cells}   order {min(sel, key=sel.get)}")
    print(f"(c, d) m_z quench, dt = {args.dt}, t <= {args.t_max}: max errors over the trajectory")
    for o, d in traj.items():
        print(
            f"  order {o}: |m_z error| {d['obs_error'].max():.2e}, "
            f"operator error {d['op_error'].max():.2e}, "
            f"ratio {d['op_error'].max() / d['obs_error'].max():.1f}"
        )
    same = np.max(np.abs(traj[1]["m_trotter"] - traj[2]["m_trotter"]))
    print(f"  max |m_z(order 1) - m_z(order 2)| = {same:.1e}  (identical: see docs/theory.md §7)")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping plot.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8), constrained_layout=True)
    ax = axes[0, 0]
    for o in ORDERS:
        sel = [x for x in conv if x["order"] == o]
        ax.loglog(
            [x["r"] for x in sel],
            [x["error"] for x in sel],
            "o-",
            color=COLOURS[o],
            lw=2,
            ms=5,
            label=f"order {o}",
        )
    ax.set_xlabel("Trotter steps r")
    ax.set_ylabel(r"$\|U - S^r\|_2$")
    ax.set_title(f"(a) convergence, N = {n}, t = 1", fontsize=10, loc="left")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for o in ORDERS:
        sel = [x for x in cost if x["order"] == o]
        ax.loglog(
            [x["eps"] for x in sel],
            [x["rzz"] for x in sel],
            "o-",
            color=COLOURS[o],
            lw=2,
            ms=5,
            label=f"order {o}",
        )
    ax.invert_xaxis()
    ax.set_xlabel("target error eps (operator norm)")
    ax.set_ylabel("RZZ gates (measured minimum)")
    ax.set_title(f"(b) gate cost, N = {n}, t = {args.t_cost}", fontsize=10, loc="left")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    t = traj[1]["t"]
    ax.plot(t, traj[1]["m_exact"], "-", color="#555555", lw=2.5, label="exact")
    for o in ORDERS:
        ls = ":" if o == 1 else "--"
        label = "order 1 (identical to order 2)" if o == 1 else f"order {o}"
        ax.plot(t, traj[o]["m_trotter"], ls, color=COLOURS[o], lw=2, label=label)
    ax.set_xlabel("time t")
    ax.set_ylabel(r"$m_z(t)=\frac{1}{N}\sum_i\langle Z_i\rangle$")
    ax.set_title(f"(c) quench from |0...0>, dt = {args.dt}", fontsize=10, loc="left")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    for o in (2, 4):
        ax.semilogy(
            t[1:],
            traj[o]["op_error"][1:],
            "-",
            color=COLOURS[o],
            lw=2,
            label=f"order {o}, worst case",
        )
        ax.semilogy(
            t[1:],
            np.maximum(traj[o]["obs_error"][1:], 1e-16),
            ":",
            color=COLOURS[o],
            lw=2,
            label=f"order {o}, m_z error",
        )
    ax.set_xlabel("time t")
    ax.set_ylabel("error")
    ax.set_title(f"(d) observable vs worst-case error, dt = {args.dt}", fontsize=10, loc="left")
    ax.legend(fontsize=8)
    for a in axes.flat:
        a.grid(True, which="both", alpha=0.25)

    fig.suptitle("Product-formula order: accuracy, cost and observables")
    fig.savefig(RESULTS / "orders.png", dpi=150)
    print(f"Saved {RESULTS / 'orders.png'} and CSVs")


if __name__ == "__main__":
    main()
