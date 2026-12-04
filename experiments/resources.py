"""Experiment 6: Trotter steps and two-qubit gates needed for a target accuracy eps.

Run from the repository root:
    python experiments/resources.py           # N = 4..8, eps = 1e-1..1e-4 (about 1 minute)
    python experiments/resources.py --n-max 6 # faster

Outputs (in experiments/results/):
    resources.csv    steps and RZZ counts (bound-based and empirical) per (N, eps, order)
    resources.png    RZZ count vs eps at the largest N, and vs N at eps = 1e-3

Two-qubit gates are counted because they dominate cost and error on real
hardware. Second order uses merged half-steps (see circuits.trotter_circuit).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from quantum_trotter.experiments import loglog_slope
from quantum_trotter.resources import bound_steps, empirical_steps, gate_count

RESULTS = Path(__file__).parent / "results"
COLOURS = {1: "#257de0", 2: "#f47230"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--n-max", type=int, default=8)
    p.add_argument("--t", type=float, default=1.0)
    args = p.parse_args()
    J = h = 1.0
    ns = list(range(4, args.n_max + 1))
    epss = [1e-1, 1e-2, 1e-3, 1e-4]

    rows = []
    for n in ns:
        for eps in epss:
            for order in (1, 2):
                merged = order == 2
                rb = bound_steps(n, J, h, args.t, eps, order)
                re = empirical_steps(n, J, h, args.t, eps, order)
                rows.append(
                    {
                        "n": n,
                        "eps": eps,
                        "order": order,
                        "r_bound": rb,
                        "r_empirical": re,
                        "overestimate": rb / re,
                        "rzz_bound": gate_count(n, rb, order, merged)["rzz"],
                        "rzz_empirical": gate_count(n, re, order, merged)["rzz"],
                    }
                )
        print(f"N={n} done")

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "resources.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nt={args.t}, J=h=1. RZZ gates to reach operator-norm error eps:")
    print(
        f"{'N':>3} {'eps':>7} {'order':>5} {'r bound':>9} {'r meas':>8} "
        f"{'x over':>7} {'RZZ meas':>9}"
    )
    for x in rows:
        print(
            f"{x['n']:>3} {x['eps']:>7.0e} {x['order']:>5} {x['r_bound']:>9} "
            f"{x['r_empirical']:>8} {x['overestimate']:>7.2f} {x['rzz_empirical']:>9}"
        )
    for order in (1, 2):
        sel = [x for x in rows if x["order"] == order and x["n"] == ns[-1]]
        slope = loglog_slope([x["eps"] for x in sel], [x["r_empirical"] for x in sel])
        print(f"order {order}: measured r ~ eps^{slope:.3f} at N={ns[-1]}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping plot.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    labels = {1: "order 1", 2: "order 2 (merged)"}
    for order in (1, 2):
        sel = [x for x in rows if x["order"] == order and x["n"] == ns[-1]]
        e = [x["eps"] for x in sel]
        ax1.plot(
            e,
            [x["rzz_empirical"] for x in sel],
            "o-",
            color=COLOURS[order],
            lw=2,
            label=f"{labels[order]}, measured",
        )
        ax1.plot(
            e,
            [x["rzz_bound"] for x in sel],
            "--",
            color=COLOURS[order],
            lw=1.5,
            alpha=0.7,
            label=f"{labels[order]}, from bound",
        )
        sel = [x for x in rows if x["order"] == order and x["eps"] == 1e-3]
        nn = [x["n"] for x in sel]
        ax2.plot(
            nn,
            [x["rzz_empirical"] for x in sel],
            "o-",
            color=COLOURS[order],
            lw=2,
            label=f"{labels[order]}, measured",
        )
        ax2.plot(
            nn,
            [x["rzz_bound"] for x in sel],
            "--",
            color=COLOURS[order],
            lw=1.5,
            alpha=0.7,
            label=f"{labels[order]}, from bound",
        )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.invert_xaxis()
    ax1.set_xlabel("target error eps (operator norm)")
    ax1.set_ylabel("RZZ gates")
    ax1.set_title(f"(a) N = {ns[-1]}, t = {args.t}", fontsize=10, loc="left")
    ax2.set_yscale("log")
    ax2.set_xticks(ns)
    ax2.set_xlabel("qubits N")
    ax2.set_ylabel("RZZ gates")
    ax2.set_title(f"(b) eps = 1e-3, t = {args.t}", fontsize=10, loc="left")
    for ax in (ax1, ax2):
        ax.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=8)
    fig.suptitle("Two-qubit gate cost of TFIM time evolution")
    fig.savefig(RESULTS / "resources.png", dpi=150)
    print(f"Saved {RESULTS / 'resources.png'} and .csv")


if __name__ == "__main__":
    main()
