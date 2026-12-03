"""Experiments 2-5: Trotter error vs time, system size and field, against the commutator bound.

Run from the repository root:
    python experiments/scaling.py

Outputs (in experiments/results/):
    scaling_time.csv, scaling_size.csv, scaling_field.csv
    scaling.png    four panels: error vs t, vs N, vs h, and error/bound vs t

All errors are spectral-norm distances between the Trotter and exact propagators
(worst case over input states). Dashed lines are the commutator bounds from
``quantum_trotter.bounds``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from quantum_trotter.experiments import loglog_slope, sweep_field, sweep_size, sweep_time

RESULTS = Path(__file__).parent / "results"
COLOURS = {1: "#257de0", 2: "#f47230"}  # order 1 blue, order 2 orange


def save_csv(rows: list[dict], name: str) -> None:
    with open(RESULTS / name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def split(rows: list[dict], order: int, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sel = [x for x in rows if x["order"] == order]
    return (
        np.array([x[key] for x in sel]),
        np.array([x["error"] for x in sel]),
        np.array([x["bound"] for x in sel]),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--n", type=int, default=6, help="system size for the t and h sweeps")
    p.add_argument("--n-max", type=int, default=10, help="largest N in the size sweep")
    p.add_argument("--dt", type=float, default=0.05, help="step size for the time sweep")
    p.add_argument("--r", type=int, default=20, help="steps for the size and field sweeps (t=1)")
    args = p.parse_args()
    J = 1.0

    ts = np.geomspace(0.25, 16, 13)
    hs = np.geomspace(0.05, 5, 13)
    ns = list(range(2, args.n_max + 1))
    time_rows = sweep_time(args.n, J, 1.0, args.dt, ts)
    size_rows = sweep_size(ns, J, 1.0, 1.0, args.r)
    field_rows = sweep_field(args.n, J, hs, 1.0, args.r)

    RESULTS.mkdir(parents=True, exist_ok=True)
    save_csv(time_rows, "scaling_time.csv")
    save_csv(size_rows, "scaling_size.csv")
    save_csv(field_rows, "scaling_field.csv")

    print(f"Time sweep (N={args.n}, J=h=1, dt={args.dt}), slope of error vs t for t >= 2:")
    for o in (1, 2):
        t, e, _ = split(time_rows, o, "t")
        print(f"  order {o}: {loglog_slope(t[t >= 2], e[t >= 2]):+.3f}")
    print(f"Size sweep (t=1, r={args.r}, J=h=1), slope of error vs N for N >= 4:")
    for o in (1, 2):
        n, e, b = split(size_rows, o, "n")
        print(
            f"  order {o}: error {loglog_slope(n[n >= 4], e[n >= 4]):+.3f}, "
            f"bound {loglog_slope(n[n >= 4], b[n >= 4]):+.3f}"
        )
    print(f"Field sweep (N={args.n}, J=1, t=1, r={args.r}), slope of error vs h for h <= 0.5:")
    for o in (1, 2):
        h, e, _ = split(field_rows, o, "h")
        print(f"  order {o}: {loglog_slope(h[h <= 0.5], e[h <= 0.5]):+.3f}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping plot (pip install -e '.[plot]').")
        return

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    panels = [
        (axes[0, 0], time_rows, "t", "total time t", f"(a) fixed dt = {args.dt}, N = {args.n}"),
        (axes[0, 1], size_rows, "n", "qubits N", f"(b) t = 1, r = {args.r}"),
        (axes[1, 0], field_rows, "h", "field h (J = 1)", f"(c) t = 1, r = {args.r}, N = {args.n}"),
    ]
    for ax, rows, key, xlabel, title in panels:
        for o in (1, 2):
            x, e, b = split(rows, o, key)
            ax.plot(x, e, "o-", color=COLOURS[o], lw=2, ms=5, label=f"order {o}, measured")
            ax.plot(x, b, "--", color=COLOURS[o], lw=1.5, alpha=0.7, label=f"order {o}, bound")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"$\|U_{\rm Trotter} - U_{\rm exact}\|_2$")
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(True, which="both", alpha=0.25)
    axes[0, 1].set_xscale("linear")
    axes[0, 0].legend(fontsize=8)

    ax = axes[1, 1]
    for o in (1, 2):
        t = np.array([x["t"] for x in time_rows if x["order"] == o])
        ratio = np.array([x["bound_ratio"] for x in time_rows if x["order"] == o])
        ax.plot(t, ratio, "o-", color=COLOURS[o], lw=2, ms=5, label=f"order {o}")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("total time t")
    ax.set_ylabel("measured error / bound")
    ax.set_title(f"(d) bound tightness, fixed dt = {args.dt}", fontsize=10, loc="left")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle("Trotter error for the transverse-field Ising model (open chain)")
    fig.savefig(RESULTS / "scaling.png", dpi=150)
    print(f"Saved {RESULTS / 'scaling.png'} and CSVs")


if __name__ == "__main__":
    main()
