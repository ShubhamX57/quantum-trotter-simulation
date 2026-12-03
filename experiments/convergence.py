"""Experiment 1: error versus number of Trotter steps r (first vs second order).

Run from the repository root:
    python experiments/convergence.py            # default: N=6, J=1, h=1, t=1
    python experiments/convergence.py --n 4 --t 2

Outputs (in experiments/results/):
    convergence_N{n}.csv   raw numbers
    convergence_N{n}.png   log-log plot with fitted slopes

Mathematical logic lives in the package; this script only orchestrates and plots.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from quantum_trotter import (
    exact_evolve,
    exact_propagator,
    fidelity,
    norm_deviation,
    operator_error,
    phase_aligned_error,
    state_error,
    tfim_hamiltonian,
    trotter_evolve,
    trotter_propagator,
)

RESULTS = Path(__file__).parent / "results"


def random_state(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return v / np.linalg.norm(v)


def fit_slope(rs: np.ndarray, errs: np.ndarray) -> float:
    """Least-squares slope of log(err) vs log(r)."""
    return float(np.polyfit(np.log(rs), np.log(errs), 1)[0])


def run(n: int, J: float, h: float, t: float, seed: int, r_max_exp: int) -> list[dict]:
    H = tfim_hamiltonian(n, J, h)
    psi0 = random_state(n, seed)
    psi_exact = exact_evolve(H, psi0, t)
    U_exact = exact_propagator(H, t)

    rows = []
    for r in 2 ** np.arange(0, r_max_exp + 1):
        r = int(r)
        for order in (1, 2):
            psi = trotter_evolve(psi0, n, J, h, t, r, order)
            rows.append(
                {
                    "order": order,
                    "r": r,
                    "state_error": state_error(psi, psi_exact),
                    "phase_aligned_error": phase_aligned_error(psi, psi_exact),
                    "infidelity": 1.0 - fidelity(psi, psi_exact),
                    "norm_deviation": norm_deviation(psi),
                    "operator_error": operator_error(
                        trotter_propagator(n, J, h, t, r, order), U_exact
                    ),
                }
            )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--J", type=float, default=1.0)
    p.add_argument("--h", type=float, default=1.0)
    p.add_argument("--t", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--r-max-exp", type=int, default=10, help="largest r is 2**this")
    p.add_argument(
        "--fit-from", type=int, default=16, help="fit slopes using r >= this (asymptotic regime)"
    )
    args = p.parse_args()

    rows = run(args.n, args.J, args.h, args.t, args.seed, args.r_max_exp)
    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = f"convergence_N{args.n}"

    with open(RESULTS / f"{stem}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"N={args.n} J={args.J} h={args.h} t={args.t} seed={args.seed}")
    print(f"{'order':>5} {'r':>6} {'state err':>11} {'op err':>11} {'max |norm-1|':>13}")
    for row in rows:
        print(
            f"{row['order']:>5} {row['r']:>6} {row['state_error']:11.3e} "
            f"{row['operator_error']:11.3e} {row['norm_deviation']:13.1e}"
        )

    slopes = {}
    for order in (1, 2):
        sel = [x for x in rows if x["order"] == order and x["r"] >= args.fit_from]
        rs = np.array([x["r"] for x in sel])
        slopes[order] = {
            key: fit_slope(rs, np.array([x[key] for x in sel]))
            for key in ("state_error", "operator_error")
        }
        print(
            f"order {order}: fitted slope (r >= {args.fit_from}) "
            f"state={slopes[order]['state_error']:.3f} "
            f"operator={slopes[order]['operator_error']:.3f}"
        )

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping plot (pip install -e '.[plot]').")
        return

    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    colours = {1: "#1f77b4", 2: "#d62728"}
    for order in (1, 2):
        sel = [x for x in rows if x["order"] == order]
        rs = np.array([x["r"] for x in sel])
        ax.loglog(
            rs,
            [x["state_error"] for x in sel],
            "o-",
            color=colours[order],
            label=f"order {order}, state (slope {slopes[order]['state_error']:.2f})",
        )
        ax.loglog(
            rs,
            [x["operator_error"] for x in sel],
            "s--",
            color=colours[order],
            alpha=0.6,
            label=f"order {order}, operator (slope {slopes[order]['operator_error']:.2f})",
        )
    ax.set_xlabel("Trotter steps r")
    ax.set_ylabel("error vs exact")
    ax.set_title(f"TFIM, N={args.n}, J={args.J}, h={args.h}, t={args.t}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(RESULTS / f"{stem}.png", dpi=150)
    print(f"Saved {RESULTS / (stem + '.png')} and .csv")


if __name__ == "__main__":
    main()
