"""Experiment drivers: pure functions that return data (no plotting, no I/O).

Each sweep compares the Trotter propagator with the exact propagator in the
spectral norm (worst case over all input states) and records the commutator
bound alongside it. Plotting and file output live in ``experiments/*.py``.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .bounds import commutator_norms, trotter_error_bound
from .exact import exact_propagator
from .hamiltonian import magnetization_z, tfim_hamiltonian
from .metrics import expectation_diagonal, operator_error, state_error
from .trotter import trotter_evolve, trotter_propagator


def _row(n: int, J: float, h: float, t: float, r: int, order: int, U_exact, norms) -> dict:
    err = operator_error(trotter_propagator(n, J, h, t, r, order), U_exact)
    bound = trotter_error_bound(n, J, h, t, r, order, norms)
    return {
        "n": n,
        "J": J,
        "h": h,
        "t": t,
        "r": r,
        "order": order,
        "error": err,
        "bound": bound,
        "bound_ratio": err / bound if bound > 0 else np.nan,
    }


def sweep_steps(n: int, J: float, h: float, t: float, rs: Iterable[int]) -> list[dict]:
    """Error vs number of Trotter steps r at fixed t."""
    U = exact_propagator(tfim_hamiltonian(n, J, h), t)
    norms = commutator_norms(n, J, h)
    return [_row(n, J, h, t, int(r), o, U, norms) for r in rs for o in (1, 2)]


def sweep_time(n: int, J: float, h: float, dt: float, ts: Iterable[float]) -> list[dict]:
    """Error vs total time t at (approximately) fixed step size dt, r = round(t / dt)."""
    H = tfim_hamiltonian(n, J, h)
    norms = commutator_norms(n, J, h)
    rows = []
    for t in ts:
        r = max(1, round(t / dt))
        U = exact_propagator(H, t)
        rows += [_row(n, J, h, float(t), r, o, U, norms) for o in (1, 2)]
    return rows


def sweep_size(ns: Iterable[int], J: float, h: float, t: float, r: int) -> list[dict]:
    """Error vs number of qubits N at fixed t and r."""
    rows = []
    for n in ns:
        U = exact_propagator(tfim_hamiltonian(n, J, h), t)
        norms = commutator_norms(n, J, h)
        rows += [_row(n, J, h, t, r, o, U, norms) for o in (1, 2)]
    return rows


def sweep_field(n: int, J: float, hs: Iterable[float], t: float, r: int) -> list[dict]:
    """Error vs transverse field h at fixed J, t and r."""
    rows = []
    for h in hs:
        h = float(h)
        U = exact_propagator(tfim_hamiltonian(n, J, h), t)
        norms = commutator_norms(n, J, h)
        rows += [_row(n, J, h, t, r, o, U, norms) for o in (1, 2)]
    return rows


def loglog_slope(x: Iterable[float], y: Iterable[float]) -> float:
    """Least-squares slope of log(y) against log(x)."""
    x, y = np.asarray(list(x), float), np.asarray(list(y), float)
    if np.any(x <= 0) or np.any(y <= 0):
        raise ValueError("log-log slope needs strictly positive data")
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def trajectory(
    n: int,
    J: float,
    h: float,
    dt: float,
    n_steps: int,
    order: int,
    psi0: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Quench dynamics of m_z = (1/N) sum_i <Z_i> on the grid t_k = k dt, k = 0..n_steps.

    Default initial state |00...0> (all spins up, m_z = 1). Returns exact and
    Trotter m_z, the observable error |m_trot - m_exact|, the state error
    ||psi_trot - psi_exact|| and the worst-case operator error ||U(t_k) - S^k||.
    """
    if psi0 is None:
        psi0 = np.zeros(2**n, dtype=np.complex128)
        psi0[0] = 1.0
    H = tfim_hamiltonian(n, J, h)
    eigvals, V = np.linalg.eigh(H)
    coeffs = V.conj().T @ psi0
    S = trotter_propagator(n, J, h, dt, 1, order)
    mz = magnetization_z(n)

    times = dt * np.arange(n_steps + 1)
    out = {k: np.empty(n_steps + 1) for k in ("m_exact", "m_trotter", "state_error", "op_error")}
    psi = np.asarray(psi0, dtype=np.complex128)
    Sk = np.eye(2**n, dtype=np.complex128)
    for k, t in enumerate(times):
        phase = np.exp(-1j * eigvals * t)
        psi_exact = V @ (phase * coeffs)
        out["m_exact"][k] = expectation_diagonal(psi_exact, mz)
        out["m_trotter"][k] = expectation_diagonal(psi, mz)
        out["state_error"][k] = state_error(psi, psi_exact)
        out["op_error"][k] = operator_error(Sk, (V * phase) @ V.conj().T)
        psi = trotter_evolve(psi, n, J, h, dt, 1, order)
        Sk = S @ Sk
    out["obs_error"] = np.abs(out["m_trotter"] - out["m_exact"])
    out["t"] = times
    return out
