"""Commutator-scaling error bounds for the two-term product formulas.

For H = A + B and r steps of size dt = t / r:

* First order (Lie-Trotter), S1(dt) = e^{-iA dt} e^{-iB dt}:
      || e^{-iHt} - S1(dt)^r || <= t^2 / (2 r) * ||[A, B]||

* Second order (Strang), S2(dt) = e^{-iA dt/2} e^{-iB dt} e^{-iA dt/2}:
      || e^{-iHt} - S2(dt)^r || <= t^3 / r^2 * ( ||[B,[B,A]]|| / 12 + ||[A,[A,B]]|| / 24 )

These are the commutator-scaling bounds discussed in Childs, Su, Tran, Wiebe and
Zhu, "Theory of Trotter Error with Commutator Scaling", Phys. Rev. X 11, 011020
(2021), arXiv:1912.08854. The norms are spectral norms. The coefficients are
checked numerically in ``tests/test_bounds.py``: one step's error divided by
dt^2 (first order) or dt^3 (second order) converges to the leading-order
commutator term as dt -> 0, and the global error never exceeds the bound.

All functions here use dense matrices, so they are for small N only.
"""

from __future__ import annotations

import numpy as np

from .hamiltonian import ComplexArray, ising_terms


def commutator(X: ComplexArray, Y: ComplexArray) -> ComplexArray:
    """[X, Y] = XY - YX."""
    return X @ Y - Y @ X


def spectral_norm(M: ComplexArray) -> float:
    """Largest singular value ||M||_2."""
    return float(np.linalg.norm(M, ord=2))


def commutator_norms(n_qubits: int, J: float, h: float) -> dict[str, float]:
    """Spectral norms of [A,B], [A,[A,B]] and [B,[B,A]] for the TFIM split."""
    A, B = ising_terms(n_qubits, J, h)
    AB = commutator(A, B)
    return {
        "AB": spectral_norm(AB),
        "AAB": spectral_norm(commutator(A, AB)),
        "BBA": spectral_norm(commutator(B, -AB)),
    }


def trotter_error_bound(
    n_qubits: int, J: float, h: float, t: float, r: int, order: int, norms: dict | None = None
) -> float:
    """Commutator bound on the operator-norm Trotter error (see module docstring)."""
    if r < 1:
        raise ValueError(f"r must be >= 1, got {r}")
    norms = norms if norms is not None else commutator_norms(n_qubits, J, h)
    if order == 1:
        return t**2 / (2 * r) * norms["AB"]
    if order == 2:
        return abs(t) ** 3 / r**2 * (norms["BBA"] / 12 + norms["AAB"] / 24)
    raise ValueError(f"bounds are implemented for orders 1 and 2 only, got {order!r}")
