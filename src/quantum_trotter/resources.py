"""Resource estimates: Trotter steps and gates needed to reach a target accuracy.

Question: to simulate e^{-iHt} to operator-norm error at most eps, how many
Trotter steps r, and hence how many two-qubit (RZZ) gates, are needed?

Two answers are compared:

* **Bound-based** (what you can promise before running anything): invert the
  commutator bounds of ``bounds.py`` in closed form,
      first order:  r = ceil( t^2 ||[A,B]|| / (2 eps) )
      second order: r = ceil( sqrt( t^3 (||[B,[B,A]]||/12 + ||[A,[A,B]]||/24) / eps ) )
* **Empirical** (what this instance actually needs): the smallest r whose
  measured error is <= eps, found by doubling and then bisection. Bisection
  assumes the error decreases monotonically in r, which holds in the asymptotic
  regime but is not guaranteed for very small r; the result is checked by the
  caller's tests rather than assumed.

The empirical search needs S(dt)^r for many r. The one-step unitary S is
normal, so its complex Schur form is diagonal: S = Z diag(lambda) Z^dagger, and
S^r = Z diag(lambda^r) Z^dagger costs one matrix product per r instead of r
products. Dense, so small N only.

Gate counts per circuit (brickwork layout from ``circuits.py``):
    first order:              r N RX,  r (N-1) RZZ
    second order:             r N RX,  2 r (N-1) RZZ
    second order, merged:     r N RX,  (r+1)(N-1) RZZ
    fourth order:             5 r N RX, 10 r (N-1) RZZ
    fourth order, merged:     5 r N RX, (5r+1)(N-1) RZZ

``bound_steps`` covers orders 1 and 2 only; for order 4 use ``empirical_steps``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import schur

from .bounds import commutator_norms
from .exact import exact_propagator
from .hamiltonian import ComplexArray, tfim_hamiltonian
from .metrics import operator_error
from .trotter import trotter_propagator


def bound_steps(n_qubits: int, J: float, h: float, t: float, eps: float, order: int) -> int:
    """Smallest r for which the commutator bound guarantees error <= eps."""
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    norms = commutator_norms(n_qubits, J, h)
    if order == 1:
        r = t**2 * norms["AB"] / (2 * eps)
    elif order == 2:
        r = math.sqrt(abs(t) ** 3 * (norms["BBA"] / 12 + norms["AAB"] / 24) / eps)
    else:
        raise ValueError(f"order must be 1 or 2, got {order!r}")
    return max(1, math.ceil(r))


class _StepPower:
    """Evaluate ||U_exact - S(t/r)^r|| quickly for many r via a diagonal Schur form."""

    def __init__(self, n_qubits: int, J: float, h: float, t: float, order: int) -> None:
        self.args = (n_qubits, J, h, t, order)
        self.U = exact_propagator(tfim_hamiltonian(n_qubits, J, h), t)
        self._cache: dict[int, float] = {}

    def error(self, r: int) -> float:
        if r not in self._cache:
            n, J, h, t, order = self.args
            S = trotter_propagator(n, J, h, t / r, 1, order)  # one step of size t/r
            T, Z = schur(S, output="complex")
            Sr = (Z * np.diag(T) ** r) @ Z.conj().T
            self._cache[r] = operator_error(Sr, self.U)
        return self._cache[r]


def empirical_steps(
    n_qubits: int, J: float, h: float, t: float, eps: float, order: int, r_max: int = 2**22
) -> int:
    """Smallest r with measured operator-norm error <= eps (doubling + bisection)."""
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")
    f = _StepPower(n_qubits, J, h, t, order)
    hi = 1
    while f.error(hi) > eps:
        hi *= 2
        if hi > r_max:
            raise RuntimeError(f"no r <= {r_max} reaches eps={eps}")
    lo = hi // 2  # error(lo) > eps, or lo == 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if f.error(mid) <= eps:
            hi = mid
        else:
            lo = mid
    return hi


def gate_count(n_qubits: int, r: int, order: int, merged: bool = False) -> dict[str, int]:
    """RX and RZZ counts for r steps (matches ``circuits.trotter_circuit``)."""
    n_bonds = n_qubits - 1
    if order == 1:
        return {"rx": r * n_qubits, "rzz": r * n_bonds}
    if order == 2:
        rzz = (r + 1) * n_bonds if merged else 2 * r * n_bonds
        return {"rx": r * n_qubits, "rzz": rzz}
    if order == 4:  # five Strang sub-steps per step
        rzz = (5 * r + 1) * n_bonds if merged else 10 * r * n_bonds
        return {"rx": 5 * r * n_qubits, "rzz": rzz}
    raise ValueError(f"order must be 1, 2 or 4, got {order!r}")


def step_power_error(n_qubits: int, J: float, h: float, t: float, r: int, order: int) -> float:
    """Public wrapper used in tests to cross-check the Schur shortcut."""
    return _StepPower(n_qubits, J, h, t, order).error(r)


def direct_error(n_qubits: int, J: float, h: float, t: float, r: int, order: int) -> float:
    """Reference: error from explicitly applying r steps (slow for large r)."""
    U: ComplexArray = exact_propagator(tfim_hamiltonian(n_qubits, J, h), t)
    return operator_error(trotter_propagator(n_qubits, J, h, t, r, order), U)
