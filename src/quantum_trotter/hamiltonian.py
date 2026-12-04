"""Transverse-field Ising model (TFIM) Hamiltonian on an open chain.

    H = H_A + H_B,   H_A = -J sum_{i=0}^{N-2} Z_i Z_{i+1},   H_B = -h sum_{i=0}^{N-1} X_i

Conventions
-----------
* hbar = 1, so time is measured in units of inverse energy.
* J and h are real, which makes H Hermitian.
* Qubit ordering is "big-endian": qubit 0 is the leftmost Kronecker factor,
  i.e. the most significant bit of the basis-state index. Basis state k
  corresponds to the bit string b_0 b_1 ... b_{N-1} of k, and the Z
  eigenvalue on qubit i is z_i = 1 - 2 b_i. Qiskit uses the opposite
  (little-endian) convention; see ``circuits.py`` once it exists.
"""

from __future__ import annotations

import math
from functools import reduce

import numpy as np
from numpy.typing import NDArray

ComplexArray = NDArray[np.complex128]
FloatArray = NDArray[np.float64]

PAULI_I: ComplexArray = np.eye(2, dtype=np.complex128)
PAULI_X: ComplexArray = np.array([[0, 1], [1, 0]], dtype=np.complex128)
PAULI_Z: ComplexArray = np.array([[1, 0], [0, -1]], dtype=np.complex128)

#: Dense matrices above this size are refused to avoid accidental huge allocations.
MAX_DENSE_QUBITS = 12


def validate_parameters(n_qubits: int, J: float = 0.0, h: float = 0.0) -> None:
    """Raise ``ValueError``/``TypeError`` for unusable model parameters."""
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, (int, np.integer)):
        raise TypeError(f"n_qubits must be an integer, got {type(n_qubits).__name__}")
    if n_qubits < 2:
        raise ValueError(f"n_qubits must be >= 2 for a chain with a bond, got {n_qubits}")
    for name, value in (("J", J), ("h", h)):
        if isinstance(value, complex) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite real number, got {value!r}")


def _check_dense_size(n_qubits: int) -> None:
    if n_qubits > MAX_DENSE_QUBITS:
        raise ValueError(
            f"Refusing to build a dense {2**n_qubits}x{2**n_qubits} matrix "
            f"(n_qubits={n_qubits} > {MAX_DENSE_QUBITS})."
        )


def single_site_operator(op: ComplexArray, site: int, n_qubits: int) -> ComplexArray:
    """Return I x ... x op x ... x I with ``op`` acting on qubit ``site``."""
    if not 0 <= site < n_qubits:
        raise ValueError(f"site must be in [0, {n_qubits - 1}], got {site}")
    _check_dense_size(n_qubits)
    factors = [PAULI_I] * n_qubits
    factors[site] = op
    return reduce(np.kron, factors)


def z_eigenvalues(n_qubits: int) -> NDArray[np.int8]:
    """Array ``z[k, i]`` = Z eigenvalue (+1/-1) of qubit ``i`` in basis state ``k``.

    Vectorised bit extraction: qubit i is bit (N - 1 - i) of the index k.
    """
    k = np.arange(2**n_qubits)[:, None]
    shifts = np.arange(n_qubits - 1, -1, -1)[None, :]
    bits = (k >> shifts) & 1
    return (1 - 2 * bits).astype(np.int8)


def zz_bond_sum(n_qubits: int) -> FloatArray:
    """Diagonal of sum_i Z_i Z_{i+1} (open chain), length 2**n_qubits."""
    z = z_eigenvalues(n_qubits).astype(np.float64)
    return np.sum(z[:, :-1] * z[:, 1:], axis=1)


def ising_terms(n_qubits: int, J: float, h: float) -> tuple[ComplexArray, ComplexArray]:
    """Return the dense matrices (H_A, H_B) of the TFIM split.

    H_A is built directly as a diagonal matrix (all its terms are diagonal);
    H_B is built from Kronecker products. They are constructed independently
    so that tests can cross-check one route against the other.
    """
    validate_parameters(n_qubits, J, h)
    _check_dense_size(n_qubits)
    H_A = np.diag(-J * zz_bond_sum(n_qubits)).astype(np.complex128)
    H_B = -h * sum(single_site_operator(PAULI_X, i, n_qubits) for i in range(n_qubits))
    return H_A, np.asarray(H_B, dtype=np.complex128)


def tfim_hamiltonian(n_qubits: int, J: float, h: float) -> ComplexArray:
    """Dense TFIM Hamiltonian H = H_A + H_B, shape (2**N, 2**N)."""
    H_A, H_B = ising_terms(n_qubits, J, h)
    return H_A + H_B


def magnetization_z(n_qubits: int) -> FloatArray:
    """Diagonal of m_z = (1/N) sum_i Z_i, the average z-magnetisation (norm 1)."""
    return z_eigenvalues(n_qubits).astype(np.float64).mean(axis=1)
