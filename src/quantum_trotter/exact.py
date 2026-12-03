"""Exact time evolution U(t) = exp(-iHt) via the spectral theorem.

For Hermitian H = V diag(lambda) V^dagger,
    U(t) = V diag(exp(-i lambda t)) V^dagger.
One eigendecomposition (O(d^3), d = 2^N) then gives U(t) for any t, which is
why this route is preferred over calling ``expm`` once per time point.
"""

from __future__ import annotations

import numpy as np

from .hamiltonian import ComplexArray


def _check_hermitian(H: ComplexArray, atol: float = 1e-12) -> None:
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"H must be a square matrix, got shape {H.shape}")
    if not np.allclose(H, H.conj().T, atol=atol, rtol=0.0):
        raise ValueError("H is not Hermitian; exp(-iHt) would not be unitary")


def _check_time(t: float) -> None:
    if not np.isfinite(t):
        raise ValueError(f"t must be finite, got {t!r}")


def exact_propagator(H: ComplexArray, t: float) -> ComplexArray:
    """Return the dense unitary exp(-iHt) using ``numpy.linalg.eigh``."""
    _check_hermitian(H)
    _check_time(t)
    eigvals, V = np.linalg.eigh(H)
    return (V * np.exp(-1j * eigvals * t)) @ V.conj().T


def exact_evolve(H: ComplexArray, psi0: ComplexArray, t: float) -> ComplexArray:
    """Return exp(-iHt) psi0 without forming U: expand psi0 in the eigenbasis."""
    _check_hermitian(H)
    _check_time(t)
    psi0 = np.asarray(psi0, dtype=np.complex128)
    if psi0.shape != (H.shape[0],):
        raise ValueError(f"psi0 must have shape ({H.shape[0]},), got {psi0.shape}")
    eigvals, V = np.linalg.eigh(H)
    coeffs = V.conj().T @ psi0
    return V @ (np.exp(-1j * eigvals * t) * coeffs)
