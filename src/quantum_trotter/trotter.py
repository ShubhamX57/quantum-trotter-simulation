"""First- and second-order Trotter-Suzuki product formulas for the TFIM.

    first order :  U(t) ~ [ e^{-i H_A dt} e^{-i H_B dt} ]^r
    second order:  U(t) ~ [ e^{-i H_A dt/2} e^{-i H_B dt} e^{-i H_A dt/2} ]^r
with dt = t / r. In a product of operators the RIGHTMOST factor acts first,
so a first-order step applies e^{-i H_B dt} to the state before e^{-i H_A dt}.

Neither factor needs a matrix exponential:
* H_A is diagonal, so e^{-i H_A dt} multiplies amplitude k by
  exp(+i J dt sum_i z_i z_{i+1}).
* H_B = -h sum_i X_i is a sum of commuting single-qubit terms, so
  e^{-i H_B dt} = prod_i (cos(h dt) I + i sin(h dt) X_i), using X^2 = I.
Each factor costs O(N 2^N) on a statevector instead of O(4^N) for a dense
matrix-vector product.

Fourth order (Suzuki's recursion):
    S4(dt) = S2(p dt) S2(p dt) S2((1 - 4p) dt) S2(p dt) S2(p dt),  p = 1 / (4 - 4^{1/3})
The coefficients sum to 1 and are chosen so the dt^3 error terms of the five S2
factors cancel. Note 1 - 4p < 0: the middle factor runs BACKWARDS in time.
Each fourth-order step costs five second-order steps.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from .hamiltonian import ComplexArray, validate_parameters, zz_bond_sum


def _as_tensor(states: ComplexArray, n_qubits: int) -> tuple[ComplexArray, tuple[int, ...]]:
    """Reshape (2^N,) or (2^N, m) into (2,)*N [+ (m,)] for per-qubit operations."""
    states = np.asarray(states, dtype=np.complex128)
    if states.shape[0] != 2**n_qubits or states.ndim not in (1, 2):
        raise ValueError(
            f"states must have shape (2**n_qubits,) or (2**n_qubits, m); got {states.shape}"
        )
    return states.reshape((2,) * n_qubits + states.shape[1:]), states.shape


def apply_zz_phase(states: ComplexArray, n_qubits: int, J: float, dt: float) -> ComplexArray:
    """Apply e^{-i H_A dt} with H_A = -J sum Z_i Z_{i+1} (elementwise phase)."""
    phase = np.exp(1j * J * dt * zz_bond_sum(n_qubits))
    states = np.asarray(states, dtype=np.complex128)
    return phase * states if states.ndim == 1 else phase[:, None] * states


def apply_x_field(states: ComplexArray, n_qubits: int, h: float, dt: float) -> ComplexArray:
    """Apply e^{-i H_B dt} with H_B = -h sum X_i, one qubit (tensor axis) at a time.

    X on qubit i swaps the two slices of tensor axis i, i.e. ``np.flip`` on that axis.
    """
    psi, shape = _as_tensor(states, n_qubits)
    c, s = np.cos(h * dt), np.sin(h * dt)
    for axis in range(n_qubits):
        psi = c * psi + 1j * s * np.flip(psi, axis=axis)
    return psi.reshape(shape)


def suzuki4_coefficients() -> tuple[float, float, float, float, float]:
    """Time fractions of the five S2 factors in one fourth-order Suzuki step."""
    p = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))
    return (p, p, 1.0 - 4.0 * p, p, p)


def _strang(psi: ComplexArray, n_qubits: int, J: float, h: float, dt: float) -> ComplexArray:
    psi = apply_zz_phase(psi, n_qubits, J, dt / 2)
    psi = apply_x_field(psi, n_qubits, h, dt)
    return apply_zz_phase(psi, n_qubits, J, dt / 2)


def trotter_evolve(
    psi0: ComplexArray,
    n_qubits: int,
    J: float,
    h: float,
    t: float,
    r: int,
    order: Literal[1, 2, 4] = 1,
) -> ComplexArray:
    """Evolve ``psi0`` (or the columns of a (2^N, m) array) with r Trotter steps."""
    validate_parameters(n_qubits, J, h)
    if isinstance(r, bool) or not isinstance(r, (int, np.integer)) or r < 1:
        raise ValueError(f"r must be a positive integer, got {r!r}")
    if order not in (1, 2, 4):
        raise ValueError(f"order must be 1, 2 or 4, got {order!r}")
    if not np.isfinite(t):
        raise ValueError(f"t must be finite, got {t!r}")

    dt = t / r
    psi = np.asarray(psi0, dtype=np.complex128).copy()
    for _ in range(r):
        if order == 1:
            psi = apply_x_field(psi, n_qubits, h, dt)
            psi = apply_zz_phase(psi, n_qubits, J, dt)
        elif order == 2:
            psi = _strang(psi, n_qubits, J, h, dt)
        else:
            for c in suzuki4_coefficients():
                psi = _strang(psi, n_qubits, J, h, c * dt)
    return psi


def trotter_propagator(
    n_qubits: int, J: float, h: float, t: float, r: int, order: Literal[1, 2, 4] = 1
) -> ComplexArray:
    """Dense Trotter unitary, obtained by evolving every basis vector (small N only)."""
    return trotter_evolve(np.eye(2**n_qubits, dtype=np.complex128), n_qubits, J, h, t, r, order)
