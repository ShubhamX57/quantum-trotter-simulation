"""Qiskit circuits for first-, second- and fourth-order Trotterised TFIM evolution.

Gate mapping (Qiskit definitions: RX(theta) = exp(-i theta X / 2),
RZZ(theta) = exp(-i theta Z x Z / 2)):

* e^{-i H_A dt} = prod_i exp(+i J dt Z_i Z_{i+1})  ->  RZZ(theta = -2 J dt) on (i, i+1)
* e^{-i H_B dt} = prod_i exp(+i h dt X_i)          ->  RX(theta = -2 h dt) on i

Circuits apply gates left to right in time, so the operator product
A B (B acts first) is drawn as B then A.

Qubit ordering
--------------
The NumPy code (``hamiltonian.py``) treats qubit 0 as the MOST significant bit
of the basis index. Qiskit treats qubit 0 as the LEAST significant bit.
We build circuits with Qiskit qubit i == model site i, so a statevector must
have its qubit order reversed when it crosses between the two conventions
(``to_qiskit_order`` / ``from_qiskit_order``). Caution: the open TFIM chain
is mirror symmetric, so the bit reversal commutes with its evolution and
forgetting the conversion gives the right answer here for ANY state. The bug
would only surface for a non-symmetric model (e.g. site-dependent fields) or a
site-resolved observable, which is why the tests check ordering separately.

This module is the only one that imports Qiskit; the exact reference and the
NumPy Trotter implementation are independent of it.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

from .hamiltonian import ComplexArray, validate_parameters
from .trotter import suzuki4_coefficients


def _reverse_qubit_order(psi: ComplexArray, n_qubits: int) -> ComplexArray:
    psi = np.asarray(psi, dtype=np.complex128)
    if psi.shape != (2**n_qubits,):
        raise ValueError(f"expected shape ({2**n_qubits},), got {psi.shape}")
    return psi.reshape((2,) * n_qubits).transpose(tuple(range(n_qubits - 1, -1, -1))).ravel()


def to_qiskit_order(psi: ComplexArray, n_qubits: int) -> ComplexArray:
    """Convert a big-endian (qubit 0 = MSB) vector to Qiskit's little-endian order."""
    return _reverse_qubit_order(psi, n_qubits)


def from_qiskit_order(psi: ComplexArray, n_qubits: int) -> ComplexArray:
    """Inverse of :func:`to_qiskit_order` (bit reversal is its own inverse)."""
    return _reverse_qubit_order(psi, n_qubits)


def _zz_layer(qc: QuantumCircuit, J: float, dt: float) -> None:
    """Even bonds (0,1),(2,3),... then odd bonds (1,2),(3,4),...

    All ZZ terms commute, so any order is exact. Bonds in the same parity class
    share no qubit and run in parallel, giving depth 2 per layer independent of N.
    The naive order (0,1),(1,2),(2,3),... forms a staircase of depth N - 1.
    """
    for start in (0, 1):
        for i in range(start, qc.num_qubits - 1, 2):
            qc.rzz(-2.0 * J * dt, i, i + 1)


def _x_layer(qc: QuantumCircuit, h: float, dt: float) -> None:
    for i in range(qc.num_qubits):
        qc.rx(-2.0 * h * dt, i)


def trotter_circuit(
    n_qubits: int,
    J: float,
    h: float,
    t: float,
    r: int,
    order: Literal[1, 2, 4] = 1,
    merge_half_steps: bool = False,
) -> QuantumCircuit:
    """Circuit implementing r Trotter steps of size dt = t / r (no initial-state prep).

    ``merge_half_steps`` (second order only): the trailing e^{-iA dt/2} of one step
    and the leading e^{-iA dt/2} of the next are exponentials of the SAME operator,
    so they combine exactly into e^{-iA dt}. This removes r - 1 ZZ layers:
        A/2 B A/2 . A/2 B A/2 ...  ->  A/2 B A B A ... B A/2.
    The unitary is unchanged; only the gate count and depth fall.

    Order 4 applies five second-order sub-steps per step (``suzuki4_coefficients``);
    with ``merge_half_steps`` all adjacent ZZ half-layers are merged, as for order 2.
    """
    validate_parameters(n_qubits, J, h)
    if isinstance(r, bool) or not isinstance(r, (int, np.integer)) or r < 1:
        raise ValueError(f"r must be a positive integer, got {r!r}")
    if order not in (1, 2, 4):
        raise ValueError(f"order must be 1, 2 or 4, got {order!r}")
    if not np.isfinite(t):
        raise ValueError(f"t must be finite, got {t!r}")

    dt = t / r
    qc = QuantumCircuit(n_qubits, name=f"trotter{order}_r{r}")
    if order == 4:
        # Sequence of Strang sub-steps; each contributes ZZ(c/2) X(c) ZZ(c/2).
        subs = [c * dt for _ in range(r) for c in suzuki4_coefficients()]
        if not merge_half_steps:
            for d in subs:
                _zz_layer(qc, J, d / 2)
                _x_layer(qc, h, d)
                _zz_layer(qc, J, d / 2)
            return qc
        _zz_layer(qc, J, subs[0] / 2)
        for k, d in enumerate(subs):
            _x_layer(qc, h, d)
            nxt = subs[k + 1] / 2 if k + 1 < len(subs) else 0.0
            _zz_layer(qc, J, d / 2 + nxt)
        return qc
    if order == 2 and merge_half_steps:
        _zz_layer(qc, J, dt / 2)
        for step in range(r):
            _x_layer(qc, h, dt)
            _zz_layer(qc, J, dt if step < r - 1 else dt / 2)
        return qc
    for _ in range(r):
        if order == 1:
            _x_layer(qc, h, dt)  # B acts first ...
            _zz_layer(qc, J, dt)  # ... then A:  U_step = A B
        else:
            _zz_layer(qc, J, dt / 2)
            _x_layer(qc, h, dt)
            _zz_layer(qc, J, dt / 2)
    return qc


def qiskit_evolve(
    psi0: ComplexArray,
    n_qubits: int,
    J: float,
    h: float,
    t: float,
    r: int,
    order: Literal[1, 2, 4] = 1,
) -> ComplexArray:
    """Evolve a big-endian NumPy state with the Qiskit circuit; return big-endian."""
    qc = trotter_circuit(n_qubits, J, h, t, r, order)
    out = Statevector(to_qiskit_order(psi0, n_qubits)).evolve(qc)
    return from_qiskit_order(out.data, n_qubits)


def tfim_pauli_op(n_qubits: int, J: float, h: float) -> SparsePauliOp:
    """TFIM Hamiltonian as a Qiskit SparsePauliOp, ZZ terms first then X terms.

    Qiskit Pauli labels are written with qubit 0 on the RIGHT, so site i maps to
    the label index n - 1 - i; ``from_sparse_list`` takes qubit indices directly
    and avoids hand-writing labels.
    """
    validate_parameters(n_qubits, J, h)
    terms = [("ZZ", [i, i + 1], -J) for i in range(n_qubits - 1)]
    terms += [("X", [i], -h) for i in range(n_qubits)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n_qubits)


def gate_counts(qc: QuantumCircuit) -> dict[str, int]:
    """Gate counts by name plus the circuit depth (key ``"depth"``)."""
    counts = {name: int(c) for name, c in qc.count_ops().items()}
    counts["depth"] = int(qc.depth())
    return counts
