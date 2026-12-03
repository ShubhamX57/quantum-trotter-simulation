from math import comb

import numpy as np
import pytest

from quantum_trotter.hamiltonian import (
    PAULI_X,
    PAULI_Z,
    ising_terms,
    single_site_operator,
    tfim_hamiltonian,
    z_eigenvalues,
    zz_bond_sum,
)


def commutator(A, B):
    return A @ B - B @ A


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_shape_and_hermiticity(n):
    H = tfim_hamiltonian(n, J=0.7, h=1.3)
    assert H.shape == (2**n, 2**n)
    np.testing.assert_allclose(H, H.conj().T, atol=0)


def test_two_qubit_matrix_matches_hand_derivation():
    J, h = 0.8, 0.3
    expected = np.array(
        [
            [-J, -h, -h, 0],
            [-h, J, 0, -h],
            [-h, 0, J, -h],
            [0, -h, -h, -J],
        ],
        dtype=complex,
    )
    np.testing.assert_allclose(tfim_hamiltonian(2, J, h), expected, atol=1e-15)


def test_qubit_zero_is_most_significant_bit():
    # Z_0 must give -1 on |10> (index 2) and +1 on |01> (index 1).
    Z0 = single_site_operator(PAULI_Z, 0, 2)
    np.testing.assert_allclose(np.diag(Z0).real, [1, 1, -1, -1])
    assert np.array_equal(z_eigenvalues(2)[:, 0], [1, 1, -1, -1])


@pytest.mark.parametrize("n", [2, 3, 5])
def test_diagonal_bond_sum_matches_kronecker_construction(n):
    dense = sum(
        single_site_operator(PAULI_Z, i, n) @ single_site_operator(PAULI_Z, i + 1, n)
        for i in range(n - 1)
    )
    np.testing.assert_allclose(np.diag(dense).real, zz_bond_sum(n))
    np.testing.assert_allclose(dense, np.diag(np.diag(dense)), atol=0)


def test_classical_limit_h_zero():
    n, J = 4, 1.5
    H = tfim_hamiltonian(n, J, 0.0)
    assert np.count_nonzero(H - np.diag(np.diag(H))) == 0
    # Fully aligned states |0000> and |1111> have energy -J (N-1).
    assert np.isclose(H[0, 0].real, -J * (n - 1))
    assert np.isclose(H[-1, -1].real, -J * (n - 1))


@pytest.mark.parametrize("n", [2, 3, 4])
def test_free_spin_limit_j_zero_spectrum(n):
    # Independent spins: energies -h * sum_i x_i with x_i = +-1,
    # i.e. -h (N - 2k) with multiplicity C(N, k).
    h = 0.9
    expected = np.sort(
        np.concatenate([np.full(comb(n, k), -h * (n - 2 * k)) for k in range(n + 1)])
    )
    np.testing.assert_allclose(
        np.linalg.eigvalsh(tfim_hamiltonian(n, 0.0, h)), expected, atol=1e-12
    )


def test_commutation_structure():
    n = 3
    H_A, H_B = ising_terms(n, 1.0, 1.0)
    X = [single_site_operator(PAULI_X, i, n) for i in range(n)]
    ZZ01 = single_site_operator(PAULI_Z, 0, n) @ single_site_operator(PAULI_Z, 1, n)
    ZZ12 = single_site_operator(PAULI_Z, 1, n) @ single_site_operator(PAULI_Z, 2, n)
    assert np.allclose(commutator(ZZ01, ZZ12), 0)
    assert np.allclose(commutator(X[0], X[2]), 0)
    assert not np.allclose(commutator(X[1], ZZ01), 0)
    # X_1 anticommutes with Z_0 Z_1.
    assert np.allclose(X[1] @ ZZ01, -ZZ01 @ X[1])
    assert not np.allclose(commutator(H_A, H_B), 0)


def test_spin_flip_symmetry():
    # P = prod_i X_i commutes with H for any J, h (global Z2 symmetry).
    n = 4
    P = np.eye(2**n)
    for i in range(n):
        P = P @ single_site_operator(PAULI_X, i, n)
    assert np.allclose(commutator(P, tfim_hamiltonian(n, 1.2, 0.4)), 0)


@pytest.mark.parametrize(
    "kwargs, exc",
    [
        ({"n_qubits": 1, "J": 1.0, "h": 1.0}, ValueError),
        ({"n_qubits": 0, "J": 1.0, "h": 1.0}, ValueError),
        ({"n_qubits": 2.0, "J": 1.0, "h": 1.0}, TypeError),
        ({"n_qubits": True, "J": 1.0, "h": 1.0}, TypeError),
        ({"n_qubits": 3, "J": np.nan, "h": 1.0}, ValueError),
        ({"n_qubits": 3, "J": 1.0, "h": np.inf}, ValueError),
        ({"n_qubits": 3, "J": 1j, "h": 1.0}, ValueError),
        ({"n_qubits": 13, "J": 1.0, "h": 1.0}, ValueError),
    ],
)
def test_invalid_inputs(kwargs, exc):
    with pytest.raises(exc):
        tfim_hamiltonian(**kwargs)


def test_single_site_out_of_range():
    with pytest.raises(ValueError):
        single_site_operator(PAULI_X, 3, 3)
