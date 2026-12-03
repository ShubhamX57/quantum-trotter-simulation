import numpy as np
import pytest
from scipy.linalg import expm

from quantum_trotter import exact_evolve, exact_propagator, tfim_hamiltonian


@pytest.fixture
def H():
    return tfim_hamiltonian(4, J=1.0, h=0.7)


def test_matches_scipy_expm(H):
    for t in [0.0, 0.3, 1.0, 5.0]:
        np.testing.assert_allclose(exact_propagator(H, t), expm(-1j * H * t), atol=1e-11)


def test_identity_at_time_zero(H):
    np.testing.assert_allclose(exact_propagator(H, 0.0), np.eye(H.shape[0]), atol=1e-13)


@pytest.mark.parametrize("t", [0.1, 2.0, -1.5])
def test_unitarity(H, t):
    U = exact_propagator(H, t)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(H.shape[0]), atol=1e-12)


def test_group_property(H):
    # U(t1) U(t2) = U(t1 + t2), and U(-t) = U(t)^dagger.
    U1, U2 = exact_propagator(H, 0.4), exact_propagator(H, 1.1)
    np.testing.assert_allclose(U1 @ U2, exact_propagator(H, 1.5), atol=1e-12)
    np.testing.assert_allclose(exact_propagator(H, -0.4), U1.conj().T, atol=1e-12)


def test_state_evolution_matches_propagator_and_conserves_norm(H):
    rng = np.random.default_rng(1234)
    psi0 = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi0 /= np.linalg.norm(psi0)
    psi_t = exact_evolve(H, psi0, 2.5)
    np.testing.assert_allclose(psi_t, exact_propagator(H, 2.5) @ psi0, atol=1e-12)
    assert abs(np.linalg.norm(psi_t) - 1) < 1e-13


def test_eigenstate_only_acquires_phase(H):
    eigvals, V = np.linalg.eigh(H)
    t = 1.7
    psi_t = exact_evolve(H, V[:, 0], t)
    np.testing.assert_allclose(psi_t, np.exp(-1j * eigvals[0] * t) * V[:, 0], atol=1e-12)


def test_rejects_non_hermitian_and_bad_inputs(H):
    with pytest.raises(ValueError):
        exact_propagator(H + 1e-3j * np.eye(H.shape[0]), 1.0)
    with pytest.raises(ValueError):
        exact_propagator(H, np.nan)
    with pytest.raises(ValueError):
        exact_evolve(H, np.ones(8), 1.0)
