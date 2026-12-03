import numpy as np
import pytest

from quantum_trotter import (
    fidelity,
    norm_deviation,
    operator_error,
    phase_aligned_error,
    state_error,
)


@pytest.fixture
def psi():
    rng = np.random.default_rng(7)
    v = rng.normal(size=8) + 1j * rng.normal(size=8)
    return v / np.linalg.norm(v)


def test_global_phase_is_invisible_to_fidelity_but_not_raw_error(psi):
    phi = np.exp(1j * 0.9) * psi
    assert np.isclose(fidelity(psi, phi), 1.0)
    assert phase_aligned_error(psi, phi) < 1e-7
    assert state_error(psi, phi) > 0.5  # raw distance is NOT phase invariant


def test_phase_aligned_error_matches_brute_force(psi):
    rng = np.random.default_rng(8)
    phi = psi + 0.1 * (rng.normal(size=8) + 1j * rng.normal(size=8))
    phi /= np.linalg.norm(phi)
    phases = np.linspace(0, 2 * np.pi, 20001)
    brute = min(np.linalg.norm(psi - np.exp(1j * a) * phi) for a in phases)
    assert np.isclose(phase_aligned_error(psi, phi), brute, atol=1e-6)


def test_orthogonal_states():
    a, b = np.array([1, 0], complex), np.array([0, 1], complex)
    assert fidelity(a, b) == 0.0
    assert np.isclose(phase_aligned_error(a, b), np.sqrt(2))


def test_norm_deviation(psi):
    assert norm_deviation(psi) < 1e-15
    assert np.isclose(norm_deviation(2 * psi), 1.0)


def test_operator_error_is_spectral_norm():
    U = np.diag([1, 1j, -1]).astype(complex)
    V = np.diag([1, 1j, 1]).astype(complex)
    assert np.isclose(operator_error(U, V), 2.0)


def test_shape_mismatch_raises(psi):
    with pytest.raises(ValueError):
        fidelity(psi, psi[:4])
    with pytest.raises(ValueError):
        operator_error(np.eye(2), np.eye(3))
