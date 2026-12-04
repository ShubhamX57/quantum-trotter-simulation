import numpy as np
import pytest
from scipy.linalg import expm

from quantum_trotter import (
    exact_propagator,
    ising_terms,
    operator_error,
    tfim_hamiltonian,
    trotter_evolve,
    trotter_propagator,
)
from quantum_trotter.trotter import apply_x_field, apply_zz_phase


def random_state(n, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return v / np.linalg.norm(v)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_structured_factors_match_dense_expm(n):
    # Cross-check the cheap factor implementations against expm of dense H_A, H_B.
    J, h, dt = 0.9, 1.4, 0.37
    H_A, H_B = ising_terms(n, J, h)
    psi = random_state(n)
    np.testing.assert_allclose(
        apply_zz_phase(psi, n, J, dt), expm(-1j * H_A * dt) @ psi, atol=1e-12
    )
    np.testing.assert_allclose(apply_x_field(psi, n, h, dt), expm(-1j * H_B * dt) @ psi, atol=1e-12)


def test_single_step_operator_ordering():
    n, J, h, t = 3, 1.0, 0.6, 0.8
    H_A, H_B = ising_terms(n, J, h)
    A, B = expm(-1j * H_A * t), expm(-1j * H_B * t)
    A_half = expm(-1j * H_A * t / 2)
    np.testing.assert_allclose(trotter_propagator(n, J, h, t, 1, order=1), A @ B, atol=1e-12)
    np.testing.assert_allclose(
        trotter_propagator(n, J, h, t, 1, order=2), A_half @ B @ A_half, atol=1e-12
    )


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("J, h", [(0.0, 1.1), (1.3, 0.0)])
def test_commuting_limits_are_exact_for_any_r(order, J, h):
    # If one part vanishes, [H_A, H_B] = 0 and the product formula is exact even at r = 1.
    n, t = 4, 2.3
    U_exact = exact_propagator(tfim_hamiltonian(n, J, h), t)
    assert operator_error(trotter_propagator(n, J, h, t, 1, order), U_exact) < 1e-12


@pytest.mark.parametrize("order", [1, 2])
def test_unitarity_and_norm(order):
    n = 4
    U = trotter_propagator(n, 1.0, 0.8, 1.5, 7, order)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(2**n), atol=1e-12)
    psi = trotter_evolve(random_state(n), n, 1.0, 0.8, 1.5, 7, order)
    assert abs(np.linalg.norm(psi) - 1) < 1e-13


@pytest.mark.parametrize("order, expected_slope", [(1, -1.0), (2, -2.0)])
def test_convergence_order(order, expected_slope):
    n, J, h, t = 4, 1.0, 0.7, 1.0
    U_exact = exact_propagator(tfim_hamiltonian(n, J, h), t)
    rs = np.array([16, 32, 64, 128])
    errs = [operator_error(trotter_propagator(n, J, h, t, int(r), order), U_exact) for r in rs]
    slope = np.polyfit(np.log(rs), np.log(errs), 1)[0]
    assert abs(slope - expected_slope) < 0.1, slope


def test_second_order_beats_first_order():
    n, J, h, t, r = 4, 1.0, 0.7, 1.0, 20
    U_exact = exact_propagator(tfim_hamiltonian(n, J, h), t)
    e1 = operator_error(trotter_propagator(n, J, h, t, r, 1), U_exact)
    e2 = operator_error(trotter_propagator(n, J, h, t, r, 2), U_exact)
    assert e2 < e1 / 10


def test_first_order_error_bounded_by_commutator():
    # Known bound for first-order Lie-Trotter: ||U - U_r|| <= t^2 ||[H_A, H_B]|| / (2r).
    n, J, h, t = 4, 1.0, 0.7, 1.0
    H_A, H_B = ising_terms(n, J, h)
    comm = np.linalg.norm(H_A @ H_B - H_B @ H_A, ord=2)
    U_exact = exact_propagator(H_A + H_B, t)
    for r in [1, 4, 32]:
        err = operator_error(trotter_propagator(n, J, h, t, r, 1), U_exact)
        assert err <= t**2 * comm / (2 * r) + 1e-12


@pytest.mark.parametrize("r", [0, -3, 2.5, True])
def test_invalid_r(r):
    with pytest.raises(ValueError):
        trotter_evolve(random_state(2), 2, 1.0, 1.0, 1.0, r)


def test_invalid_order_and_shape():
    with pytest.raises(ValueError):
        trotter_evolve(random_state(2), 2, 1.0, 1.0, 1.0, 4, order=3)
    with pytest.raises(ValueError):
        trotter_evolve(random_state(2), 2, 1.0, 1.0, 1.0, 4, order=6)
    with pytest.raises(ValueError):
        trotter_evolve(random_state(3), 2, 1.0, 1.0, 1.0, 4)


def test_suzuki4_coefficients():
    from quantum_trotter.trotter import suzuki4_coefficients

    c = suzuki4_coefficients()
    assert sum(c) == pytest.approx(1.0, abs=1e-15)
    assert c[2] < 0  # the middle sub-step runs backwards in time
    # Third-order condition: sum of c_k^3 vanishes, cancelling the dt^3 error.
    assert sum(x**3 for x in c) == pytest.approx(0.0, abs=1e-14)


def test_fourth_order_convergence_and_unitarity():
    n, J, h, t = 4, 1.0, 0.7, 1.0
    U_exact = exact_propagator(tfim_hamiltonian(n, J, h), t)
    rs = np.array([2, 4, 8, 16])
    errs = [operator_error(trotter_propagator(n, J, h, t, int(r), 4), U_exact) for r in rs]
    slope = np.polyfit(np.log(rs), np.log(errs), 1)[0]
    assert abs(slope + 4.0) < 0.15, slope
    U4 = trotter_propagator(n, J, h, t, 3, 4)
    np.testing.assert_allclose(U4.conj().T @ U4, np.eye(2**n), atol=1e-12)


def test_fourth_order_exact_when_terms_commute():
    n, t = 3, 2.0
    for J, h in [(0.0, 1.0), (1.0, 0.0)]:
        U_exact = exact_propagator(tfim_hamiltonian(n, J, h), t)
        assert operator_error(trotter_propagator(n, J, h, t, 1, 4), U_exact) < 1e-12
