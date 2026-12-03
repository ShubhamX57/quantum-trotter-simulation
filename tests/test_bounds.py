import numpy as np
import pytest
from scipy.linalg import expm

from quantum_trotter import exact_propagator, ising_terms, operator_error, trotter_propagator
from quantum_trotter.bounds import commutator, commutator_norms, trotter_error_bound


@pytest.mark.parametrize("n, J, h", [(3, 1.0, 0.7), (4, 0.5, 1.5)])
def test_one_step_error_converges_to_leading_commutator_term(n, J, h):
    # For one step of size dt: ||S1 - U|| / dt^2 -> ||[A,B]|| / 2 and
    # ||S2 - U|| / dt^3 -> ||[B,[B,A]]/12 - [A,[A,B]]/24|| as dt -> 0.
    A, B = ising_terms(n, J, h)
    AB = commutator(A, B)
    lead1 = np.linalg.norm(AB, 2) / 2
    lead2 = np.linalg.norm(commutator(B, -AB) / 12 - commutator(A, AB) / 24, 2)
    dt = 1e-3
    U = exact_propagator(A + B, dt)
    e1 = operator_error(trotter_propagator(n, J, h, dt, 1, 1), U) / dt**2
    e2 = operator_error(trotter_propagator(n, J, h, dt, 1, 2), U) / dt**3
    assert e1 == pytest.approx(lead1, rel=1e-2)
    assert e2 == pytest.approx(lead2, rel=1e-2)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("t", [0.3, 1.0, 4.0])
@pytest.mark.parametrize("r", [1, 5, 40])
def test_global_error_never_exceeds_bound(order, t, r):
    n, J, h = 4, 1.0, 0.8
    U = exact_propagator(sum(ising_terms(n, J, h)), t)
    err = operator_error(trotter_propagator(n, J, h, t, r, order), U)
    assert err <= trotter_error_bound(n, J, h, t, r, order) * (1 + 1e-9)


def test_bound_vanishes_when_terms_commute():
    for J, h in [(0.0, 1.0), (1.0, 0.0)]:
        norms = commutator_norms(4, J, h)
        assert max(norms.values()) < 1e-12


def test_commutator_norms_scale_with_couplings():
    # [A,B] is bilinear in (J, h): doubling both multiplies ||[A,B]|| by 4.
    base, scaled = commutator_norms(4, 0.7, 0.4)["AB"], commutator_norms(4, 1.4, 0.8)["AB"]
    assert scaled == pytest.approx(4 * base, rel=1e-12)


def test_first_order_is_conjugated_second_order():
    # Lie-Trotter and Strang are related exactly by a basis change:
    # S1^r = e^{-iA dt/2} S2^r e^{+iA dt/2}. The first-order "excess" error is
    # therefore a boundary effect of size O(dt) that does not accumulate with t.
    n, J, h, t, r = 4, 1.0, 0.8, 2.0, 9
    A, _ = ising_terms(n, J, h)
    V = expm(-1j * A * (t / r) / 2)
    S1 = trotter_propagator(n, J, h, t, r, 1)
    S2 = trotter_propagator(n, J, h, t, r, 2)
    np.testing.assert_allclose(S1, V @ S2 @ V.conj().T, atol=1e-12)


def test_invalid_order_and_r():
    with pytest.raises(ValueError):
        trotter_error_bound(3, 1.0, 1.0, 1.0, 2, order=3)
    with pytest.raises(ValueError):
        trotter_error_bound(3, 1.0, 1.0, 1.0, 0, order=1)
