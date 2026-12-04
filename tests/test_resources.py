import numpy as np
import pytest

from quantum_trotter.resources import (
    bound_steps,
    direct_error,
    empirical_steps,
    gate_count,
    step_power_error,
)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("r", [1, 7, 50])
def test_schur_shortcut_matches_direct_evolution(order, r):
    assert step_power_error(4, 1.0, 0.8, 1.3, r, order) == pytest.approx(
        direct_error(4, 1.0, 0.8, 1.3, r, order), abs=1e-11
    )


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("eps", [1e-2, 1e-3])
def test_empirical_steps_is_minimal_and_below_bound(order, eps):
    n, J, h, t = 4, 1.0, 1.0, 1.0
    r = empirical_steps(n, J, h, t, eps, order)
    assert direct_error(n, J, h, t, r, order) <= eps
    if r > 1:
        assert direct_error(n, J, h, t, r - 1, order) > eps
    assert r <= bound_steps(n, J, h, t, eps, order)


@pytest.mark.parametrize("eps", [1e-3, 1e-6])
def test_empirical_steps_minimal_for_fourth_order(eps):
    n, J, h, t = 4, 1.0, 1.0, 1.0
    r = empirical_steps(n, J, h, t, eps, 4)
    assert direct_error(n, J, h, t, r, 4) <= eps
    if r > 1:
        assert direct_error(n, J, h, t, r - 1, 4) > eps


def test_bound_steps_guarantee_accuracy():
    n, J, h, t, eps = 3, 0.9, 1.1, 1.5, 1e-3
    for order in (1, 2):
        assert direct_error(n, J, h, t, bound_steps(n, J, h, t, eps, order), order) <= eps


def test_step_scaling_with_eps():
    # r ~ 1/eps for first order and ~ 1/sqrt(eps) for second order.
    n, J, h, t = 4, 1.0, 1.0, 1.0
    r1 = [empirical_steps(n, J, h, t, e, 1) for e in (1e-2, 1e-4)]
    r2 = [empirical_steps(n, J, h, t, e, 2) for e in (1e-2, 1e-4)]
    assert r1[1] / r1[0] == pytest.approx(100, rel=0.05)
    assert r2[1] / r2[0] == pytest.approx(10, rel=0.15)


def test_gate_count_formulas():
    assert gate_count(5, 10, 1) == {"rx": 50, "rzz": 40}
    assert gate_count(5, 10, 2) == {"rx": 50, "rzz": 80}
    assert gate_count(5, 10, 2, merged=True) == {"rx": 50, "rzz": 44}
    assert gate_count(5, 10, 4) == {"rx": 250, "rzz": 400}
    assert gate_count(5, 10, 4, merged=True) == {"rx": 250, "rzz": 204}


def test_gate_count_matches_circuits():
    pytest.importorskip("qiskit")
    from quantum_trotter.circuits import gate_counts, trotter_circuit

    for n, r in [(3, 1), (5, 4), (6, 9)]:
        for order, merged in [(1, False), (2, False), (2, True), (4, False), (4, True)]:
            qc = trotter_circuit(n, 1.0, 1.0, 1.0, r, order, merge_half_steps=merged)
            counts = gate_counts(qc)
            expected = gate_count(n, r, order, merged)
            assert counts["rx"] == expected["rx"]
            assert counts["rzz"] == expected["rzz"]


def test_merged_circuit_has_same_unitary_and_lower_depth():
    pytest.importorskip("qiskit")
    from qiskit.quantum_info import Operator

    from quantum_trotter.circuits import gate_counts, trotter_circuit

    n, r = 5, 6
    plain = trotter_circuit(n, 0.9, 1.2, 1.4, r, 2)
    merged = trotter_circuit(n, 0.9, 1.2, 1.4, r, 2, merge_half_steps=True)
    np.testing.assert_allclose(Operator(merged).data, Operator(plain).data, atol=1e-12)
    # depth: 5 per step -> 3 per step + 2 (the two outer half layers)
    assert gate_counts(plain)["depth"] == 5 * r
    assert gate_counts(merged)["depth"] == 3 * r + 2


def test_invalid_inputs():
    with pytest.raises(ValueError):
        bound_steps(3, 1.0, 1.0, 1.0, 0.0, 1)
    with pytest.raises(ValueError):
        empirical_steps(3, 1.0, 1.0, 1.0, -1.0, 2)
    with pytest.raises(ValueError):
        gate_count(3, 2, 3)
    with pytest.raises(ValueError):
        bound_steps(3, 1.0, 1.0, 1.0, 1e-3, 4)
