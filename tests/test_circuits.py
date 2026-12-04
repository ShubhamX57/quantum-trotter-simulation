import numpy as np
import pytest

pytest.importorskip("qiskit")

from qiskit.circuit.library import PauliEvolutionGate  # noqa: E402
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector  # noqa: E402
from qiskit.synthesis import LieTrotter, SuzukiTrotter  # noqa: E402

from quantum_trotter import (  # noqa: E402
    exact_evolve,
    fidelity,
    tfim_hamiltonian,
    trotter_evolve,
    trotter_propagator,
)
from quantum_trotter.circuits import (  # noqa: E402
    from_qiskit_order,
    gate_counts,
    qiskit_evolve,
    tfim_pauli_op,
    to_qiskit_order,
    trotter_circuit,
)


def random_state(n, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    return v / np.linalg.norm(v)


def test_basis_state_ordering():
    # NumPy |10> (site 0 excited) is index 2; Qiskit puts qubit 0 in the LSB -> index 1.
    n = 2
    e = np.zeros(4, complex)
    e[2] = 1
    q = to_qiskit_order(e, n)
    assert np.argmax(abs(q)) == 1
    assert Statevector(q).probabilities_dict() == {"01": 1.0}  # Qiskit label: qubit 0 rightmost


def test_order_conversion_is_an_involution():
    psi = random_state(5, seed=3)
    np.testing.assert_allclose(from_qiskit_order(to_qiskit_order(psi, 5), 5), psi)


def test_pauli_op_matches_numpy_hamiltonian():
    # Operator(...) uses Qiskit (little-endian) ordering; reverse_qargs maps to ours.
    n, J, h = 4, 0.8, 1.3
    H_qiskit = Operator(tfim_pauli_op(n, J, h)).reverse_qargs().data
    np.testing.assert_allclose(H_qiskit, tfim_hamiltonian(n, J, h), atol=1e-14)


@pytest.mark.parametrize("n", [2, 3, 5, 6])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("r", [1, 3, 10])
def test_circuit_matches_numpy_trotter(n, order, r):
    J, h, t = 1.1, 0.6, 1.3
    psi0 = random_state(n, seed=n)
    np.testing.assert_allclose(
        qiskit_evolve(psi0, n, J, h, t, r, order),
        trotter_evolve(psi0, n, J, h, t, r, order),
        atol=1e-12,
    )


def test_full_unitary_matches_numpy_trotter():
    from quantum_trotter import trotter_propagator

    n, J, h, t, r = 3, 0.9, 0.4, 2.0, 5
    for order in (1, 2):
        U_qiskit = Operator(trotter_circuit(n, J, h, t, r, order)).reverse_qargs().data
        np.testing.assert_allclose(U_qiskit, trotter_propagator(n, J, h, t, r, order), atol=1e-12)


def test_mirror_symmetry_hides_ordering_for_tfim():
    # The open chain is mirror symmetric, so the bit-reversal R commutes with U:
    # R U R = U. Skipping the order conversion therefore gives the SAME answer
    # for the TFIM, even for a generic state. Ordering tests must use something
    # that is not mirror symmetric (see the next test and test_basis_state_ordering).
    n, J, h, t, r = 4, 1.0, 0.7, 1.0, 4
    psi0 = random_state(n, seed=11)
    unconverted = Statevector(psi0).evolve(trotter_circuit(n, J, h, t, r)).data
    np.testing.assert_allclose(unconverted, trotter_evolve(psi0, n, J, h, t, r), atol=1e-12)


def test_ordering_matters_for_a_non_symmetric_operator():
    from quantum_trotter.hamiltonian import PAULI_Z, single_site_operator

    n = 3
    Z0_ours = single_site_operator(PAULI_Z, 0, n)
    Z0_qiskit = Operator(SparsePauliOp.from_sparse_list([("Z", [0], 1.0)], num_qubits=n))
    assert not np.allclose(Z0_qiskit.data, Z0_ours)
    np.testing.assert_allclose(Z0_qiskit.reverse_qargs().data, Z0_ours)


@pytest.mark.parametrize(
    "order, synth, x_first",
    [(1, lambda r: LieTrotter(reps=r), True), (2, lambda r: SuzukiTrotter(order=2, reps=r), False)],
)
def test_agrees_with_qiskit_builtin_product_formulas(order, synth, x_first):
    # Independent check against Qiskit's own Trotter synthesis.
    # Note: Operator(PauliEvolutionGate(...)) is the EXACT exponential regardless of
    # the synthesis option, so the gate must be synthesised into a circuit first.
    # Qiskit applies listed terms in time order, so first order needs X terms listed
    # first to give A B (B acts first); second order with ZZ terms first gives
    # A/2 B A/2 because terms within each group commute.
    n, J, h, t, r = 4, 0.9, 1.2, 1.0, 6
    op = tfim_pauli_op(n, J, h)
    if x_first:
        op = SparsePauliOp(op.paulis[::-1], op.coeffs[::-1])
    builtin = synth(r).synthesize(PauliEvolutionGate(op, time=t))
    U_ours = Operator(trotter_circuit(n, J, h, t, r, order)).data
    np.testing.assert_allclose(U_ours, Operator(builtin).data, atol=1e-12)
    # Sanity: the Trotter circuit is NOT the exact evolution at this r.
    assert not np.allclose(U_ours, Operator(PauliEvolutionGate(op, time=t)).data, atol=1e-6)


@pytest.mark.parametrize("merged", [False, True])
def test_fourth_order_circuit_matches_numpy_and_builtin(merged):
    n, J, h, t, r = 4, 0.9, 1.2, 1.0, 3
    qc = trotter_circuit(n, J, h, t, r, 4, merge_half_steps=merged)
    np.testing.assert_allclose(
        Operator(qc).reverse_qargs().data, trotter_propagator(n, J, h, t, r, 4), atol=1e-12
    )
    builtin = SuzukiTrotter(order=4, reps=r).synthesize(
        PauliEvolutionGate(tfim_pauli_op(n, J, h), time=t)
    )
    np.testing.assert_allclose(Operator(qc).data, Operator(builtin).data, atol=1e-12)


def test_fourth_order_merged_depth():
    for n, r in [(4, 2), (6, 3)]:
        plain = gate_counts(trotter_circuit(n, 1.0, 1.0, 1.0, r, 4))
        merged = gate_counts(trotter_circuit(n, 1.0, 1.0, 1.0, r, 4, merge_half_steps=True))
        assert plain["depth"] == 25 * r
        assert merged["depth"] == 15 * r + 2


def test_converges_to_exact():
    n, J, h, t = 4, 1.0, 1.0, 1.0
    psi0 = random_state(n, seed=5)
    psi_exact = exact_evolve(tfim_hamiltonian(n, J, h), psi0, t)
    infid = [1 - fidelity(qiskit_evolve(psi0, n, J, h, t, r, 2), psi_exact) for r in (4, 8)]
    assert infid[1] < infid[0] / 10  # infidelity ~ error^2 ~ r^-4 for second order


@pytest.mark.parametrize("n, r", [(2, 1), (4, 3), (6, 5)])
def test_gate_counts(n, r):
    c1 = gate_counts(trotter_circuit(n, 1.0, 1.0, 1.0, r, 1))
    c2 = gate_counts(trotter_circuit(n, 1.0, 1.0, 1.0, r, 2))
    assert c1["rx"] == n * r and c1["rzz"] == (n - 1) * r
    assert c2["rx"] == n * r and c2["rzz"] == 2 * (n - 1) * r


@pytest.mark.parametrize("order, depth_per_step", [(1, 3), (2, 5)])
def test_depth_is_independent_of_system_size(order, depth_per_step):
    # Brickwork ZZ ordering: depth 2 per ZZ layer + 1 for the RX layer, for any N >= 3.
    r = 7
    depths = {
        gate_counts(trotter_circuit(n, 1.0, 1.0, 1.0, r, order))["depth"] for n in (3, 4, 6, 8)
    }
    assert depths == {depth_per_step * r}


def test_invalid_inputs():
    with pytest.raises(ValueError):
        trotter_circuit(3, 1.0, 1.0, 1.0, 0)
    with pytest.raises(ValueError):
        trotter_circuit(3, 1.0, 1.0, 1.0, 2, order=3)
    with pytest.raises(ValueError):
        to_qiskit_order(np.ones(3), 2)
