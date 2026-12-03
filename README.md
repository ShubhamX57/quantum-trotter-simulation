# Trotterised Quantum Simulation of the Transverse-Field Ising Model

Numerical accuracy, convergence and algorithmic analysis of Trotter-Suzuki product formulas,
validated against an independent exact classical reference.

> **Status: v0.2.** NumPy/SciPy reference, first/second-order Trotter, and a Qiskit circuit
> implementation are implemented and cross-validated. The wider experiment set is not built yet.

## Model

Open-boundary 1D transverse-field Ising model on N qubits (ħ = 1):

$$
H = \underbrace{-J\sum_{i=0}^{N-2} Z_i Z_{i+1}}_{H_A} \;\underbrace{-\,h\sum_{i=0}^{N-1} X_i}_{H_B}
$$

All terms within $H_A$ commute (they are diagonal), and all terms within $H_B$ commute (they act on
different qubits), but $[H_A, H_B] \neq 0$ when $J, h \neq 0$. So each half can be exponentiated
exactly and cheaply, while $e^{-iHt} \neq e^{-iH_At}e^{-iH_Bt}$.

Qubit convention: qubit 0 is the leftmost Kronecker factor (most significant bit). Qiskit uses the
opposite (little-endian) ordering, so states are bit-reversed at the boundary
(`circuits.to_qiskit_order`). Because the open chain is mirror symmetric, a missing conversion would
go unnoticed for this model, so the ordering is tested separately with non-symmetric operators.

## Methods

| Method | Formula | Cost per evaluation |
|---|---|---|
| Exact reference | $U(t) = V\,\mathrm{diag}(e^{-i\lambda_k t})\,V^\dagger$ via `numpy.linalg.eigh` | $O(8^N)$ once, $O(4^N)$ memory |
| First-order Trotter | $[e^{-iH_A\Delta t}e^{-iH_B\Delta t}]^r$ | $O(r\,N\,2^N)$ on a statevector |
| Second-order (Strang) | $[e^{-iH_A\Delta t/2}e^{-iH_B\Delta t}e^{-iH_A\Delta t/2}]^r$ | $O(r\,N\,2^N)$ on a statevector |

The Trotter factors are applied without any matrix exponential: $e^{-iH_A\Delta t}$ is an elementwise
phase, and $e^{-iH_B\Delta t} = \prod_i(\cos h\Delta t\,I + i\sin h\Delta t\,X_i)$.

## Quantum circuits (Qiskit)

`circuits.py` is the only module that imports Qiskit; the reference and NumPy Trotter code run
without it. Each factor maps to native rotations (Qiskit: $R_X(\theta)=e^{-i\theta X/2}$,
$R_{ZZ}(\theta)=e^{-i\theta Z\otimes Z/2}$):

$$
e^{-iH_A\Delta t} = \prod_i R_{ZZ}^{(i,i+1)}(-2J\Delta t), \qquad
e^{-iH_B\Delta t} = \prod_i R_X^{(i)}(-2h\Delta t)
$$

ZZ gates are placed in brickwork order (even bonds, then odd bonds). They all commute, so this is
exact, and it makes the circuit depth independent of N (for N ≥ 3):

| Order | RX per step | RZZ per step | Depth per step |
|---|---|---|---|
| 1 | N | N − 1 | 3 |
| 2 | N | 2(N − 1) | 5 |

Validation (in `tests/test_circuits.py`):
- The Qiskit statevector matches the NumPy Trotter result to 1e-12 for N = 2 to 6, both orders,
  and several values of r.
- Full circuit unitaries match the NumPy Trotter propagator.
- The circuits match Qiskit's own `LieTrotter` and `SuzukiTrotter(order=2)` synthesis.
- `SparsePauliOp` reproduces the NumPy Hamiltonian.

## First result

![convergence](experiments/results/convergence_N6.png)

N = 6, J = h = 1, t = 1, seeded random initial state. Fitted log-log slopes for r ≥ 16:
**−1.000 (first order)** and **−2.000 (second order)**, for both state error and operator (spectral
norm) error, matching the theoretical $O(1/r)$ and $O(1/r^2)$ global error. The norm deviation
grows slowly with r (from about 2e-16 at r = 1 to about 3e-13 at r = 1024), consistent with
rounding error that accumulates step by step.

Reproduce with `python experiments/convergence.py`.

## Installation and tests

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m pytest              # use the venv's pytest, not a global one
ruff check . && ruff format --check .
```

Requires Python ≥ 3.10. Qiskit (≥ 2.0) is installed by the `dev` and `quantum` extras;
without it the circuit tests are skipped and everything else runs.

## What the tests check

- The Hamiltonian is Hermitian, has the right shape, and matches the hand-derived 2-qubit matrix.
  It also matches the known spectra in the limits h = 0 and J = 0, and commutes with the
  global spin flip.
- Exact evolution: agrees with `scipy.linalg.expm`, is unitary, satisfies U(t1)U(t2) = U(t1+t2),
  and gives eigenstates only a phase.
- Trotter: the structured factors match the dense `expm`, and the operator ordering is checked.
  The product formula is exact when [H_A, H_B] = 0. The measured convergence slopes are −1 and −2.
  The first-order error stays below the commutator bound t²‖[H_A,H_B]‖/(2r).
- Metrics: global-phase invariance is tested, and the closed-form phase-aligned distance is
  checked against a brute-force minimisation.
- Invalid inputs are rejected.

## Limitations

- These are small dense simulations (N ≤ 12 is enforced for dense matrices). Classical cost grows as
  2^N, which is exactly why quantum hardware is interesting for this problem.
- Statevector simulation is noiseless and has no shot noise, so these results describe algorithmic
  (Trotter) error only, not hardware error.

## Roadmap

Error vs t, N, J and h; merging adjacent half-steps in second order; resource estimates;
higher-order Suzuki formulas; gate-count and depth analysis.
