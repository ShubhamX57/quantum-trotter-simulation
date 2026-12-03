# Trotterised Quantum Simulation of the Transverse-Field Ising Model

Numerical accuracy, convergence and algorithmic analysis of Trotter-Suzuki product formulas,
validated against an independent exact classical reference.

> **Status: v0.3.** NumPy/SciPy reference, first/second-order Trotter, and a Qiskit circuit
> implementation are cross-validated, and error is measured against time, system size, field
> strength and the commutator error bound.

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

## Error vs time, system size and field, against the commutator bound

![scaling](experiments/results/scaling.png)

The errors are spectral-norm distances between propagators, which is the worst case over all
input states. Dashed lines are the commutator-scaling bounds
([Childs, Su, Tran, Wiebe & Zhu, PRX 11, 011020 (2021)](https://arxiv.org/abs/1912.08854)):

$$
\|U - S_1^r\| \le \frac{t^2}{2r}\|[A,B]\|, \qquad
\|U - S_2^r\| \le \frac{t^3}{r^2}\left(\tfrac{1}{12}\|[B,[B,A]]\| + \tfrac{1}{24}\|[A,[A,B]]\|\right)
$$

`tests/test_bounds.py` checks the bounds and their constants numerically. For a single small step,
the error divided by dt² (first order) or dt³ (second order) converges to the leading commutator
term. The global error never exceeds the bound in any configuration tested.

**Observations** (from `python experiments/scaling.py`; slopes are log-log least-squares fits):

1. **(b) Error grows linearly with N.** Fitted slopes are 1.07 (first order) and 1.13 (second
   order) for N = 4–10, and the bounds grow at the same rate (1.09 and 1.14). This fits the
   commutators being sums of local terms, so their norms are extensive. The bounds are loose by a
   roughly constant factor of about 3.
2. **(c) At small h, error is proportional to h.** Slopes are 0.94 and 1.11 for h ≤ 0.5, consistent
   with [A,B] ∝ Jh. At large h the step hΔt is no longer small and the first-order error
   saturates.
3. **(a) At fixed step size, the second-order error grows like t (slope 0.98), but the
   first-order error does not grow at all (slope 0.15).** The naive picture, where local errors
   add up, predicts linear growth for both orders, and the first-order bound grows linearly. The
   flat line is explained by an exact identity, tested in `test_bounds.py`:
   $S_1^r = e^{-iA\Delta t/2}\,S_2^r\,e^{+iA\Delta t/2}$. First-order Trotter is second-order
   Trotter seen in a slightly rotated basis. Its extra O(Δt) error comes only from the two end
   factors and does not accumulate. This mechanism is analysed in
   [Layden, PRL 128, 210501 (2022)](https://arxiv.org/abs/2107.08032).
4. **(d) As a result, the first-order bound gets steadily looser with t:** the ratio of measured
   error to the bound falls from 0.93 to 0.02. The second-order ratio levels off at about 0.21.
   Worst-case bounds can greatly overestimate the number of Trotter steps needed. That matters
   for resource estimates.

Reproduce with `python experiments/scaling.py` (about 10 s).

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

Merging adjacent half-steps in second order; gate counts needed to reach a target accuracy
(resource estimates); higher-order Suzuki formulas; state-dependent error vs worst-case error.
