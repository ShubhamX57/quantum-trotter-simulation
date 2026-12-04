# Theory notes

This document derives everything the code relies on. Each claim is either a standard result (with a
reference) or something this repository checks numerically (with the test that checks it).
Units: ħ = 1, so time is measured in units of inverse energy.

---

## 1. The model

The open-boundary transverse-field Ising model (TFIM) on N qubits:

$$
H = \underbrace{-J\sum_{i=0}^{N-2} Z_i Z_{i+1}}_{A}\;\underbrace{-\,h\sum_{i=0}^{N-1} X_i}_{B},
\qquad
X=\begin{pmatrix}0&1\\1&0\end{pmatrix},\;
Z=\begin{pmatrix}1&0\\0&-1\end{pmatrix}.
$$

$Z_i$ means $I\otimes\cdots\otimes Z\otimes\cdots\otimes I$, with $Z$ in slot $i$. The state space is
$\mathbb{C}^{2^N}$ and $H$ is a $2^N\times 2^N$ matrix. J and h are real and the Paulis are
Hermitian, so $H$ is Hermitian.

**Convention.** Qubit 0 is the leftmost Kronecker factor, which is the most significant bit of the
basis index. Basis state $k$ is the bit string $b_0b_1\ldots b_{N-1}$ of $k$, and qubit $i$ has
$Z$-eigenvalue $z_i = 1-2b_i$. Qiskit uses the opposite convention (§7).

**Pauli algebra used below.** $X^2=Z^2=I$, $XZ=-ZX$ and $ZX=iY$. Operators on different qubits
commute. The mixed-product rule $(P\otimes Q)(R\otimes S)=PR\otimes QS$ lets you multiply qubit by
qubit.

**Sanity limits** (tested in `test_hamiltonian.py`):
- $h=0$: $H$ is diagonal and classical. The aligned states $|0\ldots0\rangle$ and
  $|1\ldots1\rangle$ have energy $-J(N-1)$.
- $J=0$: the spins are independent. The energies are $-h(N-2k)$ with multiplicity $\binom{N}{k}$.
- Spin-flip symmetry: $P=\prod_i X_i$ commutes with $H$, because each $Z_iZ_{i+1}$ picks up two
  sign flips.

## 2. Why the Hamiltonian splits into A and B

- All terms of $A$ are diagonal, so they commute with each other. Then $e^{-iA\Delta t}$ is diagonal,
  with entries $\exp\!\big(iJ\Delta t\sum_i z_iz_{i+1}\big)$. It is an element-wise phase that costs
  $O(N2^N)$.
- The terms of $B$ act on different qubits, so they also commute. Because $X^2=I$, the Taylor
  series gives $e^{i\theta X}=\cos\theta\,I+i\sin\theta\,X$. So
  $e^{-iB\Delta t}=\prod_i(\cos h\Delta t\,I+i\sin h\Delta t\,X_i)$, which is $N$ single-qubit
  rotations at $O(N2^N)$.
- **$A$ and $B$ do not commute.** Using $Z_iX_i=iY_i$ and $X_iZ_i=-iY_i$:
  $$[Z_iZ_{i+1},X_i]=2iY_iZ_{i+1},\qquad [Z_iZ_{i+1},X_{i+1}]=2iZ_iY_{i+1},$$
  and $Z_iZ_{i+1}$ commutes with every other $X_j$. So
  $$[A,B]=2iJh\sum_{i=0}^{N-2}\big(Y_iZ_{i+1}+Z_iY_{i+1}\big),\qquad
  \|[A,B]\|\le 4|Jh|(N-1).$$
  The commutator is a sum of local terms, so its norm grows linearly with $N$ (it is
  *extensive*). It is also bilinear in $(J,h)$ and vanishes if either coupling is zero. These are
  the scalings measured in experiments (b) and (c).

## 3. Exact evolution

The Schrödinger equation $i\,\dot\psi=H\psi$ is a linear ODE $\dot y=My$ with a constant matrix
$M=-iH$, so $\psi(t)=U(t)\psi(0)$ with $U(t)=e^{-iHt}$. By the spectral theorem,
$H=V\Lambda V^\dagger$ with real $\Lambda$ and unitary $V$, so

$$U(t)=V\,\mathrm{diag}\!\left(e^{-i\lambda_k t}\right)V^\dagger.$$

$U$ is unitary because $|e^{-i\lambda t}|=1$ for real $\lambda$, so the norm is conserved exactly.
`exact.py` does one `eigh` (cost $O(8^N)$, memory $O(4^N)$), after which $U(t)$ for any $t$ costs
one matrix product. The tests cross-check against `scipy.linalg.expm` and verify unitarity,
$U(t_1)U(t_2)=U(t_1+t_2)$, and that eigenstates only acquire a phase.

**Cost.** Dense $H$ for $N=20$ has $2^{40}\approx10^{12}$ complex entries, which is 16 TiB at 16
bytes each. A single statevector at $N=30$ is already 16 GiB. Exact classical simulation is
exponential in $N$, which is the motivation for simulating on quantum hardware.

## 4. Why Trotterise?

A quantum computer applies gates that act on one or two qubits. $e^{-iHt}$ acts on all qubits at
once and is not a product of local gates. But $e^{-iA\Delta t}$ and $e^{-iB\Delta t}$ are each
exactly products of local gates (§2). Product formulas approximate $e^{-iHt}$ by alternating them.

## 5. Error of the first-order formula

**Local error.** Expand to second order with $X=-iA\Delta t$ and $Y=-iB\Delta t$:

$$e^Xe^Y=I+X+Y+\tfrac12X^2+XY+\tfrac12Y^2+O(\Delta t^3),\qquad
e^{X+Y}=I+X+Y+\tfrac12(X^2+XY+YX+Y^2)+O(\Delta t^3).$$

Subtracting gives $e^Xe^Y-e^{X+Y}=\tfrac12[X,Y]+O(\Delta t^3)=-\tfrac{\Delta t^2}{2}[A,B]+O(\Delta t^3)$.
The Baker–Campbell–Hausdorff (BCH) expansion says the same thing in exponent form:
$e^Xe^Y=\exp\!\big(X+Y+\tfrac12[X,Y]+\tfrac1{12}([X,[X,Y]]+[Y,[Y,X]])+\cdots\big)$.

**Global error (telescoping).** Let $U=e^{-iH\Delta t}$ be one exact step and $S$ one Trotter step.
Then

$$U^r-S^r=\sum_{k=0}^{r-1}U^{r-1-k}(U-S)S^k
\;\Rightarrow\;\|U^r-S^r\|\le r\,\|U-S\|,$$

because $U$ and $S$ are unitary, so multiplying by them does not change norms. With
$\|U-S\|=O(\Delta t^2)$ and $r=t/\Delta t$, the global error is $O(t\Delta t)=O(t^2/r)$, which is
**first order**. This is the same argument as for an ODE integrator: local error $O(\Delta t^{p+1})$
gives global error $O(\Delta t^p)$.

**Rigorous bound.** The local estimate holds exactly, not just to leading order:
$\|e^{-iH\Delta t}-e^{-iA\Delta t}e^{-iB\Delta t}\|\le\tfrac{\Delta t^2}{2}\|[A,B]\|$. Combined
with telescoping this gives

$$\|U(t)-S_1(\Delta t)^r\|\le\frac{t^2}{2r}\|[A,B]\|$$

(Childs et al. 2021). The test `test_one_step_error_converges_to_leading_commutator_term` checks
that $\|S_1-U\|/\Delta t^2\to\|[A,B]\|/2$, and other tests check that the global bound is never
violated.

## 6. Second order: why symmetry buys an order

$S_2(\Delta t)=e^{-iA\Delta t/2}e^{-iB\Delta t}e^{-iA\Delta t/2}$ is *symmetric*:
$S_2(-\Delta t)=S_2(\Delta t)^{-1}$. Write $S_2(\Delta t)=e^{F(\Delta t)}$. Symmetry gives
$F(-\Delta t)=-F(\Delta t)$, so $F$ has only odd powers of $\Delta t$:
$F=-iH\Delta t+O(\Delta t^3)$. The $\Delta t^2$ error term cancels by symmetry. The symmetric BCH
formula gives the cubic term explicitly:

$$\log\!\big(e^{X/2}e^{Y}e^{X/2}\big)=X+Y+\tfrac1{12}[Y,[Y,X]]-\tfrac1{24}[X,[X,Y]]+O(5).$$

I checked these coefficients numerically with `scipy.linalg.logm`. The local error is $O(\Delta t^3)$;
telescoping gives a global error $O(t^3/r^2)$ and the bound

$$\|U(t)-S_2^r\|\le\frac{t^3}{r^2}\Big(\tfrac1{12}\|[B,[B,A]]\|+\tfrac1{24}\|[A,[A,B]]\|\Big).$$

This is Strang splitting (Strang 1968), the same construction used in numerical PDEs. It costs
almost nothing extra, because adjacent half-steps merge (§8).

## 7. First order is second order in disguise

Write $a=e^{-iA\Delta t/2}$ and $b=e^{-iB\Delta t}$. Then $S_1=a^2b$ and $S_2=aba$, and

$$a\,S_2^r\,a^{-1}=a(aba)(aba)\cdots(aba)a^{-1}=(a^2b)^r=S_1^r.$$

So **$S_1^r=e^{-iA\Delta t/2}S_2^re^{+iA\Delta t/2}$ exactly** (tested in
`test_first_order_is_conjugated_second_order`). Write $V=e^{-iA\Delta t/2}$. Since $\|V-I\|\le\tfrac{\Delta t}{2}\|A\|$,

$$\|U-S_1^r\|\le\|U-VUV^\dagger\|+\|V(U-S_2^r)V^\dagger\|\le\Delta t\|A\|+\|U-S_2^r\|.$$

The first-order error is therefore the second-order error plus an $O(\Delta t)$ term that comes only
from the two ends of the circuit and does not grow with $t$. At fixed $\Delta t$ the first-order
error stays roughly constant in $t$ while its bound grows linearly. This is the flat blue line in
`scaling.png`, panel (a). Layden (2022) analyses this mechanism in detail.

## 8. From formulas to circuits

Qiskit defines $R_X(\theta)=e^{-i\theta X/2}$ and $R_{ZZ}(\theta)=e^{-i\theta Z\otimes Z/2}$. We need
$e^{+iJ\Delta t\,ZZ}$ and $e^{+ih\Delta t\,X}$, so the angles are $\theta=-2J\Delta t$ and
$\theta=-2h\Delta t$.

- **Time order.** In the operator product $AB$ the right factor acts first, so a first-order step
  is drawn as the RX layer followed by the RZZ layer.
- **Brickwork.** All ZZ gates commute. Bonds $(0,1),(2,3),\ldots$ share no qubit and run in
  parallel, and so do $(1,2),(3,4),\ldots$. So a ZZ layer has depth 2 for any $N\ge3$, instead of
  the staircase depth $N-1$.
- **Merging.** In $S_2^r$, the trailing $a$ of one step meets the leading $a$ of the next. Both
  are exponentials of the same operator, so $a\cdot a=e^{-iA\Delta t}$ exactly. This leaves
  $(r+1)(N-1)$ RZZ gates instead of $2r(N-1)$, and depth $3r+2$ instead of $5r$
  (`test_merged_circuit_has_same_unitary_and_lower_depth`).
- **Endianness.** Qiskit puts qubit 0 in the least significant bit, so statevectors are
  bit-reversed at the boundary. The open chain is mirror symmetric, so the reversal $R$ commutes
  with $U$, and *forgetting the conversion gives the right answer here for every state*. A test
  that only compares TFIM evolutions cannot catch this bug. The ordering is tested separately with
  the non-symmetric operator $Z_0$.

## 9. Error metrics and global phase

States $\psi$ and $e^{i\varphi}\psi$ are physically identical, but $\|\psi-e^{i\varphi}\psi\|$ can
be as large as 2. For unit vectors,
$\|\psi-e^{i\varphi}\phi\|^2=2-2\,\mathrm{Re}\,(e^{i\varphi}\langle\psi|\phi\rangle)$, which is
minimised when $e^{i\varphi}$ cancels the phase of the overlap:

$$\min_\varphi\|\psi-e^{i\varphi}\phi\|=\sqrt{2-2|\langle\psi|\phi\rangle|},\qquad
F=|\langle\psi|\phi\rangle|^2.$$

Trotter and exact evolution introduce no relative global phase, so the raw and phase-aligned
errors agree here. The operator norm $\|U-S\|$ is the worst case over all input states, and it is
what the bounds control.

## 10. Resource scaling

Inverting the bounds gives the number of steps $r$, and the gate count is about $N r$:

| | steps $r(\varepsilon)$ | two-qubit gates |
|---|---|---|
| first order | $\dfrac{t^2\|[A,B]\|}{2\varepsilon}\propto\dfrac{Nt^2}{\varepsilon}$ | $\propto N^2t^2/\varepsilon$ |
| second order | $\sqrt{\dfrac{t^3C_2}{\varepsilon}}\propto\sqrt{\dfrac{Nt^3}{\varepsilon}}$ | $\propto N^{3/2}t^{3/2}\varepsilon^{-1/2}$ |

Here the commutator norms are extensive ($\propto N$, §2). These are worst-case operator-norm
estimates. `experiments/resources.py` measures the true minimum $r$. At $t=1$ the bound
overestimates it by about 3.1–3.3× for first order and about 1.7–2.0× for second order
(for N = 4–8), and the measured exponents are $r\propto\varepsilon^{-1.00}$ and
$\varepsilon^{-0.48}$.

## 11. Statevector simulation vs hardware

Everything here is noiseless statevector simulation, so the only error is algorithmic (Trotter)
error. Real hardware adds:
- gate errors that grow with the number of two-qubit gates, which is why gate counts matter;
- decoherence over the circuit depth;
- shot noise: you only sample measurement outcomes, so observables are estimated with
  $O(1/\sqrt{\text{shots}})$ error and the state itself is never seen;
- connectivity limits, which may need SWAP gates (not an issue here, since the chain is
  nearest-neighbour).

On hardware there is a trade-off: more Trotter steps reduce algorithmic error but increase
hardware error. That is why formulas that reach a given accuracy with fewer gates matter.

## 12. Fourth order (Suzuki's recursion)

Suzuki (1990) builds higher orders from a symmetric second-order formula:

$$S_4(\Delta t)=S_2(p\Delta t)^2\,S_2\big((1-4p)\Delta t\big)\,S_2(p\Delta t)^2,\qquad p=\frac{1}{4-4^{1/3}}\approx0.4145.$$

The coefficients satisfy $\sum_k c_k=1$, which gives consistency, and $\sum_k c_k^3=0$, which cancels
the $\Delta t^3$ error terms because each $S_2$ contributes $c_k^3\Delta t^3E_3$. Since $S_4$ is
still symmetric, the $\Delta t^4$ term vanishes too. The local error is $O(\Delta t^5)$ and the
global error is $O(t^5/r^4)$, so the measured slope is −3.99. The middle coefficient $1-4p\approx-0.66$
is **negative**: that sub-step runs backwards in time, and the total time evolved per step is still
$\Delta t$. Each step costs five $S_2$ factors. With merged half-steps that is $(5r+1)(N-1)$ RZZ gates
and depth $15r+2$. Qiskit's `SuzukiTrotter(order=4)` uses the same recursion, and the circuits
agree gate for gate (`test_fourth_order_circuit_matches_numpy_and_builtin`).

**When does it pay off?** Higher order means more gates per step but far fewer steps.
`experiments/orders.py` measures the minimum RZZ count to reach a given operator-norm error at $N=6$,
$t=4$. Second order is cheapest at ε = 1e-1, and fourth order is cheapest from ε = 1e-2 down,
needing about 16× fewer gates than second order at 1e-6. The crossover moves to looser
accuracies for longer simulations.

## 13. Observables vs worst-case error

Experiments usually measure expectation values, not full states. For an observable $O$:

$$|\langle\psi|O|\psi\rangle-\langle\phi|O|\phi\rangle|\le2\|O\|\,\|\psi-\phi\|\le2\|O\|\,\|U-S^r\|,$$

so the worst-case operator error is an upper bound. `trajectory()` simulates a quench from
$|0\ldots0\rangle$ and tracks $m_z=\tfrac1N\sum_i\langle Z_i\rangle$ (with $\|m_z\|=1$). Over
$t\le10$ at $\Delta t=0.25$, the largest $m_z$ error is about 6–9× smaller than the largest operator
error, and at most times it is smaller still.

**An exact coincidence from §7.** Here the first- and second-order $m_z$ trajectories are *identical*
to machine precision, even though the states differ. Take $S_1^k=VS_2^kV^\dagger$ with
$V=e^{-iA\Delta t/2}$. Then $|0\ldots0\rangle$ is an eigenvector of $A$ (diagonal), so
$V^\dagger|0\ldots0\rangle$ is the same state up to a phase. Also $m_z$ is diagonal and commutes
with $V$. So $V$ cancels from $\langle S_1^{k\dagger}m_zS_1^k\rangle$. For this observable and
initial state, first-order Trotter gives second-order accuracy for free
(`test_first_and_second_order_give_identical_mz_from_basis_state`). It would not hold for, say,
$\langle X_i\rangle$, or for a superposition initial state.

## References

- H. F. Trotter, *On the product of semi-groups of operators*, Proc. Amer. Math. Soc. 10, 545 (1959).
- G. Strang, *On the construction and comparison of difference schemes*, SIAM J. Numer. Anal. 5, 506 (1968).
- M. Suzuki, *Generalized Trotter's formula and systematic approximants of exponential operators and
  inner derivations with applications to many-body problems*, Commun. Math. Phys. 51, 183 (1976).
- M. Suzuki, *Fractal decomposition of exponential operators with applications to many-body
  theories and Monte Carlo simulations*, Phys. Lett. A 146, 319 (1990).
- S. Lloyd, *Universal quantum simulators*, Science 273, 1073 (1996).
- A. M. Childs, Y. Su, M. C. Tran, N. Wiebe, S. Zhu, *Theory of Trotter error with commutator
  scaling*, Phys. Rev. X 11, 011020 (2021), [arXiv:1912.08854](https://arxiv.org/abs/1912.08854).
- D. Layden, *First-order Trotter error from a second-order perspective*, Phys. Rev. Lett. 128,
  210501 (2022), [arXiv:2107.08032](https://arxiv.org/abs/2107.08032).
