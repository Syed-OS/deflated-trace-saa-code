# Package architecture (`dtoed`)

The package has two layers that compute the same quantities.

- **Dense reference layer.** It works with an explicit `Ft` (p × n) or its reduced factor `L`
  (p × r, the exact reduction to the row space of `Ft`). The 10⁴-unknown testbed runs on it.
- **Matrix-free layer.** It touches the forward model only through applications of `Ft` and
  `Ft^T` to vectors, and it counts them. The larger study (n ≈ 10⁵) runs on it.

Unit tests tie each matrix-free object to its dense reference on small instances.

## Conventions

- `Ft` is the prior-preconditioned, noise-whitened forward operator σ⁻¹ F Γ_pr^{1/2}, of shape
  p × n. Its rows `a_i` are the candidate observations. Notation follows the paper.
- H(w) = Ftᵀ diag(w) Ft, M_w = I + H(w), and W_s = {w ≥ 0, 1ᵀw = s}.
- Objectives are classes with `value(w)` and `value_grad(w)`, optionally `value_grad_hess(w)`,
  written for **minimization**. The A-criterion Φ_A = tr M_w⁻¹ is minimized as is. The
  D-criterion is minimized as −log det M_w.
- **Cost unit.** c_F is one application of `Ft` or `Ft^T` to one vector, i.e. one forward or one
  adjoint PDE solve over the observation window (the paper's cost model). Every
  `ForwardOperator` carries a `SolveCounter`, so experiments report measured solve counts.

## Modules

| Module | Layer | Contents |
|---|---|---|
| `operators` | both | grid, advection–diffusion time stepping, bilaplacian prior, sensors; `assemble_Ft` (explicit, by the discrete adjoint) and `PDEForward` (matrix-free, the identical operator) |
| `linop` | matrix-free | `ForwardOperator` protocol, `SolveCounter`, `DenseForward`, `MwOperator` |
| `krylov` | matrix-free | conjugate gradients for M_w; Lanczos; Gauss quadrature for vᵀf(M_w)v and the quadrature length it needs |
| `dataspace` | data space | exact Φ_A, Φ_D and the shared-probe estimators of Φ_A, Φ_D from K = FtFtᵀ and G = Ft·Y_b (Woodbury on the support; values, gradients, Hessians); no solves after K and G |
| `criteria` | dense | admissible φ, U_φ, U_φ^Q, Φ_A, Φ_D |
| `deflation` | both | Q_svd, Q_piv, tails ρ_k(Q); matrix-free randomized SVD, sketch-then-pivot, exact pivoting |
| `tailopt` | dense (reduced) | deflation bases with smaller tails than the SVD, and certified lower bounds on the smallest achievable tail (the tail comparison of the larger study) |
| `reduced` | dense | exact reduction to the row space of `Ft` |
| `estimators` | both | dense reference estimator; probe levels r_N; matrix-free deflated shared-probe objectives (A by CG, D by Lanczos quadrature), compressed objectives |
| `optimizers` | both | dense objectives `TraceInv`, `LogDet`; sequential QP, Frank–Wolfe, projected gradient on W_s; Frank–Wolfe gap |
| `certify` | dense | a posteriori excess bound with fresh probes (the reference for the data-space version in `dataspace`, which the larger study evaluates for its fresh-probe runs) |
| `benchmarks` | dense | synthetic dictionaries (decaying, coherent, aligned, spiky-tail) and design samplers |
| `repro`, `plotting` | — | run metadata and raw-output archiving; figure style |

## Cost accounting (as implemented)

The formulas below are those the counters verify in the tests.

- **Compressed objective.** Forming `Ft Q` costs k forward solves. Every evaluation after that is
  solve-free.
- **Deflated SAA, A-criterion.** Y = M_w⁻¹[Q, P⊥Z/√N] by CG: each CG iteration applies `Ft` and
  `Ft^T` once per column. Then `Ft Y` costs k+N forward solves. The value and the gradient come
  from Y and `Ft Y`.
- **Deflated SAA, D-criterion.** One Lanczos run of ℓ steps per column. Each step applies `Ft`
  once, and every step but the last also applies `Ft^T` (the last needs only the Rayleigh
  quotient): ℓ forward and ℓ−1 adjoint solves per column, the Golub–Kahan count 2ℓ−1 (the cost
  model charges 2ℓ). A column whose Krylov space becomes invariant after m < ℓ steps costs m
  forward and m adjoint solves. The gradient reuses the `Ft` applications stored during
  Lanczos, so it costs no extra solves.
  - The value is the Gauss rule, accurate to η‖y‖² per column at ℓ = `ell_required(b, η)`.
    The gradient is a Krylov approximation of the Fréchet derivative: exact for polynomials of
    degree ≤ m, against 2m−1 for the value, so it converges at about half the rate.
    `ell_required` controls the value, not the gradient, and a Frank–Wolfe gap built from this
    gradient is not a certified bound unless its error is accounted for.
- **Possible saving, not implemented.** In the A-criterion the k+N forward solves for `Ft Y`
  could be accumulated from the `Ft` applications CG already makes (Y is a combination of the
  CG directions), giving (k+N)γ instead of (k+N)(γ+1). The code keeps the larger count.
- **Bases.**
  - The randomized SVD with q power iterations costs (2q+2)ℓ solves, with ℓ = min(k+o, p, n);
    with one power iteration that is 4(k+o) (c_Q ≈ 4).
  - Sketch-then-pivot costs ℓ + k solves (ℓ ≥ k), plus k more for `Ft Q`.
  - Exact pivoting needs all p rows (p adjoint solves): this is the data-space baseline.

## Memory at scale

- CG keeps four n × (k+N) blocks (X, R, P and the product).
- Lockstep Lanczos with full reorthogonalization keeps the whole basis, ℓ × n × (k+N) numbers,
  plus `Ft V_m` (ℓ × p × (k+N)). At n ≈ 10⁵, ℓ = 30 and k+N = 130 that is 3.1 GB for the basis.
  Larger runs must process the columns in chunks; the runs are independent, so chunking
  changes neither values nor solve counts, only the number of PDE sweeps.

## What the tests check

- **Unbiasedness:** exact enumeration over Rademacher sign vectors (`test_core.py`, and the
  matrix-free estimators in `test_estimators_mf.py`).
- **Gradients:** finite differences against every analytic gradient (`test_estimators_mf.py`,
  `test_reduced_optimizers.py`, `test_tailopt.py`).
- **Convexity:** of the A-objective and of minus the D-objective, by the midpoint inequality
  along random segments of W_s (`test_estimators_mf.py`), and of the dense objectives
  (`test_reduced_optimizers.py`).
- **Matrix-free = dense:** `test_linop.py`, `test_pde_forward.py`, `test_deflation_mf.py`,
  `test_estimators_mf.py`.
