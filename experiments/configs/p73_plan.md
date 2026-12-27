# Step 7.3 PDE study at scale: pre-registered design

Fixed on 2026-12-15, before any of these runs (reporting standard of the timeline: instances
and stopping rules fixed before any method comparison). A change after the first run needs a
decision-log entry that says what changed and why.

The timeline asks for:
- the regime map at scale (total PDE solves to certified ε, for every strategy, across κ and ε);
- SVD against tail-optimal deflation;
- the A- and D-criteria;
- five baselines: undeflated shared-probe SAA, fresh probes per iteration, pure compression at
  matched cost, exact data-space computation where feasible, and the Eswar–Rao–Saibaba
  column-subset-selection method.

The design below follows P3.5 (`p35_strategies.py`) so that the two scales can be compared row
for row. Everything new at this scale is marked as such.

## Testbed

- **Model (as P3.2, D-018):**
  - 2D advection–diffusion with the Phase 3 velocity field, speed 1;
  - Crank–Nicolson with 2 Rannacher start-up steps;
  - bilaplacian prior with ℓ = 0.2 and Robin boundary;
  - σ = 0.01;
  - observation times {0.25, 0.5, 0.75, 1}.
- **Scale:**
  - N = 316, so n = 99 856;
  - dt = 0.005 (P3.2's base step), so J = 200 steps;
  - sensors on a 30 × 30 grid with margin 0.05, so p = 3600 rows (sensor × time);
  - one design weight per row, as in Phase 3.
- **Grid:** κ ∈ {10⁻¹, 10⁻², 10⁻³} and budgets s ∈ {10, 40, 160}, as in Phase 3.
- **Discretization check.** Reported, not a gate. Its subject is the leading 100 squared singular
  values of Ft at N = 316, compared with two variants:
  - N = 224 (n = 50 176), with the same sensors and dt, for every κ;
  - dt = 0.0025 at N = 316, for κ = 10⁻³ (the least converged case in P3.2).

  The variants are computed matrix-free by the randomized SVD (k = 100, oversampling 20, two
  power iterations). The table reports the relative differences.
- **Larger p.** p = 14 400 (16 observation times) was considered and dropped: Ft would take
  11.5 GB, so the exact data-space reference does not fit in this machine's 15 GB. p = 3600 is the
  largest p for which every strategy can be measured against an exact reference.

## The exact reference (data space)

1. **Assembly.** Ft is assembled by adjoint sweeps over chunks of sensors, using
   `operators.assemble_Ft` on each chunk, and cached on disk (git-ignored).
   - It costs p adjoint solves in the unit c_F of def:cost.
   - The wall clock is also reported. It is lower than p full sweeps, because rows observed
     early need short sweeps.
2. **Gram matrix and spectrum.** K = Ft Ftᵀ (p × p) and its eigendecomposition K = UΣ²Uᵀ.
3. **Data-space evaluation.** Every quantity below is computed exactly, to rounding, from K and
   from G = Ft·Y_b, where Y_b = [Q, P⊥Z/√N] (p × (k+N)). Notation: S = supp w, m = |S|,
   C = W_S^{1/2} K_SS W_S^{1/2}, and h(x) = log(1+x)/x.
   - Φ_A(w) = n − m + tr(I_m + C)⁻¹;
   - Φ_D(w) = log det(I_m + C);
   - hat Φ_A(w) = n − tr(B̃ᵀ(I_m + C)⁻¹B̃), with B̃ = W_S^{1/2} G_S (Woodbury);
   - hat Φ_D(w) = tr(B̃ᵀ h(C) B̃), since log(I + BᵀB) = Bᵀ h(BBᵀ) B.

   The gradients follow from the same factorization. Unit tests tie these to the dense
   reference on small instances before any run.
   - These are the objectives the matrix-free layer computes, evaluated without PDE solves.
   - So the actual excess of every strategy is exact. Its cost in solves comes from the
     measured counts of the matrix-free layer (def:cost, lem:evalcost), which are checked at
     scale on the sample below.
4. **Reference designs.** A- and D-optimal w* for every (κ, s) on W_s: 18 designs.
   - Solver: the sequential QP of P3.4 (`optimizers.minimize_simplex`), warm-started from
     `projected_gradient`.
   - Stopped at relative FW gap ≤ 10⁻¹⁰ or 200 QP steps. The gap reached is reported.
   - D* is bounded above by the certified bound from the FW gap.

## Bases: SVD against tail-optimal

Ranks k ∈ {5, 10, 20, 50, 100, 200, 400}. Five bases, each with its tail ρ_k(Q) computed exactly
in data space as max_i (K_ii − ‖(FtQ)_i‖²):

| Basis | How | Solves |
|---|---|---|
| `svd` | exact truncated SVD (from K) | ideal 2k |
| `rsvd` | `deflation.Q_rsvd_mf`, oversampling 10, one power iteration; **the basis that compression and correction use at scale** | 4(k+10) |
| `sketch` | `deflation.Q_sketch_pivot_mf`, ℓ = k + 10 | ℓ + 2k |
| `greedy` | pivoted Cholesky on K (= pivoted QR on the rows; data space) | p |
| tail-optimal | Fantope dual lower bound on ρ*_k and the best primal subspace (`tailopt`) | p |

- **Tail-optimal at this scale.** The Fantope problem is solved on the leading r′ = min(r, 1200)
  SVD coordinates of L = UΣ.
  - This is still a valid lower bound on ρ*_k. For any k-dimensional S, the distance of l_i to
    S is at least the distance of its leading r′ coordinates to the projection of S, which has
    dimension at most k.
  - The primal subspace is embedded back and evaluated on the full rows, so it is a valid
    upper bound.
- **Reported:** ρ_k(basis)/lb for every basis, and the effect of each basis's ρ_k on the
  certified costs below.
- **Not computed at this scale:** the worst-case compression brackets of Phase 6 (R*, U*). An
  ascent costs O(p(r−k)²) per step, about 36 hours for the full grid. Phase 6 found the bracket
  tight (median 1.001) on the p = 900 testbed.

## Strategies and certified cost (the regime map)

For each (κ, s, criterion), the certified excess ε runs over 241 log-spaced values from sρ₀ down
ten decades, as in P3.5. Each strategy's cost is minimized over its configurations.
Costs are in c_F; dense flops are left out of every strategy, as in def:cost(iv).

| Strategy | Certified excess | Cost |
|---|---|---|
| exact data space | FW-gap tolerance | p (assembly) |
| compression, ρ known | sρ_k(Q) | c_Q k: ideal 2k with `svd`, real 4(k+10) with `rsvd` |
| compression, matrix-free certified (**new**) | s ρ̂_k, the probe certificate of prop:probe(a) with ℓ_ρ = 50 Gaussian probes, δ_ρ = 0.05 (one seeded draw per (κ, k)) | 4(k+10) + 50 |
| deflated shared-probe SAA (k, N), `rsvd` basis | Cor. A-excess 2sρ_k(1+m(D*)) r_N, δ = 0.05 | c_Q k + T(k+N)(γ+1) |
| undeflated shared-probe SAA | the same with k = 0 | T·N(γ+1) |
| D-criterion SAA | 2sρ_k(1+m) r_N + 2η(n+k), with ℓ = ℓ_req(1+sρ₀, η) (prop:Dcrit(d)) | c_Q k + T(k+N)(2ℓ−1); the measured count, below def:cost's 2ℓ |

- **T and γ for SAA.**
  - T ∈ {10, 50}, plus T = 3 for a warm start, as in P3.5.
  - γ = 2n_CG, with n_CG measured as in P3.5 (CG at w* to relative residual 10⁻⁶, worst
    column) and checked at scale on the sample below.
- **Sensitivity (new): an ideal solver.** The SAA curves are also drawn with γ + 1 = 2, as if
  every solve with M_w cost one forward and one adjoint solve. This bounds what any
  preconditioner could gain.
- **D\*.** D* is the certified upper bound from the reference designs. It favours correction
  slightly, as in P3.5.
- **Fresh probes per iteration.** This baseline has no a priori uniform certificate: its
  iterates do not minimize one SAA objective, so Theorem A does not apply. It enters the
  certified comparison only through the a posteriori certificate (thm:cert) at its returned
  design, measured in the runs below, at cost T·N(γ+1) + (k+N′)(γ+1) with N′ = 100.
- **Outputs:**
  - the cost curves per (κ, s, criterion);
  - a winner map over (κ, ε) per s and criterion, with the cost ratio of the best certified
    correction to the best certified compression;
  - the cheapest certified correction against p (assembly).

## Actual excess at matched cost

Excess Φ(ŵ) − Φ(w*) is computed exactly against the reference.

- **Compression.**
  - Grid: every (κ, s), A and D, k as above, `rsvd` and `svd` bases.
  - The compressed problem is solved to relative FW gap ≤ 10⁻¹⁰.
- **Shared-probe SAA (deflated and undeflated).**
  - Grid: A for every κ at s = 40, and D at κ = 10⁻², s = 40. k ∈ {0, 10, 30, 100} with the
    `rsvd` basis, N ∈ {10, 100, 1000}, seeds {0, 1, 2}. That is 108 A runs and 36 D runs.
  - The SAA minimizer is computed in data space, stopped at relative FW gap ≤ 10⁻⁸ or 500
    iterations.
  - Its cost is charged with T ∈ {10, 50}. Charging the exact minimizer at T iterations is
    optimistic for SAA, as in P3.5.
- **Fresh probes per iteration.**
  - Method: stochastic Frank–Wolfe with step 2/(t+2) and N fresh Rademacher probes per
    iteration (deflated with the `rsvd` basis), returning the last iterate. It is
    parameter-free, so no step size is tuned.
  - Grid: every κ at s = 40, A only; k ∈ {0, 30}, N ∈ {10, 100}, T ∈ {10, 50, 200}, seeds
    {0, 1, 2}. That is 108 runs.
  - Also reported: the a posteriori certificate with N′ = 100 fresh probes at the returned
    design.
- **Matched cost.** Each SAA and fresh-probe configuration has a cost C. It is compared with
  compression at the largest k whose cost is ≤ C, and with the exact data-space solution when
  C ≥ p.
  - Reported: the fraction of configurations in which compression has the lower actual excess,
    and the median ratio of excesses.

### Amendment A1 to the matched-cost comparison (2026-12-15, decision D-033; before any result)

- **What the smoke test of the report showed.** At this scale every correction configuration
  costs more than assembly. Even the cheapest one (T = 10, k = 0, N = 10, n_CG = 29) costs
  10·10·59 = 5900 > p = 3600 solves. So the comparator above is always the exact optimum, with
  excess 0, and prediction 2 holds trivially.
- **What is added.** A second comparison with the best compression *in the grid*: the largest k
  with cost ≤ C, never the exact optimum. It is labelled "grid-only". It reports the same
  fraction and median ratio. The pre-registered comparison and its verdict are reported
  unchanged.
- **The cost of a D-criterion SAA run, which the plan did not fix.** It is charged at the
  A per-probe cost γ + 1, not at 2ℓ − 1 Lanczos solves. This is optimistic for SAA whenever
  ℓ > n_CG.
- **The a posteriori certificate.** It is computed for every fresh-probe design as written
  above: N′ = 100, δ = 0.05, one independent probe draw per (N, seed), the run's own `rsvd`
  basis. It is the `cert` part of stage 3.

### Amendment A3: a preconditioned secondary analysis (2026-12-19, decision D-067)

- **Timing.** Added after the P3.5 and P5.5 recomputes on the 10⁴ testbed (p35_precond.py,
  p55_precond.py), which showed the margins there shrink to 1.1–12 with the block
  preconditioner of rem:precond. Added before any p73 cost result was seen. It is a secondary
  analysis; the primary analysis and its verdicts stay as pre-registered.
- **What is added.** For each (κ, s) and each SAA rank k ∈ {0, 10, 30, 100}, n_CG^pc(k) is
  measured at w* with the block preconditioner Q(I + QᵀH(w)Q)Qᵀ + P⊥ of the run's `rsvd` basis
  (relative residual 10⁻⁶, worst of 3 right-hand sides, plus one, as for n_CG). The certified
  cost curves, the winner map and the matched-cost comparison are recomputed with
  γ(k) = 2 n_CG^pc(k) for SAA and for every a posteriori certificate.
- **Reporting.** Both analyses are reported side by side, the preconditioned one labelled
  "post hoc". The pre-registered ideal-solver curve (γ + 1 = 2) remains the bound on what any
  solver could gain.

## Eswar–Rao–Saibaba column subset selection (binary D-optimal designs)

Their problem selects exactly s rows (w ∈ {0,1}^p, Σw = s). Every binary design lies in W_s, so
the continuous optimum Φ_D(w*) is an upper bound for every method. For s ∈ {10, 40, 160} and every
κ, the methods below are compared by Φ_D of the binary design and the solves used:

| Method | Description | Solves |
|---|---|---|
| GKS (their RandGKS, Alg. 3.1) | randomized SVD with one subspace iteration and oversampling 20, then pivoted QR on U_sᵀ (the sensor-space singular vectors), selecting s rows | 4(s+20) |
| RAF-OED (their Alg. 4.1, adjoint-free) | Y = FtΩ with a Gaussian Ω of d = s + 20 columns, then pivoted QR directly on Yᵀ; the first s pivots | s + 20 forward |
| greedy | classical greedy log-det on the rows (data space; (1−1/e) for the submodular objective) | p |
| ours, rounded naively | the compressed continuous D-optimum at rank k = 50 (`rsvd`), rounded to its s largest weights | 4(k+10) |

- The settings follow their Appendix D.1 (arXiv:2402.16000v3). Their leverage-score hybrid
  (Alg. 5.1) is not included.
- The naive rounding carries no guarantee. Rounding with guarantees is Phase 8 option B.
- Reported: Φ_D relative to the continuous upper bound, and the solves.
- No prediction is registered for this comparison.
- **Amendment A2 (D-038, before the run).** Binary designs cannot use replication, and rank
  H_S ≤ s, so the continuous optimum over W_s overstates what they can reach. Each row also
  reports Φ_D relative to min{continuous optimum, Hadamard bound Σ_{top s} log(1 + K_ii),
  spectral bound Σ_{j ≤ s} log(1 + σ_j²)}. One method is added: the compressed D-optimum over
  the box W_s ∩ [0, 1]^p (Frank–Wolfe), rounded to its s largest weights.

## Matrix-free validation at scale (sample)

These runs use `operators.PDEForward` at n = 99 856 and never touch Ft. Their purpose is to check
the counted costs and the data-space values.

1. **Probe certificate and basis.** For κ ∈ {10⁻¹, 10⁻²}, s = 10, at the A-optimal w*: the
   `rsvd` basis at k = 10, and the probe certificate with ℓ_ρ = 50. Both are compared with the
   exact ρ_k(Q).
2. **A objective.** `DeflatedSAA_A.value_grad` with k = 10, N = 10 and CG tolerance 10⁻⁶.
   - Reported: n_CG per column, solves, and wall clock per solve in block mode; memory of
     the factors and working arrays against the dense Ft (added before the run, D-037).
   - Value and gradient are compared with the data-space evaluation. Agreement is expected to
     within the CG tolerance.
   - Runs at κ = 10⁻¹. At κ = 10⁻² it runs only if the measured κ = 10⁻¹ time projects to under
     4 hours.
   - κ = 10⁻³ is not run: P3.5's n_CG = 284–966 projects to days. That projection is reported
     as a result.
3. **D objective.** `DeflatedSAA_D.value` with k = 10, N = 10 at κ = 10⁻¹.
   - ℓ runs over 10, 20, 40, 80 until the value changes by less than 10⁻⁶ relative.
   - Reported: the ℓ needed, against the a priori ℓ_req(1 + sρ₀, η).

## Pre-registered predictions

1. **Certified, at every (κ, s, ε) and both criteria.**
   - Certified correction is never cheaper than certified compression.
   - It is never cheaper than the exact data-space computation either (p solves).
   - Reason: rank F̃ ≤ 3600, far below Theorem D's threshold R_min = 16T(γ+1)t′(1+m)²/c_Q
     (2·10⁵ to 2·10⁷ with P3.5's n_CG and T = 10). So the prediction is a consequence of
     Theorem D in the cost model; the experiment checks it with quantities measured at scale.
   - With the ideal solver (γ + 1 = 2), c_Q = 4 and t′ = log(p(p+1)/δ) = 19.4, the threshold
     is 155·T·(1+m)², that is 3.6·10³·T at P3.5's smallest m = 3.8. At T = 1 it is about p
     itself, so the ideal-solver curves at T = 3 are where the prediction is closest to
     failing.
   - This is the prediction most likely to be robust. The ideal-solver sensitivity tests it
     with γ + 1 = 2.
2. **Actual excess at matched cost.** Compression has the lower excess in most configurations.
   P3.5 found compression ≥ 13× better in actual excess at n = 10⁴.
3. **SVD against the tail-optimal bound.** The `svd` basis is within 1.03–4.3 of the lower bound
   (the Phase 6 range at p = 900), and within a factor 10 at every k.
4. **Assembly.** Assembly plus exact optimization is the cheapest certified strategy for small
   ε at every κ: the cost cap p of P3.5 binds at this scale too.

A prediction that fails is reported as such, with a decision-log entry.

## Compute budget

Measured costs at n = 99 856 (D-031):
- setup takes 1.3–1.8 s;
- a forward step costs 8.2 ms per column, and an adjoint step 7.5 ms (in blocks of 64);
- chunked assembly costs 1.07 s per row (32 sensors, 128 rows, peak 0.85 GB), so 1.07
  core-hours per κ.

Estimates (core-hours):

| Item | Estimate |
|---|---|
| assembly (3 κ) | about 3 |
| discretization check | about 2 |
| K, its eigendecomposition, Fantope on r′ ≤ 1200 (7 ranks × 3 κ) | about 3 |
| 18 reference designs, compression grid | about 3 |
| 144 SAA minimizers, 108 fresh-probe runs | about 6 |
| matrix-free sample | 1–4 |

That is about 18–21 core-hours, or 5–6 hours on 4 cores. Every job caches its result, so the run
is resumable. Memory: Ft takes 2.9 GB per κ and is memory-mapped from disk. One κ is held at a
time.

## Stopping rules and failure reporting

- **Optimizations:** stopped at the gaps stated above or at their iteration caps. A run that hits
  the cap is reported with the gap reached, not dropped.
- **Seeds:** base seed 7300. Probes and sketches use `default_rng([7300, κ index, s, k, N,
  seed])`.
- **Failures:** a run that fails (memory, non-convergence of CG within 10 n iterations) is
  reported in the results table with its cause.
- **Results:** every number in the eventual paper section is a generated macro from
  `results/p73_*`, as in Phases 4–6.
