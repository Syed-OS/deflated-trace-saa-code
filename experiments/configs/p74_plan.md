# Step 7.4 certificate coverage study: pre-registered design

Fixed on 2026-12-15, before any of these runs (reporting standard of the timeline: instances
and stopping rules fixed before any method comparison). A change after the first run needs a
decision-log entry that says what changed and why.

The timeline asks for hundreds of independent repetitions, and a check that the empirical
coverage of each certified bound is at least 1 − δ, with binomial confidence intervals.

## What earlier phases already show, and what this study adds

- **Phase 5 (D-026).** 648 a posteriori certificates on the Phase 3 testbed, with no failure.
  That is one probe draw per (instance, design, N′), so it is not a coverage frequency per
  cell. The certificates were 1.2–2.2× the true gap.
- **Phase 6 (D-028).** One-sided probe certificates (prop:probe(a)): coverage ≥ 0.94 in each of
  40 cases (8000 draws). The smallest Clopper–Pearson upper bound was 0.969.
- **Step 7.2 E1.** It measures the event of Theorem A (q̃(Z) ≤ r_N) on synthetic instances.

This study adds four things:
- repeated draws per cell, so each coverage is a frequency with an interval;
- the stress settings where the certificate is closest to failing: the radius r near 1,
  δ = 0.5, and adversarial designs;
- the event used in each proof, measured directly. It is the sharp test: the stated claims
  hold with a wide margin;
- a run at n ≈ 10⁵.

## Certified statements tested

| Id | Statement | Claim tested | Proof event, measured directly |
|---|---|---|---|
| C1 | thm:cert (A, a posteriori) | bound ≥ Φ_A(w) − Φ_A(w*) | for every i, the stochastic part ĝ_i^S of ‖u_i‖² satisfies \|ĝ_i^S − g_i^S\| ≤ r·g_i^S, with g_i^S = ‖P⊥u_i‖² exact; this event implies bound ≥ FW gap ≥ excess |
| C2 | cor:spend (sequential validation) | all certificates along one run hold at once, with δ_j = 6δ/(π²j²) | the C1 event at every validation j |
| C3 | prop:probe(a) (probe certificate for ρ_k(Q)) | ρ̂_k ≥ ρ_k(Q) | the same: the claim is the event |
| C4 | Theorem A, probabilistic step | q̃(Z) ≤ r_N | the same: the claim is the event |

- **No D-criterion certificate is tested.** The theory has no a posteriori certificate for
  Φ_D, and the a priori D bounds rest on the same event as C4 plus a deterministic quadrature
  bound.

## Instances

1. **Phase 3 testbed** (n = 10⁴, p = 900; `configs/p3_testbeds.json`, base discretization,
   reduced coordinates as in `p55_certificate.py`). Every κ ∈ {10⁻¹, 10⁻², 10⁻³} and
   s ∈ {10, 40, 160}.
2. **Step 7.3 testbed** (n = 99 856, p = 3600, data space, `dataspace.a_posteriori_A_DS`).
   - C1 runs at κ = 10⁻² and s = 40 only.
   - C3 runs at κ ∈ {10⁻¹, 10⁻²}.
   - These runs wait for Step 7.3's stage 2, which supplies the reference designs and bases.

## Designs (C1)

The certificate holds for any w that is independent of the validation probes. Each design below
is fixed before the validation draws.

| Design | Why |
|---|---|
| w*, the exact A-optimal design | the design a user would certify |
| the SAA minimizer at k = 30, N = 300, from probes independent of the validation probes | the intended use |
| the compressed optimum at k = 20 | the intended use, compression side |
| the stochastic Frank–Wolfe iterate after 5 iterations | far from optimal, large gap |
| uniform w = (s/p)·1 | smooth design |
| the vertex s·e_i at the row with the largest ‖P⊥a_i‖² | adversarial: all mass on the row with the largest stochastic part |
| the vertex s·e_i at the row with the largest ratio g_i^S/g_i^Q | adversarial: the row where deflation helps least |

## Settings

- **Bases.** The truncated SVD at k ∈ {0, 30} on the Phase 3 testbed, and `rsvd` at k = 30 on
  the Step 7.3 testbed.
- **N′.** N′ ∈ {30, 100, 1000}.
- **δ.** δ ∈ {0.05, 0.5}. At δ = 0.5 the radius is smallest, so the test is most sensitive.
- **Vacuous cells.** At p = 900, δ = 0.05, the radius is r = 1.88 at N′ = 30 (vacuous), 0.86 at
  N′ = 100 and 0.23 at N′ = 1000. At δ = 0.5 they are 1.59, 0.74 and 0.20. At p = 3600 and
  N′ = 100 (Step 7.3), r = 0.93. A vacuous cell (r ≥ 1, bound = +∞) is reported as vacuous,
  not as covered.
- **Repetitions.**
  - C1, Phase 3 testbed: 1000 per cell at N′ ∈ {30, 100} and 500 at N′ = 1000.
  - C1, Step 7.3 testbed: 200 per cell at N′ = 100.
  - C2: 500 runs.
  - C3: 1000 per cell on the Phase 3 testbed and 200 per cell at scale.
  - C4: 1000 per cell.
- **Sharing draws.** One validation draw is shared by all designs, both δ and all s at a given
  (κ, k, N′). Each certificate is valid marginally, so each cell's frequency is a valid
  coverage estimate. Cells that share draws are not independent, and the report does not
  combine them as if they were.
- **C2.** On the Phase 3 testbed at κ = 10⁻², s = 40: stochastic Frank–Wolfe as in Step 7.3 (A, step 2/(t+2), N = 10 fresh probes per
  iteration, k = 30), with validations at iterations 1, 2, 4, …, 128 (j = 1, …, 8). Each
  validation uses N′ = 100 new probes at δ_j. Coverage counts a run as covered only if every
  certificate in it holds.
- **C3.** ℓ ∈ {20, 50} Gaussian probes and δ_ρ ∈ {0.05, 0.5}. Bases: `rsvd` at k ∈ {10, 50} and
  the sketched-pivoting basis at k = 50.
- **C4.** N ∈ {10, 100, 1000}, δ ∈ {0.05, 0.5}, k ∈ {0, 30} (SVD), on the Phase 3 testbed.

### Amendment A1 (2026-12-15, before any run; recorded in D-034)

- **C2 uses N′ = 300 per validation, not 100.** With error spending at p = 900, N′ = 100 makes
  the certificates vacuous (r ≥ 1) from j = 4 at δ = 0.05: r₁ = 0.88 and r₄ = 1.02. Most of
  the sequential claim would then hold trivially.
- At N′ = 300, r_j runs from 0.46 to 0.55 for j = 1, …, 8 at δ = 0.05, and from 0.40 to 0.50 at
  δ = 0.5.
- The C2 budget rises to about 1.5 core-hours.
- This was found by the smoke test of the C2 driver.

## Reported

- **Per cell:**
  - the coverage of the claim and of the proof event;
  - a Clopper–Pearson 95% interval for each;
  - the test "coverage < 1 − δ", which counts as a failure only if the interval's upper end is
    below 1 − δ.
- **Conservativeness per cell:**
  - the median of bound/FW gap and of bound/excess;
  - the smallest factor c ≤ 1 such that c·bound still covers the excess (or the FW gap) in a
    fraction ≥ 1 − δ of the draws. This is an empirical calibration of the bound.
- **For C1:** the union-bound slack, i.e. the fraction of coordinates i that violate their own
  radius, averaged over draws, against the per-coordinate level δ/p.
- **Across all cells:** the number of failing cells, listed with their configurations. No
  multiplicity correction is applied: the list is reported as is.

## Predictions

1. **Every non-vacuous cell's claim** has coverage ≥ 1 − δ, and no cell fails the Clopper–Pearson
   test. The claims are conservative: Phase 5 found the certificate at 1.2–2.2× the gap, and the
   gap at 60–10⁴× the excess at SAA designs.
2. **The proof events** (C1, C2) also cover at ≥ 1 − δ in every non-vacuous cell. The
   per-coordinate violation rate is far below δ/p, because the pair lemma's tail is not tight
   for Rademacher probes. A failure here would contradict the pair lemma or the union bound, and
   would be investigated before anything else.
3. **The adversarial vertex designs** have the smallest calibration factor c, i.e. they are the
   designs where the certificate is least conservative.

## Compute budget

| Item | Estimate (core-hours) |
|---|---|
| C1, Phase 3 testbed: shared draws, 3 κ × 2 k × (1000·(30 + 100) + 500·1000) probe columns, each costing n·r ≈ 9·10⁶ flops | about 3 |
| C1, Step 7.3 testbed: 200 draws × F Z′ with Z′ of 100 columns (n·p·100 ≈ 3.6·10¹⁰ flops, about 15 s each) | about 1 |
| C2: 500 runs × 128 iterations × 10 probes, plus 8 validations of 100 probes | about 2 |
| C3 and C4 | about 1 |

That is about 7 core-hours. Every cell caches its draws' outcomes, so the run is resumable.

## Seeds

- Base seed 7400.
- Validation draws use `default_rng([7400, id, κ index, k, N′, rep])`, with id = 1, 2, 3, 4
  for C1–C4.
- Designs that need probes (SAA, stochastic FW) use `default_rng([7400, 9, κ index, s, …])`,
  which is disjoint from the validation streams.
- Key layout as implemented (clarification, 2026-12-15, before any full run): C1
  `[7400, 1, κ index, k, N′, rep]`; C2 `[7400, 2, κ index, k, N′, run, j]`, with j the
  validation index; C3 `[7400, 3, κ index, k, ℓ, basis id, rep]`, with ℓ in the place of N′;
  C4 `[7400, 4, κ index, k, N, rep]`. Draws are therefore not shared across k.
- The Step 7.3 testbed part (`p74_scale.py`) uses the same keys with a trailing 73, e.g.
  `[7400, 1, κ index, k, N′, rep, 73]`, so its streams are disjoint from the Phase 3 ones. Its
  rsvd basis for C1 is Step 7.3's stage-2 basis (`p73_actual.rsvd`); its C3 bases come from
  `[7400, 9, κ index, 3, k, basis id, 73]`.

### Erratum (2026-12-15, before any full run)

Prediction 3 says "the smallest calibration factor c, i.e. … least conservative". By the
definition under Reported, c is the (1 − δ)-quantile of gap/bound: it is near 1 when the bound
is tight and small when the bound is conservative. The least conservative designs therefore
have the **largest** c. The "i.e." clause states the prediction; the report tests it in that
form (largest median c*, per testbed).
