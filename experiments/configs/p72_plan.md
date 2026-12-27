# Step 7.2 synthetic suite: pre-registered design

Fixed on 2026-12-15, before any of these runs (reporting standard of the timeline: instances
and stopping rules fixed before any method comparison). A change after the first run needs a
decision-log entry that says what changed and why.

## Instances

All are dense, with n ≤ 400. Rows are scaled to ρ₀ = max_i ‖a_i‖² = 1, and the budget s is set
through sρ₀ ∈ {1, 10, 100}.

| Family | Generator (`dtoed.benchmarks`) | Parameters |
|---|---|---|
| controlled spectrum and tail profile | `controlled_family` | spectrum poly α ∈ {0.5, 1, 2}, exp α = 0.2; coherence μ ∈ {0, 0.5, 0.9, 1} |
| coherent (clustered rows) | `coherent` | 3 and 10 clusters, spread 0.05 |
| coordinate-aligned | `aligned` | noise 0.05 |
| spiky tail | `spiky_tail` | α = 1.5, 3 spikes of norm 0.5 |
| outlier (extremal for the SVD) | `tailopt.outlier_instance` | the family of the tail note's prop:svd |

- Sizes: p ∈ {100, 400} and n = 200 for every family. In addition, p = 1600 with n = 400 for the
  controlled family with poly α = 1 (all four μ; the large-p grid below).
- Seeds: base seed 7200, and instance j of a configuration uses `default_rng(7200 + 1000·c + j)`,
  where c is the configuration's index in the order of the table.
- Instances: the counts are in the compute budget of E1.

## Relation to earlier phases

- E2 and E3 extend Phase 4 scripts that already ran:
  - `p42_lower.py` (prop:lb, p up to 10⁵ through the exact block reduction);
  - `p43_rates.py` and `p43_tied.py` (rates, N up to 10⁶).
  The suite reruns them under this plan's seeds and reporting standard, and adds bootstrap
  intervals and the E1 families where they apply.
- E1 is new in scope: the controlled families, four bases, and the certified bracket of Phase 6.

## E1. Bound against measured uniform error (Prop. 1, Theorems A and B of v1)

- **Bases:** truncated SVD, greedy pivoting, sketch-then-pivot (ℓ = k + 10), and the randomized
  SVD with one power iteration. Ranks k from the compute budget below, kept below the numerical
  rank.
- **Prop. 1 (compression).** The measured E_φ(Q) is bracketed by multistart exponentiated-gradient
  ascent from 4 starts (uniform, the vertex of the maximal tail, tail-proportional, and R*'s
  maximizer) and by min{R*, U*, L_φ sρ_k}, each certified by its Frank–Wolfe gap. This is the
  protocol of `experiments/p6_tail.py`.
- **Theorem A.** N ∈ {10, 100, 1000}, δ = 0.05, and 200 probe draws per (instance, k, N). The
  bound factors as sρ_k(1+m)·q̃(Z) (deterministic step) times q̃(Z) ≤ r_N (probabilistic step),
  and the slack of each step is reported separately:
  - the frequency of q̃(Z) > r_N over the 200 draws, with a Clopper–Pearson 95% interval,
    against δ, and the median of q̃(Z)/r_N;
  - on the first draws (see the compute budget), the uniform error sup_W |Û_N − U| by ascent, a
    lower bound on the supremum, compared with sρ_k(1+m)q̃(Z) and with sρ_k(1+m)r_N.
- **Theorem B.** p ≤ 400 and N ∈ {100, 1000}, on the same draws. The excess Φ(ŵ) − Φ(w*), with ŵ
  the SAA optimum and w* the exact optimum, both solved by `minimize_simplex` to a Frank–Wolfe
  gap ≤ 10⁻¹⁰ relative. It is compared with 2sρ_k(1+m)q̃(Z) and with 2sρ_k(1+m)r_N.
- **Criteria:** A (φ = g) and D (φ = log(1+·)).
- **Compute budget**, fixed with the design. A first count of the cross product above gave
  about 5200 brackets plus the Theorem A ascents, roughly 9 hours on 4 cores, so the design is
  cut as follows:
  - *Main grid:* the A-criterion at sρ₀ = 10, every configuration with p ≤ 400, k ∈ {5, 20},
    4 bases and 5 instances (1 for the deterministic outlier family). About 1600 brackets.
  - *Budget and criterion grid:* sρ₀ ∈ {1, 10, 100} × {A, D} for the controlled family with
    poly α = 1, p = 400, μ ∈ {0, 1} and k = 20, with 4 bases and 5 instances.
  - *Large p:* p = 1600 for the controlled family with poly α = 1 and all four μ, k ∈ {5, 20, 50},
    the SVD and greedy bases, and 2 instances.
  - *Ascents:* 300 iterations each for the bracket (from the four starts) and for R* and U*.
  - *Theorems A and B:* p ≤ 400, the SVD and greedy bases, and the A-criterion at sρ₀ = 10.
    Theorem A uses q̃ on all 200 draws. The uniform error sup |Û_N − U| is computed on the first
    2 draws, by ascent of both signs from the vertex of the maximal tail (200 iterations).
    Theorem B runs on the same 2 draws with N ∈ {100, 1000}.
  This is about 2–3 hours on 4 cores in all.

## E2. Excess-error rates: curved against flat

- **Curved:** the controlled family with poly α = 1, μ = 0.5 and p = 400. Quadratic growth holds
  on every instance (prop:QG(a)). Here its constant is moderate and d_𝒱 is small, so the fast
  regime starts early.
- **Flat:** the instance of `prop:lb` (lower-bound note, Part I), with p = 4096 and sρ = 1.
- N ∈ {10, 20, 50, …, 10⁴} (1-2-5 steps) and 200 seeds per N.
- Reported: the mean excess with a bootstrap 95% interval, and the fitted log–log slope with its
  interval. For curved, the slope is fitted over the last 5 points. For flat, it is fitted over
  N ∈ [20, 500] (N ≪ p), and also separately past the transition.
- Predicted:
  - curved: slope −1 (thm:F), with N·E[Δ] → C (cor:limit);
  - flat, for N ≪ p: Δ ≳ x/(3e(2+x) t_p √N) with t_p² ≈ 2 log(p/(x√N)) (cor:slowrate), i.e. slope
    −1/2 up to the logarithm;
  - flat, for N ≳ d_𝒱: the fast rate of thm:dichotomy(a).
  The transition between the two regimes is itself a reported quantity.

### Amendment A1 to E2 (2026-12-15, decision D-032; before the full E2 run)

- **What was wrong.** The prediction "flat, for N ≳ d_𝒱: the fast rate of thm:dichotomy(a)" is
  mis-specified. N ≥ d_𝒱 is necessary for ϑ < 1, not sufficient: the third term of
  thm:dichotomy(a) needs 2r(x_𝒱) < 1, which on this instance holds only for N ≳ 2·10⁵. By
  prop:fast and thm:dichotomy(b), the 1/N regime begins near x√N ≳ p√(log p), i.e.
  N ≈ 1.4·10⁸. The sharp-order slow curve x/(t_p√N) meets the fast limit at N ≈ 2.2·10⁶. On
  the grid above (N ≤ 10⁴), the flat instance is in its slow regime throughout.
- **How it was found.** By computing these thresholds from the note's statements while writing
  the E2 driver. The smoke test (3 seeds, N ≤ 200) did not reach the regime in question.
- **What changes.** The flat instance is also run on the 1-2-5 grid 2·10⁴, …, 10⁹, with the
  same 200 seeds per N and the same seeding. A flat draw costs O(p) whatever N is, so the
  extension costs seconds.
- **Added outputs.** The slope past the measured breakpoint and past N = 1.4·10⁸, the measured
  breakpoint itself, and N·E[Δ] against the prop:fast limit p²/(4(p + x)).
- **Predicted.** On the extended grid, the slope tends to −1 and N·E[Δ] tends to p²/(4(p + x)),
  with the transition between 10⁶ and 10⁸.
- **What does not change.** The pre-registered grid, windows and fits are reported as written,
  next to the amended ones. The original prediction is reported as stated: it fails on the
  original grid, by the theorems themselves. The curved instance is unchanged.

## E3. Lower-bound instances: √(log p) growth

- The instance of `prop:lb` and the spread designs of `prop:spread`, with p = 2^m for
  m = 4, …, 12, N = 1000 and sρ = 1.
- 500 seeds per p. Reported: the median and the 0.95-quantile of the uniform error, against the
  lower bound of prop:lb and Theorem A's upper bound.
- Predicted: both grow like √(log p / N). By cor:sharp(a), asymptotically (N → ∞, log p/N → 0),
  Theorem A's bound is within 2(1+m(sρ)) of the prop:spread lower bound with L = ⌈log p⌉, and
  within 2(1+sρ)(1+m(sρ)) of the single-sensor bound of prop:lb. The suite reports how close
  to these limits the finite-p ratios come.

## Stopping rules and failure reporting

- Every optimizer stops on the Frank–Wolfe gap, or else it is reported as not converged, with
  its gap.
- Every probability is reported as a frequency with a Clopper–Pearson interval.
- Every ratio is reported with the configuration that attains it.
- Run time and solve counts come from `dtoed.linop.SolveCounter` where a matrix-free path is used.
