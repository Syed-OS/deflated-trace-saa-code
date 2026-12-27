"""Step 7.2, E2: excess-error rates of the SAA minimizer, curved against flat. The design is
pre-registered in configs/p72_plan.md (section E2, stopping rules and failure reporting, relation
to earlier phases); this script implements it as written. Points where the plan leaves a choice
open are marked CHOICE below and listed in the docstring of main().

Instances (A-criterion, Rademacher probes, no deflation):
* curved: the controlled family with poly alpha = 1, mu = 0.5, p = 400, n = 200, instance j = 0
  of the E1 configuration (p72_synthetic.make_instance, rho_0 = max_i ||a_i||^2 = 1), budget
  s rho_0 = SRHO_CURVED. The SAA minimizer w_hat and the exact optimum w_* are both computed by
  minimize_simplex (sequential QP, stops on the relative Frank--Wolfe gap), in the reduced
  coordinates of dtoed.reduced, with the probe factor V^T S_N^{1/2} (p43_rates.saa_objective).
* flat: the instance of prop:lb (lower-bound note, Part I) with p = 4096, rho = 1 and s rho = 1.
  The SAA minimizer is the water-filling solution of lem:saa (p43_tied.saa_closed_form), its
  Frank--Wolfe gap on the SAA objective is recorded, and the excess is exact (lem:excess).

For each instance and N in the 1-2-5 grid 10..1e4, SEEDS probe draws; the probe draw of seed j
at N uses default_rng([7200, 2, inst, N, j]) with inst = 0 (curved) and 1 (flat). Amendment A1
of the plan (D-032) adds, for the flat instance only, the 1-2-5 grid 2e4..1e9 (same seeds and
draws), so that its fast regime is reached; every pre-registered window and fit is still computed
on the pre-registered grid, and the A1 fits are reported next to them.

Reported (per instance): the mean excess with a percentile-bootstrap 95% interval (resampling
seeds), the median and quartiles, the fitted log-log slope with a bootstrap 95% interval over the
plan's windows (curved: last 5 points; flat: N in [20, 500], and separately past the
transition), the predicted curves, the transition, solver convergence (counts and worst gap), and
for every probability a frequency with a Clopper--Pearson interval.

Predicted curves:
* curved: slope -1 (thm:F) and N E[Delta] -> C (cor:limit), with C = (1/2) tr(H_F^+ Sigma_g) on
  the face of the optimum (p43_rates.fast_rate_constant, the computation of p43_rates and
  p43_fastrate); also Corollary A-excess 2 s rho_k (1 + m(D^*)) r_N (thm:dichotomy(a), 2nd term);
* flat, N << p: cor:slowrate, Delta >~ x / (3e (2+x) t_p sqrt N) with
  t_p^2 = 2 log(p/(x sqrt N)) (the plan's formula), the same with t_p the largest t satisfying
  (star) of prop:slow (p43_tied.t_star), the finite bound of prop:slow with the frequency of
  Delta above it, the sharp-order curve x/(t_p sqrt N) of rem:constants(3), and the
  deterministic equivalent of rem:fluid;
* flat, fast: p^2 / (4N(p + x)) (prop:fast, thm:dichotomy(b)), i.e. N E[Delta] -> p^2/(4(p+x))
  for x sqrt N >~ p sqrt(log p), and the upper bound of thm:dichotomy(a) (its third term is void
  unless N >= d_V and 2 r(x_V) < 1, which on this instance needs N >~ 2e5).

Rows are cached per (instance, N) in cache/p72_rates/, so an interrupted run resumes.
Outputs: results/p72_rates.{json,npz}, figures/p72_rates.pdf, theory/generated/p72_rates.tex
(--smoke writes all of them under cache/p72_rates_smoke/ instead).
Run:  .venv/bin/python experiments/p72_rates.py [--smoke] [--figure-only]
Single process; set OMP_NUM_THREADS=1 for a single core.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import math  # noqa: E402
import pickle  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy import optimize, stats  # noqa: E402

import p3_common as C_  # noqa: E402  (puts code/ on sys.path)
import p43_fastrate as P43F  # noqa: E402
import p43_rates as P43R  # noqa: E402
import p43_tied as P43T  # noqa: E402
import p72_synthetic as P72  # noqa: E402
from dtoed import estimators as est  # noqa: E402
from dtoed import optimizers as opt  # noqa: E402
from dtoed import reduced as rd  # noqa: E402
from dtoed import repro  # noqa: E402

HERE = C_.HERE
SEED = 7200
NS = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]
# Amendment A1 of the plan (decision D-032, fixed before the full run): the flat instance is
# also run on an extended grid up to N = 1e9, because by prop:fast and thm:dichotomy(b) its 1/N
# regime starts only near x sqrt N ~ p sqrt(log p) (N ~ 1.4e8), not at N ~ d_V as the plan said.
# A flat draw costs O(p) whatever N is (the block means are binomial), so the extension is cheap.
NS_FLAT_EXT = [20000, 50000, 100000, 200000, 500000, 10**6, 2 * 10**6, 5 * 10**6, 10**7,
               2 * 10**7, 5 * 10**7, 10**8, 2 * 10**8, 5 * 10**8, 10**9]
SEEDS = 200
BOOT = 2000
DELTA = 0.05
# CHOICE: the plan does not state the curved budget. s rho_0 = 10 is E1's main budget, at which
# E1 already measures the Theorem B excess on this very configuration (c = 12, N in {100, 1000}).
SRHO_CURVED = 10.0
CURVED = {"family": "controlled", "kind": "poly", "alpha": 1.0, "mu": 0.5, "p": 400}
P_FLAT, X_FLAT = 4096, 1.0
TOL_SAA, TOL_REF = 1e-11, 1e-12            # relative Frank--Wolfe gap
CURVED_LAST = 5                            # slope window: last 5 points
FLAT_WIN = (20, 500)                       # slope window for N << p
OUT = {"cache": HERE / "cache" / "p72_rates", "results": HERE / "results",
       "figures": HERE / "figures", "macros": HERE.parent / "theory" / "generated"}


# ---------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------
def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Two-sided Clopper--Pearson interval for a binomial proportion k/n."""
    a = 1 - level
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def freq(k: int, n: int) -> dict:
    lo, hi = clopper_pearson(k, n)
    return {"k": int(k), "n": int(n), "freq": k / n if n else None, "cp95": [lo, hi]}


def boot_means(X: np.ndarray, rng: np.random.Generator, B: int = BOOT) -> np.ndarray:
    """B x len(Ns) bootstrap replicates of the per-N means; X is len(Ns) x seeds. Seeds are
    resampled independently at each N (the draws at different N are independent)."""
    nN, S = X.shape
    idx = rng.integers(0, S, size=(B, nN, S))
    return np.take_along_axis(np.broadcast_to(X, (B, nN, S)), idx, axis=2).mean(axis=2)


def fit_slope(Ns, m) -> float:
    return float(np.polyfit(np.log(Ns), np.log(m), 1)[0])


def broken_stick(Ns, m, grid: int = 200) -> dict:
    """Continuous two-segment least-squares fit of log m against log N; the breakpoint is
    searched on a fine grid strictly between the second and the second-to-last points."""
    x, y = np.log(np.asarray(Ns, float)), np.log(np.asarray(m, float))
    best = None
    for b in np.linspace(x[1], x[-2], grid):
        A = np.column_stack([np.ones_like(x), x, np.maximum(x - b, 0.0)])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        sse = float(np.sum((A @ coef - y) ** 2))
        if best is None or sse < best[0]:
            best = (sse, b, coef)
    sse, b, coef = best
    return {"N_break": float(math.exp(b)), "slope_left": float(coef[1]),
            "slope_right": float(coef[1] + coef[2]), "sse": sse}


def ci(a) -> list[float]:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))] if a.size else [None, None]


def slope_report(Ns, mean, bm, sel) -> dict | None:
    """Slope over the points selected by the boolean mask sel, with a bootstrap 95% interval."""
    Ns = np.asarray(Ns, float)
    if int(np.sum(sel)) < 2:
        return None
    s = fit_slope(Ns[sel], mean[sel])
    bs = [fit_slope(Ns[sel], b[sel]) for b in bm]
    return {"N": Ns[sel].astype(int).tolist(), "slope": s, "ci95": ci(bs)}


# ---------------------------------------------------------------------------------------
# curved instance
# ---------------------------------------------------------------------------------------
def curved_setup() -> dict:
    f = OUT["cache"] / "curved_ref.pkl"
    if f.exists():
        d = pickle.loads(f.read_bytes())
        d["red"] = rd.Reduced.from_Ft(P72.make_instance(d["cfg"], 0))
        return d
    cfg = next(c for c in P72.build_configs() if all(c.get(k) == v for k, v in CURVED.items()))
    Ft = P72.make_instance(cfg, 0)
    rho0 = float(np.max(np.einsum("ij,ij->i", Ft, Ft)))
    s = SRHO_CURVED / rho0
    red = rd.Reduced.from_Ft(Ft)
    exact = opt.TraceInv(red.L, const=float(red.n - red.r))
    t0 = time.time()
    ref = opt.minimize_simplex(exact, red.p, s, tol=TOL_REF, maxit=500)
    fr = P43R.fast_rate_constant(red, exact, ref.w, s)
    D = float(red.n - ref.f)
    d = {"cfg": cfg, "j": 0, "rho0": rho0, "s": s, "srho0": s * rho0, "p": red.p, "n": red.n,
         "r": red.r, "dV": red.r, "w_star": ref.w, "phi_star": float(ref.f),
         "ref_converged": bool(ref.converged), "ref_gap": float(ref.gap),
         "ref_support": int(np.sum(ref.w > 1e-9 * s)), "Dstar": D,
         "m": min(math.sqrt(D), D), "fast_rate": fr, "seconds": time.time() - t0}
    OUT["cache"].mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(d))
    d["red"] = red
    return d


def curved_N(setup: dict, N: int) -> dict:
    f = OUT["cache"] / f"curved_N{N}_S{SEEDS}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    red, s = setup["red"], setup["s"]
    exact = opt.TraceInv(red.L, const=float(red.n - red.r))
    t0 = time.time()
    ex, conv, gaps, supp, its = [], [], [], [], []
    for j in range(SEEDS):
        rng = np.random.default_rng([SEED, 2, 0, N, j])
        obj = P43R.saa_objective(red, P43F.probe_gram(rng, red.n, N))
        res = opt.minimize_simplex(obj, red.p, s, tol=TOL_SAA, maxit=500)
        ex.append(float(exact.value(res.w) - setup["phi_star"]))
        conv.append(bool(res.converged))
        gaps.append(float(res.gap / max(1.0, abs(res.f))))
        supp.append(int(np.sum(res.w > 1e-9 * s)))
        its.append(int(res.iters))
    out = {"N": N, "excess": np.array(ex), "converged": np.array(conv),
           "rel_gap": np.array(gaps), "support": np.array(supp), "iters": np.array(its),
           "seconds": time.time() - t0}
    OUT["cache"].mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    print(f"curved N={N}: mean {np.mean(ex):.3e}, {int(np.sum(conv))}/{SEEDS} converged, "
          f"{out['seconds']:.1f} s", flush=True)
    return out


# ---------------------------------------------------------------------------------------
# flat instance (prop:lb, exact)
# ---------------------------------------------------------------------------------------
def flat_fw_gap(eta: np.ndarray, y: np.ndarray, x: float) -> tuple[float, float]:
    """Frank--Wolfe gap of y on PhiAhat = n - sum (1 + eta_i) g(y_i) over {y >= 0, sum y = x}
    (rho = 1, so y = w): grad_i = -(1 + eta_i)/(1 + y_i)^2. Returns (gap, gap / |f|)."""
    gr = -(1 + eta) / (1 + y) ** 2
    gap = float(gr @ y - x * gr.min())
    f = len(y) - float(np.sum((1 + eta) * y / (1 + y)))      # n = p (k = 0)
    return gap, gap / max(1.0, abs(f))


def flat_N(N: int) -> dict:
    f = OUT["cache"] / f"flat_N{N}_S{SEEDS}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    p, x = P_FLAT, X_FLAT
    M = p // 2
    t0 = time.time()
    ex, gaps, supp = [], [], []
    for j in range(SEEDS):
        rng = np.random.default_rng([SEED, 2, 1, N, j])
        E = (2.0 * rng.binomial(N, 0.5, size=M) - N) / N      # Ebar_b, independent (prop:lb)
        eta = np.empty(p)
        eta[0::2], eta[1::2] = E, -E
        y = P43T.saa_closed_form(eta, x)
        ex.append(P43T.excess(y, x))
        gaps.append(flat_fw_gap(eta, y, x)[1])
        supp.append(int(np.sum(y > 0)))
    out = {"N": N, "excess": np.array(ex), "converged": np.array(gaps) <= TOL_SAA,
           "rel_gap": np.array(gaps), "support": np.array(supp), "seconds": time.time() - t0}
    OUT["cache"].mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    print(f"flat N={N}: mean {np.mean(ex):.3e}, {out['seconds']:.1f} s", flush=True)
    return out


def flat_predictions(N: int) -> dict:
    p, x = P_FLAT, X_FLAT
    yb = x / p
    D = x / (1 + yb)                                         # D^* = p g(x/p)
    m = min(math.sqrt(D), D)
    rN = est.r_N(N, p, DELTA)
    arg = p / (x * math.sqrt(N))
    tp_plan = math.sqrt(2 * math.log(arg)) if arg > 1 else None
    ts = P43T.t_star(p, x, N)
    pred = {"N": N,
            "t_p_plan": tp_plan,
            "slow_plan": (x / (3 * math.e * (2 + x) * tp_plan * math.sqrt(N)) if tp_plan else None),
            "t_star": ts,
            "slow_tstar": (x / (3 * math.e * (2 + x) * ts * math.sqrt(N)) if ts else None),
            "sharp_order": (x / (tp_plan * math.sqrt(N)) if tp_plan else None),
            "fluid": P43T.fluid(p, x, N)["excess"],
            "fast": p * p / (4 * N * (p + x)),
            "cor_A_excess": 2 * x * (1 + m) * rN}
    if ts is not None:
        b, prob = P43T.prop_bound(p, x, N, ts)
        pred["prop_slow_bound"], pred["prop_slow_prob"] = b, prob
    # thm:dichotomy(a) on the block instance (form of (b)); third term void unless theta < 1
    dV = p
    xV = dV * math.log(9) + math.log(2 / DELTA)
    th = 2 * (2 * math.sqrt(xV / N) + 2 * xV / N)
    third = (p * (1 + x) * rN**2 / ((1 + yb) ** 2 * (1 - th) ** 2)
             if (th < 1 and N >= dV) else None)
    pred["dichotomy_third"] = third
    pred["dichotomy_upper"] = min(v for v in (D, 2 * x * (1 + m) * rN, third) if v is not None)
    return pred


def flat_transition_theory() -> dict:
    """N where the sharp-order slow curve x/(t_p sqrt N) meets the fast limit p^2/(4N(p+x)),
    and the boundary x sqrt N = p sqrt(log p) of thm:dichotomy(b)."""
    p, x = P_FLAT, X_FLAT

    def h(lN):
        N = math.exp(lN)
        a = p / (x * math.sqrt(N))
        if a <= 1:
            return -1.0
        slow = x / (math.sqrt(2 * math.log(a)) * math.sqrt(N))
        return math.log(p * p / (4 * N * (p + x))) - math.log(slow)

    lo, hi = math.log(10.0), math.log((p / x) ** 2 * 0.999)
    N_cross = math.exp(optimize.brentq(h, lo, hi)) if h(lo) > 0 > h(hi) else None
    return {"N_cross_sharp_vs_fast": N_cross,
            "N_dichotomy_boundary": (p * math.sqrt(math.log(p)) / x) ** 2, "d_V": p}


# ---------------------------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------------------------
def summarize(rows: list[dict], rng: np.random.Generator,
              n_min: float = 0.0) -> tuple[dict, np.ndarray]:
    Ns = np.array([r["N"] for r in rows], float)
    X = np.array([r["excess"] for r in rows])
    mean = X.mean(axis=1)
    bm = boot_means(X, rng)
    per = []
    for i, r in enumerate(rows):
        e = r["excess"]
        per.append({"N": int(r["N"]), "mean": float(mean[i]), "mean_ci95": ci(bm[:, i]),
                    "median": float(np.median(e)), "q25": float(np.quantile(e, 0.25)),
                    "q75": float(np.quantile(e, 0.75)), "min": float(e.min()),
                    "max": float(e.max()), "n_zero": int(np.sum(e <= 0)),
                    "converged": int(np.sum(r["converged"])), "seeds": int(len(e)),
                    "worst_rel_gap": float(np.max(r["rel_gap"])),
                    "support_median": float(np.median(r["support"])),
                    "seconds": float(r["seconds"])})
    keep = Ns >= n_min
    bs = broken_stick(Ns[keep], mean[keep]) if int(np.sum(keep)) >= 4 else None
    if bs is not None:
        bb = [broken_stick(Ns[keep], b[keep], grid=60)["N_break"]
              for b in bm[: min(len(bm), 300)]]
        bs["N_break_ci95"] = ci(bb)
        bs["N_min"] = n_min
    return {"rows": per, "broken_stick": bs, "local_slopes":
            (np.diff(np.log(mean)) / np.diff(np.log(Ns))).tolist()}, bm


def analyse(curved_rows, setup, flat_rows, seed_boot) -> dict:
    rng = np.random.default_rng(seed_boot)
    out = {}
    # curved
    sc, bmc = summarize(curved_rows, rng)
    Ns = np.array([r["N"] for r in curved_rows], float)
    mean = np.array([r["mean"] for r in sc["rows"]])
    C = setup["fast_rate"]["const"]
    k = min(CURVED_LAST, len(Ns))
    sel = np.zeros(len(Ns), bool)
    sel[-k:] = True
    sc["slope_last5"] = slope_report(Ns, mean, bmc, sel)
    for i, r in enumerate(sc["rows"]):
        r["N_mean_over_C"] = float(Ns[i] * mean[i] / C)
        r["N_mean_over_C_ci95"] = ci(Ns[i] * bmc[:, i] / C)
        r["C_over_N"] = C / Ns[i]
        r["cor_A_excess"] = (2 * setup["s"] * setup["rho0"] * (1 + setup["m"])
                             * est.r_N(int(Ns[i]), setup["p"], DELTA))
    ratio = Ns * mean / C
    j = int(np.argmax(ratio >= 0.5)) if np.any(ratio >= 0.5) else None
    if j:                                   # crossing of 1/2 from below (as in p43_rates)
        lr, ln_ = np.log(ratio), np.log(Ns)
        a = (math.log(0.5) - lr[j - 1]) / (lr[j] - lr[j - 1])
        sc["N_half"] = float(math.exp(ln_[j - 1] + a * (ln_[j] - ln_[j - 1])))
    else:                                   # already >= 1/2 at the first N, or never
        sc["N_half"] = None
    # first grid N from which on N E[Delta]/C stays within a factor 2 of the limit 1
    ok = (ratio >= 0.5) & (ratio <= 2.0)
    tail_ok = np.flip(np.cumprod(np.flip(ok))).astype(bool)
    sc["N_settle_factor2"] = float(Ns[int(np.argmax(tail_ok))]) if tail_ok.any() else None
    sc["setup"] = {k_: v for k_, v in setup.items() if k_ not in ("red", "w_star")}
    sc["predicted"] = {"slope": -1.0, "C": C, "C_full": setup["fast_rate"]["const_full"]}
    out["curved"] = sc
    # flat
    # the breakpoint search starts at the plan's slow window (N >= 20): the points below it are
    # in the saturation regime, which is neither of the plan's two flat regimes
    sf, bmf = summarize(flat_rows, rng, n_min=FLAT_WIN[0])
    Ns = np.array([r["N"] for r in flat_rows], float)
    mean = np.array([r["mean"] for r in sf["rows"]])
    orig = Ns <= max(NS)                     # the pre-registered grid (A1 adds N > 1e4)
    sel = (Ns >= FLAT_WIN[0]) & (Ns <= FLAT_WIN[1])
    sf["slope_N_ll_p"] = slope_report(Ns, mean, bmf, sel)
    th = flat_transition_theory()
    sf["transition_theory"] = th
    # as pre-registered: N >= d_V on the pre-registered grid
    sf["slope_past_dV"] = slope_report(Ns, mean, bmf, orig & (Ns >= th["d_V"]))
    keep = orig & (Ns >= FLAT_WIN[0])
    sf["broken_stick_original_grid"] = (broken_stick(Ns[keep], mean[keep])
                                        if int(np.sum(keep)) >= 4 else None)
    # Amendment A1: past the measured breakpoint (extended grid) and past the theoretical
    # boundary x sqrt N = p sqrt(log p) of thm:dichotomy(b)
    if sf["broken_stick"] is not None:
        sf["slope_past_break"] = slope_report(Ns, mean, bmf,
                                              Ns >= sf["broken_stick"]["N_break"])
    sf["slope_past_boundary"] = slope_report(Ns, mean, bmf,
                                             Ns >= th["N_dichotomy_boundary"])
    sf["fast_limit_NE"] = P_FLAT**2 / (4 * (P_FLAT + X_FLAT))
    for i, r in enumerate(sf["rows"]):
        pr = flat_predictions(int(Ns[i]))
        r["pred"] = pr
        e = flat_rows[i]["excess"]
        if "prop_slow_bound" in pr:
            r["prop_slow_above"] = freq(int(np.sum(e >= pr["prop_slow_bound"])), len(e))
        if pr["slow_plan"]:
            r["mean_over_slow_plan"] = r["mean"] / pr["slow_plan"]
            r["mean_t_sqrtN_over_x"] = r["mean"] * pr["t_p_plan"] * math.sqrt(Ns[i]) / X_FLAT
        r["mean_over_fast"] = r["mean"] / pr["fast"]
        r["mean_over_fast_ci95"] = ci(bmf[:, i] / pr["fast"])
        r["upper_over_mean"] = pr["dichotomy_upper"] / r["mean"]
    sf["setup"] = {"p": P_FLAT, "x": X_FLAT, "rho": 1.0, "s": X_FLAT, "d_V": P_FLAT,
                   "N_max_preregistered": max(NS), "amendment": "A1 (D-032)"}
    sf["predicted"] = {"slope_slow": -0.5, "slope_fast": -1.0}
    out["flat"] = sf
    return out


# ---------------------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------------------
def sci_tex(x: float) -> str:
    m, e = f"{x:.0e}".split("e")
    return f"{m}\\cdot 10^{{{int(e)}}}" if m != "1" else f"10^{{{int(e)}}}"


def figure(summ: dict, path):
    import matplotlib.pyplot as plt

    from dtoed.plotting import use_style

    use_style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 2.75))
    sc = summ["curved"]
    Ns = np.array([r["N"] for r in sc["rows"]], float)
    mean = np.array([r["mean"] for r in sc["rows"]])
    lo = np.array([r["mean_ci95"][0] for r in sc["rows"]])
    hi = np.array([r["mean_ci95"][1] for r in sc["rows"]])
    (ln,) = ax.loglog(Ns, mean, ms=3, label="mean excess")
    ax.fill_between(Ns, lo, hi, color=ln.get_color(), alpha=0.2, lw=0)
    C = sc["predicted"]["C"]
    ax.loglog(Ns, C / Ns, color="0.45", ls=":", lw=0.9, marker="", label="$C/N$ (classical constant)")
    ax.loglog(Ns, [r["cor_A_excess"] for r in sc["rows"]], color="0.6", ls="--", lw=0.8,
              marker="", label="slow upper bound")
    s5 = sc["slope_last5"]
    ttl = f"(a) curved, $s\\rho_0={sc['setup']['srho0']:g}$"
    if s5:
        ttl += f"; slope ${s5['slope']:.2f}$ (last 5 $N$)"
    ax.set_title(ttl, fontsize=8)
    ax.set_xlabel("probes $N$")
    ax.set_ylabel("excess $\\Phi_A(\\hat w)-\\Phi_A(w_*)$")
    ax.legend(fontsize=6, loc="lower left")

    sf = summ["flat"]
    Ns = np.array([r["N"] for r in sf["rows"]], float)
    mean = np.array([r["mean"] for r in sf["rows"]])
    lo = np.array([r["mean_ci95"][0] for r in sf["rows"]])
    hi = np.array([r["mean_ci95"][1] for r in sf["rows"]])
    (ln,) = bx.loglog(Ns, mean, ms=3, label="mean excess")
    bx.fill_between(Ns, lo, hi, color=ln.get_color(), alpha=0.2, lw=0)

    def col(key):
        return np.array([r["pred"][key] if r["pred"].get(key) is not None else np.nan
                         for r in sf["rows"]], float)

    bx.loglog(Ns, col("slow_plan"), color="0.3", ls="--", lw=0.8, marker="",
              label="slow-rate lower bound")
    bx.loglog(Ns, col("sharp_order"), color="0.5", ls="-.", lw=0.8, marker="",
              label="$x/(t_p\\sqrt{N})$")
    bx.loglog(Ns, col("fluid"), color="0.6", ls="-", lw=0.8, marker="", label="deterministic equivalent")
    bx.loglog(Ns, col("fast"), color="0.45", ls=":", lw=0.9, marker="",
              label="$p^2/(4N(p+x))$")
    bx.loglog(Ns, col("dichotomy_upper"), color="0.15", ls=(0, (1, 2)), lw=0.8, marker="",
              label="dichotomy upper bound")
    bx.axvline(sf["setup"].get("N_max_preregistered", Ns.max()), color="0.8", lw=0.6,
               marker="")
    s1 = sf["slope_N_ll_p"]
    ttl = f"(b) flat, $p={sf['setup']['p']}$, $s\\rho={sf['setup']['x']:g}$"
    if s1:
        ttl += f"; slope ${s1['slope']:.2f}$ ($N\\in[{min(s1['N'])},{max(s1['N'])}]$)"
    sb = sf.get("slope_past_boundary")
    if sb:
        ttl += f", ${sb['slope']:.2f}$ ($N\\geq{sci_tex(min(sb['N']))}$)"
    bx.set_title(ttl, fontsize=8)
    bx.set_xlabel("probes $N$")
    lo_y = np.nanmin(np.r_[mean, col("fast")])
    bx.set_ylim(bottom=lo_y * 1e-3)          # room for the legend below the slow-regime curves
    bx.legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", path)


def write_macros(summ: dict, path):
    sc, sf = summ["curved"], summ["flat"]

    def f2(v):
        return "--" if v is None else f"{v:.2f}"

    mac = {"pSevenTwoRatesCurvedC": f"{sc['predicted']['C']:.3f}"}
    if sc["slope_last5"]:
        mac.update(pSevenTwoRatesCurvedSlope=f2(sc["slope_last5"]["slope"]),
                   pSevenTwoRatesCurvedSlopeLo=f2(sc["slope_last5"]["ci95"][0]),
                   pSevenTwoRatesCurvedSlopeHi=f2(sc["slope_last5"]["ci95"][1]))
    last = sc["rows"][-1]
    mac["pSevenTwoRatesCurvedNEoverC"] = f2(last["N_mean_over_C"])
    mac["pSevenTwoRatesCurvedNSettle"] = ("--" if sc["N_settle_factor2"] is None
                                          else f"{sc['N_settle_factor2']:.0f}")
    if sf["slope_N_ll_p"]:
        mac.update(pSevenTwoRatesFlatSlope=f2(sf["slope_N_ll_p"]["slope"]),
                   pSevenTwoRatesFlatSlopeLo=f2(sf["slope_N_ll_p"]["ci95"][0]),
                   pSevenTwoRatesFlatSlopeHi=f2(sf["slope_N_ll_p"]["ci95"][1]))
    if sf.get("slope_past_dV"):
        mac["pSevenTwoRatesFlatSlopePastDV"] = f2(sf["slope_past_dV"]["slope"])
    def sci(v):
        m_, e_ = f"{v:.1e}".split("e")
        return f"{m_}\\cdot10^{{{int(e_)}}}"

    if sf.get("broken_stick"):
        mac["pSevenTwoRatesFlatNBreak"] = sci(sf["broken_stick"]["N_break"])
    if sf.get("slope_past_boundary"):
        mac["pSevenTwoRatesFlatSlopePastBoundary"] = f2(sf["slope_past_boundary"]["slope"])
    mac["pSevenTwoRatesFlatFastRatioLast"] = f2(sf["rows"][-1]["mean_over_fast"])
    th = sf["transition_theory"]
    if th["N_cross_sharp_vs_fast"]:
        mac["pSevenTwoRatesFlatNCross"] = sci(th["N_cross_sharp_vs_fast"])
    mac["pSevenTwoRatesFlatNBoundary"] = sci(th["N_dichotomy_boundary"])
    q = [r["mean_t_sqrtN_over_x"] for r in sf["rows"] if "mean_t_sqrtN_over_x" in r]
    if q:
        mac["pSevenTwoRatesFlatSharpMin"] = f2(min(q))
        mac["pSevenTwoRatesFlatSharpMax"] = f2(max(q))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    print("wrote", path)


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def main(smoke: bool = False):
    """CHOICES where the plan is silent (each is also flagged in the saved summary):
    1. curved budget s rho_0 = SRHO_CURVED = 10 (E1's main budget);
    2. curved instance j = 0 of E1's configuration c = 12; one instance, 200 probe seeds per N;
    3. seeds default_rng([7200, 2, inst, N, j]); bootstrap default_rng([7200, 2, 99]);
    4. "past the transition" for flat: N >= d_V = p (the plan's "N >~ d_V"), and also N at or
       beyond the broken-stick breakpoint of the mean curve (the measured transition);
    5. the curved transition is N_settle_factor2, the first grid N from which on N E[Delta]/C
       stays in [1/2, 2], with the broken-stick breakpoint and N_half (N E[Delta]/C crossing
       1/2 from below, as in p43_rates; None when the ratio starts above 1/2);
    6. the flat broken-stick breakpoint is searched over N >= 20 (the start of the plan's slow
       window; N = 10 is in the saturation regime, x sqrt N ~ 3).
    """
    global NS, NS_FLAT_EXT, SEEDS, BOOT
    stem = "p72_rates"
    if smoke:
        NS, NS_FLAT_EXT, SEEDS, BOOT = [10, 20, 50, 100, 200], [10**5, 10**7, 10**9], 3, 200
        for k in OUT:
            OUT[k] = HERE / "cache" / "p72_rates_smoke"
    t0 = time.time()
    cf = P43T.check_closed_form(trials=5 if smoke else 20)
    print("closed form vs minimize_simplex:", cf, flush=True)
    setup = curved_setup()
    print({k: v for k, v in setup.items() if k not in ("red", "w_star", "cfg")}, flush=True)
    curved_rows = [curved_N(setup, N) for N in NS]
    flat_rows = [flat_N(N) for N in NS + NS_FLAT_EXT]
    summ = analyse(curved_rows, setup, flat_rows, [SEED, 2, 99])
    summ["closed_form_check"] = cf
    summ["settings"] = {"Ns": NS, "Ns_flat_extension_A1": NS_FLAT_EXT, "seeds": SEEDS, "boot": BOOT, "delta": DELTA,
                        "srho_curved": SRHO_CURVED, "p_flat": P_FLAT, "x_flat": X_FLAT,
                        "tol_saa": TOL_SAA, "tol_ref": TOL_REF, "curved_last": CURVED_LAST,
                        "flat_window": FLAT_WIN, "smoke": smoke, "plan": "configs/p72_plan.md",
                        "choices": main.__doc__}
    summ["seconds_total"] = time.time() - t0
    arrays = {"Ns": np.array(NS), "Ns_flat": np.array(NS + NS_FLAT_EXT), "curved_excess": np.array([r["excess"] for r in curved_rows]),
              "flat_excess": np.array([r["excess"] for r in flat_rows]),
              "curved_rel_gap": np.array([r["rel_gap"] for r in curved_rows]),
              "curved_converged": np.array([r["converged"] for r in curved_rows]),
              "curved_support": np.array([r["support"] for r in curved_rows]),
              "flat_rel_gap": np.array([r["rel_gap"] for r in flat_rows]),
              "flat_support": np.array([r["support"] for r in flat_rows]),
              "w_star_curved": setup["w_star"]}
    repro.save_run(OUT["results"] / stem, arrays, seed=SEED, summary=to_jsonable(summ))
    write_macros(summ, OUT["macros"] / f"{stem}.tex")
    figure(summ, OUT["figures"] / f"{stem}.pdf")
    c, f = summ["curved"], summ["flat"]
    print(json.dumps(to_jsonable({"curved_slope_last5": c["slope_last5"], "N_half": c["N_half"],
                                  "N_settle_factor2": c["N_settle_factor2"],
                                  "curved_break": c["broken_stick"],
                                  "flat_slope_N_ll_p": f["slope_N_ll_p"],
                                  "flat_slope_past_dV": f["slope_past_dV"],
                                  "flat_slope_past_boundary": f["slope_past_boundary"],
                                  "flat_break": f["broken_stick"],
                                  "flat_break_original_grid": f["broken_stick_original_grid"],
                                  "flat_transition_theory": f["transition_theory"]}), indent=1))
    return summ


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Registered test E2 (configs/p72_plan.md). Without "
                                 "options: the full run.")
    ap.add_argument("--smoke", action="store_true", help="a small run, written under cache/")
    ap.add_argument("--figure-only", action="store_true",
                    help="redraw the figure and rewrite the macros from results/ only")
    a = ap.parse_args()
    if a.figure_only:
        d = json.loads((OUT["results"] / "p72_rates.json").read_text())
        figure(d["summary"], OUT["figures"] / "p72_rates.pdf")
        write_macros(d["summary"], OUT["macros"] / "p72_rates.tex")
    else:
        main(smoke=a.smoke)
