"""Step 7.2, E3: lower-bound instances and the sqrt(log p) growth of the uniform error. The
design is pre-registered in configs/p72_plan.md (section E3, stopping rules and failure
reporting, relation to earlier phases); this script implements it as written. Points where the
plan leaves a choice open are listed in the docstring of main().

Instance: prop:lb of the lower-bound note (Part I): p = 2^m (m = 4..12) orthonormal directions
in M = p/2 blocks, ||a_i||^2 = rho = 1, k = 0, s rho = 1, N = 1000 Rademacher probes, A-criterion.
On this instance the error of the estimator at any design is sum_i eta_i g(rho w_i), with
eta = (Ebar_b, -Ebar_b) per block and Ebar_1..Ebar_M independent means of N Rademachers (proof of
prop:lb), so per probe draw:
* the uniform error sup_{W_s} |PhiAhat - PhiA| is computed exactly by water-filling
  (p42_lower.exact_sup_A);
* the error of the best single-sensor design, g(s rho) max_b |Ebar_b| (the designs of prop:lb);
* the error of the spread design of prop:spread with L = ceil(log p) (weight s/L on the L blocks
  with the largest |Ebar_b|, sign-matched): L g(s rho/L) * mean of the top L |Ebar_b|.
The identity is checked against the dense estimator of p42_lower on small p with explicit probes.

Per p, REPS probe draws (draw j uses default_rng([7200, 3, m, j])). Reported: the median and the
0.95-quantile of the uniform error (with bootstrap 95% intervals), against
* the lower bound of prop:lb, g(s rho) x_*/sqrt N, and of prop:spread with L = ceil(log p),
  (s rho/(1 + s rho/L)) v/sqrt N (delta = 0.05; None where vacuous), with the frequency of the
  uniform error at or above each (Clopper--Pearson 95%), against 1 - delta;
* Theorem A's upper bound s rho (1 + m(D^*)) r_N, D^* = p g(s rho/p), with the frequency of the
  uniform error above it (Clopper--Pearson 95%), against delta;
* the finite-p ratios (Theorem A bound)/(prop:spread bound) and (Theorem A bound)/(prop:lb bound)
  against the cor:sharp(a) limits 2(1 + m(s rho)) and 2(1 + s rho)(1 + m(s rho)), and the
  ratios of Theorem A's bound to the measured median and 0.95-quantile; each extreme ratio is
  reported with the p that attains it;
* the growth: sqrt(N) * error / sqrt(2 log p) for the measured quantiles and the bounds, and the
  fitted slope of sqrt(N) * median against sqrt(log p).

Outputs: results/p72_lowerbound.{json,npz}, figures/p72_lowerbound.pdf,
theory/generated/p72_lowerbound.tex (--smoke writes all of them under cache/p72_lb_smoke/).
Run:  .venv/bin/python experiments/p72_lowerbound.py [--smoke] [--figure-only]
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

import p3_common as C_  # noqa: E402  (puts code/ on sys.path)
import p42_lower as P42  # noqa: E402
from p72_rates import ci, freq, to_jsonable  # noqa: E402
from dtoed import estimators as est  # noqa: E402
from dtoed import repro  # noqa: E402

HERE = C_.HERE
SEED = 7200
MS = list(range(4, 13))
N_PROBES = 1000
SRHO = 1.0
RHO = 1.0
REPS = 500
BOOT = 2000
DELTA = 0.05
OUT = {"cache": HERE / "cache" / "p72_lb", "results": HERE / "results",
       "figures": HERE / "figures", "macros": HERE.parent / "theory" / "generated"}


def g(y):
    return y / (1 + y)


def m_fac(y: float) -> float:
    return min(math.sqrt(y), y)


def L_of(p: int) -> int:
    return min(math.ceil(math.log(p)), p // 2)


# ---------------------------------------------------------------------------------------
# exact errors on the prop:lb instance
# ---------------------------------------------------------------------------------------
def sup_maximizer(eta: np.ndarray, srho: float) -> np.ndarray:
    """The y (sum y = s rho) attaining exact_sup_A's value max_y sum eta_i^+ g(y_i): water-filling
    y_i = (sqrt(a_i/tau) - 1)_+ with a = eta^+ (used only for the identity check)."""
    from scipy import optimize

    a = np.maximum(eta, 0.0)
    pos = a > 0
    f = lambda tau: np.sum(np.maximum(np.sqrt(a[pos] / tau) - 1, 0)) - srho  # noqa: E731
    tau = optimize.brentq(f, a.max() / (1 + srho) ** 2 * 0.5, a.max(), xtol=1e-300,
                          rtol=1e-14, maxiter=500)
    y = np.zeros_like(a)
    y[pos] = np.maximum(np.sqrt(a[pos] / tau) - 1, 0)
    return y * (srho / y.sum())


def errors(E: np.ndarray, p: int, srho: float) -> dict:
    """E = |Ebar_b| (length M). Uniform error, best single-sensor error, spread-design error."""
    L = L_of(p)
    eta = np.concatenate([E, -E])
    sup = P42.exact_sup_A(eta, srho) if np.any(E > 0) else 0.0
    top = np.sort(E)[-L:]
    return {"sup": sup, "single": g(srho) * float(E.max()),
            "spread": L * g(srho / L) * float(top.mean())}


def check_identity(trials: int = 6) -> dict:
    """Dense check (p42_lower.instance and estimator, explicit Rademacher probes): the error of
    the estimator at the water-filling maximizer, at the spread design and at the best vertex
    equals the closed forms used here, and no random design exceeds the computed supremum."""
    rng = np.random.default_rng([SEED, 3, 999])
    dev, viol = 0.0, 0.0
    gfun = lambda x: x / (1 + x)  # noqa: E731
    for t in range(trials):
        p = [16, 32, 64][t % 3]
        N = [50, 1000][t % 2]
        srho = [1.0, 0.3, 4.0][t % 3]
        A, Q = P42.instance(p, 0, RHO)
        s = srho / RHO
        Z = rng.choice([-1.0, 1.0], size=(p, N))
        Eb = np.array([np.mean(Z[2 * b] * Z[2 * b + 1]) for b in range(p // 2)])
        eta = np.empty(p)
        eta[0::2], eta[1::2] = Eb, -Eb
        er = errors(np.abs(Eb), p, srho)

        def err(w):
            e, ex, _ = P42.estimator(A, Q, w, Z, gfun)
            return abs(e - ex)                         # |Uhat_g - U_g| = |PhiAhat - PhiA|

        sgn = 1.0 if np.sum(np.maximum(eta, 0)) > 0 else -1.0
        y = sup_maximizer(sgn * eta, srho)
        dev = max(dev, abs(err(y / RHO) - er["sup"]))
        i = int(np.argmax(np.abs(eta)))
        w = np.zeros(p)
        w[i] = s
        dev = max(dev, abs(err(w) - er["single"]))
        L = L_of(p)
        blocks = np.argsort(-np.abs(Eb))[:L]
        w = np.zeros(p)
        for b in blocks:
            w[2 * b if Eb[b] >= 0 else 2 * b + 1] = s / L
        dev = max(dev, abs(err(w) - er["spread"]))
        for _ in range(50):                            # random designs stay below the sup
            w = s * rng.dirichlet(np.full(p, 0.3))
            viol = max(viol, err(w) - er["sup"])
    return {"trials": trials, "max_abs_dev": dev, "max_excess_over_sup": viol}


# ---------------------------------------------------------------------------------------
# one p
# ---------------------------------------------------------------------------------------
def bounds(p: int, N: int, srho: float) -> dict:
    M, L = p // 2, L_of(p)
    xs = P42.x_star(M, N, DELTA) if M > 2 * math.log(1 / DELTA) else None
    lb_single = g(srho) * xs / math.sqrt(N) if xs else None
    lb_spread = P42.spread_bound(p, N, srho, DELTA, L)
    Dstar = p * g(srho / p)
    rN = est.r_N(N, p, DELTA)
    assert abs(rN - P42.rN(N, p, DELTA)) < 1e-12 * rN
    thmA = srho * (1 + m_fac(Dstar)) * rN
    return {"p": p, "m": int(round(math.log2(p))), "M": M, "L": L, "x_star": xs,
            "lb_single": lb_single, "lb_spread": lb_spread, "Dstar": Dstar, "rN": rN,
            "thmA": thmA,
            "lim_spread": 2 * (1 + m_fac(srho)), "lim_single": 2 * (1 + srho) * (1 + m_fac(srho)),
            "ratio_thmA_spread": thmA / lb_spread if lb_spread else None,
            "ratio_thmA_single": thmA / lb_single if lb_single else None}


def run_p(m: int) -> dict:
    p = 2**m
    f = OUT["cache"] / f"m{m}_R{REPS}_N{N_PROBES}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    t0 = time.time()
    rows = {"sup": [], "single": [], "spread": []}
    for j in range(REPS):
        rng = np.random.default_rng([SEED, 3, m, j])
        E = np.abs(2.0 * rng.binomial(N_PROBES, 0.5, size=p // 2) - N_PROBES) / N_PROBES
        for k, v in errors(E, p, SRHO).items():
            rows[k].append(v)
    out = {"m": m, "p": p, **{k: np.array(v) for k, v in rows.items()},
           "seconds": time.time() - t0}
    OUT["cache"].mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    print(f"p=2^{m}: median sup {np.median(out['sup']):.4f}, {out['seconds']:.2f} s", flush=True)
    return out


def summarize(raw: list[dict]) -> dict:
    rng = np.random.default_rng([SEED, 3, 99])
    rows = []
    sq = math.sqrt(N_PROBES)
    for r in raw:
        b = bounds(r["p"], N_PROBES, SRHO)
        sup = r["sup"]
        n = len(sup)
        idx = rng.integers(0, n, size=(BOOT, n))
        bs = sup[idx]
        med, q95 = float(np.median(sup)), float(np.quantile(sup, 0.95))
        row = dict(b)
        row.update({
            "reps": n, "median": med, "median_ci95": ci(np.median(bs, axis=1)),
            "q95": q95, "q95_ci95": ci(np.quantile(bs, 0.95, axis=1)),
            "median_single": float(np.median(r["single"])),
            "median_spread": float(np.median(r["spread"])),
            "q95_single": float(np.quantile(r["single"], 0.95)),
            "q95_spread": float(np.quantile(r["spread"], 0.95)),
            "freq_sup_ge_lb_single": (freq(int(np.sum(sup >= b["lb_single"])), n)
                                      if b["lb_single"] else None),
            "freq_sup_ge_lb_spread": (freq(int(np.sum(sup >= b["lb_spread"])), n)
                                      if b["lb_spread"] else None),
            "freq_single_ge_lb_single": (freq(int(np.sum(r["single"] >= b["lb_single"])), n)
                                         if b["lb_single"] else None),
            "freq_spread_ge_lb_spread": (freq(int(np.sum(r["spread"] >= b["lb_spread"])), n)
                                         if b["lb_spread"] else None),
            "freq_sup_gt_thmA": freq(int(np.sum(sup > b["thmA"])), n),
            "thmA_over_median": b["thmA"] / med, "thmA_over_q95": b["thmA"] / q95,
            "median_over_lb_spread": med / b["lb_spread"] if b["lb_spread"] else None,
            "median_over_lb_single": med / b["lb_single"] if b["lb_single"] else None,
            "scaled": {k: (v * sq / math.sqrt(2 * math.log(r["p"])) if v else None)
                       for k, v in (("median", med), ("q95", q95), ("thmA", b["thmA"]),
                                    ("lb_single", b["lb_single"]),
                                    ("lb_spread", b["lb_spread"]))},
            "seconds": float(r["seconds"])})
        rows.append(row)

    def extreme(key, fn):
        cand = [(r[key], r["p"]) for r in rows if r.get(key) is not None]
        if not cand:
            return None
        v, p = fn(cand)
        return {"value": v, "p": p}

    lp = np.sqrt(np.log([r["p"] for r in rows]))
    slope = (float(np.polyfit(lp, [r["median"] * sq for r in rows], 1)[0])
             if len(rows) >= 2 else None)
    summ = {"rows": rows,
            "limits": {"spread": rows[0]["lim_spread"], "single": rows[0]["lim_single"]},
            "growth_slope_sqrtN_median_vs_sqrt_log_p": slope,
            "reference_slope_sqrt2": math.sqrt(2)}
    for key in ("ratio_thmA_spread", "ratio_thmA_single", "thmA_over_median", "thmA_over_q95",
                "median_over_lb_spread", "median_over_lb_single"):
        summ[key] = {"min": extreme(key, min), "max": extreme(key, max)}
    return summ


# ---------------------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------------------
def figure(summ: dict, path):
    import matplotlib.pyplot as plt

    from dtoed.plotting import use_style

    use_style()
    rows = summ["rows"]
    ps = np.array([r["p"] for r in rows], float)
    sq = math.sqrt(N_PROBES)

    def col(k):
        return np.array([r[k] * sq if r.get(k) is not None else np.nan for r in rows], float)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 2.75))
    ax.semilogx(ps, col("thmA"), ms=3, label="Theorem A")
    (ln,) = ax.semilogx(ps, col("median"), ms=3, label="median uniform error")
    ax.fill_between(ps, [r["median_ci95"][0] * sq for r in rows],
                    [r["median_ci95"][1] * sq for r in rows], color=ln.get_color(), alpha=0.2,
                    lw=0)
    ax.semilogx(ps, col("q95"), ms=3, label="0.95-quantile")
    ax.semilogx(ps, col("lb_spread"), ms=3, label="spread-design bound")
    ax.semilogx(ps, col("lb_single"), ms=3, label="single-sensor bound")
    pg = np.logspace(np.log10(ps.min()), np.log10(ps.max()), 50)
    ax.semilogx(pg, np.sqrt(2 * np.log(pg)) * SRHO, color="0.45", ls=":", lw=0.8, marker="",
                label="$s\\rho\\sqrt{2\\log p}$")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("candidate sensors $p$")
    ax.set_ylabel("$\\sqrt{N}\\times$ error")
    ax.set_title(f"(a) $N={N_PROBES}$, $s\\rho={SRHO:g}$, $\\delta={DELTA}$", fontsize=8)
    ax.set_yscale("log")
    ax.legend(fontsize=5.5, loc="lower right", ncol=2)
    rs = np.array([r["ratio_thmA_spread"] or np.nan for r in rows], float)
    r1 = np.array([r["ratio_thmA_single"] or np.nan for r in rows], float)
    (l1,) = bx.semilogx(ps, rs, ms=3, label="Thm A / spread-design bound")
    (l2,) = bx.semilogx(ps, r1, ms=3, label="Thm A / single-sensor bound")
    bx.axhline(summ["limits"]["spread"], color=l1.get_color(), ls=":", lw=0.8, marker="")
    bx.axhline(summ["limits"]["single"], color=l2.get_color(), ls=":", lw=0.8, marker="")
    bx.semilogx(ps, [r["thmA_over_median"] for r in rows], ms=3, label="Thm A / median")
    bx.set_xscale("log", base=2)
    bx.set_xlabel("candidate sensors $p$")
    bx.set_ylabel("ratio")
    bx.set_title("(b) ratios; dotted: their limits as $p\\to\\infty$", fontsize=8)
    bx.set_yscale("log")
    bx.legend(fontsize=5.5, loc="upper right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", path)


def write_macros(summ: dict, path):
    def f2(v):
        return "--" if v is None else f"{v:.2f}"

    mac = {}
    for key, name in (("ratio_thmA_spread", "SpreadRatio"), ("ratio_thmA_single", "SingleRatio"),
                      ("thmA_over_median", "ThmAMedian")):
        for side in ("min", "max"):
            e = summ[key][side]
            if e:
                mac[f"pSevenTwoLb{name}{side.capitalize()}"] = f2(e["value"])
                mac[f"pSevenTwoLb{name}{side.capitalize()}P"] = f"{e['p']}"
    mac["pSevenTwoLbLimSpread"] = f2(summ["limits"]["spread"])
    mac["pSevenTwoLbLimSingle"] = f2(summ["limits"]["single"])
    viol = [r["freq_sup_gt_thmA"]["k"] for r in summ["rows"]]
    mac["pSevenTwoLbThmAViolations"] = f"{sum(viol)}"
    cov = [r["freq_sup_ge_lb_spread"]["freq"] for r in summ["rows"] if r["freq_sup_ge_lb_spread"]]
    if cov:
        mac["pSevenTwoLbSpreadCovMin"] = f"{min(cov):.3f}"
    if summ["growth_slope_sqrtN_median_vs_sqrt_log_p"] is not None:
        mac["pSevenTwoLbGrowthSlope"] = f2(summ["growth_slope_sqrtN_median_vs_sqrt_log_p"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    print("wrote", path)


def main(smoke: bool = False):
    """CHOICES where the plan is silent:
    1. delta = 0.05 for both lower bounds and for r_N (the delta of E1 and of p42_lower);
    2. rho = 1 and s = 1 (s rho = 1 as the plan states; rho_0 = 1 as everywhere in Step 7.2);
    3. the "spread designs" are reported through the error of the prop:spread design on the L
       blocks with the largest |Ebar_b| (L = ceil(log p)), next to the exact supremum;
    4. seeds default_rng([7200, 3, m, j]); bootstrap default_rng([7200, 3, 99]);
    5. prop:spread is vacuous (pi >= 1) for small p; those rows report None, not a ratio.
    """
    global MS, REPS, BOOT
    stem = "p72_lowerbound"
    if smoke:
        MS, REPS, BOOT = [4, 6, 8, 10, 12], 40, 200
        for k in OUT:
            OUT[k] = HERE / "cache" / "p72_lb_smoke"
    t0 = time.time()
    ident = check_identity(trials=6)
    print("identity check:", ident, flush=True)
    raw = [run_p(m) for m in MS]
    summ = summarize(raw)
    summ["identity_check"] = ident
    summ["settings"] = {"ms": MS, "N": N_PROBES, "srho": SRHO, "rho": RHO, "reps": REPS,
                        "boot": BOOT, "delta": DELTA, "smoke": smoke,
                        "plan": "configs/p72_plan.md", "choices": main.__doc__}
    summ["seconds_total"] = time.time() - t0
    arrays = {"p": np.array([r["p"] for r in raw]),
              "sup": np.array([r["sup"] for r in raw]),
              "single": np.array([r["single"] for r in raw]),
              "spread": np.array([r["spread"] for r in raw])}
    repro.save_run(OUT["results"] / stem, arrays, seed=SEED, summary=to_jsonable(summ))
    write_macros(summ, OUT["macros"] / f"{stem}.tex")
    figure(summ, OUT["figures"] / f"{stem}.pdf")
    keys = ("p", "L", "median", "q95", "lb_single", "lb_spread", "thmA", "ratio_thmA_spread",
            "ratio_thmA_single", "thmA_over_median")
    for r in summ["rows"]:
        print({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in keys},
              "P(sup>=lb_spread)", r["freq_sup_ge_lb_spread"] and r["freq_sup_ge_lb_spread"]["freq"],
              "P(sup>thmA)", r["freq_sup_gt_thmA"]["freq"])
    print(json.dumps(to_jsonable({k: summ[k] for k in (
        "ratio_thmA_spread", "ratio_thmA_single", "thmA_over_median", "limits",
        "growth_slope_sqrtN_median_vs_sqrt_log_p")}), indent=1))
    print(f"total {summ['seconds_total']:.1f} s")
    return summ


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Registered test E3 (configs/p72_plan.md). Without "
                                 "options: the full run.")
    ap.add_argument("--smoke", action="store_true", help="a small run, written under cache/")
    ap.add_argument("--figure-only", action="store_true",
                    help="redraw the figure and rewrite the macros from results/ only")
    a = ap.parse_args()
    if a.figure_only:
        d = json.loads((OUT["results"] / "p72_lowerbound.json").read_text())
        figure(d["summary"], OUT["figures"] / "p72_lowerbound.pdf")
        write_macros(d["summary"], OUT["macros"] / "p72_lowerbound.tex")
    else:
        main(smoke=a.smoke)
