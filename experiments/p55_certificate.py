"""Phase 5, Steps 5.4-5.5 on the Phase 3 testbed: the localized excess bound, a posteriori
certificates, and certified cost with a posteriori certification.

A-criterion, base discretization, every (kappa, s) of configs/p3_testbeds.json, exact optima
of P3.4 (results/p34_designs.*), cost model of P3.5 (results/p35_strategies.json: n_CG).

For every instance:
* the gradient-error scale at the optimum, omega_k = max_i ||P_perp,k M_*^{-1} a_i||^2, for every
  truncated-SVD rank k, against the tail rho_k (lambda_k = omega_k / rho_k);
* compressed optima w_k (k in K_COMP): actual excess, exact Frank-Wolfe gap, a posteriori
  certificate (dtoed.certify) with N' fresh probes, and the a priori certificate s rho_k;
* SAA minimizers (k in K_SAA, N in N_SAA, SEEDS): actual excess, exact gap, omega at the SAA
  design, a posteriori certificates with N' fresh probes (independent of the design), and
  the localized bound of Step 5.4,
      Delta <= s * osc(grad e_*) / lambda_min(S_N on V),
  osc = max_i (grad e_*)_i - min_{i in supp w_*} (grad e_*)_i, whenever lambda_min > 0;
* certified cost: for a target eps, the cheapest configuration of each strategy whose
  certificate is <= eps (a posteriori: in every seed).

Outputs: results/p55_certificate.{json,npz}, figures/p55_certificate.pdf,
theory/generated/p55_certificate.tex.
Run:  .venv/bin/python experiments/p55_certificate.py   [--figure-only | --fresh]
"""
from __future__ import annotations

import json
import math
import pickle
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import scipy.linalg as sla  # noqa: E402

import p3_common as C  # noqa: E402
from dtoed import certify as cert  # noqa: E402
from dtoed import optimizers as opt  # noqa: E402
from dtoed import reduced as rd  # noqa: E402
from dtoed import repro  # noqa: E402

DELTA = 0.05
K_COMP = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 450, 600]
K_SAA = [0, 30, 100, 300]
N_SAA = [30, 300, 3000]
N_CERT = [300, 3000]
SEEDS = [0, 1]
T_SAA = (1, 10)
CHUNK = 500
OUT = C.HERE / "results" / "p55_certificate"
FIG = C.HERE / "figures" / "p55_certificate.pdf"
GEN = C.HERE.parent / "theory" / "generated" / "p55_certificate.tex"


def m_fac(y: float) -> float:
    return min(math.sqrt(y), y)


def r_N(N, t):
    N = np.asarray(N, float)
    return 2 * np.sqrt(t / N) + 2 * t / N


def N_star(a, t):
    a = np.asarray(a, float)
    return t * (1 + np.sqrt(1 + 2 * a)) ** 2 / a**2


def q_cost(k):
    k = np.asarray(k, float)
    return np.where(k > 0, 4 * (k + 10), 0.0)


def probes(red, Qt, N, rng):
    """zt = (I - Qt Qt^T) V^T z for N Rademacher probes, generated in chunks."""
    out = np.empty((red.r, N))
    for a in range(0, N, CHUNK):
        b = min(N, a + CHUNK)
        Z = rng.choice(np.array([-1.0, 1.0]), size=(red.n, b - a))
        out[:, a:b] = red.probes(Z, Qt)
    return out


def inputs(kappa, s):
    rows = json.loads((C.HERE / "results" / "p34_designs.json").read_text())["summary"]["rows"]
    row = [x for x in rows if x["kappa"] == kappa and x["s"] == s and x["crit"] == "A"
           and x["tag"] == "base"][0]
    wstar = np.load(C.HERE / "results" / "p34_designs.npz")[f"w_A_k{kappa:g}_s{s}_base"]
    cs = json.loads((C.HERE / "results" / "p35_strategies.json").read_text())["summary"]
    ncg = [x for x in cs["certified"] if x["kappa"] == kappa and x["s"] == s
           and x["tag"] == "base"][0]["n_cg"]
    return row, wstar, ncg


def solve_saa(red, Qt, Zt, s):
    N = Zt.shape[1]
    Vfac = np.hstack([Qt, Zt / math.sqrt(N)])
    obj = opt.TraceInv(red.L, Vfac=Vfac, const=float(red.n - np.sum(Vfac * Vfac)))
    return opt.minimize_simplex(obj, red.p, float(s), tol=1e-10, maxit=200)


def omega_of(L, w, k):
    """omega_i = ||P_perp M(w)^{-1} a_i||^2 (SVD deflation at rank k), all i."""
    M = (L.T * w) @ L
    M[np.diag_indices_from(M)] += 1.0
    U = sla.cho_solve(sla.cho_factor(M, lower=True), L.T).T
    return np.sum(U[:, k:] ** 2, axis=1), U


def _cache_path(kappa, s):
    return C.HERE / "cache" / f"p55_k{kappa:g}_s{s}.pkl"


def run(args):
    kappa, s, fresh = args
    cp = _cache_path(kappa, s)
    if cp.exists() and not fresh:
        with open(cp, "rb") as fh:
            return pickle.load(fh)
    out = _run(kappa, s)
    cp.parent.mkdir(exist_ok=True)
    with open(cp, "wb") as fh:
        pickle.dump(out, fh)
    return out


def _run(kappa, s):
    row, wstar, ncg = inputs(kappa, s)
    red = C.reduced(kappa)
    L, p, r, n = red.L, red.p, red.r, red.n
    exact = opt.TraceInv(L, const=float(n - r))
    phistar = exact.value(wstar)
    gstar_gap = cert.true_gap_A(L, wstar, s)
    prof = rd.rho_profiles(red, r)
    rho = np.maximum(prof["svd"], 0.0)
    _, Ustar = omega_of(L, wstar, 0)
    U2 = Ustar**2
    rev = np.concatenate([np.cumsum(U2[:, ::-1], axis=1)[:, ::-1], np.zeros((p, 1))], axis=1)
    omega_k = rev.max(axis=0)                                  # k = 0..r
    Dperp_k = wstar @ rev                                      # sum_i w*_i omega_{i,k}
    nu_star = float(np.sum(U2, axis=1).max())
    t = math.log(p * (p + 1) / DELTA)
    m = m_fac(row["Dstar_upper"])
    supp = wstar > 1e-9 * s / p
    res = {"kappa": kappa, "s": s, "p": p, "r": r, "n": n, "n_cg": ncg, "t": t, "m": m,
           "Dstar_upper": row["Dstar_upper"], "phistar": phistar, "ref_gap": gstar_gap,
           "nu_star": nu_star, "support": int(supp.sum())}
    arrays = {"rho": rho, "omega": omega_k, "Dperp": Dperp_k}
    comp = []
    for k in K_COMP:
        if k >= r:
            continue
        Qt = red.Qt_svd(k)
        o = opt.TraceInv(L @ Qt, const=float(n - k))
        wk = opt.minimize_simplex(o, p, float(s), tol=1e-10, maxit=200).w
        ex = exact.value(wk) - phistar
        gap = cert.true_gap_A(L, wk, s)
        om, _ = omega_of(L, wk, k)
        item = {"k": k, "excess": ex, "gap": gap, "prior": s * rho[k], "omega_hat": float(om.max())}
        for Np in N_CERT:
            rng = np.random.default_rng([55, 1, round(-math.log10(kappa)), s, k, Np])
            c = cert.a_posteriori_A(L, wk, s, Qt, probes(red, Qt, Np, rng), DELTA)
            item[f"B{Np}"] = c.bound
            item[f"cover{Np}"] = bool(ex <= c.bound and gap <= c.bound)
        comp.append(item)
    saa = []
    for k in K_SAA:
        if k >= r:
            continue
        Qt = red.Qt_svd(k)
        C_ = Ustar[:, k:]                                          # c_i at w_*, reduced coords
        for N in N_SAA:
            for seed in SEEDS:
                rng = np.random.default_rng([55, 2, round(-math.log10(kappa)), s, k, N, seed])
                Zt = probes(red, Qt, N, rng)
                fit = solve_saa(red, Qt, Zt, s)
                w = fit.w
                ex = exact.value(w) - phistar
                gap = cert.true_gap_A(L, w, s)
                om, _ = omega_of(L, w, k)
                # localized bound (Step 5.4): restricted to V = coordinates k.. (d_V = r - k)
                Zk = Zt[k:]
                ev = np.linalg.eigvalsh(Zk @ Zk.T / N)
                lam_min, theta = float(ev[0]), float(max(abs(ev[0] - 1), abs(ev[-1] - 1)))
                ge = np.sum((C_ @ Zk) ** 2, axis=1) / N - np.sum(C_**2, axis=1)
                osc = float(ge.max() - ge[supp].min())
                first = float(ge @ (w - wstar))
                loc = s * osc / lam_min if lam_min > 1e-12 else math.inf
                item = {"k": k, "N": N, "seed": seed, "excess": ex, "gap": gap,
                        "conv": bool(fit.converged), "saa_gap": float(fit.gap),
                        "omega_hat": float(om.max()), "Domega_hat": float(w @ om),
                        "lam_min": lam_min, "theta": theta, "osc": osc, "first": first,
                        "loc": loc, "loc_ok": bool(ex <= loc * (1 + 1e-8) + 1e-10),
                        "prior": 2 * s * rho[k] * (1 + m) * float(r_N(N, t))}
                for Np in N_CERT:
                    rng2 = np.random.default_rng([55, 3, round(-math.log10(kappa)), s, k, N, seed, Np])
                    c = cert.a_posteriori_A(L, w, s, Qt, probes(red, Qt, Np, rng2), DELTA)
                    item[f"B{Np}"] = c.bound
                    item[f"cover{Np}"] = bool(ex <= c.bound and gap <= c.bound)
                saa.append(item)
    res["comp"] = comp
    res["saa"] = saa
    return res, arrays


def frontier(res, arrays):
    """Certified cost curves (in c_F) against target eps."""
    s, t, m, ncg = res["s"], res["t"], res["m"], res["n_cg"]
    B = 2 * ncg + 1
    rho = arrays["rho"]
    eps = np.logspace(math.log10(s * rho[0]), math.log10(s * rho[0]) - 12, 300)
    ks = np.arange(len(rho))
    qc = q_cost(ks)
    comp = np.array([qc[s * rho <= e].min() if np.any(s * rho <= e) else np.inf for e in eps])
    out = {"eps": eps, "comp_prior": comp}
    for T in T_SAA:
        best = np.full(eps.shape, np.inf)
        for k in ks[:-1]:
            if rho[k] <= 0:
                continue
            a = eps / (2 * s * rho[k] * (1 + m))
            cost = qc[k] + T * (k + np.ceil(N_star(a, t))) * B
            best = np.minimum(best, cost)
        out[f"saa_prior_T{T}"] = best
        # a posteriori: realized certificates (worst seed) of the simulated configurations
        post = np.full(eps.shape, np.inf)
        cfg = {}
        for it in res["saa"]:
            for Np in N_CERT:
                key = (it["k"], it["N"], Np)
                cfg[key] = max(cfg.get(key, 0.0), it[f"B{Np}"])
        for (k, N, Np), bnd in cfg.items():
            cost = float(q_cost(k)) + T * (k + N) * B + (k + Np) * B
            post = np.where(eps >= bnd, np.minimum(post, cost), post)
        out[f"saa_post_T{T}"] = post
    # compression with a posteriori certificate (realized)
    post = np.full(eps.shape, np.inf)
    for it in res["comp"]:
        for Np in N_CERT:
            cost = float(q_cost(it["k"])) + (it["k"] + Np) * B
            post = np.where(eps >= it[f"B{Np}"], np.minimum(post, cost), post)
    out["comp_post"] = post
    return out


def _ratio(a, b):
    """a / b, or nan when b == 0 (e.g. a prior bound s rho_k that is exactly zero)."""
    return a / b if b != 0 else float("nan")


def _median(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    return float(np.median(v)) if v.size else None


def _covers(x, Np, n):
    """Coverage test with a rounding allowance of 16 eps n (the objective is about n in size).

    At ranks k at or above the numerical rank the deflated part vanishes and the bound equals the
    Frank--Wolfe gap, computed along a different floating-point path; without the allowance such
    cases register as failures by about 1e-15."""
    tol = 16 * np.finfo(float).eps * n
    B = x[f"B{Np}"]
    return bool(x["excess"] <= B + tol and x["gap"] <= B + tol)


def _cost_ratio(f, a, b, agg):
    """agg over eps of f[a] / f[b] where both certified costs are finite."""
    m = np.isfinite(f[a]) & np.isfinite(f[b]) & (f[b] > 0)
    return float(agg(f[a][m] / f[b][m])) if m.any() else None


def summarize(results):
    s = {}
    cov = [_covers(x, Np, r["n"]) for r, _ in results for x in r["saa"] + r["comp"] for Np in N_CERT]
    strict = [x[f"cover{Np}"] for r, _ in results for x in r["saa"] + r["comp"] for Np in N_CERT]
    s["certificates"] = len(cov)
    s["coverage_failures"] = int(sum(not c for c in cov))
    s["coverage_failures_strict"] = int(sum(not c for c in strict))
    s["strict_failure_max_excess"] = max(
        [max(x["excess"], x["gap"]) - x[f"B{Np}"] for r, _ in results for x in r["saa"] + r["comp"]
         for Np in N_CERT if not x[f"cover{Np}"]], default=0.0)
    s["loc_failures"] = int(sum(not x["loc_ok"] for r, _ in results for x in r["saa"]))
    s["loc_applicable"] = int(sum(np.isfinite(x["loc"]) for r, _ in results for x in r["saa"]))
    s["saa_all_converged"] = bool(all(x["conv"] for r, _ in results for x in r["saa"]))
    rows = []
    for r, a in results:
        f = frontier(r, a)
        def ratio(key):
            rr = f["comp_prior"] / f[key]
            rr = rr[np.isfinite(rr)]
            return float(rr.max()) if rr.size else None
        rho_, om_ = a["rho"], a["omega"][: len(a["rho"])]
        ok = rho_ > 1e-12 * rho_[0]
        lam = np.where(ok, om_ / np.where(ok, rho_, 1.0), np.nan)
        k1 = int(np.argmax(r["s"] * rho_ <= 1.0))          # first rank with s rho_k <= 1

        def adv(key):
            with np.errstate(divide="ignore", invalid="ignore"):
                rr = f[key] / f["comp_prior"]
            rr = rr[np.isfinite(rr) & (f["comp_prior"] > 0)]
            return float(rr.min()) if rr.size else None
        locs = [x for x in r["saa"] if np.isfinite(x["loc"])]
        rows.append({
            "kappa": r["kappa"], "s": r["s"], "n_cg": r["n_cg"], "m": r["m"], "nu_star": r["nu_star"],
            "rho0": float(a["rho"][0]),
            "lam_k0": float(lam[0]), "lam_k30": float(lam[30]), "lam_k100": float(lam[100]),
            "lam_k300": float(lam[300]), "k1": k1, "lam_k1": float(lam[k1]),
            "lam_max": float(np.nanmax(lam)),
            "adv_prior_T1": adv("saa_prior_T1"), "adv_post_T1": adv("saa_post_T1"),
            "adv_post_T10": adv("saa_post_T10"),
            "max_ratio_prior_T1": ratio("saa_prior_T1"),
            "max_ratio_post_T1": ratio("saa_post_T1"),
            "max_ratio_post_T10": ratio("saa_post_T10"),
            "max_ratio_comppost": ratio("comp_post"),
            "B_over_gap_saa3000": _median([_ratio(x["B3000"], x["gap"]) for x in r["saa"]]),
            "B_over_gap_saa300": _median([_ratio(x["B300"], x["gap"]) for x in r["saa"]]),
            "gap_over_excess_saa": _median([_ratio(x["gap"], x["excess"]) for x in r["saa"]
                                            if x["excess"] > 0]),
            "loc_over_excess": _median([_ratio(x["loc"], x["excess"]) for x in locs
                                        if x["excess"] > 0]) if locs else None,
            "prior_over_loc": _median([_ratio(x["prior"], x["loc"]) for x in locs]) if locs else None,
            "comp_gap_over_prior": _median([_ratio(x["gap"], x["prior"]) for x in r["comp"]]),
            "prior_over_post3000": _median([_ratio(x["prior"], x["B3000"]) for x in r["saa"]
                                            if x["prior"] > 0]),
            "post_cost_over_prior_min": _cost_ratio(f, "saa_post_T1", "saa_prior_T1", min),
            "post_cost_over_prior_max": _cost_ratio(f, "saa_post_T1", "saa_prior_T1", max),
        })
    s["rows"] = rows
    return s


def omega_ratio_random(trials: int = 3000) -> dict:
    """omega/rho_k at random (non-optimal) designs and at exact optima of small random
    instances, truncated-SVD Q (Remark rem:loc)."""
    rng = np.random.default_rng(5501)
    worst_any, worst_opt = 0.0, 0.0
    for t in range(trials):
        n = int(rng.integers(3, 12)); p = int(rng.integers(2, 12)); k = int(rng.integers(1, n))
        A = rng.standard_normal((n, p)) * rng.uniform(0.1, 5, size=p)
        Q = np.linalg.svd(A)[0][:, :k]
        Pp = np.eye(n) - Q @ Q.T
        rk = float(np.sum((Pp @ A) ** 2, axis=0).max())
        if rk < 1e-10:
            continue
        s = 10 ** rng.uniform(-1, 2.5)
        w = rng.dirichlet(np.ones(p) * rng.uniform(0.1, 2)) * s
        wo = opt.minimize_simplex(opt.TraceInv(L=A.T.copy()), p, s, tol=1e-13).w
        for ww, tag in ((w, "any"), (wo, "opt")):
            M = np.eye(n) + (A * ww) @ A.T
            om = float(np.sum((Pp @ np.linalg.solve(M, A)) ** 2, axis=0).max())
            if tag == "any":
                worst_any = max(worst_any, om / rk)
            else:
                worst_opt = max(worst_opt, om / rk)
    return {"trials": trials, "max_any": worst_any, "max_opt": worst_opt}


def sci(v: float, d: int = 1) -> str:
    if v == 0 or not np.isfinite(v):
        return "0"
    e = int(math.floor(math.log10(abs(v))))
    m = v / 10**e
    if round(m, d) >= 10:
        m, e = m / 10, e + 1
    if e in (-1, 0, 1, 2):
        return f"{v:.{max(0, d - e)}f}"
    return f"{m:.{d}f}\\cdot10^{{{e}}}"


def sci_hi(v: float, d: int = 1) -> str:
    """sci() rounded up, for quantities quoted as upper bounds ("at most")."""
    if v <= 0 or not np.isfinite(v):
        return sci(v, d)
    e = int(math.floor(math.log10(v)))
    q = 10.0 ** (-max(0, d - e)) if e in (-1, 0, 1, 2) else 10.0 ** (e - d)
    return sci(math.ceil(v / q * (1 - 1e-12)) * q, d)


def sci_lo(v: float, d: int = 1) -> str:
    """sci() rounded down, for quantities quoted as lower bounds ("at least")."""
    if v <= 0 or not np.isfinite(v):
        return sci(v, d)
    e = int(math.floor(math.log10(v)))
    q = 10.0 ** (-max(0, d - e)) if e in (-1, 0, 1, 2) else 10.0 ** (e - d)
    return sci(math.floor(v / q * (1 + 1e-12)) * q, d)


def write_macros(summary, results=None):
    rows = summary["rows"]
    def rng_(key, f=sci):
        v = [r[key] for r in rows if r[key] is not None]
        return f(min(v)), f(max(v))
    out = ["% generated by experiments/p55_certificate.py -- do not edit"]
    def put(name, val):
        out.append(f"\\newcommand{{\\pFFC{name}}}{{{val}}}")
    put("Certs", summary["certificates"])
    put("CoverFail", summary["coverage_failures"])
    put("CoverFailStrict", summary["coverage_failures_strict"])
    put("CoverFailStrictMax", sci_hi(summary["strict_failure_max_excess"]))
    put("LocApplicable", summary["loc_applicable"])
    put("LocFail", summary["loc_failures"])
    for key, name in (("lam_k0", "LamSmall"), ("lam_k1", "LamLarge"),
                      ("B_over_gap_saa3000", "BGap"), ("gap_over_excess_saa", "GapEx"),
                      ("prior_over_loc", "PriorOverLoc"), ("loc_over_excess", "LocOverEx")):
        a, b = rng_(key)
        put(name + "Min", a)
        put(name + "Max", b)
    put("LamMax", sci(max(r["lam_max"] for r in rows)))
    put("PriorAdvMin", sci_lo(min(r["adv_prior_T1"] for r in rows)))
    a, b = rng_("prior_over_post3000")
    put("PostGainMin", a)
    put("PostGainMax", b)
    put("PostCostMin", sci(min(r["post_cost_over_prior_min"] for r in rows)))
    put("PostCostMax", sci(max(r["post_cost_over_prior_max"] for r in rows)))
    put("PostAdvMin", sci_lo(min(r["adv_post_T1"] for r in rows)))
    put("GammaMin", min(2 * r["n_cg"] + 1 for r in rows))
    put("GammaMax", max(2 * r["n_cg"] + 1 for r in rows))
    if results is not None:
        # The trivial bound: every design has excess D* - D(w) <= D*.  Per instance, the median
        # over the SAA designs of B(w)/D* at N'=3000, and the share of SAA designs at which the
        # uniform bound (2.3) of the companion manuscript exceeds D*.
        med = {}
        share = {}
        for r, _ in results:
            D = r["Dstar_upper"]
            med[(r["kappa"], r["s"])] = float(np.median([x["B3000"] / D for x in r["saa"]]))
            share[(r["kappa"], r["s"])] = float(np.mean([x["prior"] > D for x in r["saa"]]))
        small = [v for (kap, _), v in med.items() if kap <= 0.01]
        large = [v for (kap, _), v in med.items() if kap > 0.01]
        put("BDstarSmallMin", sci_lo(100 * min(small), 0))
        put("BDstarSmallMax", sci_hi(100 * max(small), 0))
        big = sci_hi(max(large), 0)
        put("BDstarLargeMax", big[len("1\\cdot"):] if big.startswith("1\\cdot") else big)
        sh = [v for (kap, _), v in share.items() if kap <= 0.01]
        put("PriorOverDstarMin", f"{math.floor(100 * min(sh))}")
        put("PriorOverDstarMax", f"{math.ceil(100 * max(sh))}")
        # accuracy of the computed optima: Frank--Wolfe gap relative to Phi^*
        put("RefGapRelMax", sci_hi(max(r["ref_gap"] / r["phistar"] for r, _ in results), 0))
    rr = summary["omega_random"]
    put("RandAny", sci(rr["max_any"]))
    put("RandOpt", sci(rr["max_opt"]))
    put("RandTrials", rr["trials"])
    GEN.write_text("\n".join(out) + "\n")
    print("wrote", GEN)


def figure(results):
    import matplotlib.pyplot as plt

    from dtoed.plotting import use_style

    use_style()
    picks = [(0.1, 40), (0.01, 40), (0.001, 40)]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.9))
    for ax, (kappa, s) in zip(axs, picks):
        r, a = next((r, a) for r, a in results if r["kappa"] == kappa and r["s"] == s)
        f = frontier(r, a)
        eps = f["eps"]
        ax.loglog(eps, f["comp_prior"], "k-", lw=1.3, label=r"compression, $s\rho_k$")
        ax.loglog(eps, f["saa_prior_T1"], "-.", color="0.55", lw=1.1, label="SAA, a priori ($T=1$)")
        ax.loglog(eps, f["saa_post_T1"], "--", color="0.25", lw=1.1, label="SAA, a posteriori ($T=1$)")
        B = 2 * r["n_cg"] + 1
        ex = [x["excess"] for x in r["saa"] if x["excess"] > 0]
        cost = [float(q_cost(x["k"])) + (x["k"] + x["N"]) * B for x in r["saa"] if x["excess"] > 0]
        ax.loglog(ex, cost, "o", ms=2.5, mfc="none", color="0.4", label="SAA, actual excess ($T=1$)")
        ax.set_title(rf"$\kappa=10^{{{round(math.log10(kappa))}}}$, $s={s}$", fontsize=8)
        ax.set_xlabel(r"certified excess $\varepsilon$")
        ax.set_xlim(1e-9, eps.max())
    axs[0].set_ylabel(r"cost (PDE solves)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.savefig(FIG, metadata={"CreationDate": None, "ModDate": None})
    print("wrote", FIG)


def load_results():
    meta = json.loads(OUT.with_suffix(".json").read_text())
    arr = np.load(OUT.with_suffix(".npz"))
    out = []
    for r in meta["results"]:
        tag = f"k{r['kappa']:g}_s{r['s']}"
        out.append((r, {key: arr[f"{key}_{tag}"] for key in ("rho", "omega", "Dperp")}))
    return out


def main(fresh: bool = False):
    c = C.CONFIG
    combos = [(kappa, s, fresh) for kappa in c["kappas"] for s in c["budgets"]]
    with Pool(4) as pool:
        results = pool.map(run, combos)
    try:
        summary = summarize(results)
        summary["omega_random"] = omega_ratio_random()
    except Exception as exc:  # save the raw results whatever happens in the summary
        summary = {"error": repr(exc)}
    arrays = {}
    for r, a in results:
        tag = f"k{r['kappa']:g}_s{r['s']}"
        for key, v in a.items():
            arrays[f"{key}_{tag}"] = v
    repro.save_run(OUT, arrays, seed=55, summary=summary, results=[r for r, _ in results],
                   settings={"DELTA": DELTA, "K_COMP": K_COMP, "K_SAA": K_SAA,
                             "N_SAA": N_SAA, "N_CERT": N_CERT, "SEEDS": SEEDS})
    print(json.dumps(summary, indent=1)[:4000])


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Phase 5 certificate on the smaller testbed. Without "
                                 "options: the full run, which reuses the per-instance cache "
                                 "in experiments/cache/ if present.")
    ap.add_argument("--figure-only", action="store_true",
                    help="redraw the figure and rewrite the macros from results/ only")
    ap.add_argument("--fresh", action="store_true",
                    help="full run that recomputes every instance instead of reading the cache")
    a = ap.parse_args()
    if a.figure_only and a.fresh:
        ap.error("--fresh recomputes the results and cannot be combined with --figure-only")
    if not a.figure_only:
        main(fresh=a.fresh)
    res = load_results()
    summ = summarize(res)       # the same summary main() saves in results/p55_certificate.json
    # omega_ratio_random() (seeded) is saved by main(); reading it back avoids 3000 optimizations
    summ["omega_random"] = json.loads(OUT.with_suffix(".json").read_text())["summary"][
        "omega_random"]
    write_macros(summ, res)
    figure(res)
