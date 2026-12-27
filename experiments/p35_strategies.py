"""Phase 3.5: compression vs compress-then-correct vs deflated SAA at matched budgets.

A-criterion, on the testbeds of P3.2 (base discretization; the certified part also on the
check discretization), budgets s of the config, and the exact optima of P3.4.

Cost model (units: c_F = one PDE solve, forward or adjoint, over the whole time window).
* rank-k deflation basis Q (truncated SVD by a randomized range finder):
    idealized 2k c_F (k adjoint + k forward), realistic 4(k+10) c_F (one power iteration,
    oversampling 10). The realistic value is the default: it penalizes compression, which
    uses larger k, and so favours correction.
* explicit assembly of Ft: p adjoint solves. After it every compressed problem, including
  the exact one (k = r), needs no further PDE solve. Reported as a cap on compression.
* compressed optimization: no PDE solves (flops T(pk + k^3) only).
* deflated SAA, per first-order iteration: (I + H(w))^{-1} applied to the k + N columns of
  [Q, Z] (each c_S = 2 n_CG c_F, n_CG = conjugate-gradient iterations, measured at the
  optimal design) and Ft applied to the k + N results (gradient): (k + N)(2 n_CG + 1) c_F.
  T = 10 iterations for SAA throughout (optimistic for a first-order method; T = 50 also
  reported) and T = 3 for compress-then-correct (warm start).

Certified excess (A-criterion, L_g = 1, delta = 0.05, exact optimization):
* compression, rank k:  s rho_k                                (Cor. prop1-excess);
* correction (k, N):    2 s rho_k (1 + m(D*)) r_N              (Cor. A-excess),
  with D* the certified upper bound from P3.4 (exact; favours correction slightly).
For a target eps, each strategy's cost is minimized over its configurations (k; or k and
the smallest N with r_N <= eps / (2 s rho_k (1 + m))).

Actual excess Phi_A(w_hat) - Phi_A(w*) is computed exactly for compression at a grid of k
and for SAA minimizers at a grid of (k, N) and seeds (Rademacher probes).

Outputs: results/p35_strategies.{npz,json}, figures/p35_regime.pdf, figures/p35_actual.pdf.
Run:  .venv/bin/python experiments/p35_strategies.py [--figure-only] [--macros-only]
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import math  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

import p3_common as C  # noqa: E402
from dtoed import optimizers as opt  # noqa: E402
from dtoed import reduced as rd  # noqa: E402
from dtoed import repro  # noqa: E402

DELTA = 0.05
T_SAA = (10, 50)
T_WARM = 3
K_COMP = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 450, 600]
K_SAA = [0, 10, 30, 100]
N_SAA = [10, 30, 100, 300, 1000]
SEEDS = [0, 1, 2]
CG_TOL = 1e-6


def m_fac(y: float) -> float:
    return min(math.sqrt(y), y)


def r_N(N, t):
    N = np.asarray(N, float)
    return 2 * np.sqrt(t / N) + 2 * t / N


def N_star(a, t):
    """Smallest real N with r_N <= a (Cor. A-N)."""
    a = np.asarray(a, float)
    return t * (1 + np.sqrt(1 + 2 * a)) ** 2 / a**2


def q_cost(k, realistic=True):
    k = np.asarray(k, float)
    return np.where(k > 0, 4 * (k + 10), 0.0) if realistic else 2 * k


def cg_iters(L: np.ndarray, w: np.ndarray, rng, tol=CG_TOL, reps=3) -> int:
    """CG iterations on (I + L^T W L) x = b to relative residual tol (max over reps);
    +1 for the eigenvalue-1 cluster of I + H(w) outside the row space."""
    A = (L.T * w) @ L
    A[np.diag_indices_from(A)] += 1.0
    worst = 0
    for _ in range(reps):
        b = rng.standard_normal(A.shape[0])
        x = np.zeros_like(b)
        r = b.copy()
        pdir = r.copy()
        rr = r @ r
        nb = math.sqrt(rr)
        it = 0
        while math.sqrt(rr) > tol * nb and it < 10 * A.shape[0]:
            Ap = A @ pdir
            al = rr / (pdir @ Ap)
            x += al * pdir
            r -= al * Ap
            rn = r @ r
            pdir = r + (rn / rr) * pdir
            rr = rn
            it += 1
        worst = max(worst, it)
    return worst + 1


def designs():
    d = json.loads((C.HERE / "results" / "p34_designs.json").read_text())["summary"]["rows"]
    w = np.load(C.HERE / "results" / "p34_designs.npz")
    return d, w


def certified(args):
    """Certified cost curves for one (kappa, s, disc)."""
    kappa, s, N, dt, tag, PhiA, Dup, wstar = args
    red = C.reduced(kappa, N=N, dt=dt)
    p, r, n = red.p, red.r, red.n
    prof = rd.rho_profiles(red, r)
    rho = np.maximum(prof["svd"], 0.0)
    rho_piv = np.maximum(prof["piv"], 0.0)
    t = math.log(p * (p + 1) / DELTA)
    m = m_fac(Dup)
    ncg = cg_iters(red.L, wstar, repro.make_rng(int(1e6 * kappa) + s))
    eps = np.logspace(math.log10(s * rho[0]), math.log10(s * rho[0]) - 10, 241)
    ks = np.arange(r + 1)
    out = {"kappa": kappa, "s": s, "tag": tag, "p": p, "r": r, "n": n, "t": t, "m": m,
           "Dstar_upper": Dup, "n_cg": ncg, "c_S_over_c_F": 2 * ncg}
    curves = {"eps": eps}
    for real in (True, False):
        qc = q_cost(ks, real)
        comp = np.array([qc[rho * s <= e].min() if np.any(rho * s <= e) else np.inf
                         for e in eps])
        curves[f"comp_{'real' if real else 'ideal'}"] = comp
        for T in T_SAA + (T_WARM,):
            best = np.full(eps.shape, np.inf)
            bestk = np.full(eps.shape, -1)
            for k in ks[:-1]:
                if rho[k] <= 0:
                    continue
                a = eps / (2 * s * rho[k] * (1 + m))
                Nk = np.ceil(N_star(a, t))
                cost = qc[k] + T * (k + Nk) * (2 * ncg + 1)
                better = cost < best
                best[better] = cost[better]
                bestk[better] = k
            curves[f"corr_T{T}_{'real' if real else 'ideal'}"] = best
            curves[f"corr_T{T}_{'real' if real else 'ideal'}_k"] = bestk
    curves["comp_assembly"] = np.full(eps.shape, float(p))   # explicit Ft, then exact
    curves["rho_svd"] = rho
    curves["rho_piv"] = rho_piv
    # summary: largest cost ratio compression / correction over eps
    for T in T_SAA + (T_WARM,):
        ratio = curves["comp_real"] / curves[f"corr_T{T}_real"]
        ratio_cap = np.minimum(curves["comp_real"], p) / curves[f"corr_T{T}_real"]
        out[f"max_ratio_T{T}"] = float(np.nanmax(ratio[np.isfinite(ratio)])) \
            if np.any(np.isfinite(ratio)) else None
        out[f"max_ratio_cap_T{T}"] = float(np.nanmax(ratio_cap))
    # cheapest certified correction overall vs assembly
    out["min_corr_cost_T10"] = float(np.min(curves["corr_T10_real"]))
    return out, curves


def actual(args):
    """Actual excess of compression and SAA designs for one (kappa, s) on the base grid."""
    kappa, s, PhiA = args
    t0 = time.time()
    red = C.reduced(kappa)
    p, r, n = red.p, red.r, red.n
    exact = opt.TraceInv(red.L, const=float(n - r))
    rows = []
    for k in K_COMP:
        if k >= r:
            continue
        Qt = red.Qt_svd(k)
        obj = opt.TraceInv(red.L @ Qt, const=float(n - k))
        res = opt.minimize_simplex(obj, p, float(s), tol=1e-10, maxit=200)
        rows.append({"kind": "comp", "k": k, "N": 0, "seed": -1,
                     "excess": float(exact.value(res.w) - PhiA), "conv": bool(res.converged)})
    for k in K_SAA:
        Qt = red.Qt_svd(k)
        for N in N_SAA:
            for seed in SEEDS:
                rng = np.random.default_rng([35, round(-math.log10(kappa)), s, k, N, seed])
                Z = rng.choice([-1.0, 1.0], size=(n, N))
                Zt = red.probes(Z, Qt)
                Vfac = np.hstack([Qt, Zt / math.sqrt(N)])
                obj = opt.TraceInv(red.L, Vfac=Vfac, const=float(n - np.sum(Vfac * Vfac)))
                res = opt.minimize_simplex(obj, p, float(s), tol=1e-10, maxit=200)
                rows.append({"kind": "saa", "k": k, "N": N, "seed": seed,
                             "excess": float(exact.value(res.w) - PhiA),
                             "conv": bool(res.converged)})
    return {"kappa": kappa, "s": s, "rows": rows, "seconds": round(time.time() - t0, 1)}


def main():
    c = C.CONFIG
    d, W = designs()

    def get(kappa, s, tag):
        row = next(x for x in d if x["kappa"] == kappa and x["s"] == s and x["tag"] == tag
                   and x["crit"] == "A")
        return row, W[f"w_A_k{kappa:g}_s{s}_{tag}"]

    discs = [(c["N"], c["dt"], "base"), (c["check"]["N"], c["check"]["dt"], "check")]
    cjobs = []
    for (N, dt, tag) in discs:
        for kappa in c["kappas"]:
            for s in c["budgets"]:
                row, w = get(kappa, s, tag)
                cjobs.append((kappa, s, N, dt, tag, row["PhiA"], row["Dstar_upper"], w))
    ajobs = [(kappa, s, get(kappa, s, "base")[0]["PhiA"]) for kappa in c["kappas"]
             for s in c["budgets"]]
    with Pool(4) as pool:
        ares = pool.map_async(actual, ajobs, chunksize=1)
        cres = pool.map(certified, cjobs, chunksize=1)
        ares = ares.get()
    summary = {"certified": [], "actual": ares,
               "settings": {"delta": DELTA, "T_saa": T_SAA, "T_warm": T_WARM,
                            "K_comp": K_COMP, "K_saa": K_SAA, "N_saa": N_SAA,
                            "seeds": SEEDS, "cg_tol": CG_TOL}}
    arrays = {}
    for out, curves in cres:
        summary["certified"].append(out)
        key = f"k{out['kappa']:g}_s{out['s']}_{out['tag']}"
        for name, v in curves.items():
            arrays[f"{name}_{key}"] = np.asarray(v, float)
        print({k: out[k] for k in ("kappa", "s", "tag", "m", "n_cg", "max_ratio_T10",
                                   "max_ratio_cap_T10", "max_ratio_T3", "min_corr_cost_T10")},
              flush=True)
    for a in ares:
        print(a["kappa"], a["s"], a["seconds"], "s;",
              "nonconverged:", sum(not r["conv"] for r in a["rows"]), flush=True)
    summary["gate2"] = gate2(summary)
    print(json.dumps(summary["gate2"], indent=1), flush=True)
    repro.save_run(C.HERE / "results" / "p35_strategies", arrays, seed=35, summary=summary)
    numbers(summary)
    figures(summary, arrays)


def gate2(summary) -> dict:
    """Matched-budget comparison: certified (all eps) and actual (tested configurations)."""
    out = {"certified": [], "actual": []}
    for x in summary["certified"]:
        out["certified"].append({k: x[k] for k in (
            "kappa", "s", "tag", "n_cg", "m", "max_ratio_T10", "max_ratio_T50",
            "max_ratio_T3", "max_ratio_cap_T3", "min_corr_cost_T10")})
    cert = {(x["kappa"], x["s"]): x for x in summary["certified"] if x["tag"] == "base"}
    for a in summary["actual"]:
        ncg = cert[(a["kappa"], a["s"])]["n_cg"]
        comp = [(float(q_cost(r["k"])), r["excess"]) for r in a["rows"] if r["kind"] == "comp"]
        best = {"ratio": 0.0}
        for k in K_SAA:
            for N in N_SAA:
                ex = [r["excess"] for r in a["rows"]
                      if r["kind"] == "saa" and r["k"] == k and r["N"] == N]
                e = float(np.median(ex))
                for T in (T_WARM,) + T_SAA:
                    c_saa = float(q_cost(k)) + T * (k + N) * (2 * ncg + 1)
                    ok = [c for c, ec in comp if ec <= e]
                    c_comp = min(ok) if ok else math.inf
                    ratio = c_comp / c_saa
                    if ratio > best["ratio"]:
                        best = {"ratio": ratio, "k": k, "N": N, "T": T, "excess": e,
                                "cost_saa": c_saa, "cost_comp": c_comp}
        out["actual"].append({"kappa": a["kappa"], "s": a["s"], "best": best,
                              "comp_min_excess": min(ec for _, ec in comp)})
    out["pass_certified"] = any((x["max_ratio_T3"] or 0) >= 2 for x in out["certified"]
                                if x["kappa"] <= 1e-2)
    out["pass_actual"] = any(x["best"]["ratio"] >= 2 for x in out["actual"]
                             if x["kappa"] <= 1e-2)
    return out


def numbers(summary):
    cb = [x for x in summary["certified"]]
    gam = [2 * x["n_cg"] for x in cb]
    ms = [x["m"] for x in cb]
    t = cb[0]["t"]
    rmin = min(16 * 1 * (2 * x["n_cg"] + 1) * t * (1 + x["m"]) ** 2 / 4 for x in cb)

    def f(v, d=1):
        return f"{v:.{d}f}"

    def sci(x):
        e = int(math.floor(math.log10(x)))
        return f"{x / 10**e:.1f}\\cdot10^{{{e}}}"

    mac = {"pThreeFiveGammaMin": str(min(gam)), "pThreeFiveGammaMax": str(max(gam)),
           "pThreeFiveMMin": f(min(ms)), "pThreeFiveMMax": f(max(ms)),
           "pThreeFiveRminMin": sci(rmin)}
    gen = C.HERE.parent / "theory" / "generated"
    (gen / "p35_numbers.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    print(mac)


def figures(summary, arrays):
    import matplotlib.pyplot as plt

    from dtoed.plotting import SERIES, use_style

    use_style()
    c = C.CONFIG
    # (1) certified cost vs eps, base discretization, one panel per (kappa, s)
    fig, axes = plt.subplots(len(c["kappas"]), len(c["budgets"]), figsize=(7.0, 6.2),
                             sharex=False, sharey=True)
    for i, kap in enumerate(c["kappas"]):
        for j, s in enumerate(c["budgets"]):
            ax = axes[i, j]
            key = f"k{kap:g}_s{s}_base"
            eps = arrays[f"eps_{key}"]
            ax.loglog(eps, arrays[f"comp_real_{key}"], color=SERIES[0], lw=1.5,
                      marker="", label="compression (SVD)")
            ax.loglog(eps, arrays[f"corr_T10_real_{key}"], color=SERIES[1], lw=1.5, ls="--",
                      marker="", label="deflated SAA, $T=10$")
            ax.loglog(eps, arrays[f"corr_T3_real_{key}"], color=SERIES[2], lw=1.2, ls="-.",
                      marker="", label="compress-then-correct, $T=3$")
            ax.loglog(eps, arrays[f"comp_assembly_{key}"], color="0.5", lw=0.8, ls=":",
                      marker="", label="explicit $\\tilde F$ ($p$ solves)")
            ax.set_title(f"$\\kappa={kap:g}$, $s={s}$", fontsize=8)
            ax.invert_xaxis()
            ax.set_ylim(1e1, 1e10)
            if i == len(c["kappas"]) - 1:
                ax.set_xlabel("certified excess $\\varepsilon$")
            if j == 0:
                ax.set_ylabel("PDE solves")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(C.HERE / "figures" / "p35_regime.pdf", metadata={"CreationDate": None,
                                                                 "ModDate": None})
    # (2) actual excess vs cost: compression points and SAA points (median over seeds)
    fig, axes = plt.subplots(len(c["kappas"]), len(c["budgets"]), figsize=(7.0, 6.2),
                             sharey=False)
    cert = {(x["kappa"], x["s"]): x for x in summary["certified"] if x["tag"] == "base"}
    for a in summary["actual"]:
        i = c["kappas"].index(a["kappa"])
        j = c["budgets"].index(a["s"])
        ax = axes[i, j]
        ncg = cert[(a["kappa"], a["s"])]["n_cg"]
        comp = [r for r in a["rows"] if r["kind"] == "comp"]
        ax.loglog([q_cost(r["k"]) for r in comp], [max(r["excess"], 1e-12) for r in comp],
                  color=SERIES[0], marker="o", ms=3, lw=1.2, label="compression")
        for kk, k in enumerate(K_SAA):
            pts = []
            for N in N_SAA:
                ex = [r["excess"] for r in a["rows"]
                      if r["kind"] == "saa" and r["k"] == k and r["N"] == N]
                cost = float(q_cost(k)) + T_SAA[0] * (k + N) * (2 * ncg + 1)
                pts.append((cost, max(np.median(ex), 1e-12)))
            pts = np.array(pts)
            ax.loglog(pts[:, 0], pts[:, 1], color=SERIES[1 + kk % 5], marker="s", ms=2.5,
                      lw=0.9, ls="--", label=f"SAA, $k={k}$")
        ax.set_title(f"$\\kappa={a['kappa']:g}$, $s={a['s']}$", fontsize=8)
        if i == len(c["kappas"]) - 1:
            ax.set_xlabel("PDE solves")
        if j == 0:
            ax.set_ylabel("actual excess")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(C.HERE / "figures" / "p35_actual.pdf", metadata={"CreationDate": None,
                                                                 "ModDate": None})
    print("wrote figures")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Phase 3.5 comparison at matched budgets (see the "
                                 "module docstring). Without options: the full run.")
    ap.add_argument("--figure-only", action="store_true",
                    help="redraw the figures from results/ only")
    ap.add_argument("--macros-only", action="store_true",
                    help="rewrite theory/generated/p35_numbers.tex from results/ only")
    a = ap.parse_args()
    if a.figure_only or a.macros_only:
        d = json.loads((C.HERE / "results" / "p35_strategies.json").read_text())["summary"]
        if a.macros_only:
            numbers(d)
        if a.figure_only:
            figures(d, dict(np.load(C.HERE / "results" / "p35_strategies.npz")))
    else:
        main()
