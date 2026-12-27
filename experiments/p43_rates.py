"""Phase 4.3 groundwork (experiments first): excess of the SAA minimizer against N, from
flat to strongly curved instances.

Started before the Gate 2 decision; Phase 4 is common to every Gate 2 branch.

Family (synthetic, exact optimum available): p = 200 candidate sensors with columns
a_i = sqrt(rho) u_i, u_i independent uniform on the unit sphere of R^n, n = 40, budget s = 1,
A-criterion, no deflation (k = 0). Then tr H(w) = s rho for every design, so to first order
all designs are equally good. The objective's variation over the simplex, and its curvature
at the optimum, grow with s rho. Small s rho is the flat regime, large s rho the strongly
curved one.

For each s rho the script computes the excess Phi_A(w_hat) - Phi_A(w*) of the SAA minimizer
with N Rademacher probes (median, mean, quartiles over seeds). It reports:
* local slopes in N, and the slope over the last three N;
* the spread max_W Phi_A - min_W Phi_A, i.e. the excess of the worst design (a vertex);
* the asymptotic constant C = (1/2) tr(H_F^+ Sigma_g) (fast_rate_constant) and N E[excess]/C;
* the ratio of the Cor. A-excess certificate (delta = 0.05) to the actual excess;
* regime summaries in the collapse variable x = s rho sqrt(N) (summarize).
A p-sweep at s rho = 1 (p = 50..400, N up to 1e7) tests how the crossover scales with p.
See log/p43-groundwork.md for the findings.

Outputs: results/p43_rates.{json,npz} (via dtoed.repro.save_run), figures/p43_rates.pdf,
figures/p43_psweep.pdf, theory/generated/p43_rates.tex.
Figures and macros only, from saved results:  ... p43_rates.py --figure-only
Run:  .venv/bin/python experiments/p43_rates.py [--figure-only]
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import math  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

import p3_common as C_  # noqa: E402
from dtoed import optimizers as opt  # noqa: E402
from dtoed import reduced as rd  # noqa: E402
from dtoed import repro  # noqa: E402

P, NDIM, S = 200, 40, 1.0
RHOS = [0.01, 0.1, 1.0, 10.0, 100.0]
NS = [10, 30, 100, 300, 1000, 3000, 10**4, 3 * 10**4, 10**5, 3 * 10**5, 10**6]
# p-sweep at s rho = 1: does the crossover move with the face dimension as predicted?
PSWEEP = [50, 100, 200, 400]
NS_P = [10**j for j in range(1, 8)] + [3 * 10**j for j in range(1, 7)]
NS_P.sort()
SEEDS = list(range(10))
DELTA = 0.05


def directions(p: int = P):
    rng = np.random.default_rng(43)
    U = rng.standard_normal((p, NDIM))
    return U / np.linalg.norm(U, axis=1, keepdims=True)


def probe_gram(rng, N: int, chunk: int = 100_000) -> np.ndarray:
    """S_N = Z Z^T / N for an NDIM x N Rademacher matrix Z, built in column chunks."""
    S = np.zeros((NDIM, NDIM))
    done = 0
    while done < N:
        c = min(chunk, N - done)
        Z = rng.integers(0, 2, size=(NDIM, c)).astype(float) * 2.0 - 1.0
        S += Z @ Z.T
        done += c
    return S / N


def saa_objective(red, S):
    """Phi_N(w) = n - tr(S_N g(H(w))) with the factor V^T S_N^{1/2} (cost free of N)."""
    lam, Qs = np.linalg.eigh(S)
    Vfac = red.V.T @ (Qs * np.sqrt(np.maximum(lam, 0.0)))
    return opt.TraceInv(red.L, Vfac=Vfac, const=float(red.n - np.sum(Vfac * Vfac)))


def fast_rate_constant(red, exact, w, s):
    """lim N E[excess] = (1/2) tr(H_F^+ Sigma_g) on the face of the optimum.

    H_F: Hessian of Phi_A restricted to {v : v_i = 0 off the support, 1^T v = 0}.
    Sigma_g: N times the covariance of the SAA gradient error at w. The gradient is
    -c_i^T S_N c_i with c_i = V X^{-1} l_i (original coordinates); for Rademacher probes
    N Cov(c_i^T S_N c_i, c_m^T S_N c_m) = 2[(c_i.c_m)^2 - sum_j c_ij^2 c_mj^2].
    Valid under strict complementarity at w (checked via the reduced-gradient margins).
    """
    _, g, H = exact.value_grad_hess(w)
    X = (red.L.T * w) @ red.L + np.eye(red.r)
    Cm = np.linalg.solve(X, red.L.T).T @ red.V.T                     # p x n, rows c_i
    G = Cm @ Cm.T
    Sig = 2.0 * (G * G - (Cm**2) @ (Cm**2).T)
    S_ = np.flatnonzero(w > 1e-7 * s / len(w))
    lam = g[S_].mean()                                                # multiplier of 1^T w = s
    off = np.setdiff1d(np.arange(len(w)), S_)
    margin = float((g[off] - lam).min() / np.abs(g).max()) if off.size else None
    def const(idx):
        ones = np.ones((idx.size, 1)) / math.sqrt(idx.size)
        B = np.linalg.svd(np.eye(idx.size) - ones @ ones.T)[0][:, : idx.size - 1]
        Hr = B.T @ H[np.ix_(idx, idx)] @ B
        Sr = B.T @ Sig[np.ix_(idx, idx)] @ B
        return float(0.5 * np.trace(np.linalg.solve(Hr, Sr))), float(np.linalg.eigvalsh(Hr)[0])

    c_face, mu = const(S_)
    # Off-support coordinates with a small margin behave as free ones until N is large enough
    # to identify the active set; the limit constant then lies in [c_face, c_full] (pathwise
    # monotonicity of the cone-constrained quadratic program in the cone).
    c_full, _ = const(np.arange(len(w)))
    return {"const": c_face, "const_full": c_full, "face_dim": int(S_.size - 1),
            "margin": margin, "mu_min": mu, "kkt_spread": float(np.ptp(g[S_]) / np.abs(g).max())}


def run(job) -> dict:
    rho, p, Ns_ = job
    red = rd.Reduced.from_Ft(math.sqrt(rho) * directions(p))
    exact = opt.TraceInv(red.L, const=float(red.n - red.r))
    ref = opt.minimize_simplex(exact, p, S, tol=1e-12, maxit=500)
    worst = max(exact.value(S * np.eye(p)[i]) for i in range(p))     # concave max: a vertex
    D = float(red.n - ref.f)                                          # D* = n - Phi_A(w*)
    m = min(math.sqrt(D), D)
    t = math.log(p * (p + 1) / DELTA)
    fr = fast_rate_constant(red, exact, ref.w, S)
    rows = []
    for N in Ns_:
        ex, conv, supp = [], 0, []
        for sd in SEEDS:
            rng = np.random.default_rng([43, int(round(1000 * rho)), N, sd, p])
            obj = saa_objective(red, probe_gram(rng, N))
            res = opt.minimize_simplex(obj, p, S, tol=1e-11, maxit=500)
            conv += bool(res.converged)
            ex.append(float(exact.value(res.w) - ref.f))
            supp.append(int(np.sum(res.w > 1e-9 * S)))
        rN = 2 * math.sqrt(t / N) + 2 * t / N
        cert = 2 * S * rho * (1 + m) * rN
        med = float(np.median(ex))
        rows.append({"N": N, "median": med, "mean": float(np.mean(ex)),
                     "q25": float(np.quantile(ex, 0.25)), "q75": float(np.quantile(ex, 0.75)),
                     "min": float(np.min(ex)), "converged": conv,
                     "support_median": float(np.median(supp)),
                     "N_times_mean_over_const": float(N * np.mean(ex) / fr["const"]),
                     "certificate": cert, "cert_over_actual": cert / med if med > 0 else None})
    med = np.array([r["median"] for r in rows])
    Ns = np.array(Ns_, float)
    ratio = np.array([r["N_times_mean_over_const"] for r in rows])
    j = int(np.argmax(ratio >= 0.5)) if np.any(ratio >= 0.5) else None
    if j:                                   # log-interpolated x where N E[excess] / C = 1/2
        lr, ln_ = np.log(ratio), np.log(Ns)
        a = (math.log(0.5) - lr[j - 1]) / (lr[j] - lr[j - 1])
        x_half = S * rho * math.sqrt(math.exp(ln_[j - 1] + a * (ln_[j] - ln_[j - 1])))
    else:
        x_half = None
    local = (np.diff(np.log(med)) / np.diff(np.log(Ns))).tolist()
    tail = float(np.polyfit(np.log(Ns[-3:]), np.log(med[-3:]), 1)[0])
    out = {"rho": rho, "p": p, "s_rho": S * rho, "Dstar": D, "m": m, "x_half": x_half,
           "slow_peak": float(max(r["median"] * math.sqrt(r["N"]) for r in rows) / (S * rho)),
           "support": int(np.sum(ref.w > 1e-9 * S)), "ref_gap": float(ref.gap),
           "spread": float(worst - ref.f), "fast_rate": fr, "rows": rows,
           "local_slopes": local, "tail_slope": tail}
    keys = ("p", "s_rho", "Dstar", "support", "spread", "tail_slope", "x_half")
    print({k: out[k] for k in keys}, fr,
          [f"{x:.2f}" for x in local],
          [f"{r['N_times_mean_over_const']:.2f}" for r in rows], flush=True)
    return out


SLOW = {"max_srho": 1.0, "x_lo": 3.0, "x_hi": 100.0, "N_min": 1000}   # x = s rho sqrt(N)
FAST_X = 1000.0


def summ_psweep(psweep) -> dict:
    return {str(r["p"]): {"x_half": r["x_half"], "C": r["fast_rate"]["const"],
                          "face_dim": r["fast_rate"]["face_dim"],
                          "x_half_over_C": (r["x_half"] / r["fast_rate"]["const"]
                                            if r["x_half"] else None),
                          "slow_peak": r["slow_peak"],
                          "final_ratio": r["rows"][-1]["N_times_mean_over_const"]}
            for r in psweep}


def summarize(res) -> dict:
    """Regime summaries in the collapse variable x = s rho sqrt(N) (definitions fixed here)."""
    slow, fast, cert_curved = [], [], {}
    for r in res:
        for x in r["rows"]:
            xx = r["s_rho"] * math.sqrt(x["N"])
            if (r["s_rho"] <= SLOW["max_srho"] and SLOW["x_lo"] <= xx <= SLOW["x_hi"]
                    and x["N"] >= SLOW["N_min"]):
                slow.append((x["median"] * math.sqrt(x["N"]) / r["s_rho"], x["cert_over_actual"]))
            if xx >= FAST_X:
                fast.append(x["N_times_mean_over_const"])
        if r["s_rho"] >= 10:
            cert_curved[str(r["s_rho"])] = r["rows"][-1]["cert_over_actual"]
    flat = [r for r in res if r["s_rho"] <= SLOW["max_srho"]]
    c_slow = float(np.median([a for a, _ in slow]))
    C_flat = float(np.mean([r["fast_rate"]["const"] for r in flat]))
    return {"slow_def": SLOW, "fast_x": FAST_X,
            "slow_const_range": [min(a for a, _ in slow), max(a for a, _ in slow)],
            "slow_const_median": c_slow,
            "slow_cert_over_actual_range": [min(b for _, b in slow), max(b for _, b in slow)],
            "fast_ratio_range": [min(fast), max(fast)], "fast_points": len(fast),
            "C_flat_mean": C_flat, "x_cross": C_flat / c_slow,
            "cert_over_actual_curved_Nmax": cert_curved,
            "fast_const": {str(r["s_rho"]): r["fast_rate"]["const"] for r in res},
            "tail_slopes": {str(r["s_rho"]): r["tail_slope"] for r in res}}


def figure(res, summ):
    import matplotlib.pyplot as plt

    from dtoed.plotting import use_style

    use_style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 2.75))
    for r in res:
        sr = r["s_rho"]
        Ns = np.array([x["N"] for x in r["rows"]], float)
        med = np.array([x["median"] for x in r["rows"]])
        lo = np.array([x["q25"] for x in r["rows"]])
        hi = np.array([x["q75"] for x in r["rows"]])
        (ln,) = ax.loglog(Ns, med / sr, ms=3, label=f"$s\\rho={sr:g}$")
        ax.fill_between(Ns, lo / sr, hi / sr, color=ln.get_color(), alpha=0.15, lw=0)
        if max(x["N_times_mean_over_const"] for x in r["rows"]) > 0.8:
            ax.loglog(Ns, r["fast_rate"]["const"] / (Ns * sr), color=ln.get_color(), ls=":",
                      lw=0.9, marker="")
        bx.loglog(sr * np.sqrt(Ns), med / sr**2, color=ln.get_color(), marker=ln.get_marker(),
                  ls=ln.get_linestyle(), ms=3)
    xg = np.logspace(-1.5, 5, 50)
    c, C = summ["slow_const_median"], summ["C_flat_mean"]
    bx.loglog(xg, c / xg, color="0.45", ls="--", lw=0.8, marker="")
    bx.loglog(xg, C / xg**2, color="0.45", ls=":", lw=0.8, marker="")
    bx.axvline(summ["x_cross"], color="0.75", lw=0.6, marker="")
    bx.text(0.05, 0.06, f"dashed ${c:.2f}/x$, dotted ${C:.0f}/x^2$", transform=bx.transAxes,
            fontsize=6.5, color="0.3")
    bx.set_ylim(1e-9, 3)
    ax.set_xlabel("probes $N$")
    ax.set_ylabel("excess $/\\,(s\\rho)$")
    ax.set_title("(a) median excess, IQR; dotted: $C/N$", fontsize=8)
    bx.set_xlabel("$x = s\\rho\\sqrt{N}$")
    bx.set_ylabel("excess $/\\,(s\\rho)^2$")
    bx.set_title("(b) scaling collapse", fontsize=8)
    ax.legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    fig.savefig(C_.HERE / "figures" / "p43_rates.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    print("wrote figure")


def figure_psweep(psweep):
    import matplotlib.pyplot as plt

    from dtoed.plotting import use_style

    use_style()
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for r in psweep:
        C = r["fast_rate"]["const"]
        Ns = np.array([x["N"] for x in r["rows"]], float)
        ratio = np.array([x["N_times_mean_over_const"] for x in r["rows"]])
        ax.semilogx(r["s_rho"] * np.sqrt(Ns) / C, ratio, ms=3,
                    label=f"$p={r['p']}$ ($C={C:.0f}$)")
    ax.axhline(1.0, color="0.45", ls=":", lw=0.8, marker="")
    ax.set_xlabel("$s\\rho\\sqrt{N}\\,/\\,C$")
    ax.set_ylabel("$N\\,\\mathbb{E}[\\mathrm{excess}]\\,/\\,C$")
    ax.set_ylim(0, 1.25)
    ax.legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(C_.HERE / "figures" / "p43_psweep.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    print("wrote p-sweep figure")


def write_macros(summ):
    s = summ
    mac = {
        "pFourThreeSlowCMin": f"{s['slow_const_range'][0]:.2f}",
        "pFourThreeSlowCMax": f"{s['slow_const_range'][1]:.2f}",
        "pFourThreeSlowCMed": f"{s['slow_const_median']:.2f}",
        "pFourThreeSlowGapMin": f"{s['slow_cert_over_actual_range'][0]:.0f}",
        "pFourThreeSlowGapMax": f"{s['slow_cert_over_actual_range'][1]:.0f}",
        # The range is quoted as an interval: round it outward.
        "pFourThreeFastRatioMin": f"{np.floor(s['fast_ratio_range'][0] * 1000) / 1000:.3f}",
        "pFourThreeFastRatioMax": f"{np.ceil(s['fast_ratio_range'][1] * 1000) / 1000:.3f}",
        "pFourThreeCFlat": f"{s['C_flat_mean']:.0f}",
        "pFourThreeXCross": f"{s['x_cross']:.0f}",
    }
    if "psweep" in s:
        q = [v["x_half_over_C"] for v in s["psweep"].values() if v["x_half_over_C"] is not None]
        mac["pFourThreeXHalfOverCMin"] = f"{min(q):.2f}"
        mac["pFourThreeXHalfOverCMax"] = f"{max(q):.2f}"
    (C_.HERE.parent / "theory" / "generated" / "p43_rates.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))


def main():
    jobs = [(1.0, p, NS_P) for p in PSWEEP[::-1]] + [(rho, P, NS) for rho in RHOS if rho != 1.0]
    with Pool(4) as pool:
        out_all = pool.map(run, jobs, chunksize=1)
    psweep = sorted((r for r in out_all if r["rho"] == 1.0), key=lambda r: r["p"])
    by_rho = {r["rho"]: r for r in out_all if r["p"] == P and r["rho"] != 1.0}
    main200 = next(r for r in psweep if r["p"] == P)
    keep = set(NS)                         # the p = 200, s rho = 1 run restricted to NS
    by_rho[1.0] = dict(main200, rows=[x for x in main200["rows"] if x["N"] in keep])
    res = [by_rho[rho] for rho in RHOS]
    for r in res:
        rec = np.array([x["median"] for x in r["rows"]])
        r["local_slopes"] = (np.diff(np.log(rec)) / np.diff(np.log(np.array(NS, float)))).tolist()
        r["tail_slope"] = float(np.polyfit(np.log(NS[-3:]), np.log(rec[-3:]), 1)[0])
    summ = summarize(res)
    summ["psweep"] = summ_psweep(psweep)
    settings = {"p": P, "n": NDIM, "s": S, "rhos": RHOS, "Ns": NS, "psweep": PSWEEP,
                "Ns_psweep": NS_P, "seeds": len(SEEDS), "delta": DELTA}
    arrays = {"Ns": np.array(NS), "rhos": np.array(RHOS),
              "median": np.array([[x["median"] for x in r["rows"]] for r in res]),
              "mean": np.array([[x["mean"] for x in r["rows"]] for r in res])}
    repro.save_run(C_.HERE / "results" / "p43_rates", arrays, seed=43, settings=settings,
                   summary=summ, results=res, psweep=psweep)
    print(json.dumps(summ, indent=1))
    write_macros(summ)
    figure(res, summ)
    figure_psweep(psweep)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Phase 4.3 rates on the third family of instances. "
                                 "Without options: the full run.")
    ap.add_argument("--figure-only", action="store_true",
                    help="redraw the figures and rewrite the macros from results/ only")
    if ap.parse_args().figure_only:
        f = C_.HERE / "results" / "p43_rates.json"
        d = json.loads(f.read_text())
        old = json.loads(json.dumps(d))
        d["summary"] = summarize(d["results"])
        d["summary"]["psweep"] = summ_psweep(d["psweep"])
        if json.loads(json.dumps(d)) != old:          # rewrite only if the summary changed
            f.write_text(json.dumps(d, indent=2, default=str))
        write_macros(d["summary"])
        figure(d["results"], d["summary"])
        figure_psweep(d["psweep"])
    else:
        main()
