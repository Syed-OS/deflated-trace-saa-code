"""Phase 4.3 groundwork: the exactly solvable tied instance (slow-rate lower bound).

Started before the Gate 2 decision; Phase 4 is common to every Gate 2 branch.

Instance: the block instance of the paper (p = 2M orthonormal directions
a_i / sqrt(rho), ||a_i||^2 = rho, Rademacher probes). With x = s rho and y_i = rho w_i:
    PhiA(w)     = n - sum_i g(y_i),                    minimized at y_i = x / p;
    PhiAhat(w)  = n - sum_i (1 + eta_i) g(y_i),        eta_{2b-1} = Ebar_b = -eta_{2b}.
So the SAA minimizer is a water-filling solution y_i = (sqrt((1+eta_i)/tau) - 1)_+, and the
excess is sum_i (y_i - x/p)^2 / ((1 + y_i)(1 + x/p)^2), exactly (lem:excess).

The script:
1. checks the closed form against the generic SQP solver on small instances, and the excess
   identity and support bound (lem:excess) on random designs;
2. tabulates the excess against N (saturation, slow and fast regimes; the fast limit is
   p/(4N)) and compares it with the deterministic equivalent of rem:fluid;
3. checks prop:slow (slow-rate lower bound) by Monte Carlo wherever its condition holds;
4. checks prop:fast (full-support identity and the two-sided fast-rate bound).

Outputs: results/p43_tied.{json,npz}, figures/p43_tied.pdf, theory/generated/p43_tied.tex.
Run:  .venv/bin/python experiments/p43_tied.py [--figure-only]
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize, stats

import p3_common as C_  # noqa: F401  (puts code/ on sys.path)
from dtoed import optimizers as opt  # noqa: E402
from dtoed import repro  # noqa: E402

HERE = C_.HERE


def g(y):
    return y / (1 + y)


def saa_closed_form(eta: np.ndarray, x: float) -> np.ndarray:
    """argmax sum (1+eta_i) g(y_i) s.t. y >= 0, sum y = x (requires 1 + eta > 0)."""
    a = 1 + eta
    f = lambda tau: np.sum(np.maximum(np.sqrt(a / tau) - 1, 0)) - x  # noqa: E731
    tau = optimize.brentq(f, a.max() / (1 + x) ** 2 * 0.5, a.max(), xtol=1e-16, rtol=1e-15,
                          maxiter=500)
    y = np.maximum(np.sqrt(a / tau) - 1, 0)
    return y * (x / y.sum())


def excess(y, x):
    """PhiA(w) - min PhiA = sum (y_i - ybar)^2 / ((1 + y_i)(1 + ybar)^2)  (lem:excess; sum y = x)."""
    yb = x / len(y)
    return float(np.sum((y - yb) ** 2 / ((1 + y) * (1 + yb) ** 2)))


def check_closed_form(trials: int = 20) -> dict:
    """Generic SQP on PhiAhat (TraceInv with the probe factor) vs the closed form."""
    rng = np.random.default_rng(431)
    worst = 0.0
    for _ in range(trials):
        M = int(rng.integers(2, 8))
        p, k, N = 2 * M, int(rng.integers(0, 3)), int(rng.integers(5, 200))
        rho, s = float(rng.uniform(0.2, 3)), float(rng.uniform(0.2, 2))
        n = p + k
        A = np.zeros((p, n))
        for b in range(M):
            A[2 * b, 2 * b] = A[2 * b, 2 * b + 1] = math.sqrt(rho / 2)
            A[2 * b + 1, 2 * b], A[2 * b + 1, 2 * b + 1] = math.sqrt(rho / 2), -math.sqrt(rho / 2)
        Z = rng.choice([-1.0, 1.0], size=(n, N))
        Zp = Z.copy()
        Zp[p:] = 0.0                                     # P_perp z (Q = last k coordinates)
        # PhiAhat(w) = tr(Q^T (I+H)^{-1} Q) + (1/N) sum zp^T (I+H)^{-1} zp, H = A^T W A
        Vf = np.concatenate([np.eye(n)[:, p:], Zp / math.sqrt(N)], axis=1)
        # const = 0: Rademacher probes have ||P_perp z||^2 = n - k exactly
        obj = opt.TraceInv(A, Vfac=Vf, const=0.0)
        res = opt.minimize_simplex(obj, p, s, tol=1e-13, maxit=500)
        Ebar = np.array([np.mean(Z[2 * b] * Z[2 * b + 1]) for b in range(M)])
        eta = np.empty(p)
        eta[0::2], eta[1::2] = Ebar, -Ebar
        if np.min(1 + eta) <= 1e-12:
            continue
        y = saa_closed_form(eta, s * rho)
        worst = max(worst, float(np.max(np.abs(rho * res.w - y))))
    return {"trials": trials, "max_abs_dev_y": worst}


# ---------------------------------------------------------------------------------------------
def check_excess_lemma(trials: int = 4000) -> dict:
    """Excess identity and support bound (lem:excess) on random designs."""
    rng = np.random.default_rng(434)
    dev, ratio = 0.0, np.inf
    for _ in range(trials):
        p, x = int(rng.integers(2, 60)), float(10 ** rng.uniform(-3, 2))
        k = int(rng.integers(1, p + 1))
        y = np.zeros(p)
        y[rng.choice(p, k, replace=False)] = rng.exponential(size=k) ** rng.uniform(0.2, 3)
        y *= x / y.sum()
        yb = x / p
        direct = p * g(yb) - float(np.sum(g(y)))
        ident = excess(y, x)
        dev = max(dev, abs(direct - ident) / x)          # rounding in the direct difference
        S = int(np.sum(y > 0))
        if S < p:
            ratio = min(ratio, ident / support_bound(S, p, x))
    return {"trials": trials, "max_dev_identity_over_x": dev, "min_ratio_to_support_bound": ratio}


def support_bound(S: float, p: int, x: float) -> float:
    """x^2 (1 - S/p)^2 / ((1 + x/p)^2 (S + x))  (lem:excess)."""
    return x * x * (1 - S / p) ** 2 / ((1 + x / p) ** 2 * (S + x))


def step(t: float) -> float:
    return 1 / max(t, 1.0)


def q1(t: float, N: int) -> float:
    """2 Qbar(x~(t + a, N)) <= P(|Ebar| >= (t + a)/sqrt N), a = step(t)  (lem:tail)."""
    c = t + step(t) + 2 / math.sqrt(N)
    if c * c >= N:
        return 0.0
    return 2 * float(stats.norm.sf(c / math.sqrt(1 - c * c / N)))


def q2bar(t: float, N: int) -> float:
    """2 Qbar(t - 2/sqrt N) >= P(|Ebar| > t/sqrt N)  (lower side of Zubkov--Serov)."""
    return 2 * float(stats.norm.sf(t - 2 / math.sqrt(N)))


def h_cond(t: float, p: int, x: float, N: int) -> float:
    """M q1(t) - max(25, 2 (2+x)(1+t/sqrt N) x sqrt N / a); prop:slow needs >= 0."""
    M = p // 2
    need = 2 * (2 + x) * (1 + t / math.sqrt(N)) * x * math.sqrt(N) / step(t)
    return M * q1(t, N) - max(25.0, need)


def t_star(p: int, x: float, N: int) -> float | None:
    """Largest t >= 2/sqrt N satisfying the condition of prop:slow (h_cond is decreasing)."""
    t0 = 2 / math.sqrt(N)
    if h_cond(t0, p, x, N) < 0:
        return None
    hi = max(t0, 0.5)
    while h_cond(hi, p, x, N) >= 0 and hi < 60:
        hi *= 1.5
    lo = hi / 1.5 if hi / 1.5 >= t0 and h_cond(hi / 1.5, p, x, N) >= 0 else t0
    return float(optimize.brentq(lambda t: h_cond(t, p, x, N), lo, hi, xtol=1e-12))


def prop_bound(p: int, x: float, N: int, t: float) -> tuple[float, float]:
    """(lower bound on the excess, probability) of prop:slow."""
    M, q2 = p // 2, q2bar(t, N)
    prob = 1 - math.exp(-M * q1(t, N) / 8) - math.exp(-M * q2 / 10)
    return support_bound(0.75 * p * q2, p, x), prob


def check_prop(reps: int = 400) -> list[dict]:
    rng = np.random.default_rng(433)
    rows = []
    for p in [2000, 20000, 200000]:
        M = p // 2
        for x in [0.01, 0.1, 1.0]:
            for N in [10**j for j in range(2, 8)]:
                t = t_star(p, x, N)
                if t is None:
                    continue
                bound, prob = prop_bound(p, x, N, t)
                ex, supp = [], []
                for _ in range(reps):
                    E = (2.0 * rng.binomial(N, 0.5, size=M) - N) / N
                    eta = np.concatenate([E, -E])
                    y = saa_closed_form(eta, x)
                    ex.append(excess(y, x))
                    supp.append(int(np.sum(y > 0)))
                ex = np.array(ex)
                rows.append({"p": p, "x": x, "N": N, "t": t, "bound": bound, "prob": prob,
                             "frac_above": float(np.mean(ex >= bound)),
                             "median_over_bound": float(np.median(ex) / bound),
                             "support_bound": 0.75 * p * q2bar(t, N),
                             "support_max": int(max(supp)),
                             "bound_scaled": bound * t * math.sqrt(N) / x,
                             "median_scaled": float(np.median(ex)) * t * math.sqrt(N) / x})
                print(rows[-1], flush=True)
    return rows


# ---------------------------------------------------------------------------------------------
def fluid(p: int, x: float, N: int) -> dict:
    """Deterministic equivalent (rem:fluid): replace the empirical law of eta by the law of Ebar.

    tau solves p E[y(eta)] = x with y(eta) = (sqrt((1+eta)/tau) - 1)_+, and the excess is
    p E[(y - ybar)^2 / ((1 + y)(1 + ybar)^2)] (the identity of lem:excess).
    """
    sd = math.sqrt(N) / 2
    lo, hi = max(0, int(N / 2 - 15 * sd)), min(N, int(N / 2 + 15 * sd) + 1)
    j = np.arange(lo, hi + 1)
    w = stats.binom.pmf(j, N, 0.5)
    w /= w.sum()
    eta = (2.0 * j - N) / N
    a = 1 + eta
    pos = a > 0
    a, w = a[pos], w[pos]
    f = lambda tau: p * np.sum(w * np.maximum(np.sqrt(a / tau) - 1, 0)) - x  # noqa: E731
    tau = optimize.brentq(f, 1e-6 * a.max(), a.max(), xtol=1e-16, rtol=1e-15, maxiter=500)
    y = np.maximum(np.sqrt(a / tau) - 1, 0)
    yb = x / p
    ex = p * np.sum(w * (y - yb) ** 2 / ((1 + y) * (1 + yb) ** 2))
    theta = tau - 1
    return {"excess": float(ex), "t": float(theta * math.sqrt(N)),
            "support": float(p * np.sum(w[y > 0]))}


def regimes(reps: int = 200) -> list[dict]:
    rng = np.random.default_rng(432)
    rows = []
    for p in [200, 2000]:
        M = p // 2
        for x in [0.01, 0.1, 1.0]:
            for N in [10**j for j in range(1, 8)]:
                ex, sup = [], []
                for _ in range(reps):
                    E = (2.0 * rng.binomial(N, 0.5, size=M) - N) / N
                    eta = np.concatenate([E, -E])
                    y = saa_closed_form(eta, x)
                    ex.append(excess(y, x))
                    sup.append(int(np.sum(y > 0)))
                fl = fluid(p, x, N)
                rows.append({"p": p, "x": x, "N": N, "mean": float(np.mean(ex)),
                             "median": float(np.median(ex)),
                             "q05": float(np.quantile(ex, 0.05)),
                             "q95": float(np.quantile(ex, 0.95)),
                             "support_median": float(np.median(sup)),
                             "fluid": fl["excess"], "fluid_t": fl["t"],
                             "fluid_support": fl["support"],
                             "fluid_ratio": float(np.mean(ex) / fl["excess"]),
                             "fast_ratio": float(np.mean(ex) / (p / (4 * N))),
                             "slow_scaled": float(np.mean(ex) * math.sqrt(N) / x)})
                print(rows[-1], flush=True)
    return rows


def figure(reg: list[dict], pr: list[dict]):
    import matplotlib.pyplot as plt

    from dtoed.plotting import use_style

    use_style()
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.75), sharey=True)
    for ax, p in zip(axs, [200, 2000]):
        for x in [0.01, 0.1, 1.0]:
            rr = [r for r in reg if r["p"] == p and r["x"] == x]
            Ns = np.array([r["N"] for r in rr], float)
            med = np.array([r["mean"] for r in rr])
            (ln,) = ax.loglog(Ns, med / x, ms=3, ls="", label=f"$s\\rho={x:g}$")
            Ng = np.logspace(1, 7, 61)
            ax.loglog(Ng, [fluid(p, x, int(n))["excess"] / x for n in Ng], color=ln.get_color(),
                      lw=0.9, marker="")
            ax.loglog(Ng, p / (4 * Ng) / x, color=ln.get_color(), ls=":", lw=0.7, marker="")
        ax.set_ylim(1e-7, 1)
        ax.set_xlabel("probes $N$")
        ax.set_title(f"$p={p}$", fontsize=8)
    axs[0].set_ylabel("$\\mathbb{E}[\\mathrm{excess}]\\,/\\,(s\\rho)$")
    axs[0].legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "p43_tied.pdf", metadata={"CreationDate": None, "ModDate": None})
    print("wrote figure")


# ---------------------------------------------------------------------------------------------
def check_fast(reps: int = 400, delta: float = 0.05, delta2: float = 0.05) -> dict:
    """prop:fast: full-support identity, and the two-sided fast-rate bound by Monte Carlo."""
    rng = np.random.default_rng(435)
    dev = 0.0
    for _ in range(300):                                   # identity of prop:fast (full support)
        M = int(rng.integers(1, 50))
        p, x = 2 * M, float(10 ** rng.uniform(-1, 2))
        yb = x / p
        E = rng.uniform(-1, 1, M) * min(0.5, 0.99 * yb * (2 + yb) / (1 + yb) ** 2)
        eta = np.concatenate([E, -E])
        y = saa_closed_form(eta, x)
        r = np.sqrt(1 + eta)
        ident = p * p / (p + x) * (np.mean(r) * np.mean(1 / r) - 1)
        dev = max(dev, abs(excess(y, x) - ident) / ident)
    rows = []
    for p in [200, 2000]:
        M = p // 2
        for x in [1.0, 10.0, 100.0]:
            yb = x / p
            for N in [10**j for j in range(3, 8)]:
                e1 = math.sqrt(2 * math.log(p / delta) / N)
                if e1 >= min(0.5, yb * (2 + yb) / (1 + yb) ** 2):
                    continue
                tol = 1.4 * e1**2 + math.sqrt(2 / (M * delta2)) * (1 + 1.4 * e1**2)
                ref = p * p / (4 * N * (p + x))
                ok, ratio = 0, []
                for _ in range(reps):
                    E = (2.0 * rng.binomial(N, 0.5, size=M) - N) / N
                    eta = np.concatenate([E, -E])
                    y = saa_closed_form(eta, x)
                    q = excess(y, x) / ref
                    ratio.append(q)
                    ok += bool(np.all(y > 0) and abs(q - 1) <= tol)
                rows.append({"p": p, "x": x, "N": N, "e1": e1, "tol": tol,
                             "cover": ok / reps, "mean_ratio": float(np.mean(ratio)),
                             "x_sqrtN_over_p": x * math.sqrt(N) / p})
                print(rows[-1], flush=True)
    return {"identity_max_rel_dev": dev, "rows": rows}


def write_macros(cf, lem, reg, pr, fa):
    def win(r):  # slow window: many support points, not yet full support
        return 3 <= r["x"] * math.sqrt(r["N"]) <= r["p"] / 20

    fast = [r["fast_ratio"] for r in reg if r["x"] * math.sqrt(r["N"]) >= 3 * r["p"]]
    flu = [r["fluid_ratio"] for r in reg if r["support_median"] >= 30]
    peak = [max(r["slow_scaled"] for r in reg if r["p"] == p and r["x"] == x)
            for p in [200, 2000] for x in [0.01, 0.1, 1.0]]
    slow_t = [r["mean"] * r["fluid_t"] * math.sqrt(r["N"]) / r["x"] for r in reg
              if win(r) and r["fluid_t"] >= 1]
    prw = [r for r in pr if win(r)]
    sci = lambda v: f"{v:.0e}".replace("e-0", "e-").replace("e-", "\\cdot10^{-") + "}"  # noqa
    mac = {
        "pFourThreeTiedCF": sci(cf["max_abs_dev_y"]),
        "pFourThreeTiedLemDev": sci(lem["max_dev_identity_over_x"]),
        "pFourThreeTiedLemRatio": f"{lem['min_ratio_to_support_bound']:.2f}",
        "pFourThreeTiedFastMin": f"{min(fast):.2f}", "pFourThreeTiedFastMax": f"{max(fast):.2f}",
        "pFourThreeTiedFluidMin": f"{min(flu):.2f}", "pFourThreeTiedFluidMax": f"{max(flu):.2f}",
        "pFourThreeTiedPeakMin": f"{min(peak):.2f}", "pFourThreeTiedPeakMax": f"{max(peak):.2f}",
        "pFourThreeTiedSlowTMin": f"{min(slow_t):.2f}",
        "pFourThreeTiedSlowTMax": f"{max(slow_t):.2f}",
        "pFourThreeTiedPropCases": f"{len(pr)}",
        "pFourThreeTiedPropFracMin": f"{min(r['frac_above'] for r in pr):.3f}",
        "pFourThreeTiedPropProbMin": f"{min(r['prob'] for r in pr):.2f}",
        "pFourThreeTiedPropSlackMin": f"{min(r['median_over_bound'] for r in pr):.0f}",
        "pFourThreeTiedPropSlackMax": f"{max(r['median_over_bound'] for r in pr):.0f}",
        "pFourThreeTiedPropWinCases": f"{len(prw)}",
        "pFourThreeTiedPropWinSlackMin": f"{min(r['median_over_bound'] for r in prw):.0f}",
        "pFourThreeTiedPropWinSlackMax": f"{max(r['median_over_bound'] for r in prw):.0f}",
        "pFourThreeTiedFastIdent": sci(fa["identity_max_rel_dev"]),
        "pFourThreeTiedFastCases": f"{len(fa['rows'])}",
        "pFourThreeTiedFastCov": f"{min(r['cover'] for r in fa['rows']):.3f}",
        "pFourThreeTiedFastMeanMin": f"{min(r['mean_ratio'] for r in fa['rows']):.3f}",
        "pFourThreeTiedFastMeanMax": f"{max(r['mean_ratio'] for r in fa['rows']):.3f}",
        "pFourThreeTiedFastTolMin": f"{min(r['tol'] for r in fa['rows']):.2f}",
        "pFourThreeTiedFastTolMax": f"{max(r['tol'] for r in fa['rows']):.2f}",
    }
    (HERE.parent / "theory" / "generated" / "p43_tied.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    print(mac)


def main(figure_only: bool = False):
    import json

    if figure_only:
        d = json.loads((HERE / "results" / "p43_tied.json").read_text())
        figure(d["regimes"], d["proposition"])
        return
    cf = check_closed_form()
    print("closed form", cf, flush=True)
    lem = check_excess_lemma()
    print("excess lemma", lem, flush=True)
    reg = regimes()
    pr = check_prop()
    fa = check_fast()
    arrays = {"N": np.array([r["N"] for r in reg]), "mean": np.array([r["mean"] for r in reg])}
    repro.save_run(HERE / "results" / "p43_tied", arrays, seed=432, closed_form=cf,
                   excess_lemma=lem, regimes=reg, proposition=pr, fast=fa)
    write_macros(cf, lem, reg, pr, fa)
    figure(reg, pr)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Phase 4.3 tied instance. Without options: the full "
                                 "run.")
    ap.add_argument("--figure-only", action="store_true",
                    help="redraw the figure from results/ only")
    main(figure_only=ap.parse_args().figure_only)
