"""Phase 4.2 groundwork: a uniform lower bound for the shared-probe estimator.

Started before the Gate 2 decision; Phase 4 is common to every Gate 2 branch.

Construction (k >= 0, p even, M = p/2 blocks):
* n = p + k, Q = [e_{p+1}, ..., e_{p+k}];
* block b holds a_{2b-1} = sqrt(rho)(e_{2b-1} + e_{2b})/sqrt 2 and
  a_{2b} = sqrt(rho)(e_{2b-1} - e_{2b})/sqrt 2.
Then b_i = a_i, rho_k = rho. At the vertex design w = s e_i, H = s rho a a^T / rho, and with
Rademacher probes (diagonal of E_N is exactly zero) the error of the estimator is
    Uhat_phi(w) - U_phi(w) = tr(E_N phi(H)) = +- phi(s rho) * Ebar_b,
where Ebar_b = (1/N) sum_l z_{l,2b-1} z_{l,2b}. The products are independent Rademachers,
so Ebar_1, ..., Ebar_M are independent means of N Rademachers. Hence
    sup_{W_s} |PhiA_hat - PhiA| >= g(s rho) max_b |Ebar_b|,   g(x) = x / (1 + x).

The script:
1. checks the identity by direct computation with the estimator of the v1 note, for g and
   for log(1 + x);
2. checks the tail lemma P(S_N >= x sqrt N) >= Q(x~),
   x~ = (x + 2/sqrt N)/sqrt(1 - (x + 2/sqrt N)^2/N)
   (a consequence of the Zubkov--Serov inequality) against exact binomial tails;
3. by Monte Carlo, compares sqrt(N) max_b |Ebar_b| with:
   * the proven high-probability lower bound x_*;
   * sqrt(2 log M);
   * Theorem A's bound (divided by g(s rho)).

Outputs: results/p42_lower.{json,npz}, figures/p42_lower.pdf, theory/generated/p42_lower.tex.
Run:  .venv/bin/python experiments/p42_lower.py [--spread | --figure-only]
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
from scipy import optimize, stats

import p3_common as C_  # noqa: F401  (puts code/ on sys.path)
from dtoed import repro  # noqa: E402

HERE = C_.HERE
DELTA = 0.05
SRHO = 0.01          # s rho for the Theorem A comparison (small: the factors (1+m), 1+s rho ~ 1)


# ---------------------------------------------------------------------------------------------
def instance(p: int, k: int, rho: float):
    n = p + k
    A = np.zeros((p, n))
    for b in range(p // 2):
        j, l = 2 * b, 2 * b + 1
        A[j, j] = A[j, l] = math.sqrt(rho / 2)
        A[l, j], A[l, l] = math.sqrt(rho / 2), -math.sqrt(rho / 2)
    Q = np.eye(n)[:, p:]
    return A, Q


def estimator(A, Q, w, Z, phi):
    """U_hat_phi(w) = tr(Q^T phi(H) Q) + (1/N) sum (P_perp z)^T phi(H) (P_perp z)."""
    n = A.shape[1]
    H = (A.T * w) @ A
    lam, U = np.linalg.eigh(H)
    F = (U * phi(np.maximum(lam, 0.0))) @ U.T
    Zp = Z - Q @ (Q.T @ Z)
    est = np.trace(Q.T @ F @ Q) + np.einsum("il,ij,jl->", Zp, F, Zp) / Z.shape[1]
    return float(est), float(np.trace(F)), n


def check_identity(trials: int = 40) -> dict:
    rng = np.random.default_rng(42)
    worst = 0.0
    for t in range(trials):
        p = 2 * int(rng.integers(2, 6))
        k = int(rng.integers(0, 4))
        rho, s = float(rng.uniform(0.1, 5)), float(rng.uniform(0.1, 5))
        N = int(rng.integers(1, 60))
        A, Q = instance(p, k, rho)
        Z = rng.choice([-1.0, 1.0], size=(p + k, N))
        Ebar = np.array([np.mean(Z[2 * b] * Z[2 * b + 1]) for b in range(p // 2)])
        for name, phi in (("g", lambda x: x / (1 + x)), ("log", np.log1p)):
            for i in range(p):
                w = np.zeros(p)
                w[i] = s
                est, exact, _ = estimator(A, Q, w, Z, phi)
                sign = 1.0 if i % 2 == 0 else -1.0
                pred = sign * float(phi(np.array(s * rho))) * Ebar[i // 2]
                worst = max(worst, abs((est - exact) - pred))
    return {"trials": trials, "max_abs_dev": worst}


# ---------------------------------------------------------------------------------------------
def xtilde(x, N):
    """x~ = (x + 2/sqrt N) / sqrt(1 - (x + 2/sqrt N)^2 / N)  (requires (x + 2/sqrt N)^2 < N)."""
    c = x + 2 / math.sqrt(N)
    return c / math.sqrt(1 - c * c / N)


def lemma_logrhs(x, N):
    """log Q(x~): the lemma says P(S_N >= x sqrt N) >= Q(x~(x, N)).

    Proof: Zubkov--Serov (arXiv:1207.3838, Thm.), P{X >= j} >= Q(sqrt(2N D(j/N || 1/2))) for
    N/2 <= j <= N-1, with j = ceil((N + x sqrt N)/2), u = j/N - 1/2 <= x/(2 sqrt N) + 1/N
    and D(1/2 + u || 1/2) <= 2u^2 / (1 - 4u^2).
    """
    return float(stats.norm.logsf(xtilde(x, N)))


def check_lemma() -> dict:
    """The lemma against exact binomial tails, on a grid of N in [64, 1e6] and x in
    [0, sqrt(N)/8].

    The tail P(X >= kk) is bounded below by a partial sum of exact log-pmf terms (the
    first 4 sqrt(N)/max(x, 1/4) + 20 terms), so a positive slack is a rigorous verification at that
    grid point. Only underflow-free points are used: those with x <= 35.
    """
    from scipy.special import logsumexp

    worst, count = np.inf, 0
    for N in sorted(set(np.unique(np.logspace(np.log10(64), 6, 120).astype(int)))):
        for x in np.linspace(0.0, min(math.sqrt(N) / 8, 35.0), 40):
            kk = math.ceil((N + x * math.sqrt(N)) / 2 - 1e-12)
            if kk > N - 1:
                continue
            L = min(N - kk + 1, int(4 * math.sqrt(N) / max(x, 0.25)) + 20)
            lp = stats.binom.logpmf(np.arange(kk, kk + L), N, 0.5)
            logtail_lb = float(logsumexp(lp))
            worst = min(worst, logtail_lb - lemma_logrhs(x, N))
            count += 1
    # sanity check of the cited inequality itself (exact tails; underflowed points skipped)
    zs_worst = np.inf
    for N in [2, 3, 5, 10, 31, 100, 1000, 10**4]:
        j = np.arange(math.ceil(N / 2), N)
        q = j / N
        D = q * np.log(2 * q) + (1 - q) * np.log(2 * (1 - q))
        lhs = stats.binom.logsf(j - 1, N, 0.5)
        rhs = stats.norm.logsf(np.sqrt(2 * N * D))
        ok = np.isfinite(lhs) & (lhs > -700)
        zs_worst = min(zs_worst, float(np.min(lhs[ok] - rhs[ok])))
    return {"points": count, "min_log_slack": worst, "holds": bool(worst >= 0),
            "zubkov_serov_min_log_slack": zs_worst}


def x_star(M: int, N: int, delta: float) -> float | None:
    """Largest x with M Q(x~(x, N)) >= log(1/delta), in closed form.

    z = Q^{-1}(log(1/delta)/M) and x = z / sqrt(1 + z^2/N) - 2/sqrt(N). With probability at
    least 1 - delta, max_b S_b >= x sqrt(N) (independent blocks: P(max < x sqrt N) <=
    exp(-M Q(x~)) <= delta).
    """
    a = math.log(1 / delta) / M
    if a >= 0.5:
        return None
    z = float(stats.norm.isf(a))
    x = z / math.sqrt(1 + z * z / N) - 2 / math.sqrt(N)
    return x if x > 0 else None


# ---------------------------------------------------------------------------------------------
def montecarlo(reps: int = 2000) -> list[dict]:
    rng = np.random.default_rng(4242)
    rows = []
    for p in [10, 100, 1000, 10**4, 10**5]:
        M = p // 2
        for N in [100, 1000, 10**4]:
            stat = np.empty(reps)
            for r in range(reps):
                S = 2.0 * rng.binomial(N, 0.5, size=M) - N
                stat[r] = np.max(np.abs(S)) / math.sqrt(N)       # sqrt(N) max_b |Ebar_b|
            t = math.log(p * (p + 1) / DELTA)
            rN = 2 * math.sqrt(t / N) + 2 * t / N
            # Theorem A / g(s rho) in units of 1/sqrt(N), with D* <= s rho and m = min(sqrt, id)
            m = min(math.sqrt(SRHO), SRHO)
            thmA = SRHO * (1 + m) * rN / (SRHO / (1 + SRHO)) * math.sqrt(N)
            xs = x_star(M, N, DELTA)
            rows.append({"p": p, "N": N, "median": float(np.median(stat)),
                         "q_delta": float(np.quantile(stat, DELTA)),
                         "mean": float(np.mean(stat)),
                         "x_star": xs,
                         "coverage": (float(np.mean(stat >= xs)) if xs else None),
                         "sqrt2logM": math.sqrt(2 * math.log(M)),
                         "thmA": thmA, "thmA_over_median": thmA / float(np.median(stat))})
            print(rows[-1], flush=True)
    return rows


def figure(rows):
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(HERE.parent / "code"))
    from dtoed.plotting import use_style

    use_style()
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    N0 = 1000
    sel = [r for r in rows if r["N"] == N0]
    ps = np.array([r["p"] for r in sel], float)
    ax.semilogx(ps, [r["thmA"] for r in sel], label="Theorem A $/\\,g(s\\rho)$", ms=3)
    ax.semilogx(ps, [r["median"] for r in sel], label="median (Monte Carlo)", ms=3)
    ax.semilogx(ps, [r["q_delta"] for r in sel], label="5% quantile", ms=3)
    ax.semilogx(ps, [r["x_star"] or np.nan for r in sel], label="proven $x_*$", ms=3)
    pg = np.logspace(1, 5, 50)
    ax.semilogx(pg, np.sqrt(2 * np.log(pg / 2)), color="0.45", ls=":", lw=0.8, marker="",
                label="$\\sqrt{2\\log(p/2)}$")
    ax.set_xlabel("number of candidate sensors $p$")
    ax.set_ylabel("$\\sqrt{N}\\,\\max_b|\\bar E_b|$")
    ax.set_title(f"$N={N0}$, $\\delta={DELTA}$, $s\\rho={SRHO}$", fontsize=8)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "p42_lower.pdf",
                metadata={"CreationDate": None, "ModDate": None})
    print("wrote figure")


def macros(ident, lemma, rows):
    big = [r for r in rows if r["p"] >= 1000]
    cov = [r["coverage"] for r in rows if r["coverage"] is not None]
    assert lemma["holds"] and lemma["zubkov_serov_min_log_slack"] >= 0
    mac = {
        "pFourTwoIdentDev": f"{ident['max_abs_dev']:.0e}".replace("e-", "\\cdot10^{-") + "}",
        "pFourTwoLemmaPoints": f"{lemma['points']}",
        "pFourTwoRatioMin": f"{min(r['thmA_over_median'] for r in big):.1f}",
        "pFourTwoRatioMax": f"{max(r['thmA_over_median'] for r in big):.1f}",
        "pFourTwoCovMin": f"{min(cov):.3f}",
    }
    (HERE.parent / "theory" / "generated" / "p42_lower.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))


def main():
    ident = check_identity()
    print("identity", ident, flush=True)
    lemma = check_lemma()
    print("lemma", lemma, flush=True)
    rows = montecarlo()
    arrays = {"p": np.array([r["p"] for r in rows]), "N": np.array([r["N"] for r in rows]),
              "median": np.array([r["median"] for r in rows])}
    repro.save_run(HERE / "results" / "p42_lower", arrays, seed=4242, identity=ident,
                   lemma=lemma, rows=rows, delta=DELTA, srho=SRHO)
    macros(ident, lemma, rows)
    figure(rows)


# ---------------------------------------------------------------------------------------------
def spread_bound(p: int, N: int, srho: float, delta: float, L: int) -> float | None:
    """(s rho / (1 + s rho / L)) v / sqrt N of prop:spread (None if vacuous)."""
    M = p // 2
    pi = max(2 * L, 8 * math.log(1 / delta)) / M
    if pi >= 1:
        return None
    vt = float(stats.norm.isf(pi / 2))
    v = vt / math.sqrt(1 + vt * vt / N) - 2 / math.sqrt(N)
    if v <= 0:
        return None
    return srho / (1 + srho / L) * v / math.sqrt(N)


def exact_sup_A(eta: np.ndarray, srho: float) -> float:
    """sup over W_s of |PhiAhat - PhiA| = max_y sum_i eta_i^+ g(y_i) (eta symmetric per block)."""
    a = np.maximum(eta, 0.0)
    a = a[a > 0]
    f = lambda tau: np.sum(np.maximum(np.sqrt(a / tau) - 1, 0)) - srho  # noqa: E731
    tau = optimize.brentq(f, a.max() / (1 + srho) ** 2 * 0.5, a.max(), xtol=1e-300,
                          rtol=1e-14, maxiter=500)
    y = np.maximum(np.sqrt(a / tau) - 1, 0)
    y *= srho / y.sum()
    return float(np.sum(a * y / (1 + y)))


def check_spread(reps: int = 200, delta: float = 0.05) -> list[dict]:
    """prop:spread by Monte Carlo: spread-design error, exact sup over W_s, and the bounds."""
    rng = np.random.default_rng(4243)
    rows = []
    for p in [10**4, 10**5, 10**6]:
        M, L = p // 2, math.ceil(math.log(p))
        for N in [100, 400, 1000]:
            for srho in [1.0, 4.0]:
                b = spread_bound(p, N, srho, delta, L)
                dstar = p * (srho / p) / (1 + srho / p)              # D* = p g(s rho / p)
                xs = x_star(M, N, delta)
                b1 = srho / (1 + srho) * xs / math.sqrt(N) if xs else None
                spr, sup = [], []
                for _ in range(reps):
                    E = np.abs(2.0 * rng.binomial(N, 0.5, size=M) - N) / N
                    top = np.partition(E, M - L)[M - L:]
                    spr.append(L * srho / L / (1 + srho / L) * top.min())   # error >= this
                    sup.append(exact_sup_A(np.concatenate([E, -E]), srho))
                spr, sup = np.array(spr), np.array(sup)
                rows.append({"p": p, "N": N, "srho": srho, "L": L, "bound_spread": b,
                             "bound_vertex": b1,
                             "cover_spread": float(np.mean(spr >= b)) if b else None,
                             "median_sup": float(np.median(sup)),
                             "sup_over_spread_bound": float(np.median(sup) / b) if b else None,
                             "thmA_over_median_sup": float(
                                 srho * (1 + min(math.sqrt(dstar), dstar))
                                 * rN(N, p, delta) / np.median(sup))})
                print(rows[-1], flush=True)
    return rows


def rN(N: int, p: int, delta: float) -> float:
    t = math.log(p * (p + 1) / delta)
    return 2 * math.sqrt(t / N) + 2 * t / N


def spread_main():
    rows = check_spread()
    repro.save_run(HERE / "results" / "p42_spread", {"N": np.array([r["N"] for r in rows])},
                   seed=4243, rows=rows)
    ok = [r for r in rows if r["bound_spread"]]
    gain = [r["bound_spread"] / r["bound_vertex"] for r in ok if r["bound_vertex"]]
    mac = {
        "pFourTwoSpreadCovMin": f"{min(r['cover_spread'] for r in ok):.3f}",
        "pFourTwoSpreadGainMin": f"{min(gain):.1f}", "pFourTwoSpreadGainMax": f"{max(gain):.1f}",
        "pFourTwoSpreadSupMin": f"{min(r['sup_over_spread_bound'] for r in ok):.2f}",
        "pFourTwoSpreadSupMax": f"{max(r['sup_over_spread_bound'] for r in ok):.2f}",
        "pFourTwoSpreadThmAMin": f"{min(r['thmA_over_median_sup'] for r in rows):.1f}",
        "pFourTwoSpreadThmAMax": f"{max(r['thmA_over_median_sup'] for r in rows):.1f}",
    }
    (HERE.parent / "theory" / "generated" / "p42_spread.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    print(mac)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Phase 4.2 uniform lower bound. Without options: "
                                 "the main run.")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--spread", action="store_true", help="the spread-design study instead")
    g.add_argument("--figure-only", action="store_true",
                   help="redraw the figure and rewrite the macros from results/ only")
    a = ap.parse_args()
    if a.spread:
        spread_main()
    elif a.figure_only:
        d = json.loads((HERE / "results" / "p42_lower.json").read_text())
        macros(d["identity"], d["lemma"], d["rows"])
        figure(d["rows"])
    else:
        main()
