"""Step 7.4: certificate coverage study, Step 7.3 testbed part (configs/p74_plan.md, instance 2).

The assembled operator of Step 7.3 (n = 99 856, p = 3600), in data space. Needs Step 7.3's
stages 1 and 2 (p73_assemble.py; p73_study.py --part designs). Two parts, cached per kappa
under cache/p74/:

* ``c1x`` (thm:cert) at kappa = 1e-2, s = 40, rsvd basis at k = 30 (Step 7.3's stage-2 seed,
  ``p73_actual.rsvd``), N' = 100, delta in {0.05, 0.5}, REPS_C1X draws. The seven designs of
  the plan are fixed before any validation draw: w* (stage 2), SAA at k = 30, N = 300,
  the compressed optimum at k = 20 (SVD basis, Ft V_k = U_k Sigma_k), stochastic Frank--Wolfe
  after 5 iterations (10 probes each, k = 30), uniform, and the two vertices (largest
  ||P_perp a_i||^2; largest g^S_i / g^Q_i at the uniform design). The certificate is
  ``dataspace.a_posteriori_A_DS`` written out to share each design's factorization across
  draws. Exact g_i = ||M^{-1} a_i||^2 from ``PhiA_DS``; g^Q_i from the same row formula on
  Ft Q; g^S_i = g_i - g^Q_i. The proof event allows a rounding term ALLOW p g_i on top of
  r g^S_i.
* ``c3x`` (prop:probe(a)) at kappa in {1e-1, 1e-2}: rsvd at k in {10, 50} and the sketched
  pivoting basis at k = 50 (both from stream 9), ell in {20, 50} Gaussian probes, delta in
  {0.05, 0.5}, REPS_C3X draws per (basis, ell), each used for both delta. rho_k(Q) is exact
  (``p73_study.tails_mf``).

Seeds: as in p74_coverage.py with a trailing 73 that marks this testbed, e.g. C1
[7400, 1, kappa index, k, N', rep, 73]; designs from [7400, 9, kappa index, s, j, 73].

Run:  .venv/bin/python experiments/p74_scale.py [--part c1x|c3x|all] [--smoke]
"""
from __future__ import annotations

import argparse
import math
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from scipy.stats import chi2  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
from dtoed.repro import write_atomic  # noqa: E402

import p73_actual as A  # noqa: E402
import p73_assemble as S1  # noqa: E402
import p73_study as S2  # noqa: E402
from dtoed import dataspace as ds  # noqa: E402
from dtoed import deflation as df  # noqa: E402
from dtoed import optimizers as opt  # noqa: E402
from dtoed.certify import r_level  # noqa: E402
from dtoed.linop import DenseForward  # noqa: E402

SEED, TB = 7400, 73
KAPPAS = [0.1, 0.01, 0.001]                 # the kappa index of p74_coverage.py
KAPPA_C1X, S_C1X, K_C1X, NP_C1X, REPS_C1X = 0.01, 40, 30, 100, 200
N_SAA, K_COMP, T_FW, N_FW = 300, 20, 5, 10          # SAA uses the c1x basis (k = 30)
KAPPAS_C3X = [0.1, 0.01]
C3_BASES = [("rsvd", 10), ("rsvd", 50), ("sketch", 50)]
ELLS = [20, 50]
REPS_C3X = 200
DELTAS = [0.05, 0.5]
CACHE = HERE / "cache" / "p74"
ALLOW = 16 * np.finfo(float).eps


def kidx(kappa: float) -> int:
    return KAPPAS.index(kappa) if kappa in KAPPAS else 9


def rng(*keys: int) -> np.random.Generator:
    return np.random.default_rng([SEED, *keys, TB])


def _cached(name: str, fn, *args):
    f = CACHE / f"{name}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    out = fn(*args)
    CACHE.mkdir(parents=True, exist_ok=True)
    write_atomic(f, pickle.dumps(out))
    return out


class _Rows:
    """g_i-type quantities ||rows of R(G)||^2 at one design (dataspace._Core), reused per draw."""

    def __init__(self, K, w):
        self.c = ds._Core(K, w)

    def sq(self, G):
        c = self.c
        R = G - c.X.T @ c.solve(c.d[:, None] * G[c.S, :]) if c.m else G
        return np.einsum("ij,ij->i", R, R)


def _rademacher(g: np.random.Generator, n: int, N: int) -> np.ndarray:
    return g.choice([-1.0, 1.0], size=(n, N))


# ---------------------------------------------------------------------------------------
# C1 at scale
# ---------------------------------------------------------------------------------------
def designs(kappa: float, D: dict, Q, FQ, s: int, k: int) -> dict:
    K, n, p, F = D["K"], D["n"], D["p"], D["F"]
    ki = kidx(kappa)
    out = {"wstar": np.asarray(S2.part_designs(kappa)["w"][f"A_s{s}"], float),
           "uniform": np.full(p, s / p)}
    t0 = time.time()
    Z = _rademacher(rng(9, ki, s, 1), n, N_SAA)
    G = ds.G_from(FQ, F @ Z, Q.T @ Z, N_SAA)
    obj = ds.SAA_A_DS(K, G, n)
    pg = opt.projected_gradient(obj, p, float(s), iters=100, tol=A.TOL_SAA)
    out["saa"] = opt.minimize_simplex(obj, p, float(s), w0=pg.w, tol=A.TOL_SAA,
                                      maxit=A.IT_SAA - 100).w
    FQc = D["U"][:, :K_COMP] * np.sqrt(D["sig2"][:K_COMP])
    out["comp"] = A._solve_compressed(FQc, n, K_COMP, "A", p, s).w
    g9 = rng(9, ki, s, 2)
    w = np.zeros(p)
    w[int(np.argmax(np.diag(K)))] = float(s)
    for t in range(T_FW):
        Z = _rademacher(g9, n, N_FW)
        _, g = ds.SAA_A_DS(K, ds.G_from(FQ, F @ Z, Q.T @ Z, N_FW), n).value_grad(w)
        gam = 2.0 / (t + 2.0)
        w *= 1.0 - gam
        w[int(np.argmin(g))] += gam * s
    out["fw5"] = w
    v = np.zeros(p)
    v[int(np.argmax(S2.tails_mf(F, Q, FQ)))] = float(s)
    out["vertex_tail"] = v
    _, gneg = ds.PhiA_DS(K, n).value_grad(out["uniform"])
    gQ = _Rows(K, out["uniform"]).sq(FQ)
    ratio = (-gneg - gQ) / np.maximum(gQ, 1e-300)
    v = np.zeros(p)
    v[int(np.argmax(ratio))] = float(s)
    out["vertex_ratio"] = v
    print(f"  kappa={kappa:g} c1x designs ready ({time.time() - t0:.0f} s)", flush=True)
    return out


def part_c1x(kappa: float) -> dict:
    D = S2.load(kappa)
    K, n, p, F = D["K"], D["n"], D["p"], D["F"]
    s, k, Np = S_C1X, K_C1X, NP_C1X
    ref = {(x["crit"], x["s"]): x["f"] for x in S2.part_designs(kappa)["rows"]}
    Q, FQ, _ = A.rsvd(D, kappa, k)
    W = designs(kappa, D, Q, FQ, s, k)
    exact = ds.PhiA_DS(K, n)
    pre = {}
    for name, w in W.items():
        f, gneg = exact.value_grad(w)
        g = -gneg
        R = _Rows(K, w)
        gQ = R.sq(FQ)
        pre[name] = {"w": w, "R": R, "g": g, "gQ": gQ, "gS": g - gQ,
                     "gap": float(s * g.max() - w @ g), "excess": float(f - ref[("A", s)]),
                     "support": int(np.sum(w > 0))}
    rad = {d: r_level(math.log(2 * p / d), Np) for d in DELTAS}
    cells = {(nm, d): {"bound": [], "event": [], "viol": []} for nm in pre for d in DELTAS}
    t0 = time.time()
    for rep in range(REPS_C1X):
        Z = _rademacher(rng(1, kidx(kappa), k, Np, rep), n, Np)
        FPZ = F @ Z - FQ @ (Q.T @ Z)
        for name, q in pre.items():
            gSh = q["R"].sq(FPZ) / Np
            dev = np.abs(gSh - q["gS"])
            for d in DELTAS:
                rr, c = rad[d], cells[(name, d)]
                if rr >= 1.0:
                    c["bound"].append(math.inf)
                else:
                    up = q["gQ"] + gSh / (1 - rr)
                    lo = q["gQ"] + gSh / (1 + rr)
                    c["bound"].append(float(s * up.max() - q["w"] @ lo))
                bad = dev > rr * q["gS"] + ALLOW * p * q["g"]
                c["event"].append(not bool(bad.any()))
                c["viol"].append(float(bad.mean()))
        if rep % 20 == 19:
            print(f"  kappa={kappa:g} c1x {rep + 1}/{REPS_C1X} draws "
                  f"({time.time() - t0:.0f} s)", flush=True)
    out = {"kappa": kappa, "p": p, "n": n, "k": k, "s": s, "Np": Np, "radius": rad, "cells": []}
    for (name, d), c in cells.items():
        q = pre[name]
        out["cells"].append({"k": k, "s": s, "design": name, "Np": Np, "delta": d,
                             "radius": rad[d], "gap": q["gap"], "excess": q["excess"],
                             "support": q["support"], "bound": np.array(c["bound"]),
                             "event": np.array(c["event"]), "viol": np.array(c["viol"])})
    return out


# ---------------------------------------------------------------------------------------
# C3 at scale
# ---------------------------------------------------------------------------------------
def part_c3x(kappa: float) -> dict:
    D = S2.load(kappa)
    F, n = D["F"], D["n"]
    ki = kidx(kappa)
    rows = []
    for name, k in C3_BASES:
        t0 = time.time()
        bid = len(name)
        g = rng(9, ki, 3, k, bid)
        Fop = DenseForward(F)
        if name == "rsvd":
            Q, FQ = df.Q_rsvd_mf(Fop, k, oversample=10, power=1, rng=g)
        else:
            Q, FQ, _ = df.Q_sketch_pivot_mf(Fop, k, ell=k + 10, rng=g)
        rho = float(S2.tails_mf(F, Q, FQ).max())
        for ell in ELLS:
            T = []
            for rep in range(REPS_C3X):
                xi = rng(3, ki, k, ell, bid, rep).standard_normal((n, ell))
                Y = F @ xi - FQ @ (Q.T @ xi)
                T.append(float(np.max(np.mean(Y**2, axis=1))))
            T = np.array(T)
            for d in DELTAS:
                est_ = T / (chi2.ppf(d, ell) / ell)
                rows.append({"basis": name, "k": k, "ell": ell, "delta": d, "rho": rho,
                             "rho_hat": est_, "covered": est_ >= rho * (1 - ALLOW * n)})
        print(f"  kappa={kappa:g} c3x {name} k={k} done ({time.time() - t0:.0f} s)",
              flush=True)
    return {"kappa": kappa, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["c1x", "c3x", "all"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    global CACHE, KAPPA_C1X, S_C1X, K_C1X, NP_C1X, REPS_C1X, N_SAA, K_COMP
    global KAPPAS_C3X, C3_BASES, REPS_C3X
    if a.smoke:
        S2.smoke_setup()
        CACHE = HERE / "cache" / "p74_smoke"
        KAPPA_C1X, S_C1X, K_C1X, NP_C1X, REPS_C1X = S1.CFG["kappas"][0], 8, 5, 100, 40
        N_SAA, K_COMP = 30, 3
        KAPPAS_C3X, C3_BASES, REPS_C3X = S1.CFG["kappas"][:1], [("rsvd", 5), ("sketch", 10)], 40
    if a.part in ("c1x", "all"):
        _cached(f"c1x_k{KAPPA_C1X:g}", part_c1x, KAPPA_C1X)
    if a.part in ("c3x", "all"):
        for kappa in KAPPAS_C3X:
            _cached(f"c3x_k{kappa:g}", part_c3x, kappa)


if __name__ == "__main__":
    main()
