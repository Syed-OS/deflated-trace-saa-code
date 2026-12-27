"""Step 7.4: certificate coverage study, Phase 3 testbed part (C1--C4 of configs/p74_plan.md;
the Step 7.3 testbed part is p74_scale.py).

Reduced coordinates of the Phase 3 testbed (n = 1e4, p = 900, `p3_common.reduced`): L = U Sigma
(p x r), the SVD basis at rank k is Qt = [e_1 .. e_k], so P_perp zeroes the first k
coordinates. Every validation stream is keyed by k (configs/p74_plan.md, Seeds).

C1 (thm:cert). For every design w (fixed before the draws), with u_i = M(w)^{-1} l_i:
  g_i = ||u_i||^2 = g_i^Q + g_i^S, g_i^Q = ||u_i[:k]||^2, g_i^S = ||u_i[k:]||^2 (exact);
  per draw Zt (N' projected Rademacher probes), hat g_i^S = (1/N') sum_l (zt_l^T u_i)^2,
  r = r(log(2p/delta), N'), upper_i = g^Q + hat g^S/(1-r), lower_i = g^Q + hat g^S/(1+r),
  bound = s max upper - w.lower (certify.a_posteriori_A, written out to share M^{-1} across draws).
  Recorded per draw: bound; the claim bound >= excess and bound >= FW gap; the proof event
  |hat g^S_i - g^S_i| <= r g^S_i for all i; the fraction of coordinates violating it.
C3 (prop:probe(a)). rho_hat = max_i T_i / q_delta, T_i = (1/l) sum (l_i^T P_perp g)^2 with
  g ~ N(0, I_r) (exactly the law of V^T xi for Gaussian xi in R^n), q_delta = chi2_l^{-1}(delta)/l;
  claim rho_hat >= rho_k(Q) = max_i ||P_perp l_i||^2.
C4 (Theorem A). q~(Z) <= r_N(p, delta), q~ = estimators.q_tilde_of(B_k, Zt Zt^T/N - P_perp).
C2 (cor:spend). Stochastic Frank--Wolfe (A, step 2/(t+2), N_FW2 fresh probes per iteration,
  SVD deflation at k = K_C2, from the vertex of the largest row norm) at kappa = 1e-2, s = 40,
  validated at iterations 1, 2, 4, ..., 128 (j = 1..8) with N' = NP_C2 new probes each, at
  delta_j = 6 delta / (pi^2 j^2). A run is covered if every certificate in it holds (claim:
  bound >= FW gap; proof event: the coordinate-wise radii at every j).

Cached per (part, kappa) under cache/p74/; --smoke runs a small grid into cache/p74_smoke/.
Run:  .venv/bin/python experiments/p74_coverage.py [--part c1|c2|c3|c4|all] [--kappa K] [--smoke]
"""
from __future__ import annotations

import argparse
import math
import os
import pickle
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import scipy.linalg as sla  # noqa: E402
from scipy.stats import chi2  # noqa: E402

import p3_common as C  # noqa: E402
from dtoed.repro import write_atomic  # noqa: E402
import p55_certificate as P55  # noqa: E402
from dtoed import deflation as dfl  # noqa: E402
from dtoed import estimators as est  # noqa: E402
from dtoed import linop  # noqa: E402
from dtoed import optimizers as opt  # noqa: E402
from dtoed import tailopt as to  # noqa: E402
from dtoed.certify import r_level  # noqa: E402

SEED = 7400
KAPPAS = [0.1, 0.01, 0.001]
BUDGETS = [10, 40, 160]
K_C1 = [0, 30]
NP_C1 = {30: 1000, 100: 1000, 1000: 500}           # N' -> repetitions
DELTAS = [0.05, 0.5]
K_SAA, N_SAA, K_COMP, T_FW, N_FW = 30, 300, 20, 5, 10
ELLS = [20, 50]
C3_BASES = [("rsvd", 10), ("rsvd", 50), ("sketch", 50)]
REPS_C3 = 1000
NS_C4 = [10, 100, 1000]
REPS_C4 = 1000
KAPPA_C2, S_C2, K_C2, N_FW2, NP_C2, RUNS_C2 = 0.01, 40, 30, 10, 300, 500   # N' = 300: plan A1
VALIDATE_AT = [1, 2, 4, 8, 16, 32, 64, 128]
C2_CHECKPOINT = 5                                   # runs between checkpoints of C2
CACHE = C.HERE / "cache" / "p74"
ALLOW = 16 * np.finfo(float).eps                    # rounding allowance per unit of dimension
# (D-026 used 16 eps n for bound vs gap; the report applies that one and gives the strict count)


def kidx(kappa: float) -> int:
    return KAPPAS.index(kappa) if kappa in KAPPAS else 9


def _cached(name: str, fn, *args):
    f = CACHE / f"{name}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    out = fn(*args)
    CACHE.mkdir(parents=True, exist_ok=True)
    write_atomic(f, pickle.dumps(out))
    (CACHE / f"{name}.partial.pkl").unlink(missing_ok=True)   # C2's checkpoint, now superseded
    return out


# ---------------------------------------------------------------------------------------
# designs (fixed before any validation draw; their probes come from stream 9)
# ---------------------------------------------------------------------------------------
def _grad_parts(L, w, k):
    M = (L.T * w) @ L
    M[np.diag_indices_from(M)] += 1.0
    Ut = sla.cho_solve(sla.cho_factor(M, lower=True), L.T)        # r x p, column i = u_i
    gQ = np.sum(Ut[:k] ** 2, axis=0)
    gS = np.sum(Ut[k:] ** 2, axis=0)
    return Ut, gQ, gS


def designs(kappa: float, s: float, red, k: int) -> dict:
    L, p, r, n = red.L, red.p, red.r, red.n
    _, wstar, _ = P55.inputs(kappa, s)
    out = {"wstar": np.asarray(wstar, float), "uniform": np.full(p, s / p)}
    rng = np.random.default_rng([SEED, 9, kidx(kappa), int(s), 1])
    Qt = np.eye(r)[:, :K_SAA]
    Zt = P55.probes(red, Qt, N_SAA, rng)
    out["saa"] = P55.solve_saa(red, Qt, Zt, s).w
    comp = opt.TraceInv(L[:, :K_COMP], const=float(n - K_COMP))
    out["comp"] = opt.minimize_simplex(comp, p, float(s), tol=1e-10, maxit=200).w
    rng = np.random.default_rng([SEED, 9, kidx(kappa), int(s), 2])
    w = np.zeros(p)
    w[int(np.argmax(np.sum(L * L, axis=1)))] = s
    for t in range(T_FW):
        Zf = P55.probes(red, Qt, N_FW, rng)
        Vfac = np.hstack([Qt, Zf / math.sqrt(N_FW)])
        _, g = opt.TraceInv(L, Vfac=Vfac, const=0.0).value_grad(w)
        gam = 2.0 / (t + 2.0)
        w *= 1 - gam
        w[int(np.argmin(g))] += gam * s
    out["fw5"] = w
    tails = np.sum(L[:, k:] ** 2, axis=1)
    v = np.zeros(p)
    v[int(np.argmax(tails))] = s
    out["vertex_tail"] = v
    _, gQ, gS = _grad_parts(L, out["uniform"], k)
    ratio = gS / np.maximum(gQ, 1e-300) if k else gS
    v = np.zeros(p)
    v[int(np.argmax(ratio))] = s
    out["vertex_ratio"] = v
    return out


# ---------------------------------------------------------------------------------------
# C1
# ---------------------------------------------------------------------------------------
def part_c1(kappa: float) -> dict:
    red = C.reduced(kappa)
    L, p, r, n = red.L, red.p, red.r, red.n
    exact = opt.TraceInv(L, const=float(n - r))
    t0 = time.time()
    pre = {}                                      # (k, s, design) -> fixed quantities
    for k in K_C1:
        for s in BUDGETS:
            D = designs(kappa, s, red, k)
            phistar = exact.value(D["wstar"])
            for name, w in D.items():
                Ut, gQ, gS = _grad_parts(L, w, k)
                g = gQ + gS
                pre[(k, s, name)] = {"w": w, "Ut": Ut, "gQ": gQ, "gS": gS,
                                     "gap": float(s * g.max() - w @ g),
                                     "excess": float(exact.value(w) - phistar),
                                     "support": int(np.sum(w > 0))}
    print(f"  kappa={kappa:g} C1 designs ready ({time.time() - t0:.0f} s)", flush=True)
    cells = {key: {d: {"bound": [], "event": [], "viol": []} for d in DELTAS}
             for key in [(k, s, nm, Np) for (k, s, nm) in pre for Np in NP_C1]}
    rad = {(Np, d): r_level(math.log(2 * p / d), Np) for Np in NP_C1 for d in DELTAS}
    for Np, reps in NP_C1.items():
        t1 = time.time()
        for rep in range(reps):
            for kk in K_C1:                                     # one draw per (k, N', rep)
                rng = np.random.default_rng([SEED, 1, kidx(kappa), kk, Np, rep])
                Z0 = P55.probes(red, np.zeros((r, 0)), Np, rng)       # rows < k are dropped below
                for (k, s, name), q in pre.items():
                    if k != kk:
                        continue
                    A = Z0[k:].T @ q["Ut"][k:]                        # N' x p, P_perp part only
                    gSh = np.einsum("ij,ij->j", A, A) / Np
                    dev = np.abs(gSh - q["gS"])
                    for d in DELTAS:
                        rr = rad[(Np, d)]
                        c = cells[(k, s, name, Np)][d]
                        if rr >= 1.0:
                            c["bound"].append(math.inf)
                        else:
                            up = q["gQ"] + gSh / (1 - rr)
                            lo = q["gQ"] + gSh / (1 + rr)
                            c["bound"].append(float(s * up.max() - q["w"] @ lo))
                        tol = (rr + ALLOW * r) * q["gS"]              # relative rounding allowance
                        bad = dev > tol
                        c["event"].append(not bool(bad.any()))
                        c["viol"].append(float(bad.mean()))
        print(f"  kappa={kappa:g} C1 N'={Np}: {reps} draws ({time.time() - t1:.0f} s)",
              flush=True)
    out = {"kappa": kappa, "p": p, "r": r, "n": n, "radius": rad, "cells": []}
    for (k, s, name, Np), per in cells.items():
        q = pre[(k, s, name)]
        for d, c in per.items():
            out["cells"].append({"k": k, "s": s, "design": name, "Np": Np, "delta": d,
                                 "radius": rad[(Np, d)], "gap": q["gap"], "excess": q["excess"],
                                 "support": q["support"], "bound": np.array(c["bound"]),
                                 "event": np.array(c["event"]), "viol": np.array(c["viol"])})
    return out


# ---------------------------------------------------------------------------------------
# C3
# ---------------------------------------------------------------------------------------
def part_c3(kappa: float) -> dict:
    red = C.reduced(kappa)
    L, p, r = red.L, red.p, red.r
    rows = []
    for name, k in C3_BASES:
        rng = np.random.default_rng([SEED, 9, kidx(kappa), 3, k, len(name)])
        if name == "rsvd":
            Qt = dfl.Q_rsvd_mf(linop.DenseForward(L), k, oversample=10, power=1, rng=rng)[0]
        else:
            Qt = to.sketch_pivot(L, k, k + 10, rng)[0]
        B = L - (L @ Qt) @ Qt.T
        rho = float(np.max(np.sum(B * B, axis=1)))
        for ell in ELLS:
            for d in DELTAS:
                qd = chi2.ppf(d, ell) / ell
                est_ = []
                for rep in range(REPS_C3):
                    g = np.random.default_rng([SEED, 3, kidx(kappa), k, ell, len(name), rep]
                                              ).standard_normal((r, ell))
                    est_.append(float(np.max(np.mean((B @ g) ** 2, axis=1)) / qd))
                est_ = np.array(est_)
                rows.append({"basis": name, "k": k, "ell": ell, "delta": d, "rho": rho,
                             "rho_hat": est_, "covered": est_ >= rho * (1 - ALLOW * r)})
        print(f"  kappa={kappa:g} C3 {name} k={k} done", flush=True)
    return {"kappa": kappa, "rows": rows}


# ---------------------------------------------------------------------------------------
# C4
# ---------------------------------------------------------------------------------------
def part_c4(kappa: float) -> dict:
    red = C.reduced(kappa)
    L, p, r = red.L, red.p, red.r
    rows = {(k, N): [] for k in K_C1 for N in NS_C4}
    for N in NS_C4:
        t1 = time.time()
        for rep in range(REPS_C4):
            for k in K_C1:
                rng = np.random.default_rng([SEED, 4, kidx(kappa), k, N, rep])
                Zk = P55.probes(red, np.zeros((r, 0)), N, rng)
                Zk[:k] = 0.0
                E = Zk @ Zk.T / N
                E[np.arange(k, r), np.arange(k, r)] -= 1.0
                Bk = L.copy()
                Bk[:, :k] = 0.0
                rows[(k, N)].append(est.q_tilde_of(Bk, E))
        print(f"  kappa={kappa:g} C4 N={N}: {REPS_C4} draws ({time.time() - t1:.0f} s)",
              flush=True)
    out = []
    for (k, N), q in rows.items():
        q = np.array(q)
        for d in DELTAS:
            rN = est.r_N(N, p, d)
            out.append({"k": k, "N": N, "delta": d, "rN": rN, "q": q, "covered": q <= rN})
    return {"kappa": kappa, "p": p, "rows": out}


def part_c2(kappa: float) -> dict | None:
    if kappa != KAPPA_C2:
        return None
    red = C.reduced(kappa)
    L, p, r = red.L, red.p, red.r
    k, s = K_C2, float(S_C2)
    Qt = np.eye(r)[:, :k]
    i0 = int(np.argmax(np.sum(L * L, axis=1)))
    # Each run has its own seeds, so runs are independent: completed runs are checkpointed every
    # C2_CHECKPOINT runs and skipped on restart (the result is identical to an uninterrupted run).
    part = CACHE / f"c2_k{kappa:g}.partial.pkl"
    runs = pickle.loads(part.read_bytes()) if part.exists() else []
    if runs:
        print(f"  kappa={kappa:g} C2 resuming after {len(runs)}/{RUNS_C2} runs", flush=True)
    t1 = time.time()
    for run in range(len(runs), RUNS_C2):
        rng = np.random.default_rng([SEED, 9, kidx(kappa), S_C2, 3, run])
        w = np.zeros(p)
        w[i0] = s
        rec = {d: {"claim": [], "event": [], "bound": [], "gap": []} for d in DELTAS}
        for t in range(1, max(VALIDATE_AT) + 1):
            Zf = P55.probes(red, Qt, N_FW2, rng)
            Vfac = np.hstack([Qt, Zf / math.sqrt(N_FW2)])
            _, g = opt.TraceInv(L, Vfac=Vfac, const=0.0).value_grad(w)
            gam = 2.0 / (t + 1.0)                          # step 2/(t'+2) with t' = t - 1
            w *= 1 - gam
            w[int(np.argmin(g))] += gam * s
            if t in VALIDATE_AT:
                j = VALIDATE_AT.index(t) + 1
                Ut, gQ, gS = _grad_parts(L, w, k)
                gfull = gQ + gS
                gap = float(s * gfull.max() - w @ gfull)
                vr = np.random.default_rng([SEED, 2, kidx(kappa), k, NP_C2, run, j])
                Z0 = P55.probes(red, np.zeros((r, 0)), NP_C2, vr)
                A = Z0[k:].T @ Ut[k:]
                gSh = np.einsum("ij,ij->j", A, A) / NP_C2
                dev = np.abs(gSh - gS)
                for d in DELTAS:
                    dj = 6.0 * d / (math.pi**2 * j * j)
                    rr = r_level(math.log(2 * p / dj), NP_C2)
                    if rr >= 1.0:
                        b = math.inf
                    else:
                        b = float(s * (gQ + gSh / (1 - rr)).max() - w @ (gQ + gSh / (1 + rr)))
                    rec[d]["bound"].append(b)
                    rec[d]["gap"].append(gap)
                    rec[d]["claim"].append(b >= gap * (1 - ALLOW * red.n))
                    rec[d]["event"].append(not bool(np.any(dev > (rr + ALLOW * r) * gS)))
        runs.append(rec)
        if (run + 1) % C2_CHECKPOINT == 0 and run + 1 < RUNS_C2:
            CACHE.mkdir(parents=True, exist_ok=True)
            tmp = part.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(runs))
            os.replace(tmp, part)                          # atomic: never a half-written file
        if (run + 1) % 50 == 0:
            print(f"  kappa={kappa:g} C2 {run + 1}/{RUNS_C2} runs ({time.time() - t1:.0f} s)",
                  flush=True)
    out = {"kappa": kappa, "s": s, "k": k, "validate_at": VALIDATE_AT, "Np": NP_C2,
           "cells": []}
    for d in DELTAS:
        out["cells"].append({
            "delta": d,
            "radius_j": [r_level(math.log(2 * p / (6 * d / (math.pi**2 * j * j))), NP_C2)
                         for j in range(1, len(VALIDATE_AT) + 1)],
            "claim_all": np.array([all(x[d]["claim"]) for x in runs]),
            "event_all": np.array([all(x[d]["event"]) for x in runs]),
            "bound": np.array([x[d]["bound"] for x in runs]),
            "gap": np.array([x[d]["gap"] for x in runs])})
    return out


PARTS = {"c1": part_c1, "c2": part_c2, "c3": part_c3, "c4": part_c4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=list(PARTS) + ["all"])
    ap.add_argument("--kappa", type=float, default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    global CACHE, BUDGETS, NP_C1, REPS_C3, REPS_C4, NS_C4, C3_BASES, RUNS_C2, VALIDATE_AT
    global KAPPA_C2
    kappas = KAPPAS if a.kappa is None else [a.kappa]
    if a.smoke:
        CACHE = C.HERE / "cache" / "p74_smoke"
        BUDGETS, NP_C1, REPS_C3, REPS_C4, NS_C4 = [40], {30: 10, 100: 10}, 50, 10, [10, 100]
        C3_BASES = [("rsvd", 10), ("sketch", 50)]
        RUNS_C2, VALIDATE_AT = 4, [1, 2, 4, 8]
        kappas = kappas[:1]
        KAPPA_C2 = kappas[0]
    for kappa in kappas:
        for name, fn in PARTS.items():
            if a.part in (name, "all"):
                _cached(f"{name}_k{kappa:g}", fn, kappa)


if __name__ == "__main__":
    main()
