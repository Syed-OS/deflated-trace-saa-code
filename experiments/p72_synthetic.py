"""Step 7.2, E1: bound against measured error for Prop. 1 and Theorems A and B of v1 on the
synthetic suite. The design (families, sizes, seeds, ranks, budgets, iteration counts and the
compute budget) is pre-registered in configs/p72_plan.md; this script implements it as written.

Everything runs in the reduced coordinates of dtoed.reduced (L = U S, p x r): exact for every
quantity here, with probes entering through V^T z.

Per configuration c (the order of build_configs) and instance j < instances(c), with
rng = default_rng(7200 + 1000 c + j) for the instance:
* bases at each rank k: truncated SVD, greedy pivoting, sketch-then-pivot (ell = k + 10), and the
  randomized SVD with one power iteration (the randomized bases draw from
  default_rng([7200 + 1000 c + j, k]));
* Prop. 1: E_phi(Q) bracketed between local ascent from 4 starts (uniform, vertex of the maximal
  tail, tail-proportional, and R^*'s maximizer) and min{R^*, U^*, s rho_k}, each upper bound
  certified by its Frank--Wolfe gap (tailopt, crit "A" or "D");
* Theorem A (p <= 400, SVD and greedy bases, A-criterion, s rho_0 = 10): for N in NS, 200
  Rademacher draws give the frequency of q~(Z) > r_N and the median q~/r_N; on the first
  DRAWS_SUP draws the uniform error sup |Uhat - U| by ascent of both signs from the vertex of the
  maximal tail (ITERS_A iterations), against s rho_k (1+m) q~ and s rho_k (1+m) r_N;
* Theorem B (same draws, N in NS_B): the excess Phi_A(w_hat) - Phi_A(w_*), both by
  minimize_simplex, against 2 s rho_k (1+m) q~ and 2 s rho_k (1+m) r_N.
The grids (main, budget and criterion, large p) are those of the plan's compute budget.

Rows are cached per (configuration, instance) in cache/p72/, so an interrupted run resumes.
Run:  .venv/bin/python experiments/p72_synthetic.py [--smoke] [--workers 4]
"""
from __future__ import annotations

import json
import math
import pickle
import time
from multiprocessing import Pool

import numpy as np

import p3_common as C_  # noqa: F401  (puts code/ on sys.path)
from dtoed import benchmarks as bm  # noqa: E402
from dtoed import deflation as dfl  # noqa: E402
from dtoed import estimators as est  # noqa: E402
from dtoed import linop  # noqa: E402
from dtoed import optimizers as opt  # noqa: E402
from dtoed import reduced as rd  # noqa: E402
from dtoed import repro  # noqa: E402
from dtoed import tailopt as to  # noqa: E402

HERE = C_.HERE
CACHE = HERE / "cache" / "p72"
SEED = 7200
INST_MAIN, INST_LARGE = 5, 2
ITERS = 300                 # bracket ascents and R^*, U^*
ITERS_A, DRAWS_A, DRAWS_SUP = 200, 200, 2
NS, NS_B = [10, 100, 1000], [100, 1000]
AB_BASES = ("svd", "piv")
DELTA = 0.05
SRHO_MAIN = 10.0
SRHO_EXTRA = [1.0, 100.0]


# ---------------------------------------------------------------------------------------
# configurations (the order of the plan's table; c is the index in this list)
# ---------------------------------------------------------------------------------------
def build_configs() -> list[dict]:
    cfg = []
    for kind, alpha in [("poly", 0.5), ("poly", 1.0), ("poly", 2.0), ("exp", 0.2)]:
        for mu in (0.0, 0.5, 0.9, 1.0):
            sizes = [(100, 200), (400, 200)] + ([(1600, 400)] if (kind, alpha) == ("poly", 1.0) else [])
            for p, n in sizes:
                cfg.append({"family": "controlled", "kind": kind, "alpha": alpha, "mu": mu,
                            "p": p, "n": n})
    for clusters in (3, 10):
        for p in (100, 400):
            cfg.append({"family": "coherent", "clusters": clusters, "p": p, "n": 200})
    for p in (100, 400):
        cfg.append({"family": "aligned", "p": p, "n": 200})
    for p in (100, 400):
        cfg.append({"family": "spiky_tail", "p": p, "n": 200})
    for p in (100, 400):
        cfg.append({"family": "outlier", "p": p})
    for c, x in enumerate(cfg):
        x["c"] = c
    return cfg


def large(cfg: dict) -> bool:
    return cfg["p"] > 400


def instances(cfg: dict) -> int:
    if cfg["family"] == "outlier":
        return 1                                      # deterministic
    return INST_LARGE if large(cfg) else INST_MAIN


def ranks(cfg: dict) -> list[int]:
    return [5, 20, 50] if large(cfg) else [5, 20]


def basis_names(cfg: dict) -> tuple[str, ...]:
    return ("svd", "piv") if large(cfg) else ("svd", "piv", "sketch", "rsvd")


def budgets(cfg: dict, k: int) -> list[tuple[float, str]]:
    """(s rho_0, criterion) pairs for the Prop. 1 bracket: the main grid, plus the budget and
    criterion grid for the controlled family with poly alpha = 1, p = 400, mu in {0, 1}, k = 20."""
    if (cfg["family"] == "controlled" and (cfg["kind"], cfg["alpha"]) == ("poly", 1.0)
            and cfg["p"] == 400 and cfg["mu"] in (0.0, 1.0) and k == 20):
        return [(x, c) for x in [SRHO_EXTRA[0], SRHO_MAIN, SRHO_EXTRA[1]] for c in ("A", "D")]
    return [(SRHO_MAIN, "A")]


def make_instance(cfg: dict, j: int, k: int | None = None) -> np.ndarray:
    """Ft (p x n) with rho_0 = max_i ||a_i||^2 = 1. The outlier family depends on k: it is the
    extremal instance of the tail note's prop:svd at rank k (b^2 = 0.9 (p - k) c^2, big rows
    2 sqrt(p) c so that the SVD keeps them), and is returned in its own coordinates."""
    rng = np.random.default_rng(SEED + 1000 * cfg["c"] + j)
    p = cfg["p"]
    f = cfg["family"]
    if f == "controlled":
        return bm.controlled_family(p, cfg["n"], rng, cfg["kind"], cfg["alpha"], cfg["mu"], 1.0)
    if f == "coherent":
        return bm.coherent(p, cfg["n"], rng, clusters=cfg["clusters"], spread=0.05)
    if f == "aligned":
        return bm.aligned(p, cfg["n"], rng, noise=0.05)
    if f == "spiky_tail":
        return bm.spiky_tail(p, cfg["n"], rng, alpha=1.5, spikes=3, spike_norm=0.5)
    if f == "outlier":
        L = to.outlier_instance(p, k, b=math.sqrt(0.9 * (p - k)), c=1.0, big=2 * math.sqrt(p))
        return L / np.sqrt(np.max(np.einsum("ij,ij->i", L, L)))
    raise ValueError(f)


# ---------------------------------------------------------------------------------------
# bases and the Prop. 1 bracket
# ---------------------------------------------------------------------------------------
def bases(L: np.ndarray, k: int, rng: np.random.Generator, names) -> list[tuple[str, np.ndarray]]:
    """The bases in reduced coordinates, built in a fixed order (the randomized ones draw from
    rng in this order)."""
    r = L.shape[1]
    out = [("svd", np.eye(r)[:, :k]), ("piv", to.qrcp_basis(L, k)[0])]
    if "sketch" in names:
        out.append(("sketch", to.sketch_pivot(L, k, k + 10, rng)[0]))
    if "rsvd" in names:
        out.append(("rsvd", dfl.Q_rsvd_mf(linop.DenseForward(L), k, oversample=10, power=1,
                                          rng=rng)[0]))
    return out


def bracket(L, W, s, crit):
    t = dfl.row_tails(L, W)
    rho = float(t.max())
    starts = [np.ones(len(t)), np.eye(len(t))[int(np.argmax(t))] + 1e-6, np.exp(20 * t / rho)]
    lb3, _, vals = to.worst_gap_lb(L, W, s, starts, iters=ITERS, crit=crit)
    rv, rub, wr = to.tail_variance(L, W, s, iters=ITERS, crit=crit)
    lb4, _, _ = to.worst_gap_lb(L, W, s, [wr / s], iters=ITERS, crit=crit)
    uv, uub = to.tail_utility(L, W, s, iters=ITERS, crit=crit)
    return {"rho": rho, "s_rho": s * rho, "E_lb": max(lb3, lb4), "E_lb_starts": vals + [lb4],
            "R": rv, "R_ub": rub, "U": uv, "U_ub": uub, "E_ub": min(rub, uub, s * rho)}


# ---------------------------------------------------------------------------------------
# Theorems A and B (A-criterion)
# ---------------------------------------------------------------------------------------
def m_fac(y: float) -> float:
    y = max(float(y), 0.0)
    return min(math.sqrt(y), y)


def d_star(L: np.ndarray, s: float) -> tuple[float, np.ndarray]:
    """D^* = max over W_s of tr g(M(w)) = r - min Phi_A in reduced coordinates, and the
    A-optimal design."""
    r = L.shape[1]
    res = opt.minimize_simplex(opt.TraceInv(L), L.shape[0], s, tol=1e-10)
    return float(r - res.f), res.w


def _sup_error(L, Vt, s, sign, u0, iters):
    """Ascent of sign * (Uhat - U) = sign * tr((Vt - I) g(M)) over W_s; gradient
    sign * l_i^T (I + M)^{-1} (Vt - I) (I + M)^{-1} l_i."""
    r = L.shape[1]
    E = Vt - np.eye(r)

    def fun(w):
        Mi = np.linalg.inv(np.eye(r) + (L.T * w) @ L)
        Y = L @ Mi
        val = -float(np.einsum("ij,ji->", E, Mi))           # tr(E g(M)) = tr E - tr(E Mi)
        val += float(np.trace(E))
        return sign * val, sign * np.einsum("ij,jk,ik->i", Y, E, Y)

    f, _, _ = to._eg_ascent(fun, u0, s, iters)
    return f


def theorem_AB(red: rd.Reduced, Lk: np.ndarray, W: np.ndarray, s: float, Dstar: float,
               wstar: np.ndarray, rng: np.random.Generator, with_B: bool) -> dict:
    p, r = Lk.shape
    B = Lk - (Lk @ W) @ W.T
    t = np.einsum("ij,ij->i", B, B)
    rho = float(t.max())
    m = m_fac(Dstar)
    phi_star = float(np.trace(np.linalg.inv(np.eye(r) + (Lk.T * wstar) @ Lk)))
    out = {"rho": rho, "m": m, "N": {}}
    V = red.V[:, :r]
    for N in NS:
        rN = est.r_N(N, p, DELTA)
        qs, sups, exc = [], [], []
        for d in range(DRAWS_A):
            Z = est.rademacher(red.n, N, rng)
            Zt = V.T @ Z
            Zt -= W @ (W.T @ Zt)
            q = est.q_tilde_of(B, (Zt @ Zt.T) / N - (np.eye(r) - W @ W.T))
            qs.append(q)
            if d < DRAWS_SUP:
                Vt = W @ W.T + (Zt @ Zt.T) / N
                u0 = np.eye(p)[int(np.argmax(t))] + 1e-6
                sup = max(_sup_error(Lk, Vt, s, sg, u0, ITERS_A) for sg in (1, -1))
                sups.append(sup)
                if with_B and N in NS_B:
                    obj = opt.TraceInv(Lk, V=Vt, const=0.0)
                    wh = opt.minimize_simplex(obj, p, s, tol=1e-10).w
                    ph = float(np.trace(np.linalg.inv(np.eye(r) + (Lk.T * wh) @ Lk)))
                    exc.append(ph - phi_star)
        qs = np.array(qs)
        row = {"rN": rN, "freq_q_gt_rN": float(np.mean(qs > rN)),
               "n_q_gt_rN": int(np.sum(qs > rN)), "med_q_over_rN": float(np.median(qs / rN)),
               "sup": sups, "q_first": qs[:DRAWS_SUP].tolist(),
               "bound_q": [s * rho * (1 + m) * q for q in qs[:DRAWS_SUP]],
               "bound_rN": s * rho * (1 + m) * rN}
        if exc:
            row["excess"] = exc
        out["N"][N] = row
    return out


# ---------------------------------------------------------------------------------------
# one (configuration, instance)
# ---------------------------------------------------------------------------------------
def run_one(args) -> dict:
    cfg, j = args
    f = CACHE / f"c{cfg['c']:03d}_j{j}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    t0 = time.time()
    rows = []
    out = {"cfg": cfg, "j": j, "rows": rows}
    for k in ranks(cfg):
        Ft = make_instance(cfg, j, k)
        red = rd.Reduced.from_Ft(Ft)
        keep = red.sv**2 > 1e-15 * red.sv[0] ** 2
        Lk = red.L[:, keep]
        if k >= Lk.shape[1]:
            continue
        rng = np.random.default_rng([SEED + 1000 * cfg["c"] + j, k])
        bs = bases(Lk, k, rng, basis_names(cfg))
        for name, W in bs:
            for srho, crit in budgets(cfg, k):
                x = bracket(Lk, W, srho, crit)          # rho_0 = 1, so s = s rho_0
                x.update(k=k, Q=name, srho0=srho, crit=crit)
                rows.append(x)
        if large(cfg):
            continue
        # Theorems A and B at s rho_0 = 10, A-criterion, p <= 400
        Dstar, wstar = d_star(Lk, SRHO_MAIN)
        out.setdefault("thmA", {})[k] = {}
        rng_ab = np.random.default_rng([SEED + 1000 * cfg["c"] + j, k, 1])
        for name, W in bs:
            if name in AB_BASES:
                out["thmA"][k][name] = theorem_AB(red, Lk, W, SRHO_MAIN, Dstar, wstar, rng_ab,
                                                 with_B=True)
        out.setdefault("Dstar", {})[k] = Dstar
    out["seconds"] = time.time() - t0
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    print(f"c={cfg['c']} j={j} {cfg['family']} p={cfg['p']}: {len(rows)} brackets, "
          f"{out['seconds']:.0f} s", flush=True)
    return out


def main(smoke: bool = False, workers: int = 4):
    cfgs = build_configs()
    jobs = [(c, j) for c in cfgs for j in range(instances(c))]
    if smoke:
        global ITERS, ITERS_A, DRAWS_A, NS, CACHE
        ITERS, ITERS_A, DRAWS_A, NS, CACHE = 30, 20, 10, [10], CACHE.parent / "p72_smoke"
        jobs = [(cfgs[0], 0), (cfgs[-1], 0)]
    jobs.sort(key=lambda a: -a[0]["p"])                      # largest first
    with Pool(workers) as pool:
        res = pool.map(run_one, jobs, chunksize=1)
    if not smoke:
        repro.save_run(HERE / "results" / "p72_synthetic", {}, seed=SEED,
                       summary={"rows": res, "plan": "configs/p72_plan.md"})
    return res


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Registered test E1 (configs/p72_plan.md): the "
                                 "per-job runs; p72_e1_report.py writes the report.")
    ap.add_argument("--smoke", action="store_true", help="a small run")
    ap.add_argument("--workers", type=int, default=4, help="processes (default 4)")
    a = ap.parse_args()
    main(smoke=a.smoke, workers=a.workers)
