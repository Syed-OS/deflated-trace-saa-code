"""Step 7.3, stage 3: actual excess at matched cost, and the Eswar--Rao--Saibaba comparison.

Pre-registered in configs/p73_plan.md (sections "Actual excess at matched cost" and
"Eswar--Rao--Saibaba column subset selection"). Needs stages 1 and 2 (p73_assemble.py,
p73_study.py --part designs). Every excess is exact, from ``dtoed.dataspace`` against the
reference designs of stage 2; every cost is the counted solves of the matrix-free layer.

Parts (cached per kappa under cache/p73/, resumable):

* ``comp``: compression for every s, A and D, bases svd (Ft V_k = U_k Sigma_k, exact) and rsvd
  (``Q_rsvd_mf`` on the assembled operator, same seeds as stage 2), k in KS; the compressed
  problem is solved to relative FW gap 1e-10 (``optimizers.TraceInv``/``LogDet`` on Ft Q).
* ``saa``: shared-probe SAA minimizers, A at every kappa and D at kappa = 1e-2, s = 40;
  k in {0, 10, 30, 100} (rsvd), N in {10, 100, 1000}, seeds {0, 1, 2}. A: sequential QP from a
  projected-gradient start (relative gap 1e-8, at most 500 steps in all); D: projected gradient
  (no Hessian), 500 steps, relative gap 1e-8.
* ``fresh``: stochastic Frank--Wolfe with N fresh Rademacher probes per iteration, step
  2/(t+2), from the vertex s e_i of the largest row norm; A, every kappa, s = 40, k in {0, 30},
  N in {10, 100}, seeds {0, 1, 2}; the excess is recorded at T = 10, 50, 200 (one run of 200
  iterations per seed: the shorter runs are its prefixes). The probes Z_t are shared by k = 0
  and k = 30 (only Ft Z_t is costly).
* ``cert``: the a posteriori certificate (thm:cert; ``dataspace.a_posteriori_A_DS``) at every
  returned fresh-probe design, with N' = N_CERT fresh Rademacher probes, independent of the run
  (one draw per (N, seed), shared by k and T; each certificate is valid on its own), the same
  rsvd basis as the run and delta = DELTA_CERT. Recorded: the bound, the plug-in gap, the exact
  FW gap and the excess, and the solve counts for the cost T N (gamma + 1) + (k + N')(gamma + 1).
* ``ers``: binary D-optimal designs with exactly s rows, s in budgets: RandGKS (rsvd of rank s,
  oversampling 20, one power iteration, pivoted QR on U_s^T), RAF-OED (Y = Ft Omega, s + 20
  Gaussian columns, pivoted QR on Y^T), greedy log-det (data space) and the compressed
  continuous D-optimum at k = 50 rounded to its s largest weights. Phi_D relative to the
  continuous optimum Phi_D(w*) (an upper bound for every binary design).

Run:  .venv/bin/python experiments/p73_actual.py [--part comp|saa|fresh|cert|ers|all]
                                                 [--kappa K] [--smoke]
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import math  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.linalg as sla  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
from dtoed.repro import write_atomic  # noqa: E402

import p73_assemble as S1  # noqa: E402
import p73_study as S2  # noqa: E402
from dtoed import dataspace as ds  # noqa: E402
from dtoed import deflation as df  # noqa: E402
from dtoed import optimizers as opt  # noqa: E402
from dtoed.linop import DenseForward  # noqa: E402

S_SAA = 40
K_SAA = [0, 10, 30, 100]
N_SAA = [10, 100, 1000]
SEEDS = [0, 1, 2]
K_FRESH = [0, 30]
N_FRESH = [10, 100]
T_FRESH = [10, 50, 200]
K_ROUND = 50
N_CERT = 100
DELTA_CERT = 0.05
TOL_COMP = 1e-10
TOL_SAA = 1e-8
IT_SAA = 500


def cache_file(kappa: float, part: str) -> Path:
    return S1.CACHE / f"actual_{part}_k{kappa:g}.pkl"


def _cached(kappa, part, fn):
    f = cache_file(kappa, part)
    if f.exists():
        return pickle.loads(f.read_bytes())
    out = fn(kappa)
    write_atomic(f, pickle.dumps(out))
    _Ckpt.path(kappa, part).unlink(missing_ok=True)   # the job checkpoint is now superseded
    return out


class _Ckpt:
    """Job checkpoint of a part: the rows of its finished jobs.

    Every job draws from its own seeds (the rsvd basis by k, the SAA probes by (k, N, seed), the
    fresh probes by (N, seed), ...), so skipping finished jobs on a restart gives the same rows,
    in the same order, as an uninterrupted run. Written atomically after each job; ``comp`` also
    saves after each compressed solve and ``saa`` after each seed, so an interruption loses at
    most one solve or one seed.
    """

    @staticmethod
    def path(kappa, part):
        return S1.CACHE / f"actual_{part}_k{kappa:g}.partial.pkl"

    def __init__(self, kappa, part):
        self.f = self.path(kappa, part)
        st = pickle.loads(self.f.read_bytes()) if self.f.exists() else {"done": [], "rows": []}
        self.done_jobs, self.rows = st["done"], st["rows"]
        if self.done_jobs:
            print(f"  kappa={kappa:g} {part}: resuming after {len(self.done_jobs)} jobs",
                  flush=True)

    def done(self, job):
        return job in self.done_jobs

    def mark(self, job):
        self.done_jobs.append(job)
        self.save()

    def save(self):
        tmp = self.f.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps({"done": self.done_jobs, "rows": self.rows}))
        os.replace(tmp, self.f)


def rsvd(D, kappa, k, oversample=10, keys=(1,)):
    """The rsvd basis of stage 2 (same seed for the same k): (Q, FQ, solves)."""
    Fop = DenseForward(D["F"])
    Q, FQ = df.Q_rsvd_mf(Fop, k, oversample=oversample, power=1,
                         rng=S2.rng_for(kappa, *keys, k))
    return Q, FQ, Fop.counter.total


def reference(kappa):
    Dz = S2.part_designs(kappa)
    return {(x["crit"], x["s"]): x["f"] for x in Dz["rows"]}, Dz["w"]


def _solve_compressed(FQ, n, k, crit, p, s):
    obj = opt.TraceInv(FQ, const=float(n - k)) if crit == "A" else opt.LogDet(FQ)
    return opt.minimize_simplex(obj, p, float(s), tol=TOL_COMP, maxit=200)


# ---------------------------------------------------------------------------------------
def part_comp(kappa):
    D = S2.load(kappa)
    K, n, p, U, sig2 = D["K"], D["n"], D["p"], D["U"], D["sig2"]
    ref, _ = reference(kappa)
    exact = {"A": ds.PhiA_DS(K, n), "D": ds.NegPhiD_DS(K)}
    B = S2.part_bases(kappa)
    ks = [x["k"] for x in B["rows"] if not x["skipped"]]
    ck = _Ckpt(kappa, "comp")
    rows = ck.rows
    for k in ks:
        if ck.done(k):
            continue
        bases = {"svd": (U[:, :k] * np.sqrt(sig2[:k]), 2 * k)}
        _, FQ, solves = rsvd(D, kappa, k)
        bases["rsvd"] = (FQ, solves)
        have = {(r["basis"], r["crit"], r["s"]) for r in rows if r["k"] == k}  # saved solves
        for name, (FQ, cost) in bases.items():
            for crit in ("A", "D"):
                for s in S1.CFG["budgets"]:
                    if (name, crit, s) in have:
                        continue
                    t0 = time.time()
                    res = _solve_compressed(FQ, n, k, crit, p, s)
                    ex = exact[crit].value(res.w) - ref[(crit, s)]
                    rows.append({"basis": name, "k": k, "crit": crit, "s": s, "cost": cost,
                                 "excess": float(ex), "rel_gap": float(res.gap / max(1, abs(res.f))),
                                 "converged": bool(res.converged),
                                 "seconds": round(time.time() - t0, 2)})
                    ck.save()
        print(f"  kappa={kappa:g} comp k={k} done", flush=True)
        ck.mark(k)
    return {"kappa": kappa, "rows": rows}


# ---------------------------------------------------------------------------------------
def _probe_G(D, FQ, Q, Z, N):
    FZ = D["F"] @ Z
    return ds.G_from(FQ if Q.shape[1] else None, FZ, (Q.T @ Z) if Q.shape[1] else None, N)


def part_saa(kappa):
    D = S2.load(kappa)
    K, n, p = D["K"], D["n"], D["p"]
    ref, _ = reference(kappa)
    exactA, exactD = ds.PhiA_DS(K, n), ds.NegPhiD_DS(K)
    crits = ["A"] + (["D"] if math.isclose(kappa, 0.01) or len(S1.CFG["kappas"]) == 1 else [])
    ck = _Ckpt(kappa, "saa")
    rows = ck.rows
    for k in K_SAA:
        if all(ck.done((k, N)) for N in N_SAA):
            continue
        if k:
            Q, FQ, qsolves = rsvd(D, kappa, k)
        else:
            Q, FQ, qsolves = np.zeros((n, 0)), np.zeros((p, 0)), 0
        for N in N_SAA:
            if ck.done((k, N)):
                continue
            for seed in SEEDS:
                if ck.done((k, N, seed)):
                    continue
                rng = S2.rng_for(kappa, 3, S_SAA, k, N, seed)
                Z = rng.choice([-1.0, 1.0], size=(n, N))
                G = _probe_G(D, FQ, Q, Z, N)
                for crit in crits:
                    t0 = time.time()
                    if crit == "A":
                        obj = ds.SAA_A_DS(K, G, n)
                        pg = opt.projected_gradient(obj, p, float(S_SAA), iters=100, tol=TOL_SAA)
                        res = opt.minimize_simplex(obj, p, float(S_SAA), w0=pg.w, tol=TOL_SAA,
                                                   maxit=IT_SAA - 100)
                        ex = exactA.value(res.w) - ref[("A", S_SAA)]
                    else:
                        obj = ds.NegSAA_D_DS(K, G)
                        res = opt.projected_gradient(obj, p, float(S_SAA), iters=IT_SAA, tol=TOL_SAA)
                        ex = exactD.value(res.w) - ref[("D", S_SAA)]
                    rows.append({"crit": crit, "k": k, "N": N, "seed": seed, "basis_solves": qsolves,
                                 "excess": float(ex), "rel_gap": float(res.gap / max(1, abs(res.f))),
                                 "converged": bool(res.converged), "support": int(np.sum(res.w > 0)),
                                 "seconds": round(time.time() - t0, 1)})
                ck.mark((k, N, seed))
            print(f"  kappa={kappa:g} saa k={k} N={N} done", flush=True)
            ck.mark((k, N))
    return {"kappa": kappa, "s": S_SAA, "rows": rows}


# ---------------------------------------------------------------------------------------
def part_fresh(kappa):
    D = S2.load(kappa)
    K, n, p = D["K"], D["n"], D["p"]
    ref, _ = reference(kappa)
    exactA = ds.PhiA_DS(K, n)
    bases = {}
    for k in K_FRESH:
        if k:
            Q, FQ, qs = rsvd(D, kappa, k)
        else:
            Q, FQ, qs = np.zeros((n, 0)), np.zeros((p, 0)), 0
        bases[k] = (Q, FQ, qs)
    i0 = int(np.argmax(np.diag(K)))
    ck = _Ckpt(kappa, "fresh")
    rows = ck.rows
    for N in N_FRESH:
        for seed in SEEDS:
            if ck.done((N, seed)):
                continue
            rng = S2.rng_for(kappa, 4, S_SAA, N, seed)
            w = {k: np.zeros(p) for k in K_FRESH}
            for k in K_FRESH:
                w[k][i0] = float(S_SAA)
            t0 = time.time()
            for t in range(max(T_FRESH)):
                Z = rng.choice([-1.0, 1.0], size=(n, N))
                FZ = D["F"] @ Z
                for k in K_FRESH:
                    Q, FQ, qs = bases[k]
                    G = ds.G_from(FQ if k else None, FZ, (Q.T @ Z) if k else None, N)
                    _, g = ds.SAA_A_DS(K, G, n).value_grad(w[k])
                    gam = 2.0 / (t + 2.0)
                    w[k] *= 1.0 - gam
                    w[k][int(np.argmin(g))] += gam * S_SAA
                    if t + 1 in T_FRESH:
                        rows.append({"k": k, "N": N, "seed": seed, "T": t + 1, "basis_solves": qs,
                                     "excess": float(exactA.value(w[k]) - ref[("A", S_SAA)]),
                                     "support": int(np.sum(w[k] > 0)), "w": w[k].copy()})
            print(f"  kappa={kappa:g} fresh N={N} seed={seed} done ({time.time() - t0:.0f} s)",
                  flush=True)
            ck.mark((N, seed))
    return {"kappa": kappa, "s": S_SAA, "rows": rows}


# ---------------------------------------------------------------------------------------
def _pivots(Mt: np.ndarray, s: int) -> np.ndarray:
    """First s column pivots of Businger--Golub QR on Mt (columns = candidate rows)."""
    _, _, piv = sla.qr(Mt, mode="economic", pivoting=True)
    return piv[:s]


def greedy_D(K: np.ndarray, s: int) -> np.ndarray:
    """Classical greedy for log det(I + sum_{i in S} a_i a_i^T), binary: pick the largest
    residual d_i = a_i^T M_S^{-1} a_i (pivoted Cholesky of K with +1 in the pivot)."""
    p = K.shape[0]
    d = np.diag(K).copy()
    Lc = np.zeros((p, s))
    chosen = []
    for j in range(s):
        dd = d.copy()
        dd[chosen] = -np.inf
        i = int(np.argmax(dd))
        chosen.append(i)
        col = (K[:, i] - Lc[:, :j] @ Lc[i, :j]) / math.sqrt(1.0 + d[i])
        Lc[:, j] = col
        d = d - col**2
    return np.array(chosen)


FW_BOX_IT = 500


def fw_box(obj, p: int, s: int, iters: int = FW_BOX_IT, tol: float = TOL_COMP):
    """Frank--Wolfe for the convex ``obj`` on the box relaxation W_s cap [0, 1]^p, the convex
    hull of the binary designs (D-038). The linear minimizer is the indicator of the s
    smallest gradient entries. Starts at s/p (feasible for s <= p); backtracking from the full
    step. Returns (w, f, gap) at the last iterate; gap bounds f(w) - min f from above."""
    w = np.full(p, s / p)
    f, g = obj.value_grad(w)
    for _ in range(iters):
        v = np.zeros(p)
        v[np.argsort(g, kind="stable")[:s]] = 1.0
        d = v - w
        gap = float(-(g @ d))
        if gap <= tol * max(1.0, abs(f)):
            break
        t = 1.0
        while t > 1e-14:
            if obj.value(w + t * d) <= f - 1e-4 * t * gap:
                break
            t *= 0.5
        w = w + t * d
        f, g = obj.value_grad(w)
    v = np.zeros(p)
    v[np.argsort(g, kind="stable")[:s]] = 1.0
    return w, f, float(g @ (w - v))


def binary_D_bounds(K: np.ndarray, sig2: np.ndarray, s: int) -> dict:
    """Upper bounds on Phi_D over binary designs with s rows, free given K and its spectrum
    (D-038). Hadamard: log det(I + K_SS) <= sum_{i in S} log(1 + K_ii). Spectral: H_S <= H(1)
    in the Loewner order and rank H_S <= s, so log det(I + H_S) <= sum_{j <= s} log(1 + sig2_j).
    The continuous optimum over W_s, which allows replication, is the third bound."""
    dK = np.sort(np.maximum(np.diag(K), 0.0))[::-1]
    sp = np.sort(np.maximum(sig2, 0.0))[::-1]
    return {"ub_hadamard": float(np.sum(np.log1p(dK[:s]))),
            "ub_spectral": float(np.sum(np.log1p(sp[:s])))}


def part_ers(kappa):
    D = S2.load(kappa)
    K, n, p, F = D["K"], D["n"], D["p"], D["F"]
    ref, _ = reference(kappa)
    exactD = ds.NegPhiD_DS(K)
    _, FQr, solves_round = rsvd(D, kappa, K_ROUND)
    ck = _Ckpt(kappa, "ers")
    rows = ck.rows
    for s in S1.CFG["budgets"]:
        if ck.done(s):
            continue
        phistar = -ref[("D", s)]
        sel = {}
        # RandGKS
        Q, FQ, sol = rsvd(D, kappa, s, oversample=20, keys=(5,))
        Us = np.linalg.svd(FQ, full_matrices=False)[0]
        sel["gks"] = (_pivots(Us.T, s), sol)
        # RAF-OED
        rng = S2.rng_for(kappa, 6, s)
        Fop = DenseForward(F)
        Y = Fop.matvec(rng.standard_normal((n, s + 20)))
        sel["raf"] = (_pivots(Y.T, s), Fop.counter.total)
        # greedy (data space)
        sel["greedy"] = (greedy_D(K, s), p)
        # ours: compressed continuous D-optimum at k = K_ROUND, top-s weights
        res = _solve_compressed(FQr, n, K_ROUND, "D", p, s)
        sel["ours_round"] = (np.argsort(-res.w)[:s], solves_round)
        # added before the run (D-038): the same, but from the box relaxation (no replication,
        # so the top s weights are never padded with zero-weight rows)
        wb, _, gap_box = fw_box(opt.LogDet(FQr), p, s)
        sel["ours_round_box"] = (np.argsort(-wb, kind="stable")[:s], solves_round)
        ub = binary_D_bounds(K, D["sig2"], s)
        ub_bin = min(phistar, ub["ub_hadamard"], ub["ub_spectral"])
        for name, (S, solves) in sel.items():
            w = np.zeros(p)
            w[np.asarray(S, int)] = 1.0
            phi = -exactD.value(w)
            rows.append({"s": s, "method": name, "phiD": float(phi), "phiD_star": float(phistar),
                         "rel": float(phi / phistar), "solves": int(solves),
                         "distinct": int(len(set(np.asarray(S, int).tolist()))),
                         **ub, "ub_bin": float(ub_bin), "rel_bin": float(phi / ub_bin),
                         "support_cont": int(np.sum(res.w > 1e-12 * s)),
                         "gap_box_compressed": gap_box if name == "ours_round_box" else None})
        print(f"  kappa={kappa:g} ers s={s}: " + ", ".join(
            f"{x['method']} {x['rel']:.4f}" for x in rows if x["s"] == s), flush=True)
        ck.mark(s)
    return {"kappa": kappa, "rows": rows}


def part_cert(kappa):
    D = S2.load(kappa)
    K, n, p, F = D["K"], D["n"], D["p"], D["F"]
    fr = _cached(kappa, "fresh", part_fresh)
    bases = {}
    for k in sorted({r["k"] for r in fr["rows"]}):
        bases[k] = rsvd(D, kappa, k)[:2] if k else (np.zeros((n, 0)), None)
    ck = _Ckpt(kappa, "cert")
    rows = ck.rows
    for N, seed in sorted({(r["N"], r["seed"]) for r in fr["rows"]}):
        if ck.done((N, seed)):
            continue
        rng = S2.rng_for(kappa, 10, fr["s"], N, seed)
        Zc = rng.choice([-1.0, 1.0], size=(n, N_CERT))
        FZ = F @ Zc
        for r in (x for x in fr["rows"] if x["N"] == N and x["seed"] == seed):
            Q, FQ = bases[r["k"]]
            FPZ = FZ - FQ @ (Q.T @ Zc) if r["k"] else FZ
            c = ds.a_posteriori_A_DS(K, r["w"], fr["s"], FQ, FPZ, DELTA_CERT)
            gap = ds.fw_gap_A_DS(K, r["w"], fr["s"], n)
            rows.append({"k": r["k"], "N": N, "seed": seed, "T": r["T"], "N_cert": N_CERT,
                         "delta": DELTA_CERT, "radius": c.radius, "bound": c.bound,
                         "gap_hat": c.gap_hat, "gap": gap, "excess": r["excess"],
                         "covered": bool(c.bound >= gap),
                         "probe_solves_run": r["T"] * N, "probe_solves_cert": r["k"] + N_CERT,
                         "basis_solves": r["basis_solves"]})
        print(f"  kappa={kappa:g} cert N={N} seed={seed}: " + ", ".join(
            f"k={x['k']} T={x['T']} bound/gap {x['bound'] / max(x['gap'], 1e-300):.2f}"
            for x in rows[-len(bases) * len({y["T"] for y in fr["rows"]}):]), flush=True)
        ck.mark((N, seed))
    return {"kappa": kappa, "s": fr["s"], "rows": rows}


PARTS = {"comp": part_comp, "saa": part_saa, "fresh": part_fresh, "cert": part_cert,
         "ers": part_ers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=list(PARTS) + ["all"])
    ap.add_argument("--kappa", type=float, default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        S2.smoke_setup()
        global S_SAA, K_SAA, N_SAA, K_FRESH, N_FRESH, T_FRESH, K_ROUND, SEEDS
        S_SAA, K_SAA, N_SAA, SEEDS = 8, [0, 5], [10, 100], [0]
        K_FRESH, N_FRESH, T_FRESH, K_ROUND = [0, 5], [10], [5, 20], 10
        S1.CFG["kappas"] = S1.CFG["kappas"][:1]
    kappas = S1.CFG["kappas"] if a.kappa is None else [a.kappa]
    for kappa in kappas:
        for name, fn in PARTS.items():
            if a.part in (name, "all"):
                _cached(kappa, name, fn)


if __name__ == "__main__":
    main()
