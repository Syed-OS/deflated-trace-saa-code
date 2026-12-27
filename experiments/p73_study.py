"""Step 7.3, stage 2: bases, reference designs and the certified regime map at scale.

Pre-registered in configs/p73_plan.md (sections "The exact reference", "Bases: SVD against
tail-optimal", "Strategies and certified cost"). Needs stage 1 (p73_assemble.py): Ft on disk,
K = Ft Ft^T and its eigendecomposition K = U diag(sig2) U^T, so that L = U diag(sig2)^{1/2} is
the exact reduced factor (rows l_i with l_i^T l_j = a_i^T a_j).

Per kappa (each part cached under cache/p73/, resumable):

* ``bases``: tails rho_k(Q) at k in KS for
  - svd (exact, from U and sig2; every k), ideal cost 2k;
  - rsvd (``deflation.Q_rsvd_mf``, oversampling 10, one power iteration) and sketch
    (``deflation.Q_sketch_pivot_mf``, ell = k + 10), applied to ``linop.DenseForward`` on the
    assembled Ft. That operator equals ``PDEForward`` to rounding (stage 1 checks it at scale),
    so the bases and the counted solves are those of the matrix-free run. Tails are computed
    from the residual rows of Ft P_perp (no cancellation);
  - greedy: pivoted Cholesky on K (= pivoted QR on the rows; data space);
  - tail-optimal: Fantope dual lower bound and the best primal subspace (weighted SVD at the
    dual weights, cluster polish; ``tailopt``) on the leading r' = min(#{sig2_j > 1e-15
    sig2_1}, R_PRIME) SVD coordinates. A lower bound there is a lower bound for the full rows
    (projection argument of the plan); the primal subspaces are evaluated on the full rows.
  - the probe certificate of prop:probe(a) for the rsvd basis: ELL_RHO Gaussian probes,
    Ft P_perp xi = Ft xi - (Ft Q)(Q^T xi), ELL_RHO forward solves, bound max_i T_i / q_delta.
  Ranks with svd tail below FLOOR rho_0 (rounding level) are skipped, as in Phase 6.
* ``designs``: A- and D-optimal w* for every s (``dataspace.PhiA_DS`` / ``NegPhiD_DS``),
  projected gradient warm start, then ``optimizers.minimize_simplex`` to relative FW gap
  TOL_REF or MAXIT_REF steps; the certified upper bound D*_up = n - (Phi_A(w*) - gap); n_CG at
  w* as in P3.5 (CG on I + L_S^T W L_S to relative residual 1e-6, worst of 3 right-hand sides,
  + 1 for the eigenvalue-1 cluster).
* ``certified``: cost curves over EPS (241 values from s rho_0 down ten decades), as in P3.5,
  plus the new curves of the plan (realized rsvd tails, probe-certified compression, ideal
  solver, D-criterion with Lanczos quadrature at the measured count 2 ell - 1).

Run:  .venv/bin/python experiments/p73_study.py [--part bases|designs|certified|all]
                                                [--kappa K] [--smoke]
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import math  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import chi2  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
from dtoed.repro import write_atomic  # noqa: E402

import p73_assemble as S1  # noqa: E402
from dtoed import dataspace as ds  # noqa: E402
from dtoed import deflation as df  # noqa: E402
from dtoed import optimizers as opt  # noqa: E402
from dtoed import tailopt as to  # noqa: E402
from dtoed.krylov import ell_required  # noqa: E402
from dtoed.linop import DenseForward  # noqa: E402

KS = [5, 10, 20, 50, 100, 200, 400]
FLOOR = 1e-11            # skip k once the svd tail is below FLOOR * rho_0 (Phase 6)
KEEP_REL = 1e-15         # kept SVD coordinates for the Fantope problem (Phase 6)
R_PRIME = 1200
FANTOPE_ITERS = 500
ELL_RHO = 50
DELTA = 0.05
TOL_REF = 1e-10
MAXIT_REF = 200
PG_WARM = 300
CG_TOL = 1e-6
T_SAA = (10, 50)
T_WARM = 3


# ---------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------
CHECK_TOL = 1e-10        # stage 1's matrix-free check must be at rounding level


def load(kappa: float) -> dict:
    P = S1.paths(kappa)
    meta = json.loads(P["meta"].read_text())
    if max(meta["err_forward"], meta["err_adjoint"]) > CHECK_TOL:
        raise RuntimeError(f"stage 1 check failed for kappa={kappa:g}: {meta}")
    K = np.load(P["K"])
    e = np.load(P["eig"])
    sig2 = np.maximum(e["sig2"], 0.0)
    U = e["U"]
    p = K.shape[0]
    n = S1.CFG["N"] ** 2
    F = np.memmap(P["Ft"], dtype=np.float64, mode="r", shape=(p, n))
    return {"K": K, "sig2": sig2, "U": U, "F": F, "p": p, "n": n,
            "L": U * np.sqrt(sig2)[None, :], "rho0": float(np.max(np.diag(K)))}


def cache_file(kappa: float, part: str) -> Path:
    return S1.CACHE / f"study_{part}_k{kappa:g}.pkl"


def rng_for(kappa: float, *keys: int) -> np.random.Generator:
    i = S1.CFG["kappas"].index(kappa) if kappa in S1.CFG["kappas"] else 9
    return np.random.default_rng([S1.CFG["seed"], i, *keys])


# ---------------------------------------------------------------------------------------
# tails
# ---------------------------------------------------------------------------------------
def svd_tails(U: np.ndarray, sig2: np.ndarray) -> np.ndarray:
    """rho_k(svd) for k = 0..r: max_i sum_{j >= k} sig2_j U_ij^2 (sums of positive terms)."""
    C = np.cumsum((U**2 * sig2[None, :])[:, ::-1], axis=1)[:, ::-1]   # C[i, k] = sum_{j>=k}
    prof = C.max(axis=0)
    return np.concatenate([prof, [0.0]])


def tails_mf(F: np.ndarray, Q: np.ndarray, FQ: np.ndarray, block: int = 600) -> np.ndarray:
    """||(I - QQ^T) a_i||^2 from the residual rows a_i - (FQ)_i Q^T, in row blocks."""
    p = F.shape[0]
    out = np.empty(p)
    for i0 in range(0, p, block):
        i1 = min(i0 + block, p)
        R = np.array(F[i0:i1]) - FQ[i0:i1] @ Q.T
        out[i0:i1] = np.einsum("ij,ij->i", R, R)
    return out


def greedy_tails(K: np.ndarray, kmax: int) -> np.ndarray:
    """Max residual diagonal after k steps of pivoted Cholesky on K, k = 0..kmax (pivoted QR on
    the rows: the residual diagonal is ||(I - P_S) a_i||^2, S the span of the chosen rows)."""
    p = K.shape[0]
    d = np.diag(K).copy()
    Lc = np.zeros((p, kmax))
    out = [float(d.max())]
    for j in range(kmax):
        i = int(np.argmax(d))
        if d[i] <= 0:
            out.extend([0.0] * (kmax - j))
            break
        col = K[:, i] - Lc[:, :j] @ Lc[i, :j]
        Lc[:, j] = col / math.sqrt(d[i])
        d = np.maximum(d - Lc[:, j] ** 2, 0.0)
        d[i] = 0.0
        out.append(float(d.max()))
    return np.array(out)


def probe_certificate(F, Q, FQ, ell: int, delta: float, rng) -> tuple[float, int]:
    """prop:probe(a): rho_k(Q) <= max_i T_i / q_delta w.p. >= 1 - delta; ell forward solves."""
    Fop = DenseForward(F)
    xi = rng.standard_normal((F.shape[1], ell))
    Y = Fop.matvec(xi) - FQ @ (Q.T @ xi)
    T = np.mean(Y**2, axis=1)
    q = chi2.ppf(delta, ell) / ell
    return float(T.max() / q), Fop.counter.total


# ---------------------------------------------------------------------------------------
# part 1: bases
# ---------------------------------------------------------------------------------------
def part_bases(kappa: float) -> dict:
    f = cache_file(kappa, "bases")
    if f.exists():
        return pickle.loads(f.read_bytes())
    D = load(kappa)
    F, K, L, sig2, U = D["F"], D["K"], D["L"], D["sig2"], D["U"]
    p, rho0 = D["p"], D["rho0"]
    prof_svd = svd_tails(U, sig2)
    kmax = max(KS)
    prof_greedy = greedy_tails(K, min(kmax, p))
    keep = sig2 > KEEP_REL * sig2[0]
    rk = int(min(keep.sum(), R_PRIME))
    Lk = L[:, :rk]
    rows = []
    for k in KS:
        if k >= p or prof_svd[k] <= FLOOR * rho0:
            rows.append({"k": k, "skipped": True, "rho_svd": float(prof_svd[min(k, p)])})
            continue
        t0 = time.time()
        row = {"k": k, "skipped": False, "rho_svd": float(prof_svd[k]),
               "rho_greedy": float(prof_greedy[k])}
        rng = rng_for(kappa, 1, k)
        Fop = DenseForward(F)
        Q, FQ = df.Q_rsvd_mf(Fop, k, oversample=10, power=1, rng=rng)
        row["solves_rsvd"] = Fop.counter.total
        row["rho_rsvd"] = float(tails_mf(F, Q, FQ).max())
        row["rho_probe"], row["solves_probe"] = probe_certificate(F, Q, FQ, ELL_RHO, DELTA, rng)
        Fop = DenseForward(F)
        Qs, FQs, _ = df.Q_sketch_pivot_mf(Fop, k, ell=k + 10, rng=rng)
        row["solves_sketch"] = Fop.counter.total
        row["rho_sketch"] = float(tails_mf(F, Qs, FQs).max())
        if k < rk:
            dual = to.fantope_dual(Lk, k, FANTOPE_ITERS)
            Ww = np.zeros((L.shape[1], k))
            Ww[:rk] = to.weighted_basis(Lk, dual.u, k)
            Wc_k, _, m_cl, _ = to.polish_cluster(Lk, dual.u, k, rel_tol=0.05, rng=rng)
            Wc = np.zeros((L.shape[1], k))
            Wc[:rk] = Wc_k
            row.update(lb=float(dual.lb), rho_wsvd=float(df.row_tails(L, Ww).max()),
                       rho_cluster=float(df.row_tails(L, Wc).max()), cluster=int(m_cl),
                       fantope_iters=int(dual.iters))
        else:
            row.update(lb=0.0, rho_wsvd=None, rho_cluster=None, cluster=0, fantope_iters=0)
        cands = [row[c] for c in ("rho_svd", "rho_greedy", "rho_wsvd", "rho_cluster")
                 if row.get(c) is not None]
        row["rho_best"] = float(min(cands))
        row["seconds"] = round(time.time() - t0, 1)
        print(f"  kappa={kappa:g} k={k}: svd {row['rho_svd']:.3e} rsvd {row['rho_rsvd']:.3e} "
              f"best {row['rho_best']:.3e} lb {row['lb']:.3e} probe {row['rho_probe']:.3e} "
              f"({row['seconds']} s)", flush=True)
        rows.append(row)
    out = {"kappa": kappa, "p": p, "n": D["n"], "rho0": rho0, "r_kept": rk,
           "prof_svd": prof_svd, "prof_greedy": prof_greedy, "rows": rows}
    write_atomic(f, pickle.dumps(out))
    return out


# ---------------------------------------------------------------------------------------
# part 2: reference designs
# ---------------------------------------------------------------------------------------
def cg_iters(L: np.ndarray, w: np.ndarray, rng, tol: float = CG_TOL, reps: int = 3) -> int:
    """CG iterations on (I + L_S^T W_S L_S) x = b to relative residual tol, worst of reps
    Gaussian right-hand sides, + 1 for the eigenvalue-1 cluster outside the row space (P3.5)."""
    S = np.flatnonzero(w > 0)
    LS = L[S]
    A = (LS.T * w[S]) @ LS
    A[np.diag_indices_from(A)] += 1.0
    worst = 0
    for _ in range(reps):
        b = rng.standard_normal(A.shape[0])
        x = np.zeros_like(b)
        r = b.copy()
        d = r.copy()
        rr = float(r @ r)
        nb = math.sqrt(rr)
        it = 0
        while math.sqrt(rr) > tol * nb and it < 10 * A.shape[0]:
            Ad = A @ d
            al = rr / float(d @ Ad)
            x += al * d
            r -= al * Ad
            rn = float(r @ r)
            d = r + (rn / rr) * d
            rr = rn
            it += 1
        worst = max(worst, it)
    return worst + 1


def part_designs(kappa: float) -> dict:
    f = cache_file(kappa, "designs")
    if f.exists():
        return pickle.loads(f.read_bytes())
    D = load(kappa)
    K, n, p, L = D["K"], D["n"], D["p"], D["L"]
    rows, W = [], {}
    for crit in ("A", "D"):
        for s in S1.CFG["budgets"]:
            t0 = time.time()
            obj = ds.PhiA_DS(K, n) if crit == "A" else ds.NegPhiD_DS(K)
            pg = opt.projected_gradient(obj, p, float(s), iters=PG_WARM, tol=TOL_REF)
            res = opt.minimize_simplex(obj, p, float(s), w0=pg.w, tol=TOL_REF, maxit=MAXIT_REF)
            row = {"crit": crit, "s": s, "f": float(res.f), "gap": float(res.gap),
                   "rel_gap": float(res.gap / max(1.0, abs(res.f))),
                   "converged": bool(res.converged), "qp_steps": int(res.iters),
                   "support": int(np.sum(res.w > 0)), "seconds": round(time.time() - t0, 1)}
            if crit == "A":
                row["Dstar_upper"] = float(n - (res.f - res.gap))
                row["n_cg"] = cg_iters(L, res.w, rng_for(kappa, 2, s))
            W[f"{crit}_s{s}"] = res.w
            print(f"  kappa={kappa:g} {crit} s={s}: f={row['f']:.10e} rel gap "
                  f"{row['rel_gap']:.1e} support {row['support']} ({row['seconds']} s)",
                  flush=True)
            rows.append(row)
    out = {"kappa": kappa, "rows": rows, "w": W}
    write_atomic(f, pickle.dumps(out))
    return out


# ---------------------------------------------------------------------------------------
# part 3: certified cost curves (P3.5 conventions, plus the new curves of the plan)
# ---------------------------------------------------------------------------------------
def m_fac(y: float) -> float:
    return min(math.sqrt(y), y)


def N_star(a, t):
    """Smallest real N with r_N <= a (Cor. A-N)."""
    a = np.asarray(a, float)
    return t * (1 + np.sqrt(1 + 2 * a)) ** 2 / a**2


def q_cost(k, realistic=True):
    k = np.asarray(k, float)
    return np.where(k > 0, 4 * (k + 10), 0.0) if realistic else 2 * k


def _corr_curve(eps, rho, ks, s, m, t, qc, per_probe, T):
    """min over k of qc[k] + T (k + N_k) per_probe, N_k the smallest N certifying eps."""
    best = np.full(eps.shape, np.inf)
    bestk = np.full(eps.shape, -1)
    for k in ks:
        if rho[k] <= 0:
            continue
        a = eps / (2 * s * rho[k] * (1 + m))
        cost = qc[k] + T * (k + np.ceil(N_star(a, t))) * per_probe(k)
        better = cost < best
        best[better], bestk[better] = cost[better], k
    return best, bestk


def part_certified(kappa: float) -> dict:
    B, Dz = part_bases(kappa), part_designs(kappa)
    p, n, rho0 = B["p"], B["n"], B["rho0"]
    prof = B["prof_svd"]
    r = len(prof) - 1
    ks = np.arange(r)
    t = math.log(p * (p + 1) / DELTA)
    out = {"kappa": kappa, "p": p, "t": t, "rows": []}
    curves = {}
    for s in S1.CFG["budgets"]:
        dA = next(x for x in Dz["rows"] if x["crit"] == "A" and x["s"] == s)
        m, ncg = m_fac(dA["Dstar_upper"]), dA["n_cg"]
        eps = np.logspace(math.log10(s * rho0), math.log10(s * rho0) - 10, 241)
        c = {"eps": eps}
        for real in (True, False):
            qc = q_cost(np.arange(r + 1), real)
            tag = "real" if real else "ideal"
            c[f"comp_{tag}"] = np.array([qc[prof * s <= e].min() if np.any(prof * s <= e)
                                         else np.inf for e in eps])
            for T in T_SAA + (T_WARM,):
                c[f"corr_T{T}_{tag}"], c[f"corr_T{T}_{tag}_k"] = _corr_curve(
                    eps, prof, ks, s, m, t, qc, lambda k: 2 * ncg + 1, T)
                c[f"corr_T{T}_{tag}_idealsolver"], _ = _corr_curve(
                    eps, prof, ks, s, m, t, qc, lambda k: 2.0, T)
        rows_ok = [x for x in B["rows"] if not x["skipped"]]
        for key, rho_key, extra in (("comp_rsvd", "rho_rsvd", 0), ("comp_mf", "rho_probe", ELL_RHO)):
            c[key] = np.array([min([4 * (x["k"] + 10) + extra for x in rows_ok
                                    if s * x[rho_key] <= e], default=np.inf) for e in eps])
        # D-criterion correction: Lanczos at ell_req(1 + s rho0, eta), eta = eps / (4 (n + k)),
        # measured count 2 ell - 1 per probe and evaluation; half of eps for the quadrature
        qc = q_cost(np.arange(r + 1), True)
        for T in T_SAA + (T_WARM,):
            best = np.full(eps.shape, np.inf)
            for k in ks:
                if prof[k] <= 0:
                    continue
                a = (eps / 2) / (2 * s * prof[k] * (1 + m))
                ell = np.array([ell_required(1 + s * rho0, e / (4 * (n + k))) for e in eps])
                cost = qc[k] + T * (k + np.ceil(N_star(a, t))) * (2 * ell - 1)
                best = np.minimum(best, cost)
            c[f"corrD_T{T}_real"] = best
        c["exact"] = np.full(eps.shape, float(p))
        summ = {"s": s, "m": m, "n_cg": ncg}
        for T in T_SAA + (T_WARM,):
            for v in ("", "_idealsolver"):
                ratio = c["comp_real"] / c[f"corr_T{T}_real{v}"]
                fin = np.isfinite(ratio)
                summ[f"max_ratio_T{T}{v}"] = float(np.max(ratio[fin])) if np.any(fin) else None
                summ[f"min_corr_T{T}{v}"] = float(np.min(c[f"corr_T{T}_real{v}"]))
        out["rows"].append(summ)
        curves[f"s{s}"] = c
    out["curves"] = curves
    return out


def smoke_setup():
    """Small grid (N = 40, 6 x 6 sensors) in a scratch cache, assembled by stage 1."""
    S1.CFG = dict(S1.CFG, N=40, n_sensors_side=6, chunk_sensors=4, budgets=[2, 8])
    S1.CACHE = HERE / "cache" / "p73_smoke"
    S1.CACHE.mkdir(parents=True, exist_ok=True)
    global KS
    KS = [2, 5, 10, 40]
    for kappa in S1.CFG["kappas"][:1]:
        if not S1.paths(kappa)["eig"].exists():
            S1.assemble(kappa, 1)
            S1.check_and_gram(kappa, np.random.default_rng(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["bases", "designs", "certified", "all"])
    ap.add_argument("--kappa", type=float, default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        smoke_setup()
    kappas = S1.CFG["kappas"][:1] if a.smoke else (
        S1.CFG["kappas"] if a.kappa is None else [a.kappa])
    for kappa in kappas:
        if a.part in ("bases", "all"):
            part_bases(kappa)
        if a.part in ("designs", "all"):
            part_designs(kappa)
        if a.part in ("certified", "all"):
            out = part_certified(kappa)
            for row in out["rows"]:
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
