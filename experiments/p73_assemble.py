"""Step 7.3, stage 1: assemble Ft at scale and form K = Ft Ft^T (data-space reference).

Testbed: configs/p73_testbed.json (fixed with configs/p73_plan.md). For each kappa:

1. Ft (p x n, p = 3600, n = 99 856) by adjoint sweeps over chunks of sensors
   (``operators.assemble_Ft`` on each chunk), written into a memory-mapped file
   cache/p73/Ft_k{kappa}.f64 (git-ignored, 2.9 GB). Row order is that of the whole testbed:
   row l * n_s + s for sensor s and observation time l. Each finished chunk leaves a marker,
   so the stage is resumable. Cost: p adjoint solves (one per row; def:cost), wall clock per
   chunk recorded.
2. Check against the matrix-free operator: Ft x for random x by one forward sweep of
   ``operators.PDEForward`` and Ft^T y for random y by one adjoint sweep, compared with the
   assembled matrix (relative errors recorded; they must be at rounding level).
3. K = Ft Ft^T in row blocks, saved as cache/p73/K_k{kappa}.npy, with its eigendecomposition
   K = U diag(sig2) U^T (cache/p73/eig_k{kappa}.npz).

Outputs: results/p73_assemble.{json,npz} via repro.save_run (timings, solve counts, checks,
row norms rho_0, the spectrum).
Run:  .venv/bin/python experiments/p73_assemble.py [--workers W] [--kappa K]
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
from dtoed.repro import write_atomic  # noqa: E402

from dtoed import operators as op  # noqa: E402
from dtoed import repro  # noqa: E402

CFG = json.loads((HERE / "configs" / "p73_testbed.json").read_text())
CACHE = HERE / "cache" / "p73"


def model_prior(kappa: float, N: int | None = None, dt: float | None = None):
    N = CFG["N"] if N is None else N
    dt = CFG["dt"] if dt is None else dt
    grid = op.Grid(N)
    model = op.AdvectionDiffusion(grid, kappa=kappa, dt=dt, speed=CFG["speed"],
                                  rannacher=CFG["rannacher"])
    prior = op.BilaplacianPrior(grid, ell=CFG["ell"], robin=CFG["robin"])
    sensors = op.sensors_grid(grid, CFG["n_sensors_side"])
    steps = [int(round(t / dt)) for t in CFG["obs_times"]]
    return model, prior, sensors, steps


def forward_operator(kappa: float, N: int | None = None, dt: float | None = None):
    model, prior, sensors, steps = model_prior(kappa, N, dt)
    return op.PDEForward(model, prior, sensors, steps, CFG["sigma"])


def paths(kappa: float) -> dict[str, Path]:
    tag = f"k{kappa:g}"
    return {"Ft": CACHE / f"Ft_{tag}.f64", "K": CACHE / f"K_{tag}.npy",
            "eig": CACHE / f"eig_{tag}.npz", "done": CACHE / f"chunks_{tag}",
            "meta": CACHE / f"meta_{tag}.json"}


def chunks(ns: int) -> list[tuple[int, int]]:
    b = CFG["chunk_sensors"]
    return [(a, min(a + b, ns)) for a in range(0, ns, b)]


def _assemble_chunk(args):
    kappa, a, b = args
    P = paths(kappa)
    marker = P["done"] / f"{a:04d}_{b:04d}.json"
    if marker.exists():
        return json.loads(marker.read_text())
    t0 = time.time()
    model, prior, sensors, steps = model_prior(kappa)
    t_setup = time.time() - t0
    ns, nt, n = len(sensors), len(steps), model.grid.n
    t0 = time.time()
    tb = op.assemble_Ft(model, prior, sensors[a:b], steps, CFG["sigma"])
    t_sweep = time.time() - t0
    F = np.memmap(P["Ft"], dtype=np.float64, mode="r+", shape=(ns * nt, n))
    nb = b - a
    for l in range(nt):
        F[l * ns + a: l * ns + b] = tb.Ft[l * nb:(l + 1) * nb]
    F.flush()
    del F
    rec = {"a": a, "b": b, "rows": nb * nt, "setup_s": round(t_setup, 2),
           "sweep_s": round(t_sweep, 2), "s_per_row": round(t_sweep / (nb * nt), 4)}
    write_atomic(marker, json.dumps(rec))
    return rec


def assemble(kappa: float, workers: int) -> dict:
    P = paths(kappa)
    P["done"].mkdir(parents=True, exist_ok=True)
    model, prior, sensors, steps = model_prior(kappa)
    ns, nt, n = len(sensors), len(steps), model.grid.n
    p = ns * nt
    if not P["Ft"].exists():
        np.memmap(P["Ft"], dtype=np.float64, mode="w+", shape=(p, n)).flush()
    jobs = [(kappa, a, b) for a, b in chunks(ns)]
    t0 = time.time()
    if workers > 1:
        with Pool(workers) as pool:
            recs = []
            for rec in pool.imap_unordered(_assemble_chunk, jobs):
                recs.append(rec)
                print(f"  kappa={kappa:g} chunk {rec['a']}-{rec['b']}: {rec['sweep_s']} s "
                      f"({rec['s_per_row']} s/row)", flush=True)
    else:
        recs = []
        for j in jobs:
            rec = _assemble_chunk(j)
            recs.append(rec)
            print(f"  kappa={kappa:g} chunk {rec['a']}-{rec['b']}: {rec['sweep_s']} s "
                  f"({rec['s_per_row']} s/row)", flush=True)
    recs.sort(key=lambda r: r["a"])
    return {"kappa": kappa, "p": p, "n": n, "adjoint_solves": p,
            "sweep_core_s": round(sum(r["sweep_s"] for r in recs), 1),
            "wall_s_this_call": round(time.time() - t0, 1), "chunks": recs}


def check_and_gram(kappa: float, rng: np.random.Generator) -> dict:
    P = paths(kappa)
    if P["meta"].exists() and P["K"].exists() and P["eig"].exists():     # done before
        return json.loads(P["meta"].read_text()), np.load(P["eig"])["sig2"]
    Fop = forward_operator(kappa)
    p, n = Fop.p, Fop.n
    F = np.memmap(P["Ft"], dtype=np.float64, mode="r", shape=(p, n))
    x = rng.standard_normal((n, 2))
    y = rng.standard_normal((p, 2))
    t0 = time.time()
    Fx = Fop.matvec(x)
    t_fwd = (time.time() - t0) / 2
    t0 = time.time()
    FTy = Fop.rmatvec(y)
    t_adj = (time.time() - t0) / 2
    Fx_d = np.asarray(F @ x)
    FTy_d = np.asarray(F.T @ y)
    err_f = float(np.linalg.norm(Fx - Fx_d) / np.linalg.norm(Fx_d))
    err_a = float(np.linalg.norm(FTy - FTy_d) / np.linalg.norm(FTy_d))
    # K = Ft Ft^T in row blocks
    t0 = time.time()
    B = 600
    K = np.zeros((p, p))
    blocks = [(i, min(i + B, p)) for i in range(0, p, B)]
    for bi, (i0, i1) in enumerate(blocks):
        Fi = np.array(F[i0:i1])
        for (j0, j1) in blocks[bi:]:
            Kij = Fi @ np.array(F[j0:j1]).T
            K[i0:i1, j0:j1] = Kij
            K[j0:j1, i0:i1] = Kij.T
    t_gram = time.time() - t0
    np.save(P["K"], K)
    t0 = time.time()
    sig2, U = np.linalg.eigh(K)
    sig2, U = sig2[::-1].copy(), U[:, ::-1].copy()
    t_eig = time.time() - t0
    np.savez(P["eig"], sig2=sig2, U=U)
    rows = np.diag(K).copy()
    out = {"kappa": kappa, "err_forward": err_f, "err_adjoint": err_a,
           "s_forward_sweep_single": round(t_fwd, 2), "s_adjoint_sweep_single": round(t_adj, 2),
           "gram_s": round(t_gram, 1), "eig_s": round(t_eig, 1),
           "rho0": float(rows.max()), "row_norm_median": float(np.median(rows)),
           "sig2_max": float(sig2[0]), "sig2_min": float(sig2[-1]),
           "n_neg_eig": int(np.sum(sig2 < 0))}
    write_atomic(P["meta"], json.dumps(out, indent=1))
    return out, sig2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--kappa", type=float, default=None)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    kappas = CFG["kappas"] if a.kappa is None else [a.kappa]
    summary, arrays = {"assemble": [], "checks": []}, {}
    for i, kappa in enumerate(kappas):
        print(f"kappa={kappa:g}: assembling", flush=True)
        summary["assemble"].append(assemble(kappa, a.workers))
        print(f"kappa={kappa:g}: checks and Gram matrix", flush=True)
        chk, sig2 = check_and_gram(kappa, np.random.default_rng([CFG["seed"], i, 0]))
        print(f"  {chk}", flush=True)
        summary["checks"].append(chk)
        arrays[f"sig2_k{kappa:g}"] = sig2
    if a.kappa is None:
        repro.save_run(HERE / "results" / "p73_assemble", arrays, seed=CFG["seed"],
                       summary=summary)


if __name__ == "__main__":
    main()
