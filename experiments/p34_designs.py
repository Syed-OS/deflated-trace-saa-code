"""Phase 3.4: exact reference designs for the A- and D-criteria on the testbeds.

For each kappa, budget s (config budgets) and discretization (base, check): minimize
  Phi_A(w) = tr (I + H(w))^{-1}          and          -Phi_D(w) = -log det (I + H(w))
over W_s, in the exact row-space reduction (dtoed.reduced), with the sequential-QP method
of dtoed.optimizers. Each solution carries the Frank--Wolfe gap, a certified bound on
its suboptimality (convexity). From the A-optimal design:

  D* = sup_{W_s} tr g(H(w)) = n - min Phi_A,   certified:  D* <= n - (Phi_A(w) - gap),

which is the quantity entering m(D*) in Theorems A/B.

Outputs: results/p34_designs.{npz,json} (weights of every design), figures/p34_designs.pdf.
Run:  .venv/bin/python experiments/p34_designs.py [--figure-only]
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

import p3_common as C  # noqa: E402
from dtoed import optimizers as opt  # noqa: E402
from dtoed import repro  # noqa: E402

TOL = 1e-10


def solve(args):
    kappa, N, dt, tag, s, crit = args
    t0 = time.time()
    red = C.reduced(kappa, N=N, dt=dt)
    n, p, r = red.n, red.p, red.r
    if crit == "A":
        obj = opt.TraceInv(red.L, const=float(n - r))
    else:
        obj = opt.LogDet(red.L)
    res = opt.minimize_simplex(obj, p, float(s), tol=TOL, maxit=200)
    f, g = obj.value_grad(res.w)
    gap = opt.fw_gap(res.w, g, float(s))
    out = {"kappa": kappa, "N": N, "dt": dt, "tag": tag, "s": s, "crit": crit, "n": n,
           "p": p, "r": r, "f": float(f), "gap": float(gap), "iters": res.iters,
           "converged": bool(res.converged), "support": int(np.sum(res.w > 1e-9 * s)),
           "seconds": round(time.time() - t0, 1)}
    if crit == "A":
        out["PhiA"] = float(f)
        out["Dstar_lower"] = float(n - f)              # attained by w
        out["Dstar_upper"] = float(n - (f - gap))      # certified
    else:
        out["PhiD"] = float(-f)
        out["PhiD_upper"] = float(-f + gap)            # certified sup of log det
    # the other criterion at this design (cross-efficiency)
    other = opt.LogDet(red.L) if crit == "A" else opt.TraceInv(red.L, const=float(n - r))
    out["other_value"] = float(other.value(res.w))
    return out, res.w


def main():
    c = C.CONFIG
    discs = [(c["N"], c["dt"], "base"), (c["check"]["N"], c["check"]["dt"], "check")]
    jobs = [(k, N, dt, tag, s, crit) for (N, dt, tag) in discs for k in c["kappas"]
            for s in c["budgets"] for crit in ("A", "D")]
    # largest jobs first for load balance
    jobs.sort(key=lambda j: (j[3] != "base", -j[4]))
    with Pool(4) as pool:
        res = pool.map(solve, jobs, chunksize=1)
    rows, arrays = [], {}
    for out, w in res:
        rows.append(out)
        arrays[f"w_{out['crit']}_k{out['kappa']:g}_s{out['s']}_{out['tag']}"] = w
        print({k: out[k] for k in ("kappa", "tag", "s", "crit", "f", "gap", "iters",
                                   "converged", "support", "seconds")}, flush=True)
    bad = [r for r in rows if not r["converged"]]
    repro.save_run(C.HERE / "results" / "p34_designs", arrays, seed=34,
                   summary={"rows": rows, "tol": TOL, "not_converged": len(bad)})
    figure(rows, arrays)


def figure(rows, arrays):
    import matplotlib.pyplot as plt

    from dtoed import operators as op
    from dtoed.plotting import use_style

    use_style()
    c = C.CONFIG
    grid = op.Grid(c["N"])
    sens = op.sensors_grid(grid, c["n_sensors_side"])
    cen = grid.centers() if callable(grid.centers) else grid.centers
    xy = cen[sens]
    ns, nt = len(sens), len(c["obs_times"])
    s = c["budgets"][1]
    fig, axes = plt.subplots(len(c["kappas"]), nt, figsize=(6.4, 4.9), sharex=True, sharey=True)
    for i, kap in enumerate(c["kappas"]):
        w = arrays[f"w_A_k{kap:g}_s{s}_base"].reshape(nt, ns)
        for j in range(nt):
            ax = axes[i, j]
            ax.scatter(xy[:, 0], xy[:, 1], s=1.0, color="0.8", lw=0)
            m = w[j] > 1e-6 * s
            ax.scatter(xy[m, 0], xy[m, 1], s=60 * w[j, m] / w.max(), color="k", lw=0)
            ax.set_aspect("equal")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"$t={c['obs_times'][j]:g}$")
            if j == 0:
                ax.set_ylabel(f"$\\kappa={kap:g}$")
    fig.suptitle(f"A-optimal weights, $s={s}$ (marker area $\\propto w_i$)", fontsize=8)
    fig.tight_layout()
    out = C.HERE / "figures" / "p34_designs.pdf"
    fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
    print("wrote", out)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Phase 3.4 exact designs. Without options: the full "
                                 "run.")
    ap.add_argument("--figure-only", action="store_true",
                    help="redraw the figure from results/ only")
    if ap.parse_args().figure_only:
        figure(None, dict(np.load(C.HERE / "results" / "p34_designs.npz")))
    else:
        main()
