"""Step 7.2, E1 report: Prop. 1, Theorems A and B against measured quantities, from the per-job
caches of p72_synthetic.py (cache/p72/c*_j*.pkl). It reads whatever jobs are cached, so it can
run on a partial E1 run (the summary records how many jobs it saw out of how many).

Reported, as pre-registered in configs/p72_plan.md (E1, stopping rules and failure reporting):

* Prop. 1 (compression). Per (configuration, instance, k, basis, s rho_0, criterion): the
  certified bracket E_lb <= E_phi(Q) <= E_ub, its width E_ub/E_lb, and the slack of the
  bound s rho_k against the measured error, which lies in [s rho_k/E_ub, s rho_k/E_lb]. The
  bases are compared through certified ratios: E(Q)/E(svd) >= E_lb(Q)/E_ub(svd) and
  <= E_ub(Q)/E_lb(svd).
* Theorem A. The probabilistic step: the frequency of q~(Z) > r_N, pooled over instances per
  (configuration, k, basis, N) and overall per N, with Clopper--Pearson 95% intervals, against
  delta; the median of q~/r_N. The deterministic step: sup_W |Uhat_N - U| (a lower bound, by
  ascent) against s rho_k (1+m) q~(Z) -- a measured supremum above it would contradict the
  theorem and is counted -- and the slack of each step.
* Theorem B. The excess against 2 s rho_k (1+m) q~(Z) (deterministic; violations counted) and
  2 s rho_k (1+m) r_N.

Every ratio is reported with the configuration that attains it.
Outputs: results/p72_e1.{json,npz}, theory/generated/p72_e1.tex, figures/p72_e1.pdf.
Run:  .venv/bin/python experiments/p72_e1_report.py [--cache DIR] [--out-dir D] [--figure-only]
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE))

import p72_synthetic as P72  # noqa: E402
from p72_rates import clopper_pearson, freq, to_jsonable  # noqa: E402
from dtoed import repro  # noqa: E402

# An excess at or below EXC_RES is at the resolution of the solves (relative FW gap 1e-10 on
# Phi_A of order 10-200): it is counted as zero and kept out of the ratios.
EXC_RES = 1e-8
OUT = {"results": HERE / "results", "figures": HERE / "figures",
       "macros": HERE.parent / "theory" / "generated"}


def label(cfg: dict) -> str:
    f = cfg["family"]
    if f == "controlled":
        return f"{cfg['kind']} {cfg['alpha']:g}, mu {cfg['mu']:g}"
    if f == "coherent":
        return f"coherent ({cfg['clusters']})"
    return {"aligned": "aligned", "spiky_tail": "spiky tail", "outlier": "outlier"}[f]


def group(cfg: dict) -> str:
    """Coarse family group for the figure."""
    if cfg["family"] == "controlled":
        return f"{cfg['kind']} {cfg['alpha']:g}"
    return {"coherent": "coherent", "aligned": "aligned", "spiky_tail": "spiky",
            "outlier": "outlier"}[cfg["family"]]


def load_jobs(cache: Path) -> tuple[list[dict], int]:
    cfgs = P72.build_configs()
    expected = sum(P72.instances(c) for c in cfgs)
    jobs = []
    for f in sorted(cache.glob("c*_j*.pkl")):
        jobs.append(pickle.loads(f.read_bytes()))
    return jobs, expected


# ---------------------------------------------------------------------------------------
def prop1(jobs: list[dict]) -> dict:
    rows = []
    for J in jobs:
        cfg = J["cfg"]
        for x in J["rows"]:
            lb, ub, sr = x["E_lb"], x["E_ub"], x["s_rho"]
            rows.append({"c": cfg["c"], "j": J["j"], "label": label(cfg), "group": group(cfg),
                         "p": cfg["p"], "k": x["k"], "Q": x["Q"], "srho0": x["srho0"],
                         "crit": x["crit"], "E_lb": lb, "E_ub": ub, "s_rho": sr,
                         "width": ub / lb if lb > 0 else math.inf,
                         "slack_lo": sr / ub if ub > 0 else math.inf,
                         "slack_hi": sr / lb if lb > 0 else math.inf,
                         "R_ub_over_lb": x["R_ub"] / lb if lb > 0 else math.inf,
                         "U_ub_over_lb": x["U_ub"] / lb if lb > 0 else math.inf})
    # basis comparison against svd (same job, k, budget, criterion)
    idx = {(r["c"], r["j"], r["k"], r["srho0"], r["crit"], r["Q"]): r for r in rows}
    for r in rows:
        sv = idx.get((r["c"], r["j"], r["k"], r["srho0"], r["crit"], "svd"))
        if sv is not None and r["Q"] != "svd":
            r["vs_svd_lo"] = r["E_lb"] / sv["E_ub"] if sv["E_ub"] > 0 else None
            r["vs_svd_hi"] = r["E_ub"] / sv["E_lb"] if sv["E_lb"] > 0 else None

    def ext(sel, key, fn):
        cand = [r for r in sel if r.get(key) is not None and math.isfinite(r[key])]
        if not cand:
            return None
        r = fn(cand, key=lambda z: z[key])
        return {"value": r[key], "label": r["label"], "p": r["p"], "k": r["k"], "Q": r["Q"],
                "srho0": r["srho0"], "crit": r["crit"], "j": r["j"]}

    main = [r for r in rows if r["srho0"] == P72.SRHO_MAIN and r["crit"] == "A"]
    out = {"n_brackets": len(rows),
           "width_max": ext(rows, "width", max),
           "frac_width_le_1p01": float(np.mean([r["width"] <= 1.01 for r in rows])) if rows else None,
           "frac_width_le_1p1": float(np.mean([r["width"] <= 1.1 for r in rows])) if rows else None,
           "slack_hi_max": ext(rows, "slack_hi", max), "slack_lo_min": ext(rows, "slack_lo", min),
           "slack_hi_median_main_svd": (float(np.median([r["slack_hi"] for r in main
                                                         if r["Q"] == "svd"])) if main else None),
           "per_group": {}, "per_basis": {}, "budget_grid": []}
    for g in sorted({r["group"] for r in rows}):
        sel = [r for r in main if r["group"] == g]
        if sel:
            out["per_group"][g] = {
                "n": len(sel),
                "slack_hi_median": float(np.median([r["slack_hi"] for r in sel])),
                "slack_lo_median": float(np.median([r["slack_lo"] for r in sel])),
                "slack_hi_max": ext(sel, "slack_hi", max), "width_max": ext(sel, "width", max)}
    for q in sorted({r["Q"] for r in rows} - {"svd"}):
        sel = [r for r in rows if r["Q"] == q and r.get("vs_svd_lo") is not None]
        if sel:
            out["per_basis"][q] = {
                "n": len(sel),
                "vs_svd_lo_median": float(np.median([r["vs_svd_lo"] for r in sel])),
                "vs_svd_hi_median": float(np.median([r["vs_svd_hi"] for r in sel])),
                "vs_svd_lo_max": ext(sel, "vs_svd_lo", max),
                "vs_svd_hi_min": ext(sel, "vs_svd_hi", min),
                "frac_certainly_worse": float(np.mean([r["vs_svd_lo"] > 1 for r in sel])),
                "frac_certainly_better": float(np.mean([r["vs_svd_hi"] < 1 for r in sel]))}
    for (srho, crit) in sorted({(r["srho0"], r["crit"]) for r in rows
                                if (r["srho0"], r["crit"]) != (P72.SRHO_MAIN, "A")}
                               | {(P72.SRHO_MAIN, "D")}):
        sel = [r for r in rows if r["srho0"] == srho and r["crit"] == crit]
        if sel:
            out["budget_grid"].append({"srho0": srho, "crit": crit, "n": len(sel),
                                       "slack_hi_median": float(np.median([r["slack_hi"]
                                                                           for r in sel])),
                                       "width_max": ext(sel, "width", max)})
    return {"summary": out, "rows": rows}


# ---------------------------------------------------------------------------------------
def theorem_ab(jobs: list[dict]) -> dict:
    pooled = defaultdict(lambda: [0, 0])          # (c, k, basis, N) -> [count q > rN, draws]
    perN = defaultdict(lambda: [0, 0])
    med = defaultdict(list)
    det, prob, excess = [], [], []
    for J in jobs:
        cfg = J["cfg"]
        for k, per_b in (J.get("thmA") or {}).items():
            for b, T in per_b.items():
                for N, row in T["N"].items():
                    N = int(N)
                    pooled[(cfg["c"], int(k), b, N)][0] += row["n_q_gt_rN"]
                    pooled[(cfg["c"], int(k), b, N)][1] += P72.DRAWS_A
                    perN[N][0] += row["n_q_gt_rN"]
                    perN[N][1] += P72.DRAWS_A
                    med[N].append(row["med_q_over_rN"])
                    for d, (sup, bq) in enumerate(zip(row["sup"], row["bound_q"])):
                        det.append({"label": label(cfg), "c": cfg["c"], "j": J["j"], "k": int(k),
                                    "Q": b, "N": N, "draw": d, "sup": sup, "bound_q": bq,
                                    "bound_rN": row["bound_rN"],
                                    "det_slack": bq / sup if sup > 0 else math.inf,
                                    "prob_slack": row["bound_rN"] / bq if bq > 0 else math.inf,
                                    "violation": bool(sup > bq * (1 + 1e-9))})
                    for d, ex in enumerate(row.get("excess", [])):
                        bq = row["bound_q"][d]
                        excess.append({"label": label(cfg), "c": cfg["c"], "j": J["j"],
                                       "k": int(k), "Q": b, "N": N, "draw": d, "excess": ex,
                                       "bound_q2": 2 * bq, "bound_rN2": 2 * row["bound_rN"],
                                       "ratio_q": 2 * bq / ex if ex > EXC_RES else math.inf,
                                       "ratio_rN": (2 * row["bound_rN"] / ex if ex > EXC_RES
                                                    else math.inf),
                                       "violation": bool(ex > 2 * bq * (1 + 1e-9))})
    cells = []
    for (c, k, b, N), (cnt, n) in sorted(pooled.items()):
        lo, hi = clopper_pearson(cnt, n)
        cells.append({"c": c, "k": k, "Q": b, "N": N, "count": cnt, "draws": n,
                      "freq": cnt / n, "cp95": [lo, hi], "cp_lo_above_delta": lo > P72.DELTA})
    summ = {"delta": P72.DELTA,
            "per_N": {N: {**freq(cnt, n), "median_q_over_rN": float(np.median(med[N]))}
                      for N, (cnt, n) in sorted(perN.items())},
            "cells": len(cells), "cells_cp_lo_above_delta": sum(c["cp_lo_above_delta"]
                                                                for c in cells),
            "worst_cell": max(cells, key=lambda c: c["freq"]) if cells else None,
            "det_violations": sum(r["violation"] for r in det), "det_n": len(det),
            "B_violations": sum(r["violation"] for r in excess), "B_n": len(excess)}
    fin = [r for r in det if math.isfinite(r["det_slack"])]
    if fin:
        summ["det_slack_median"] = float(np.median([r["det_slack"] for r in fin]))
        summ["det_slack_min"] = min(fin, key=lambda r: r["det_slack"])
        summ["det_slack_max"] = max(fin, key=lambda r: r["det_slack"])
        summ["prob_slack_median"] = float(np.median([r["prob_slack"] for r in fin]))
        summ["total_slack_median"] = float(np.median([r["bound_rN"] / r["sup"] for r in fin]))
        summ["det_slack_median_per_N"] = {N: float(np.median([r["det_slack"] for r in fin
                                                              if r["N"] == N]))
                                          for N in sorted({r["N"] for r in fin})}
    finB = [r for r in excess if math.isfinite(r["ratio_q"])]
    if finB:
        summ["B_ratio_q_median"] = float(np.median([r["ratio_q"] for r in finB]))
        summ["B_ratio_q_min"] = min(finB, key=lambda r: r["ratio_q"])
        summ["B_ratio_rN_median"] = float(np.median([r["ratio_rN"] for r in finB]))
        summ["B_ratio_q_median_per_N"] = {N: float(np.median([r["ratio_q"] for r in finB
                                                               if r["N"] == N]))
                                          for N in sorted({r["N"] for r in finB})}
    summ["B_excess_at_resolution"] = len(excess) - len(finB)
    summ["B_excess_resolution"] = EXC_RES
    return {"summary": summ, "cells": cells, "det": det, "excess": excess}


# ---------------------------------------------------------------------------------------
def figure(P1: dict, AB: dict, path: Path):
    import matplotlib.pyplot as plt

    from dtoed.plotting import use_style

    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.5))
    ax = axes[0]
    rows = [r for r in P1["rows"] if r["srho0"] == P72.SRHO_MAIN and r["crit"] == "A"
            and r["Q"] == "svd" and math.isfinite(r["slack_hi"])]
    groups = sorted({r["group"] for r in rows})
    rng = np.random.default_rng(0)
    for i, g in enumerate(groups):
        ys = [r["slack_hi"] for r in rows if r["group"] == g]
        ax.plot(i + 0.25 * (rng.random(len(ys)) - 0.5), ys, ls="", marker="o", ms=2.2,
                    mfc="none", mew=0.6, color="C0")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, rotation=90, ha="center", fontsize=6)
    ax.axhline(1.0, color="0.3", lw=0.6, marker="")
    ax.set_ylabel("$s\\rho_k\\,/\\,E_{\\mathrm{lb}}$", fontsize=8)
    ax.set_title("(a) Compression bound, SVD", fontsize=8)

    bx = axes[1]
    det = [r for r in AB["det"] if math.isfinite(r["det_slack"])]
    Ns = sorted({r["N"] for r in det})
    data_d = [[r["det_slack"] for r in det if r["N"] == N] for N in Ns]
    data_p = [[r["prob_slack"] for r in det if r["N"] == N] for N in Ns]
    if Ns:
        pos = np.arange(len(Ns))
        b1 = bx.boxplot(data_d, positions=pos - 0.18, widths=0.3, patch_artist=True,
                        showfliers=False)
        b2 = bx.boxplot(data_p, positions=pos + 0.18, widths=0.3, patch_artist=True,
                        showfliers=False)
        for b, col, h in ((b1, "C0", ""), (b2, "C1", "////")):
            for patch in b["boxes"]:
                patch.set(facecolor="white", edgecolor=col, hatch=h, lw=0.8)
            for key in ("medians", "whiskers", "caps"):
                for ln in b[key]:
                    ln.set(color=col, lw=0.8)
        bx.set_yscale("log")
        bx.set_xticks(pos)
        bx.set_xticklabels([f"$N={N}$" for N in Ns], fontsize=7)
        bx.legend([b1["boxes"][0], b2["boxes"][0]], ["deterministic step", "$r_N/\\tilde q$"],
                  fontsize=6, loc="upper right")
    bx.axhline(1.0, color="0.3", lw=0.6, marker="")
    bx.set_title("(b) Theorem A: slack of each step", fontsize=8)

    cx = axes[2]
    ex = [r for r in AB["excess"] if math.isfinite(r["ratio_q"])]
    NB = sorted({r["N"] for r in ex})
    if NB:
        pos = np.arange(len(NB))
        b1 = cx.boxplot([[r["ratio_q"] for r in ex if r["N"] == N] for N in NB],
                        positions=pos - 0.18, widths=0.3, patch_artist=True, showfliers=False)
        b2 = cx.boxplot([[r["ratio_rN"] for r in ex if r["N"] == N] for N in NB],
                        positions=pos + 0.18, widths=0.3, patch_artist=True, showfliers=False)
        for b, col, h in ((b1, "C0", ""), (b2, "C1", "////")):
            for patch in b["boxes"]:
                patch.set(facecolor="white", edgecolor=col, hatch=h, lw=0.8)
            for key in ("medians", "whiskers", "caps"):
                for ln in b[key]:
                    ln.set(color=col, lw=0.8)
        cx.set_yscale("log")
        cx.set_xticks(pos)
        cx.set_xticklabels([f"$N={N}$" for N in NB], fontsize=7)
        cx.legend([b1["boxes"][0], b2["boxes"][0]], ["with $\\tilde q(Z)$", "with $r_N$"],
                  fontsize=6, loc="lower right")
    cx.axhline(1.0, color="0.3", lw=0.6, marker="")
    cx.set_title("(c) Theorem B: bound / excess", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", path)


def macros(summ: dict, path: Path):
    def f2(v):
        return "--" if v is None else f"{v:.2f}"

    def f3(v):
        return "--" if v is None else f"{v:.3f}"

    P, A = summ["prop1"], summ["thmAB"]
    mac = {"pSevenTwoEOneJobs": f"{summ['jobs_seen']}/{summ['jobs_expected']}",
           "pSevenTwoEOneBrackets": str(P["n_brackets"]),
           "pSevenTwoEOneWidthMax": f3(P["width_max"]["value"] if P["width_max"] else None),
           "pSevenTwoEOneWidthFracOneP": f2(P["frac_width_le_1p01"]),
           "pSevenTwoEOneSlackMedianSvd": f2(P["slack_hi_median_main_svd"]),
           "pSevenTwoEOneSlackMax": f2(P["slack_hi_max"]["value"] if P["slack_hi_max"] else None),
           "pSevenTwoEOneDetViolations": f"{A['det_violations']}/{A['det_n']}",
           "pSevenTwoEOneBViolations": f"{A['B_violations']}/{A['B_n']}",
           "pSevenTwoEOneDetSlackMedian": f2(A.get("det_slack_median")),
           "pSevenTwoEOneProbSlackMedian": f2(A.get("prob_slack_median")),
           "pSevenTwoEOneTotalSlackMedian": f2(A.get("total_slack_median")),
           "pSevenTwoEOneBRatioMedian": f2(A.get("B_ratio_q_median")),
           "pSevenTwoEOneBRatioRNMedian": f2(A.get("B_ratio_rN_median"))}
    for N, d in A["per_N"].items():
        nm = {10: "Ten", 100: "Hundred", 1000: "Thousand"}.get(int(N), str(N))
        mac[f"pSevenTwoEOneFreq{nm}"] = f3(d["freq"])
        m_, e_ = f"{d['cp95'][1]:.1e}".split("e")
        mac[f"pSevenTwoEOneFreqHi{nm}"] = f"{m_}\\cdot10^{{{int(e_)}}}"
        mac[f"pSevenTwoEOneMedQ{nm}"] = f2(d["median_q_over_rN"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description="Report of registered test E1 "
                                 "(configs/p72_plan.md) from the caches of p72_synthetic.py.")
    ap.add_argument("--cache", default=str(P72.CACHE))
    ap.add_argument("--out-dir", default=None, help="write every output here instead")
    ap.add_argument("--figure-only", action="store_true",
                    help="redraw the figure and rewrite the macros from results/ only")
    a = ap.parse_args()
    if a.out_dir:
        for k in OUT:
            OUT[k] = Path(a.out_dir)
    if a.figure_only:
        d = json.loads((OUT["results"] / "p72_e1.json").read_text())["summary"]

        def back(rows, keys):                     # JSON null was a non-finite float
            return [{**r, **{k: math.nan for k in keys if r.get(k) is None}} for r in rows]

        figure({"rows": back(d["prop1_rows"], ["slack_hi"])},
               {"det": back(d["det"], ["det_slack", "prob_slack"]),
                "excess": back(d["excess"], ["ratio_q", "ratio_rN"])},
               OUT["figures"] / "p72_e1.pdf")
        macros({k: d[k] for k in ("jobs_seen", "jobs_expected", "complete", "prop1", "thmAB",
                                  "plan")}, OUT["macros"] / "p72_e1.tex")
        return
    jobs, expected = load_jobs(Path(a.cache))
    P1 = prop1(jobs)
    AB = theorem_ab(jobs)
    summ = {"jobs_seen": len(jobs), "jobs_expected": expected, "complete": len(jobs) == expected,
            "prop1": P1["summary"], "thmAB": AB["summary"], "plan": "configs/p72_plan.md"}
    arrays = {"prop1_slack_hi": np.array([r["slack_hi"] for r in P1["rows"]]),
              "prop1_width": np.array([r["width"] for r in P1["rows"]]),
              "det_slack": np.array([r["det_slack"] for r in AB["det"]]),
              "B_ratio_q": np.array([r["ratio_q"] for r in AB["excess"]])}
    repro.save_run(OUT["results"] / "p72_e1", arrays, seed=P72.SEED,
                   summary=to_jsonable({**summ, "prop1_rows": P1["rows"], "cells": AB["cells"],
                                        "det": AB["det"], "excess": AB["excess"]}))
    macros(to_jsonable(summ), OUT["macros"] / "p72_e1.tex")
    figure(P1, AB, OUT["figures"] / "p72_e1.pdf")
    print(json.dumps(to_jsonable(summ), indent=1)[:6000])


if __name__ == "__main__":
    main()
