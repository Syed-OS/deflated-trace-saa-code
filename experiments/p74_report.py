"""Step 7.4 report: coverage per cell with Clopper--Pearson 95% intervals, the registered
predictions of configs/p74_plan.md, calibration factors, macros and a figure. Reads the caches
of p74_coverage.py; computes nothing heavy.

Conventions:
* A cell fails the coverage test if the upper end of its Clopper--Pearson interval is below
  1 - delta. Vacuous cells (radius >= 1, bound = +inf) are listed as vacuous, never as covered.
* C1 claim: bound >= FW gap at the design (the gap dominates the excess), with the rounding
  allowance of D-026 (bound >= gap (1 - 16 eps n)); the strict count is reported too.
* Calibration factor c* of a cell: the smallest c such that c * bound >= gap in a fraction
  >= 1 - delta of the draws, i.e. the (1 - delta)-quantile of gap / bound. c* < 1 measures
  how conservative the certificate is; c* close to 1 means it is nearly tight.

Run:  .venv/bin/python experiments/p74_report.py [--smoke] [--figure-only]
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))

from p72_rates import clopper_pearson, to_jsonable  # noqa: E402
from dtoed import repro  # noqa: E402

EPS = np.finfo(float).eps
OUT = {"results": HERE / "results", "figures": HERE / "figures",
       "macros": HERE.parent / "theory" / "generated"}


def cov(hits: np.ndarray, delta: float) -> dict:
    k, n = int(np.sum(hits)), int(len(hits))
    lo, hi = clopper_pearson(k, n)
    return {"k": k, "n": n, "freq": k / n if n else None, "cp95": [lo, hi],
            "fails": bool(hi < 1 - delta)}


def fmin(xs) -> str:
    return f"{min(xs, default=float('nan')):.3f}"


def load(cache: Path, name: str):
    f = cache / f"{name}.pkl"
    return pickle.loads(f.read_bytes()) if f.exists() else None


def c1(cache: Path, kappas, prefix: str = "c1", testbed: str = "phase3") -> dict:
    cells = []
    for kap in kappas:
        d = load(cache, f"{prefix}_k{kap:g}")
        if d is None:
            continue
        n = d["n"]
        for c in d["cells"]:
            keys = ("k", "s", "design", "Np", "delta", "radius", "gap", "excess")
            rec = {"kappa": kap, "testbed": testbed, **{k: c[k] for k in keys}}
            if c["radius"] >= 1:
                rec["vacuous"] = True
                cells.append(rec)
                continue
            b, gap = c["bound"], c["gap"]
            rec.update(vacuous=False,
                       claim=cov(b >= gap * (1 - 16 * EPS * n), c["delta"]),
                       claim_strict=int(np.sum(b >= gap)),
                       claim_excess=cov(b >= c["excess"], c["delta"]),
                       event=cov(c["event"], c["delta"]),
                       viol_mean=float(np.mean(c["viol"])),
                       viol_per_coord_level=c["delta"] / d["p"],
                       bound_over_gap_median=float(np.median(b / gap)) if gap > 0 else None,
                       calib=float(np.quantile(gap / b, 1 - c["delta"])) if gap > 0 else None)
            cells.append(rec)
    return {"cells": cells}


def c2(cache: Path, kappas) -> dict | None:
    for kap in kappas:
        d = load(cache, f"c2_k{kap:g}")
        if d:
            return {"kappa": kap, "Np": d["Np"], "validate_at": d["validate_at"],
                    "cells": [{"delta": c["delta"], "radius_j": c["radius_j"],
                               "claim_all": cov(c["claim_all"], c["delta"]),
                               "event_all": cov(c["event_all"], c["delta"]),
                               "bound_over_gap_median_per_j":
                                   np.median(c["bound"] / c["gap"], axis=0).tolist()}
                              for c in d["cells"]]}
    return None


def c3(cache: Path, kappas, prefix: str = "c3", testbed: str = "phase3") -> dict:
    cells = []
    for kap in kappas:
        d = load(cache, f"{prefix}_k{kap:g}")
        if d is None:
            continue
        for x in d["rows"]:
            cells.append({"kappa": kap, "testbed": testbed, "basis": x["basis"], "k": x["k"],
                          "ell": x["ell"],
                          "delta": x["delta"], "rho": x["rho"],
                          "claim": cov(x["covered"], x["delta"]),
                          "overestimate_median": float(np.median(x["rho_hat"]) / x["rho"]),
                          "calib": float(np.quantile(x["rho"] / x["rho_hat"], 1 - x["delta"]))})
    return {"cells": cells}


def c4(cache: Path, kappas) -> dict:
    cells = []
    for kap in kappas:
        d = load(cache, f"c4_k{kap:g}")
        if d is None:
            continue
        for x in d["rows"]:
            cells.append({"kappa": kap, "k": x["k"], "N": x["N"], "delta": x["delta"],
                          "rN": x["rN"], "claim": cov(x["covered"], x["delta"]),
                          "q_over_rN_median": float(np.median(x["q"]) / x["rN"]),
                          "q_over_rN_max": float(np.max(x["q"]) / x["rN"])})
    return {"cells": cells}


DESIGN_NAMES = {"wstar": "$w^\\star$", "saa": "SAA", "comp": "compression", "fw5": "FW, 5 steps",
                "uniform": "uniform", "vertex_tail": "vertex (tail)",
                "vertex_ratio": "vertex (ratio)"}


def figure(C1: dict, C3: dict, C4: dict, path: Path):
    import matplotlib.pyplot as plt

    from dtoed.plotting import use_style

    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.4))
    groups = [("C1 claim", [(c["claim"], c["delta"]) for c in C1["cells"] if not c["vacuous"]]),
              ("C1 event", [(c["event"], c["delta"]) for c in C1["cells"] if not c["vacuous"]]),
              ("C3", [(c["claim"], c["delta"]) for c in C3["cells"]]),
              ("C4", [(c["claim"], c["delta"]) for c in C4["cells"]])]
    ax = axes[0]
    for i, (lab, cs) in enumerate(groups):
        for d, mk, col in ((0.05, "v", "C0"), (0.5, "s", "C1")):
            sel = [c for c, dc in cs if dc == d]
            if not sel:
                continue
            x = i + 0.3 * (np.random.default_rng(i).random(len(sel)) - 0.5)
            ax.plot(x, [c["cp95"][0] for c in sel], ls="", marker=mk, ms=2.5, mfc="none",
                    mew=0.6, color=col, label=f"$\\delta={d}$" if i == 0 else None)
    ax.legend(fontsize=6, loc="lower left")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=7, rotation=20)
    ax.set_ylabel("lower end of 95% CP interval", fontsize=7)
    ax.axhline(0.95, color="0.3", lw=0.6, ls=":", marker="")
    ax.axhline(0.5, color="0.3", lw=0.6, ls=":", marker="")
    ax.set_title("(a) coverage, every cell", fontsize=8)

    bx = axes[1]
    ok = [c for c in C1["cells"] if not c["vacuous"] and c.get("calib")]
    designs = sorted({c["design"] for c in ok})
    for i, dsg in enumerate(designs):
        for tb, mk, col, lab in (("phase3", "o", "C1", "$n=10^4$"),
                                 ("p73", "x", "C0", "$n=99\\,856$")):
            ys = [c["calib"] for c in ok if c["design"] == dsg and c["testbed"] == tb]
            if ys:
                bx.plot(i + 0.3 * (np.random.default_rng(7 + i).random(len(ys)) - 0.5), ys,
                        ls="", marker=mk, ms=2.2 if mk == "o" else 3, mfc="none", mew=0.6,
                        color=col, label=lab if i == 0 else None)
    bx.set_yscale("log")
    bx.set_xticks(range(len(designs)))
    bx.set_xticklabels([DESIGN_NAMES.get(d, d) for d in designs], fontsize=6, rotation=60,
                       ha="right")
    bx.axhline(1.0, color="0.3", lw=0.6, marker="")
    bx.set_title("(b) C1 calibration $c^*$ by design", fontsize=8)
    if any(c["testbed"] == "p73" for c in ok):
        bx.legend(fontsize=6, loc="lower left")

    cx = axes[2]
    for mk, d in (("o", 0.05), ("s", 0.5)):
        sel = [c for c in C4["cells"] if c["delta"] == d]
        cx.semilogx([c["N"] for c in sel], [c["q_over_rN_max"] for c in sel], ls="", marker=mk,
                    ms=3, mfc="none", mew=0.7, label=f"$\\delta={d}$")
    cx.axhline(1.0, color="0.3", lw=0.6, marker="")
    cx.set_xlabel("$N$", fontsize=8)
    cx.set_ylabel("max over draws of $\\tilde q / r_N$", fontsize=7)
    cx.legend(fontsize=6)
    cx.set_title("(c) C4: Theorem A event", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", path)


def write_macros(summ: dict, path: Path):
    """theory/generated/p74_coverage.tex from the summary that main() saves in
    results/p74_coverage.json, so that --figure-only rewrites it from results/ alone."""
    preds, C1, C2, C3 = summ["predictions"], summ["C1"], summ["C2"], summ["C3"]
    nv = [c for c in C1["cells"] if not c["vacuous"]]
    fail_claim, fail_event = preds["1"]["failing_cells"], preds["2"]["failing_cells"]
    mac = {"pSevenFourPredOne": preds["1"]["verdict"], "pSevenFourPredTwo": preds["2"]["verdict"],
           "pSevenFourPredThree": str(preds["3"]["verdict"]),
           "pSevenFourCOneCells": str(len(nv)), "pSevenFourCOneVacuous":
               str(len(C1["cells"]) - len(nv)),
           "pSevenFourFailClaim": str(len(fail_claim)), "pSevenFourFailEvent": str(len(fail_event)),
           "pSevenFourCOneMinCov": fmin([c["claim"]["freq"] for c in nv]),
           "pSevenFourCOneMinEvent": fmin([c["event"]["freq"] for c in nv])}
    for tb, nm in (("phase3", "Small"), ("p73", "Large")):
        sel = [c for c in nv if c["testbed"] == tb]
        if sel:
            mac[f"pSevenFourCOneMinCov{nm}"] = fmin([c["claim"]["freq"] for c in sel])
            bg = [c["bound_over_gap_median"] for c in sel if c["bound_over_gap_median"]]
            mac[f"pSevenFourCOneMedBoundGap{nm}"] = f"{np.median(bg):.2f}"
    if C2:
        for c in C2["cells"]:
            nm = "Five" if c["delta"] == 0.05 else "Half"
            mac[f"pSevenFourCTwoCov{nm}"] = f"{c['claim_all']['freq']:.3f}"
            mac[f"pSevenFourCTwoEvent{nm}"] = f"{c['event_all']['freq']:.3f}"
    for d, nm in ((0.05, "Five"), (0.5, "Half")):
        cs = [c["claim"]["freq"] for c in C3["cells"] if c["delta"] == d]
        if cs:
            mac[f"pSevenFourCThreeMinCov{nm}"] = f"{min(cs):.3f}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description="Report of the coverage study (configs/p74_plan.md).")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--figure-only", action="store_true",
                    help="redraw the figure and rewrite the macros from results/ only")
    a = ap.parse_args()
    cache = HERE / "cache" / ("p74_smoke" if a.smoke else "p74")
    kappas = [0.1, 0.01, 0.001]
    if a.smoke:
        for k in OUT:
            OUT[k] = cache
    if a.figure_only:
        d = json.loads((OUT["results"] / "p74_coverage.json").read_text())["summary"]
        figure(d["C1"], d["C3"], d["C4"], OUT["figures"] / "p74_coverage.pdf")
        write_macros(d, OUT["macros"] / "p74_coverage.tex")
        return
    C1, C2, C3, C4 = c1(cache, kappas), c2(cache, kappas), c3(cache, kappas), c4(cache, kappas)
    C1["cells"] += c1(cache, kappas, "c1x", "p73")["cells"]       # Step 7.3 testbed (p74_scale)
    C3["cells"] += c3(cache, kappas, "c3x", "p73")["cells"]
    nv = [c for c in C1["cells"] if not c["vacuous"]]
    fail_claim = [c for c in nv if c["claim"]["fails"]] + \
        [c for c in C3["cells"] if c["claim"]["fails"]] + \
        [c for c in C4["cells"] if c["claim"]["fails"]] + \
        ([c for c in C2["cells"] if c["claim_all"]["fails"]] if C2 else [])
    fail_event = [c for c in nv if c["event"]["fails"]] + \
        ([c for c in C2["cells"] if c["event_all"]["fails"]] if C2 else [])
    calib_med, least = {}, {}                  # least conservative = largest c* (plan erratum)
    for tb in sorted({c["testbed"] for c in nv}):
        calib = {}
        for c in nv:
            if c["testbed"] == tb and c.get("calib") is not None:
                calib.setdefault(c["design"], []).append(c["calib"])
        calib_med[tb] = {k: float(np.median(v)) for k, v in calib.items()}
        if calib_med[tb]:
            least[tb] = max(calib_med[tb], key=calib_med[tb].get)
    vert = ("vertex_tail", "vertex_ratio")
    preds = {
        "1": {"statement": "every non-vacuous claim covers at >= 1 - delta (CP test)",
              "verdict": "holds" if not fail_claim else "fails",
              "failing_cells": fail_claim},
        "2": {"statement": "the proof events cover at >= 1 - delta; per-coordinate violation "
                           "rate far below delta/p",
              "verdict": "holds" if not fail_event else "fails", "failing_cells": fail_event,
              "max_viol_over_level": max([c["viol_mean"] / c["viol_per_coord_level"]
                                          for c in nv], default=None)},
        "3": {"statement": "the adversarial vertex designs are the least conservative",
              "verdict": ("holds" if all(v in vert for v in least.values()) else "fails")
              if least else None,
              "calibration_median_by_design": calib_med, "least_conservative": least},
    }
    summ = {"predictions": preds, "C1": C1, "C2": C2, "C3": C3, "C4": C4,
            "vacuous_C1_cells": len(C1["cells"]) - len(nv), "smoke": a.smoke,
            "plan": "configs/p74_plan.md"}
    repro.save_run(OUT["results"] / "p74_coverage",
                   {"calib_C1": np.array([c.get("calib") or np.nan for c in nv])},
                   seed=7400, summary=to_jsonable(summ))
    write_macros(to_jsonable(summ), OUT["macros"] / "p74_coverage.tex")
    figure(C1, C3, C4, OUT["figures"] / "p74_coverage.pdf")
    print(json.dumps(to_jsonable({k: {kk: vv for kk, vv in v.items() if kk != "failing_cells"}
                                  for k, v in preds.items()}), indent=1))
    print("failing (claim):", len(fail_claim), " failing (event):", len(fail_event))


if __name__ == "__main__":
    main()
