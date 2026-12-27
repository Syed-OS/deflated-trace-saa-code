"""Figures and numbers of the paper, from saved results only.

Reads results/p72_rates.json (registered test E2 and its amendment A1, configs/p72_plan.md) and
results/p74_coverage.json (registered coverage study, configs/p74_plan.md), and writes
figures/p2_rates.pdf, figures/p2_coverage.pdf and theory/generated/p2_numbers.tex. It runs no
experiment and changes no registered output: the registered reports remain p72_rates.py and
p74_report.py. The figures differ from theirs only in what they show: curves of results that
the paper does not contain (the dichotomy bound and the deterministic equivalent of p72_rates;
the probe certificate C3 and the Theorem A event C4 of p74_report) are left out.

Run:  .venv/bin/python experiments/p2_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))

RES = HERE / "results"
FIG = HERE / "figures"
MAC = HERE.parent / "theory" / "generated" / "p2_numbers.tex"

DESIGNS = ["fw5", "vertex_tail", "vertex_ratio", "uniform", "comp", "saa", "wstar"]
NAMES = {"wstar": "$w^{*}$", "saa": "SAA", "comp": "compressed", "fw5": "FW, 5 steps",
         "uniform": "uniform", "vertex_tail": "vertex (tail)", "vertex_ratio": "vertex (ratio)"}
FAR = ("fw5", "vertex_tail", "vertex_ratio")      # designs far from the optimum on both testbeds


def save(fig, path: Path) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote", path)


def rates_figure(e2: dict) -> None:
    import matplotlib.pyplot as plt

    from dtoed.plotting import use_style

    use_style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.5, 3.0))
    sc = e2["curved"]
    Ns = np.array([r["N"] for r in sc["rows"]], float)
    mean = np.array([r["mean"] for r in sc["rows"]])
    lo = np.array([r["mean_ci95"][0] for r in sc["rows"]])
    hi = np.array([r["mean_ci95"][1] for r in sc["rows"]])
    (ln,) = ax.loglog(Ns, mean, ms=3, label="mean excess")
    ax.fill_between(Ns, lo, hi, color=ln.get_color(), alpha=0.2, lw=0)
    ax.loglog(Ns, sc["predicted"]["C"] / Ns, color="0.45", ls=":", lw=0.9, marker="",
              label="$\\mathsf{C}/N$")
    ax.loglog(Ns, [r["cor_A_excess"] for r in sc["rows"]], color="0.6", ls="--", lw=0.8,
              marker="", label="uniform bound")
    ax.set_title(f"(a) curved, $p={sc['setup']['p']}$, $s\\rho_0={sc['setup']['srho0']:g}$",
                 fontsize=9)
    ax.set_xlabel("probes $N$")
    ax.set_ylabel("excess $\\Delta$")
    ax.legend(fontsize=8, loc="lower left")

    sf = e2["flat"]
    Ns = np.array([r["N"] for r in sf["rows"]], float)
    mean = np.array([r["mean"] for r in sf["rows"]])
    lo = np.array([r["mean_ci95"][0] for r in sf["rows"]])
    hi = np.array([r["mean_ci95"][1] for r in sf["rows"]])
    (ln,) = bx.loglog(Ns, mean, ms=3, label="mean excess")
    bx.fill_between(Ns, lo, hi, color=ln.get_color(), alpha=0.2, lw=0)

    def col(key):
        return np.array([r["pred"][key] if r["pred"].get(key) is not None else np.nan
                         for r in sf["rows"]], float)

    bx.loglog(Ns, col("prop_slow_bound"), color="0.3", ls="--", lw=0.8, marker="",
              label="proved lower bound")
    bx.loglog(Ns, col("sharp_order"), color="0.5", ls="-.", lw=0.8, marker="",
              label="$x/(\\ell_p\\sqrt{N})$")
    bx.loglog(Ns, col("fast"), color="0.45", ls=":", lw=0.9, marker="",
              label="$p^2/(4N(p+x))$")
    bx.axvline(sf["setup"]["N_max_preregistered"], color="0.6", lw=0.8, marker="")
    bx.set_title(f"(b) block instance (B), $p={sf['setup']['p']}$, $x={sf['setup']['x']:g}$",
                 fontsize=9)
    bx.set_xlabel("probes $N$")
    bx.set_ylabel("excess $\\Delta$")
    bx.set_ylim(bottom=np.nanmin(np.r_[mean, col("fast")]) * 1e-3)
    bx.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    save(fig, FIG / "p2_rates.pdf")


def coverage_figure(cov: dict) -> None:
    import matplotlib.pyplot as plt

    from dtoed.plotting import use_style

    use_style()
    nv = [c for c in cov["C1"]["cells"] if not c["vacuous"]]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.5, 3.0), gridspec_kw={"width_ratios": [1, 1.5]})
    groups = [("C1 claim", [(c["claim"], c["delta"]) for c in nv]),
              ("C1 event", [(c["event"], c["delta"]) for c in nv]),
              ("C2 claim", [(c["claim_all"], c["delta"]) for c in cov["C2"]["cells"]]),
              ("C2 event", [(c["event_all"], c["delta"]) for c in cov["C2"]["cells"]])]
    for i, (_, cs) in enumerate(groups):
        for d, mk, colr in ((0.05, "v", "C0"), (0.5, "s", "C1")):
            sel = [c for c, dc in cs if dc == d]
            x = i + 0.3 * (np.random.default_rng(i).random(len(sel)) - 0.5)
            ax.plot(x, [c["cp95"][0] for c in sel], ls="", marker=mk, ms=2.5, mfc="none",
                    mew=0.6, color=colr, label=f"$\\delta={d}$" if i == 0 else None)
    ax.axhline(0.95, color="0.3", lw=0.6, ls=":", marker="")      # 1 - delta at delta = 0.05
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=8, rotation=20)
    ax.set_ylabel("lower end of 95% CP interval", fontsize=8)
    ax.set_ylim(0.9, 1.004)                  # 1 - delta = 0.5 lies below the axis
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("(a) coverage, every cell", fontsize=9)

    ok = [c for c in nv if c.get("calib")]
    # At w* the gap is at rounding level, so its calibration says nothing; panel (b) omits it.
    DES_B = [d for d in DESIGNS if d != "wstar"]
    for i, dsg in enumerate(DES_B):
        for tb, mk, colr, lab in (("phase3", "o", "C1", "$n=10^4$"),
                                  ("p73", "x", "C0", "$n=99\\,856$")):
            ys = [c["calib"] for c in ok if c["design"] == dsg and c["testbed"] == tb]
            if ys:
                bx.plot(i + 0.3 * (np.random.default_rng(7 + i).random(len(ys)) - 0.5), ys,
                        ls="", marker=mk, ms=2.2 if mk == "o" else 4.5, mfc="none",
                        mew=0.6 if mk == "o" else 0.9,
                        color=colr, label=lab if i == 0 else None)
    bx.set_yscale("log")
    bx.set_xticks(range(len(DES_B)))
    bx.set_xticklabels([NAMES[d] for d in DES_B], fontsize=8, rotation=30, ha="right")
    bx.axhline(1.0, color="0.3", lw=0.6, marker="")
    bx.set_ylabel("calibration $c^{*}$", fontsize=8)
    bx.set_title("(b) C1: calibration by design", fontsize=9)
    bx.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    save(fig, FIG / "p2_coverage.pdf")


def fmt(v: float, nd: int = 2) -> str:
    """Descriptive values (medians, ranges) are rounded to nearest."""
    return f"{v:.{nd}f}"


def ceil_fmt(v: float, nd: int = 1) -> str:
    """Upper bounds are printed rounded up."""
    return f"{np.ceil(v * 10**nd) / 10**nd:.{nd}f}"


def floor_fmt(v: float, nd: int = 2) -> str:
    """Lower ends of quoted intervals are printed rounded down."""
    return f"{np.floor(v * 10**nd) / 10**nd:.{nd}f}"


def sci_tex(v: float, nd: int = 1) -> str:
    """v as a TeX number m\\cdot10^{e} with nd decimals (plain for 1 <= v < 1000)."""
    e = int(np.floor(np.log10(abs(v))))
    if 0 <= e <= 2:
        return f"{v:.0f}"
    m = round(v / 10**e, nd)
    if m >= 10:
        m, e = m / 10, e + 1
    return f"{m:.{nd}f}\\cdot10^{{{e}}}"


def loc_bound_block(p: int, x: float, rho: float, N: int, delta: float = 0.05):
    """The localized bound 2 s omega r_N / (1 - theta_0) of the paper on the block instance (B),
    with omega = rho/(1 + x/p)^2 at the uniform optimum and s = x/rho; None where theta_0 >= 1."""
    r = lambda y: 2 * np.sqrt(y / N) + 2 * y / N
    theta0 = 2 * r(p * np.log(9) + np.log(2 / delta))
    if theta0 >= 1:
        return None
    omega = rho / (1 + x / p) ** 2
    return 2 * (x / rho) * omega * r(np.log(p * (p + 1) / delta)) / (1 - theta0)


def numbers(cov: dict, e2: dict) -> dict:
    nv = [c for c in cov["C1"]["cells"] if not c["vacuous"]]
    small = [c for c in nv if c["testbed"] == "phase3"]
    large = [c for c in nv if c["testbed"] == "p73"]
    reps = {(c["testbed"], c["Np"]): c["claim"]["n"] for c in nv}
    assert len({c["claim"]["n"] for c in small if c["Np"] == 100}) == 1
    assert len({c["claim"]["n"] for c in small if c["Np"] == 1000}) == 1
    draws = sum(c["claim"]["n"] for c in nv)
    strict_all = all(c["claim_strict"] == c["claim"]["n"] for c in nv)
    excess_all = all(c["claim_excess"]["k"] == c["claim_excess"]["n"] for c in nv)
    assert strict_all and excess_all, "the text says every certificate covered, without rounding"

    def med(cells, designs, Np):
        v = [c["bound_over_gap_median"] for c in cells if c["design"] in designs
             and c["Np"] == Np and c["bound_over_gap_median"]]
        return float(np.median(v))

    def rng(cells, designs, Np):
        v = [med(cells, (d,), Np) for d in designs]
        return min(v), max(v)

    def span(lo, hi, nd):
        # A range of per-design medians, printed as one value when its ends round alike.
        a, b = fmt(lo, nd), fmt(hi, nd)
        return a if a == b else f"{a}--{b}"

    # Tightness medians are taken at delta = 0.05 only: the delta = 0.5 cells have a smaller radius,
    # so a median pooled over both levels would fall between the two groups. Their medians are no
    # larger, as the text says.
    assert {c["delta"] for c in nv} == {0.05, 0.5}
    assert {c["k"] for c in small} == {0, 30}
    for cells in (small, large):
        for dsg in FAR + ("uniform", "comp", "saa"):
            for k in (0, 30):
                for Np in (100, 1000):
                    a = [c for c in cells if c["k"] == k and c["delta"] == 0.05]
                    b = [c for c in cells if c["k"] == k and c["delta"] == 0.5]
                    if any(c["design"] == dsg and c["Np"] == Np for c in a):
                        assert med(b, (dsg,), Np) <= med(a, (dsg,), Np), (dsg, k, Np)
    s05 = [c for c in small if c["delta"] == 0.05]
    l05 = [c for c in large if c["delta"] == 0.05]
    # The far designs and the compressed minimizer are split by deflation rank: their k=0 and k=30
    # cells do not overlap. The uniform and SAA designs are pooled over k, whose cells overlap.
    byk = {k: [c for c in s05 if c["k"] == k] for k in (0, 30)}
    far = {(k, Np): rng(byk[k], FAR, Np) for k in (0, 30) for Np in (100, 1000)}
    comp = {(k, Np): med(byk[k], ("comp",), Np) for k in (0, 30) for Np in (100, 1000)}

    def overlap(dsg, Np):
        v = [[c["bound_over_gap_median"] for c in byk[k] if c["design"] == dsg and c["Np"] == Np]
             for k in (0, 30)]
        return max(min(x) for x in v) <= min(max(x) for x in v)

    assert all(overlap(d, Np) for d in ("uniform", "saa") for Np in (100, 1000))
    # C3 cells whose observed coverage is below 1 - delta (none fails by the plan's rule).
    c3 = [c for c in cov["C3"]["cells"] if c["claim"]["n"]]
    assert not any(c["claim"]["fails"] for c in c3)
    c3_low = [c for c in c3 if c["claim"]["freq"] < 1 - c["delta"]]
    assert {c["kappa"] for c in c3_low} == {0.1}, "the text says all are at kappa = 0.1"
    c3_short = max(round((1 - c["delta"]) - c["claim"]["freq"], 9) for c in c3_low)
    # Independent validation draws behind the certificates: draws are shared across the designs,
    # budgets and levels of a (testbed, kappa, k, N') group.
    groups = {(c["testbed"], c["kappa"], c["k"], c["Np"]): c["claim"]["n"] for c in nv}
    indep = sum(groups.values())
    # Curved instance of E2: N E[Delta] / C at every N, and the first N from which it stays
    # within 10% of 1.
    rows = e2["curved"]["rows"]
    ratio = [r["N_mean_over_C"] for r in rows]
    within = next(rows[i]["N"] for i in range(len(rows))
                  if all(abs(v - 1) <= 0.1 for v in ratio[i:]))
    # Block instance of E2: the asymptotic lower bound of the plan, and the proved bound.
    fl = [r for r in e2["flat"]["rows"] if r["N"] <= max(x["N"] for x in rows)]
    slow_ratio = [r["mean_over_slow_plan"] for r in fl]
    proved = [r for r in e2["flat"]["rows"] if "prop_slow_above" in r]
    # The curve x/(ell_p sqrt N), ell_p^2 = 2 log(p/(x sqrt N)), on the window of the registered
    # slope fit: its least-squares log-log slope, and the mean excess as a fraction of it.
    st = e2["flat"]["setup"]
    win = e2["flat"]["slope_N_ll_p"]["N"]
    Nw = np.array(win, float)
    curve = st["x"] / (np.sqrt(2 * np.log(st["p"] / (st["x"] * np.sqrt(Nw)))) * np.sqrt(Nw))
    curve_slope = float(np.polyfit(np.log(Nw), np.log(curve), 1)[0])
    frac = [r["mean_t_sqrtN_over_x"] for r in e2["flat"]["rows"] if r["N"] in win]
    assert len(frac) == len(win)
    assert all(r["prop_slow_above"]["k"] == r["prop_slow_above"]["n"] for r in proved)
    # Curved instance: the classical constant C and the constant C_0 of the curvature bound.
    fr = e2["curved"]["setup"]["fast_rate"]
    dstar_curved = e2["curved"]["setup"]["Dstar"]
    assert all(rw["cor_A_excess"] > dstar_curved for rw in e2["curved"]["rows"]), \
        "the text says the uniform bound exceeds D* at every N of the curved instance"
    # Block instance: consecutive log-log slopes of the mean excess for 10^3 <= N <= 10^6
    # (exploratory), and the localized bound against the mean excess where it applies, up to
    # the measured breakpoint of the broken-stick fit.
    fr_rows = e2["flat"]["rows"]
    loc_slopes = [float(np.log(b["mean"] / a["mean"]) / np.log(b["N"] / a["N"]))
                  for a, b in zip(fr_rows, fr_rows[1:]) if 1e3 <= a["N"] and b["N"] <= 1e6]
    nbreak = e2["flat"]["broken_stick"]["N_break"]
    locr = [(rw["N"], loc_bound_block(st["p"], st["x"], st["rho"], rw["N"]) / rw["mean"])
            for rw in fr_rows if loc_bound_block(st["p"], st["x"], st["rho"], rw["N"]) is not None
            and rw["N"] <= nbreak]
    yV = st["p"] * np.log(9) + np.log(2 / 0.05)
    c2 = cov["C2"]
    r5 = [c for c in c2["cells"] if c["delta"] == 0.05][0]["radius_j"]
    bg = [v for c in c2["cells"] for v in c["bound_over_gap_median_per_j"]]
    # j <= 4 (iterations 1, 2, 4, 8): the ratio stays near 1 before it grows.
    bg_early = [v for c in c2["cells"] for v in c["bound_over_gap_median_per_j"][:4]]
    assert min(bg_early) == min(bg)
    calib = cov["predictions"]["3"]["calibration_median_by_design"]
    viol = cov["predictions"]["2"]["max_viol_over_level"]
    return {
        "pTwoCOneSmallCells": str(len(small)), "pTwoCOneLargeCells": str(len(large)),
        "pTwoCOneRepsHundred": str(reps[("phase3", 100)]),
        "pTwoCOneRepsThousand": str(reps[("phase3", 1000)]),
        "pTwoCOneRepsLarge": str(reps[("p73", 100)]),
        "pTwoCOneDraws": f"{draws:,}".replace(",", "\\,"),
        "pTwoViolOverLevel": ceil_fmt(viol, 2),
        "pTwoCThreeBelow": str(len(c3_low)), "pTwoCThreeShortMax": ceil_fmt(c3_short, 3),
        "pTwoFarHundredKzero": span(*far[0, 100], 1), "pTwoFarHundredKthirty": span(*far[30, 100], 1),
        "pTwoFarThousandKzero": span(*far[0, 1000], 1), "pTwoFarThousandKthirty": span(*far[30, 1000], 1),
        "pTwoSAAHundred": f"{med(s05, ('saa',), 100):.0f}",
        "pTwoSAAThousand": fmt(med(s05, ("saa",), 1000), 1),
        "pTwoCompHundredKzero": fmt(comp[0, 100], 1), "pTwoCompHundredKthirty": fmt(comp[30, 100], 1),
        "pTwoCompThousandKzero": fmt(comp[0, 1000], 2), "pTwoCompThousandKthirty": fmt(comp[30, 1000], 2),
        "pTwoLargeFarMin": fmt(rng(l05, FAR[:3], 100)[0], 2),
        "pTwoLargeFarMax": fmt(rng(l05, FAR[:3], 100)[1], 2),
        "pTwoLargeSAA": f"{med(l05, ('saa',), 100):.0f}",
        "pTwoCTwoRuns": str(c2["cells"][0]["claim_all"]["n"]),
        "pTwoCTwoNp": str(c2["Np"]), "pTwoCTwoJ": str(len(c2["validate_at"])),
        "pTwoCTwoItMax": str(max(c2["validate_at"])),
        "pTwoCTwoRadMin": floor_fmt(min(r5), 2), "pTwoCTwoRadMax": ceil_fmt(max(r5), 2),
        "pTwoCTwoBGMin": fmt(min(bg), 2), "pTwoCTwoBGMax": fmt(max(bg), 2),
        "pTwoCTwoBGEarlyMax": fmt(max(bg_early), 2),
        "pTwoCalLargeFW": fmt(calib["p73"]["fw5"], 3),
        "pTwoCalLargeVTail": fmt(calib["p73"]["vertex_tail"], 3),
        "pTwoCalLargeVRatio": fmt(calib["p73"]["vertex_ratio"], 3),
        "pTwoCalSmallVTail": fmt(calib["phase3"]["vertex_tail"], 3),
        "pTwoCalSmallVRatio": fmt(calib["phase3"]["vertex_ratio"], 3),
        "pTwoCalSmallFW": fmt(calib["phase3"]["fw5"], 3),
        "pTwoUnifHundred": fmt(med(s05, ("uniform",), 100), 1),
        "pTwoUnifThousand": fmt(med(s05, ("uniform",), 1000), 1),
        "pTwoUnifLarge": f"{med(l05, ('uniform',), 100):.0f}",
        "pTwoIndepDraws": f"{indep:,}".replace(",", "\\,"),
        "pTwoCurvedRatioMin": fmt(min(ratio), 2), "pTwoCurvedRatioMax": fmt(max(ratio), 2),
        "pTwoCurvedWithin": str(within),
        "pTwoFlatPlanRatioMin": fmt(min(slow_ratio), 0), "pTwoFlatPlanRatioMax": fmt(max(slow_ratio), 0),
        "pTwoFlatProvedNMin": str(min(r["N"] for r in proved)),
        "pTwoFlatProvedNMax": f"10^{{{round(np.log10(max(r['N'] for r in proved)))}}}",
        "pTwoFlatProvedDraws": str(proved[0]["prop_slow_above"]["n"]),
        "pTwoFlatCurveSlope": fmt(curve_slope, 2),
        # The registered slope fit on the same window, to three decimals (p72_rates.tex has two,
        # which makes the estimate coincide with an end of its interval).
        "pTwoFlatSlope": fmt(e2["flat"]["slope_N_ll_p"]["slope"], 3),
        "pTwoFlatSlopeLo": fmt(e2["flat"]["slope_N_ll_p"]["ci95"][0], 3),
        "pTwoFlatSlopeHi": fmt(e2["flat"]["slope_N_ll_p"]["ci95"][1], 3),
        "pTwoFlatCurveFracMin": fmt(min(frac), 2), "pTwoFlatCurveFracMax": fmt(max(frac), 2),
        "pTwoFlatWinMin": str(min(win)), "pTwoFlatWinMax": str(max(win)),
        "pTwoCurvedC": fmt(fr["const"], 2), "pTwoCurvedDstar": fmt(dstar_curved, 1), "pTwoCurvedCzero": f"{fr['const_full']:.0f}",
        "pTwoCurvedCRatio": f"{round(fr['const_full'] / fr['const'], -1):.0f}",
        "pTwoFlatLocalSlopeMin": fmt(min(loc_slopes), 2),
        "pTwoFlatLocalSlopeMax": fmt(max(loc_slopes), 2),
        "pTwoFlatLocThreshold": sci_tex((12 + 8 * np.sqrt(2)) * yV),
        "pTwoFlatLocFirstN": sci_tex(min(n for n, _ in locr), 0).replace("1\\cdot", ""),
        "pTwoFlatLocLastN": sci_tex(max(n for n, _ in locr), 0).replace("1\\cdot", ""),
        "pTwoFlatLocRatioMin": f"{np.floor(min(v for _, v in locr)):.0f}",
        "pTwoFlatLocRatioMax": f"{np.ceil(max(v for _, v in locr)):.0f}",
    }


def main() -> None:
    e2 = json.loads((RES / "p72_rates.json").read_text())["summary"]
    cov = json.loads((RES / "p74_coverage.json").read_text())["summary"]
    rates_figure(e2)
    coverage_figure(cov)
    mac = numbers(cov, e2)
    MAC.write_text("% generated by experiments/p2_figures.py -- do not edit\n" + "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    print("wrote", MAC)


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description="Figures and numbers of the paper, from results/ only "
                            "(no options).").parse_args()
    main()
