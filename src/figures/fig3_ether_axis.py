# -*- coding: utf-8 -*-
"""Figure 3 - the ether-lipid axis (locked_protocol Section 14, figure_plan.md Section 4).

Eight panels, 170 x 208 mm, 4 rows x 2 columns, row heights 52/47/52/45 mm, gaps 4.0 mm:

  A  rank enrichment across four exposure axes      bar_with_error_and_n
  B  ether-definition sensitivity A-G               forest (dot rows; documented
                                                    deviation from the plan's bar:
                                                    seven long labels do not fit 83 mm)
  C  abundance-matched null (41-ether median |B|)   forest
  D  within-chemical-class contrast (PC)            bar_with_error_and_n
  E  dose-response: abundance quintiles             bar_with_error_and_n
  F  ether score across ln(TG/HDL-C) tertiles       bar_with_error_and_n (3 x 3)
  G  sex stratification                             forest
  H  stability summary (R24) + note strip           forest + text axes

Data: outputs/99_repro/lead_check/*.tsv (authoritative) and
outputs/03_metabolomics/confirmed/sex_stratified_hits_confirmed.tsv.
No statistics are computed here; the script only reads result tables and draws.

Number provenance is written to outputs/03_metabolomics/fig3/fig3_numbers.tsv.
Panel-A per-exposure mean percentiles for ln(HDL-C)/ln(TG)/non-HDL-C exist only
in the R20 table of 04_lead_verification_log.md (never saved as TSV); the
ln(TG/HDL-C) entry is cross-checked against ether_definition_sensitivity.tsv
(set A row 0.9045 -> displayed 0.905).

Wording (C14.3): association/enrichment/graded relationship only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # this release/
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "utils"))

import calib  # noqa: E402
import components as C  # noqa: E402
import paths  # noqa: E402
import repro  # noqa: E402
import style  # noqa: E402

LEAD = ROOT / "outputs" / "99_repro" / "lead_check"
REVIEW = ROOT / "outputs" / "05_review_response"  # expert-review Batch B layer
CONF = ROOT / "outputs" / "03_metabolomics" / "confirmed"
FIG_DIR = paths.figure_dir(3)
PANEL_DIR = FIG_DIR / "panels"
NUM_DIR = paths.out(layer="metabolomics", subdir="fig3")

BLUE = style.GROUP_COLOR["NL"]          # enriched / ether side
VERM = style.GROUP_COLOR["DL"]
GREY = style.GREY
INK = style.INK

# R20 per-exposure mean percentiles (plasmenyl-39 recipe; log-provenance only)
R20 = {
    "ln(HDL-C)":   dict(mean_pctile=0.884, mwu_p=4.94e-18),
    "ln(TG)":      dict(mean_pctile=0.877, mwu_p=1.99e-17),
    "ln(TG/HDL-C)": dict(mean_pctile=0.905, mwu_p=8.65e-20),
    "non-HDL-C":   dict(mean_pctile=0.383, mwu_p=0.996),
}


def _pstr(p: float) -> str:
    """Format a p value for a figure annotation."""
    return f"{p:.3f}" if p >= 0.005 else f"{p:.1e}"


# --------------------------------------------------------------- data loading
def collect() -> dict:
    d = {}

    defs = pd.read_csv(LEAD / "ether_definition_sensitivity.tsv", sep="\t")
    row_a = defs.iloc[0]
    row_b = defs.iloc[1]
    assert str(row_a["set"]).startswith("A "), "set A must be the first row"
    assert str(row_b["set"]).startswith("B "), "set B must be the second row"
    # R20 log row 3 (0.905, p=8.65e-20) == TSV set A (0.9045, 8.649e-20)
    assert abs(float(row_a["mean_pctile"]) - 0.9045) < 1e-9
    assert abs(float(row_a["mean_pctile"]) - R20["ln(TG/HDL-C)"]["mean_pctile"]) < 0.001
    assert abs(float(row_b["mean_pctile"]) - 0.9058) < 1e-9
    d["defs"] = defs

    # Abundance-matched null: the expert-review rerun (Batch B, B1) raised the draw
    # count from 2,000 to 20,000 and is the interval/tier of record here; the lead
    # 2,000-draw table is kept and cross-checked so the two cannot drift apart.
    b1 = pd.read_csv(REVIEW / "B1_matched_null_20000.tsv", sep="\t")
    b1r = b1[(b1["feature_set"] == "ether_41")
             & (b1["exposure"] == "ln_TG_HDLC_ratio")].iloc[0]
    assert int(b1r["n_draw"]) == 20000
    assert abs(float(b1r["observed_median_absbeta"]) - 0.5911) < 1e-3
    lead_m = pd.read_csv(LEAD / "ether_abundance_matched_null.tsv", sep="\t").iloc[0]
    assert abs(float(lead_m["observed_median_absbeta"])
               - float(b1r["observed_median_absbeta"])) < 1e-3, \
        "lead 2,000-draw and B1 20,000-draw observed statistics must agree"
    assert float(b1r["empirical_p"]) < 1e-4
    d["matched"] = b1r
    d["matched_lead"] = lead_m

    chem = pd.read_csv(LEAD / "ether_by_chemical_class.tsv", sep="\t")
    pc = chem[chem["parent_class"] == "PC"].iloc[0]
    other = chem[chem["parent_class"] != "PC"].iloc[0]
    ratio_pc = float(pc["median_absbeta_plasmenyl"]) / float(pc["median_absbeta_non"])
    assert abs(ratio_pc - 4.62) < 0.05
    assert float(pc["mwu_pl_vs_non"]) < 1e-9
    d["pc"] = pc
    d["other"] = other

    q = pd.read_csv(LEAD / "ether_abundance_quintile.tsv", sep="\t").sort_values(
        "abundance_quintile")
    q3, q4, q5 = (q.iloc[i] for i in (2, 3, 4))
    assert float(q5["median_absbeta_ether"]) > float(q4["median_absbeta_ether"]) > \
        float(q3["median_absbeta_ether"])
    assert int(q5["n_ether"]) == 22
    d["quintile"] = q

    t = pd.read_csv(LEAD / "ether_score_tertiles.tsv", sep="\t")
    assert set(t["subset"]) == {"all", "NL only", "DL only"}
    for _, r in t.iterrows():  # monotone decreasing T1 > T2 > T3 in every stratum
        assert float(r["T1"]) > float(r["T2"]) > float(r["T3"])
        assert float(r["kruskal_p"]) < 1e-3
    d["tertiles"] = t

    sex = pd.read_csv(LEAD / "ether_score_by_sex.tsv", sep="\t")
    assert set(sex["subset"]) == {"all", "women", "men"}
    women = float(sex.loc[sex["subset"] == "women", "partial_rho"].iloc[0])
    men = float(sex.loc[sex["subset"] == "men", "partial_rho"].iloc[0])
    assert women < 0 and men < 0  # same direction in both sexes
    d["sex"] = sex

    hits = pd.read_csv(CONF / "sex_stratified_hits_confirmed.tsv", sep="\t")
    hw = hits[(hits["mode"] == "POS") & (hits["stratum"] == "female")
              & (hits["exposure"] == "ln_TG_HDL_ratio")]
    hm = hits[(hits["mode"] == "POS") & (hits["stratum"] == "male")
              & (hits["exposure"] == "ln_TG_HDL_ratio")]
    n_w, n_m = len(hw), len(hm)
    assert n_w == 6 and n_m == 1, f"expected 6 female / 1 male hits, got {n_w}/{n_m}"
    q_w = float(hw["q"].min())
    q_m = float(hm["q"].min())
    d["hits"] = dict(n_w=n_w, n_m=n_m, q_w=q_w, q_m=q_m)

    # ratio interval: feature-level jackknife of record is the Batch-B delete-one
    # recomputation (4.42 [4.39, 4.63]); the frozen 117-fold [2.37, 6.82] could not
    # be reproduced and is no longer cited anywhere.
    ri_b1 = pd.read_csv(REVIEW / "B1_ratio_interval.tsv", sep="\t")
    jk = ri_b1[ri_b1["method"] == "jackknife_delete_one_feature"].iloc[0]
    norm = ri_b1[ri_b1["method"] == "normal_approximation"].iloc[0]
    assert int(jk["n_folds"]) == 41
    assert abs(float(jk["point"]) - 4.42) < 0.01
    d["ratio_jk"] = jk
    d["ratio_norm"] = norm

    ri = pd.read_csv(LEAD / "ether_stability_ratio_intervals.tsv", sep="\t")
    jack = ri[(ri["stat"] == "med|beta| ratio (primary)")
              & (ri["interval"] == "jackknife95")].iloc[0]
    boot = ri[(ri["stat"] == "med|beta| ratio (primary)")
              & (ri["interval"].str.startswith("bootstrap95"))].iloc[0]
    assert float(jack["lo"]) > 1.0 and float(boot["lo"]) > 1.0
    assert abs(float(jack["point"]) - 4.592) < 0.01
    d["jack"], d["boot"] = jack, boot

    loo = pd.read_csv(LEAD / "ether_stability_leave_one_out_summary.tsv", sep="\t")
    mp = loo[loo["metric"] == "mean_pctile"].iloc[0]
    worst = loo[loo["metric"] == "mwu_p_max_over_41_drops"].iloc[0]
    d["loo_pctile"] = (float(mp["min"]), float(mp["max"]))
    d["loo_worst_p"] = float(worst["max"])

    sh = pd.read_csv(LEAD / "ether_stability_splithalf_summary.tsv", sep="\t").iloc[0]
    d["sh"] = sh
    assert int(sh["n_tests"]) == 400
    # lead is authoritative: 99.75% of 400 = 399 (confirmed twin is seed variation)
    n_sig = float(sh["pct_tests_p_lt_05"]) * int(sh["n_tests"])
    assert abs(n_sig - 399.0) < 0.5

    bs = pd.read_csv(LEAD / "ether_stability_bootstrap_summary.tsv", sep="\t").iloc[0]
    assert abs(float(bs["boot_ci_lo"]) - float(boot["lo"])) < 1e-9
    assert abs(float(bs["boot_ci_hi"]) - float(boot["hi"])) < 1e-9
    d["boot_median"] = float(bs["boot_median"])

    return d


# --------------------------------------------------------------- panel helpers
def _mm(ax, dx, dy):
    """Offset helper: data-independent placement is done via axes fraction."""
    return dx, dy


# ------------------------------------------------------------------- panels
def panel_a(ax, d):
    """A - rank enrichment across four exposure axes."""
    order = ["ln(HDL-C)", "ln(TG)", "ln(TG/HDL-C)", "non-HDL-C"]
    df = pd.DataFrame({
        "x": order,
        "mean": [R20[k]["mean_pctile"] for k in order],
        "filled": [True] * 4,
    })
    colors = {k: (GREY if k == "non-HDL-C" else BLUE) for k in order}
    fig = C.bar_with_error_and_n(
        ax, df, x_col="x", mean_col="mean", colors=colors,
        annotate_values=True, value_fmt="%.3f", width=0.55,
        ytitle="mean percentile of $|\\beta|$", ygrid=False)
    ax.axhline(0.5, color=style.REF_LINE, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(3.45, 0.515, "expectation 0.5", ha="right", va="bottom",
            fontsize=5, color=style.REF_LINE)
    for i, k in enumerate(order):
        ax.text(i, R20[k]["mean_pctile"] + 0.045, "p = " + _pstr(R20[k]["mwu_p"]),
                ha="center", va="bottom", fontsize=5.5, color=INK)
    return fig


def panel_b(ax, d):
    """B - ether-definition sensitivity, sets A-G (dot rows)."""
    defs = d["defs"]
    short = {
        "A": "plasmenyl only", "B": "ether (P- + alkyl)", "C": "ether minus PE",
        "D": "all PC", "E": "plasmenyl PC", "F": "other lipids",
        "G": "non-lipid",
    }
    rows = []
    for _, r in defs.iterrows():
        letter = str(r["set"])[0]
        rows.append(dict(
            label=f"{letter} {short[letter]} (n={int(r['n_set'])}) · p = {_pstr(r['mwu_p'])}",
            estimate=float(r["mean_pctile"]), lo=float(r["mean_pctile"]),
            hi=float(r["mean_pctile"]), letter=letter))
    df = pd.DataFrame(rows)
    fig = C.forest(ax, df, ref=0.5, xlim=(0.0, 1.02), label_size=6.0,
                   xtitle="mean percentile of $|\\beta|$")
    # t13 I-06: the long x-label spilled the canvas by 1.6 pt; the 0.5-line
    # meaning now lives in this in-plot note (shortened per audit option a)
    ax.text(0.02, 0.98, "dashed: 0.5 = expectation", transform=ax.transAxes,
            ha="left", va="top", fontsize=5.5, color=style.REF_LINE)
    # highlight set B (the locked primary definition); grey the structural negatives
    lines = ax.lines
    for i, letter in enumerate(df["letter"]):
        y = len(df) - 1 - i
        if letter == "B":
            ax.plot([float(df.loc[i, "estimate"])], [y],
                    marker="o", ms=6.2, mfc="none", mec=style.BLACK,
                    mew=0.8, zorder=6, clip_on=False)
        elif letter in ("F", "G"):
            # rows F (y=1) / G (y=0) of the single errorbar container
            cont = ax.containers[0]
            data_line = cont[0]
            want = 1.0 if letter == "F" else 0.0
            want_idx = int(np.where(np.asarray(
                data_line.get_ydata(), dtype=float) == want)[0][0])
            # markers: draw only the F/G row (markevery suppresses the rest)
            if letter == "F":
                data_line.set_markevery([want_idx])
            else:  # G overwrites F's index -> keep both rows' indices instead
                cur = data_line.get_markevery()
                cur = cur if isinstance(cur, list) else []
                data_line.set_markevery(sorted(cur + [want_idx]))
            data_line.set_markerfacecolor(GREY)
            data_line.set_markeredgecolor(GREY)
            # caps at this row
            for cap in cont[1] + cont[2]:
                yd = np.asarray(cap.get_ydata(), dtype=float) \
                    if hasattr(cap, "get_ydata") else None
                if yd is not None and yd.size and np.all(yd == want):
                    cap.set_color(GREY)
            # stem (LineCollection) covering only this row
            for coll in cont[2]:
                segs = coll.get_segments()
                keep = [s for s in segs
                        if abs(s[0][1] - want) < 1e-9 and abs(s[1][1] - want) < 1e-9]
                if len(keep) == 1:
                    coll.set_segments(keep)
                    coll.set_color(GREY)
    return fig


def panel_c(ax, d):
    """C - observed ether median |B| vs the 20,000-draw abundance-matched null."""
    m = d["matched"]
    df = pd.DataFrame({
        "label": ["Observed ether set (n=41)", "Abundance-matched null (20,000 draws)"],
        "estimate": [float(m["observed_median_absbeta"]), float(m["null_median"])],
        "lo": [float(m["observed_median_absbeta"]), float(m["null_p025"])],
        "hi": [float(m["observed_median_absbeta"]), float(m["null_p975"])],
    })
    fig = C.forest(ax, df, ref=float(m["null_median"]), xlim=(0.0, 0.72),
                   label_size=6.0, xtitle="median $|\\beta|$ (ether features)")
    ax.text(0.97, 0.95,
            f"fold {float(m['fold_over_null']):.2f} · p = {_pstr(float(m['empirical_p']))}",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color=INK)
    ax.text(float(m["null_median"]), 0.42, "null median", ha="center", va="bottom",
            fontsize=5, color=style.REF_LINE)
    return fig


def panel_d(ax, d):
    """D - within-chemical-class contrast: plasmenyl vs non-plasmenyl PC."""
    pc, other = d["pc"], d["other"]
    df = pd.DataFrame({
        "x": ["PC plasmenyl", "PC non-plasmenyl", "other lipids"],
        "mean": [float(pc["median_absbeta_plasmenyl"]),
                 float(pc["median_absbeta_non"]),
                 float(other["median_absbeta"])],
        "n": [int(pc["n_plasmenyl"]), int(pc["n_non_plasmenyl"]), int(other["n"])],
        "filled": [True, False, False],
    })
    colors = {"PC plasmenyl": BLUE, "PC non-plasmenyl": GREY, "other lipids": GREY}
    fig = C.bar_with_error_and_n(
        ax, df, colors=colors, annotate_values=True, value_fmt="%.2f",
        ytitle="median $|\\beta|$\nwith ln(TG/HDL-C)")
    # note moved below the y-axis top (t13 fix batch: at cell height 52 mm the
    # old top-left anchor collided with the composite letter 'D')
    jk = d["ratio_jk"]
    ax.text(0.97, 0.97,
            f"PC: 4.6× (MWU p = 9.0e-10)\nratio 4.42, feature-level 95% CI "
            f"[{float(jk['ci_low']):.2f}, {float(jk['ci_high']):.2f}]",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color=INK)
    return fig


def panel_e(ax, d):
    """E - dose-response across ether-abundance quintiles."""
    q = d["quintile"]
    order = [f"Q{i}" for i in range(1, 6)]
    mean = [float(r["median_absbeta_ether"]) if pd.notna(r["median_absbeta_ether"])
            else np.nan for _, r in q.iterrows()]
    n = [int(r["n_ether"]) for _, r in q.iterrows()]
    df = pd.DataFrame({"x": order, "mean": mean, "n": n, "filled": [True] * 5})
    fig = C.bar_with_error_and_n(
        ax, df, colors={k: BLUE for k in order},
        xtitle="plasma ether-lipid abundance quintile",
        ytitle="median $|\\beta|$ (ether features)")
    ylim = ax.get_ylim()
    for i, (_, r) in enumerate(q.iterrows()):
        m, p = r["median_absbeta_ether"], r["mwu_p"]
        if pd.notna(m):
            ax.text(i, m / 2.0, "%.2f" % m, ha="center", va="center",
                    fontsize=5.5, color=style.segment_text_color(True))
            ax.text(i, m + (ylim[1] - ylim[0]) * 0.02, "p = " + _pstr(p),
                    ha="center", va="bottom", fontsize=5.5, color=INK)
        else:
            ax.text(i, (ylim[1] - ylim[0]) * 0.03,
                    "no ether lipid" if int(r["n_ether"]) == 0 else "n too small",
                    ha="center", va="bottom", fontsize=5, color=style.REF_LINE)
    return fig


def panel_f(ax, d):
    """F - ether score across exposure tertiles, all / NL / DL."""
    t = d["tertiles"]
    tmap = {"all": ("all", style.BLACK), "NL only": ("NL", style.GROUP_COLOR["NL"]),
            "DL only": ("DL", style.GROUP_COLOR["DL"])}
    rows = []
    for _, r in t.iterrows():
        tag, _col = tmap[str(r["subset"])]
        for tt in ("T1", "T2", "T3"):
            rows.append(dict(x=f"{tag} {tt}", mean=float(r[tt]), filled=True))
    df = pd.DataFrame(rows)
    colors = {f"{tag} {tt}": col for k, (tag, col) in tmap.items() for tt in ("T1", "T2", "T3")}
    fig = C.bar_with_error_and_n(
        ax, df, colors=colors, ylim=(-0.62, 0.55),
        brackets=[(0, 2, "K-W p = 3.2e-07"), (3, 5, "p = 9.1e-04"), (6, 8, "p = 4.8e-04")],
        ytitle="ether score (tertile mean)")
    ax.set_xticklabels([s.get_text() for s in ax.get_xticklabels()],
                       rotation=30, ha="right", fontsize=6)
    ax.text(0.02, 0.03, "n = 117 (all) · 78 (NL) · 39 (DL)",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=5,
            color=style.REF_LINE)
    return fig


def panel_g(ax, d):
    """G - sex stratification of the ether-score association."""
    sex = d["sex"]
    order = ["all", "women", "men"]
    nm = {"all": "All", "women": "Women", "men": "Men"}
    rows = []
    for k in order:
        r = sex[sex["subset"] == k].iloc[0]
        rho = float(r["partial_rho"])
        rows.append(dict(label=f"{nm[k]} (n={int(r['n'])})", estimate=rho,
                         lo=rho, hi=rho))
    df = pd.DataFrame(rows)
    fig = C.forest(ax, df, ref=0.0, xlim=(-0.75, 0.25), label_size=6.0,
                   xtitle="partial $\\rho$: ether score vs ln(TG/HDL-C)")
    h = d["hits"]
    ax.text(0.97, 0.95, f"Women: {h['n_w']}/586 q<0.05 (min q = {h['q_w']:.3f})",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color=INK)
    ax.text(0.97, 0.85, f"Men: {h['n_m']}/586 q<0.05 (q = {h['q_m']:.3f})",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color=INK)
    ax.text(0.97, 0.75, "consistent in both sexes (interaction terms null)",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color=INK)
    return fig


def panel_h(ax, d):
    """H - stability of the ether-vs-non-ether ratio + note strip.

    Three intervals, deliberately not interchangeable (Batch B, B1):
      * delete-one-ether-feature jackknife percentile, 4.42 [4.39, 4.63] - the
        quoted, *feature-level* interval: does the ratio survive dropping any
        single ether feature?
      * normal approximation, 4.59 [3.12, 6.06] - the wide population-scale
        alternative, shown for reference;
      * participant bootstrap, 3.15 [1.99, 4.17] - biased (-31%) because
        resampling inflates the non-ether median faster than the ether median;
        drawn grey, as a transparency check only.
    The frozen 117-fold [2.37, 6.82] could not be reproduced by either
    recomputation and is no longer cited anywhere.
    """
    jk, norm = d["ratio_jk"], d["ratio_norm"]
    boot = d["boot"]
    bm = d["boot_median"]
    df = pd.DataFrame({
        "label": ["Jackknife, 41 folds — quoted",
                  "Normal approx., 41 folds",
                  "Bootstrap — transparency only"],
        "estimate": [float(jk["point"]), float(norm["point"]), bm],
        "lo": [float(jk["ci_low"]), float(norm["ci_low"]), float(boot["lo"])],
        "hi": [float(jk["ci_high"]), float(norm["ci_high"]), float(boot["hi"])],
    })
    fig = C.forest(ax, df, ref=1.0, xlim=(0.0, 8.6), label_size=5.6,
                   xtitle="median-$|\\beta|$ ratio, ether vs non-ether")
    # forest() draws every row with ONE marker Line2D, so colouring the
    # bootstrap row needs markevery: keep markers on the two quoted rows and
    # draw the grey bootstrap marker separately (the caps are already greyed by
    # the loop over y == 0).
    cont = ax.containers[0]
    data_line = cont[0]
    ys = np.asarray(data_line.get_ydata(), dtype=float)
    keep = [int(i) for i, v in enumerate(ys) if v != 0.0]
    data_line.set_markevery(keep)
    ax.plot([bm], [0.0], marker="o", ms=3.2, mfc=GREY, mec=style.BLACK,
            mew=0.25, ls="none", zorder=4)
    for ln in ax.lines:
        yd = np.asarray(ln.get_ydata(), dtype=float)
        if yd.size and np.all(yd == 0):
            ln.set_color(GREY)
    # note strip (axis-off axes under the forest); t13 audit_05: footer text
    # must be >= 5 pt (was 4.8) -> widened strip absorbs the longer lines
    f = ax.figure
    notes = C.fill(f, 34, 2, 46.5, 10.5, 83, 45)
    notes.axis("off")
    lo, hi = d["loo_pctile"]
    lines = [
        f"LOO: pctile {lo:.3f}–{hi:.3f}; worst MWU p = {d['loo_worst_p']:.1e}",
        f"Split-half: 399/400 p<0.05; median pctile {float(d['sh']['pctile_median']):.3f}",
        "n = 117 (delete-1)",
    ]
    for i, s in enumerate(lines):
        notes.text(0.0, 0.62 - i * 0.30, s, transform=notes.transAxes,
                   ha="left", va="top", fontsize=5.0, color=INK)
    return fig


# ------------------------------------------------------------------ assembly
# Per-panel cell heights (2026-11-12 compaction): dense rows keep 52 mm, the
# sparse rows (C/D: 2-3 bars; G/H: 2-3 forest rows + note strip) shrink so the
# content fills its cell instead of floating in blank canvas.
PANELS = [
    ("A", "Fig3_A_rank_enrichment", panel_a, dict(left_mm=13, right_mm=2.5,
                                                  bottom_mm=13, top_mm=3), 52.0),
    ("B", "Fig3_B_definition_sensitivity", panel_b, dict(left_mm=42, right_mm=2.5,
                                                         bottom_mm=13, top_mm=3), 52.0),
    ("C", "Fig3_C_abundance_matched_null", panel_c, dict(left_mm=42, right_mm=2.5,
                                                         bottom_mm=13, top_mm=3), 47.0),
    ("D", "Fig3_D_within_class", panel_d, dict(left_mm=15, right_mm=2.5,
                                               bottom_mm=15, top_mm=3), 47.0),
    ("E", "Fig3_E_abundance_quintile", panel_e, dict(left_mm=13, right_mm=2.5,
                                                     bottom_mm=15, top_mm=3), 52.0),
    ("F", "Fig3_F_ether_score_tertiles", panel_f, dict(left_mm=13, right_mm=2.5,
                                                       bottom_mm=16, top_mm=3), 52.0),
    ("G", "Fig3_G_sex_stratified", panel_g, dict(left_mm=20, right_mm=2.5,
                                                 bottom_mm=13, top_mm=3), 45.0),
    ("H", "Fig3_H_stability_summary", panel_h, dict(left_mm=40, right_mm=2.5,
                                                    bottom_mm=18, top_mm=3), 45.0),
]


def numbers_table(d) -> pd.DataFrame:
    rows = []
    add = lambda panel, item, value, source, note="": rows.append(
        dict(panel=panel, item=item, value=value, source=source, note=note))
    for k in ("ln(HDL-C)", "ln(TG)"):
        add("A", f"mean_pctile {k}", R20[k]["mean_pctile"],
            "04_lead_verification_log.md R20 table",
            "not saved as TSV; plasmenyl-39 recipe")
        add("A", f"mwu_p {k}", R20[k]["mwu_p"], "04_lead_verification_log.md R20 table")
    add("A", "mean_pctile ln(TG/HDL-C)", 0.905,
        "99_repro/lead_check/ether_definition_sensitivity.tsv set A mean_pctile (0.9045)",
        "displayed rounded to 3 dp; equals R20 row 3")
    add("A", "mwu_p ln(TG/HDL-C)", 8.65e-20,
        "ether_definition_sensitivity.tsv set A mwu_p (8.649e-20)", "")
    add("A", "mean_pctile non-HDL-C", 0.383, "04_lead_verification_log.md R20 table",
        "not saved as TSV")
    add("A", "mwu_p non-HDL-C", 0.996, "04_lead_verification_log.md R20 table")
    for _, r in d["defs"].iterrows():
        add("B", f"mean_pctile set {str(r['set'])[0]}", float(r["mean_pctile"]),
            "ether_definition_sensitivity.tsv", f"n_set={int(r['n_set'])}")
        add("B", f"mwu_p set {str(r['set'])[0]}", float(r["mwu_p"]),
            "ether_definition_sensitivity.tsv", "")
    m = d["matched"]
    add("C", "observed_median_absbeta", float(m["observed_median_absbeta"]),
        "B1_matched_null_20000.tsv", f"n={int(m['n'])}; n_set={int(m['n_set'])}")
    add("C", "null_median", float(m["null_median"]), "B1_matched_null_20000.tsv",
        f"95% [{float(m['null_p025']):.4f}, {float(m['null_p975']):.4f}]")
    add("C", "fold_over_null", float(m["fold_over_null"]),
        "B1_matched_null_20000.tsv",
        f"empirical_p={float(m['empirical_p']):.2e}; n_draw={int(m['n_draw'])}; "
        f"match_tol={float(m['match_tol'])}")
    add("C", "lead_2000draw_ratio", float(d["matched_lead"]["ratio"]),
        "ether_abundance_matched_null.tsv",
        f"cross-check only: 2,000 draws, null_mean {float(d['matched_lead']['null_mean']):.4f}")
    pc, other = d["pc"], d["other"]
    add("D", "median_absbeta_plasmenyl_PC", float(pc["median_absbeta_plasmenyl"]),
        "ether_by_chemical_class.tsv", f"n={int(pc['n_plasmenyl'])}")
    add("D", "median_absbeta_non_PC", float(pc["median_absbeta_non"]),
        "ether_by_chemical_class.tsv", f"n={int(pc['n_non_plasmenyl'])}")
    add("D", "median_absbeta_other", float(other["median_absbeta"]),
        "ether_by_chemical_class.tsv", f"n={int(other['n'])}")
    add("D", "mwu_pl_vs_non_PC", float(pc["mwu_pl_vs_non"]), "ether_by_chemical_class.tsv", "")
    for _, r in d["quintile"].iterrows():
        v = r["median_absbeta_ether"]
        add("E", f"median_absbeta_ether Q{int(r['abundance_quintile'])}",
            float(v) if pd.notna(v) else "NA", "ether_abundance_quintile.tsv",
            f"n_ether={int(r['n_ether'])}; mwu_p={r['mwu_p']}")
    for _, r in d["tertiles"].iterrows():
        add("F", f"T1/T2/T3 {str(r['subset'])}",
            f"{float(r['T1']):.4f}/{float(r['T2']):.4f}/{float(r['T3']):.4f}",
            "ether_score_tertiles.tsv", f"kruskal_p={float(r['kruskal_p']):.2e}")
    for _, r in d["sex"].iterrows():
        add("G", f"partial_rho {str(r['subset'])}", float(r["partial_rho"]),
            "ether_score_by_sex.tsv", f"p={float(r['p']):.2e}; n={int(r['n'])}")
    h = d["hits"]
    add("G", "n_hits_women", h["n_w"], "sex_stratified_hits_confirmed.tsv",
        f"min q={h['q_w']:.4f}")
    add("G", "n_hits_men", h["n_m"], "sex_stratified_hits_confirmed.tsv",
        f"min q={h['q_m']:.4f}")
    jk, norm, boot = d["ratio_jk"], d["ratio_norm"], d["boot"]
    add("H", "ratio_quote_point", float(jk["point"]),
        "B1_ratio_interval.tsv", "delete-one-ether-feature jackknife, 41 folds")
    add("H", "ratio_quote_ci", f"[{float(jk['ci_low']):.3f}, {float(jk['ci_high']):.3f}]",
        "B1_ratio_interval.tsv",
        "FEATURE-LEVEL interval: does the ratio survive dropping any single ether "
        "feature? Not a population CI")
    add("H", "ratio_normal_approx", float(norm["point"]),
        "B1_ratio_interval.tsv",
        f"95% [{float(norm['ci_low']):.3f}, {float(norm['ci_high']):.3f}]; "
        f"se {float(norm['se']):.3f}; wide alternative")
    add("H", "ratio_frozen_lead_row", f"{float(d['jack']['point']):.3f}",
        "ether_stability_ratio_intervals.tsv",
        f"95% [{float(d['jack']['lo']):.3f}, {float(d['jack']['hi']):.3f}] - "
        "NOT reproducible by either recomputation; no longer cited")
    add("H", "bootstrap_ratio_point", float(boot["point"]),
        "ether_stability_ratio_intervals.tsv",
        f"95% [{float(boot['lo']):.3f}, {float(boot['hi']):.3f}]; biased, "
        f"transparency only (B1 relative bias {float(3.15-4.42)/4.42*100:.0f}%)")
    add("H", "loo_mean_pctile_range", f"{d['loo_pctile'][0]:.4f}-{d['loo_pctile'][1]:.4f}",
        "ether_stability_leave_one_out_summary.tsv",
        f"worst MWU p={d['loo_worst_p']:.1e}")
    add("H", "splithalf_tests_p_lt_05", f"{float(d['sh']['pct_tests_p_lt_05'])*400:.0f}/400",
        "ether_stability_splithalf_summary.tsv",
        f"median percentile {float(d['sh']['pctile_median']):.4f}")
    # --- layout / fix-batch provenance rows (t13 fix batch; append-only) ---
    add("layout", "panel_cell_mm", "83x52/47/52/45 (row-varied)",
        "fig3_ether_axis.py PANELS",
        "t13 fix batch: 56->52; 2026-11-12: sparse rows C/D->47, G/H->45; "
        "composite 170x208 mm")
    add("layout", "composite_page_mm", "170x208",
        "calib.audit_pdf expect_w/h", "was 170x236, then 170x220 (t13)")
    add("layout", "row_col_gap_mm", f"{style.ROW_GAP_MM}/{style.COL_GAP_MM}",
        "style.ROW_GAP_MM/COL_GAP_MM", "unchanged")
    add("layout", "B_xlabel_text", "mean percentile of |beta|",
        "fig3_ether_axis.py panel_b",
        "t13 I-06: '(0.5 = expectation)' moved into in-plot note (5.5 pt, "
        "dashed: 0.5 = expectation); long label spilled canvas by 1.6 pt")
    add("layout", "H_notes_font_pt", 5.0,
        "fig3_ether_axis.py panel_h",
        "t13 audit_05 min_font>=5: was 4.8; strip widened 40->46.5 mm")
    return pd.DataFrame(rows)


def main() -> int:
    style.apply_style()
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    NUM_DIR.mkdir(parents=True, exist_ok=True)

    d = collect()

    rec = repro.start_run(script=__file__, output_dir=str(
        ROOT / "outputs" / "99_repro" / "fig3_ether_axis"),
        note="Figure 3 ether-lipid axis: 8 panels from lead_check + confirmed tables")

    made = []
    rows = []
    # row-varied cell heights (2026-11-12: dense rows 52, sparse rows 47/45;
    # composite 170x208 mm; panel aspects 1.60/1.77/1.60/1.84 in qa [1.2, 2.0])
    for row_i, chunk in enumerate((PANELS[0:2], PANELS[2:4], PANELS[4:6], PANELS[6:8])):
        prow = []
        for letter, name, fn, margins, cell_h in chunk:
            f = C.panel(fn, d, width_mm=83, height_mm=cell_h, **margins)
            l, b, r, t = style.layout_overflow_mm(f)
            assert max(l, b, r, t) <= 0.01, f"{name}: layout overflow {(l, b, r, t)}"
            pdf = style.save(f, PANEL_DIR, name, also_png=True, dpi_submit=600)
            rec.add_output(pdf, f"panel {letter}")
            for src in _inputs_of(letter):
                rec.add_input(src)
            prow.append((letter, name))
            made.append(name)
        rows.append(prow)

    comp = style.composite_panels(rows, FIG_DIR, "Fig3", row_gap=style.ROW_GAP_MM,
                                  col_gap=style.COL_GAP_MM, letter=True,
                                  align="left", panel_dir=PANEL_DIR,
                                  dpi_submit=600,
                                  meta_path=FIG_DIR / "Fig3_meta.json")
    rec.add_output(comp, "composite 170x208 mm, 4x2, row heights 52/47/52/45")
    made.append("Fig3.pdf")

    # audits: page size, bitmaps, fonts, letters
    problems = calib.audit_pdf(comp, expect_w_mm=170.0, expect_h_mm=208.0,
                               tol=0.15, expect_letters=list("ABCDEFGH"))
    assert problems["ok"], f"composite audit: {problems['problems']}"

    num = numbers_table(d)
    num_path = NUM_DIR / "fig3_numbers.tsv"
    num.to_csv(num_path, sep="\t", index=False)
    rec.add_output(num_path, "displayed-number provenance")

    repro.finish_run(rec)
    print(f"Figure 3 done: {comp}")
    print(f"numbers: {num_path}")
    return 0


def _inputs_of(letter: str):
    lead = {
        "A": ["ether_definition_sensitivity.tsv"],
        "B": ["ether_definition_sensitivity.tsv"],
        "C": ["B1_matched_null_20000.tsv", "ether_abundance_matched_null.tsv"],
        "D": ["ether_by_chemical_class.tsv"],
        "E": ["ether_abundance_quintile.tsv"],
        "F": ["ether_score_tertiles.tsv"],
        "G": ["ether_score_by_sex.tsv"],
        "H": ["B1_ratio_interval.tsv",
              "ether_stability_ratio_intervals.tsv",
              "ether_stability_leave_one_out_summary.tsv",
              "ether_stability_splithalf_summary.tsv"],
    }[letter]
    if letter in ("C", "H"):
        out = [str(REVIEW / f) if f.startswith("B1_") else str(LEAD / f)
               for f in lead]
    else:
        out = [str(LEAD / f) for f in lead]
    if letter == "G":
        out.append(str(CONF / "sex_stratified_hits_confirmed.tsv"))
    return out


if __name__ == "__main__":
    sys.exit(main())
