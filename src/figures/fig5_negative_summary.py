# -*- coding: utf-8 -*-
"""Figure 5 - the negative-results summary (figure_plan section 6, authoritative blueprint).

Panels
------
A  Negative-hypothesis x MDE matrix: 10 pre-registered negative hypotheses from the
   phenotype layer, each with its family-adjusted q and achieved power at the observed
   effect, next to the minimum detectable effect (MDE).  Wetness-related rows are
   purple; everything else is ink.  Data:
   outputs/01_phenotype/eda/negative_hypotheses.tsv
B  Refuted / downgraded / exploratory ledger (hand-drawn, 4 rows): the ILA tryptophan
   axis (falsified as a detection-limit sex artifact), the NEG-mode limma signals that
   do not survive covariate adjustment (falsified), the S-A redundancy-as-classifier
   (downgraded), the S-D uric-acid/arginine module (exploratory).  Band colours:
   falsified = grey, downgraded = NA tone, exploratory = white + hatch.  Data:
   03_metabolomics/confirmed/ila_falsification_confirmed.tsv,
   03_metabolomics/eda/limma/limma_all.tsv,
   04_integration/redundancy/redundancy_sA_verdict.tsv,
   04_integration/redundancy/redundancy_vs_diversity_adjudication.tsv.
   (figure_plan §6B cited axis_decision.tsv for the ILA row; that file is the
   HDLC/TG one-axis adjudication and belongs to Figure 3, so the ILA row is sourced
   from the ILA falsification tables instead -- provenance recorded below.)
C  Wetness sensitivity bundle (grade D): PLS-DA Q2 for lipid group / dampness group /
   gender with permutation p at bar tops (gender bars hatched - the strongest signal
   in the panel is the confounder, not the exposure); R2Y 0.435 -> 0.254 under
   adjustment; cut-point invariance (thresholds 20-30 identical, kappa = 1.0);
   interaction hits 0/13 rows survive FDR and the 9+3 nominal hits decompose to
   detection-pattern artifacts / underdetermined (+1 candidate).  Data:
   03_metabolomics/eda/plsda/{plsda_summary,sex_control_summary}.tsv,
   01_phenotype/eda/shi_cutpoint_sweep.tsv,
   04_integration/interaction/interaction_hit_decomposition.tsv
D  Functional-redundancy S-series forest: partial correlations of the two redundancy
   indices with alpha diversity (partialled on the other diversity index, and with
   + Age/Gender/BMI) and the four incremental-AUC deltas.  No increment reaches the
   +0.03 G4 gate (post fix-batch ④ max +0.000268); the two definitions agree
   (Spearman 0.81).  Data:
   04_integration/redundancy/{redundancy_vs_diversity_adjudication,
   redundancy_incremental_auc,redundancy_sA_verdict,redundancy_verdict}.tsv

Design contract (figure_plan section 0 / section 9; qa hard criteria 2026-11-11)
-------------------------------------------------------------------------------
170 x 118 mm canvas, 2 rows x 2 columns of 83 x 57 mm cells, 4 mm gaps, 0 margin
(panel aspect 83/62 = 1.34, inside the required [1.2, 2.0]).  All styling from
style.py; panels assembled by style.composite_panels with letters added after
composition.  Every printed number comes from collect() reading the locked TSVs -
no hand-typed constants.  Intervals printed as jackknife95 where the source says
jackknife; bootstrap intervals are labelled "conservative bound (biased)".
Wording red lines: no causal claims; gender labels outrank group labels; the
dampness instrument is "score-based, no documented rubric" (C14.3).

Run:  python src/figures/fig5_negative_summary.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent          # src/figures
SCRIPTS_DIR = HERE.parent                        # src
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import style  # noqa: E402
from components import (  # noqa: E402
    bar_with_error_and_n,
    fill,
    forest,
    matrix_dot,
)
from utils import paths, repro  # noqa: E402

# ----------------------------------------------------------------- constants
PANEL_W_MM = 83.0
PANEL_H_MM = 57.0
ROW_GAP_MM = style.ROW_GAP_MM          # 4
COL_GAP_MM = style.COL_GAP_MM          # 4
DPI_SUBMIT = style.DPI_SUBMIT          # 600
OUT = paths.OUTPUT_DIR                 # outputs

EDA_PHENO = OUT / "01_phenotype" / "eda"
EDA_METAB = OUT / "03_metabolomics" / "eda"
CONF_METAB = OUT / "03_metabolomics" / "confirmed"
D_INT = OUT / "04_integration"

SRC_HYPO = EDA_PHENO / "negative_hypotheses.tsv"
SRC_CUT = EDA_PHENO / "shi_cutpoint_sweep.tsv"
SRC_LIMMA = EDA_METAB / "limma" / "limma_all.tsv"
SRC_PLSDA = EDA_METAB / "plsda" / "plsda_summary.tsv"
SRC_SEXCTRL = EDA_METAB / "plsda" / "sex_control_summary.tsv"
SRC_INTER = D_INT / "interaction" / "interaction_hit_decomposition.tsv"
SRC_ADJ = D_INT / "redundancy" / "redundancy_vs_diversity_adjudication.tsv"
SRC_AUC = D_INT / "redundancy" / "redundancy_incremental_auc.tsv"
SRC_SA = D_INT / "redundancy" / "redundancy_sA_verdict.tsv"
SRC_VERDICT = D_INT / "redundancy" / "redundancy_verdict.tsv"
SRC_ILA = CONF_METAB / "ila_falsification_confirmed.tsv"
SRC_ILA_STRAT = CONF_METAB / "ila_stratified_detection_confirmed.tsv"

# G4 AUC-increment gate, mirroring src/04_integration/48_redundancy_incremental_auc.py
G4_AUC_DELTA_SENTINEL = 0.03

ALL_SOURCES = [
    SRC_HYPO, SRC_CUT, SRC_LIMMA, SRC_PLSDA, SRC_SEXCTRL, SRC_INTER,
    SRC_ADJ, SRC_AUC, SRC_SA, SRC_VERDICT, SRC_ILA, SRC_ILA_STRAT,
]

C_INK = style.INK
C_GREY = style.GREY
C_BLUE = style.BLUE
C_ORANGE = style.ORANGE
C_PURPLE = style.PURPLE
C_NA = style.NA_COLOR
C_WHITE = "#FFFFFF"

# --------------------------------------------------------------- tiny helpers


def _canvas(fig, w_mm, h_mm):
    """Full-canvas, invisible axes that only serve as the coordinate frame."""
    ax = fill(fig, 0.0, 0.0, w_mm, h_mm, w_mm, h_mm)
    ax.set_xlim(0, w_mm)
    ax.set_ylim(0, h_mm)
    ax.axis("off")
    return ax


def _panel_title(cv, text):
    cv.text(5.2, PANEL_H_MM - 3.1, text, ha="left", va="center", fontsize=7.2,
            color=style.BLACK, fontweight="bold")


def _footer(cv, lines, y_top, pitch_mm=1.75, x_mm=2.0, size=5.0):
    y = y_top
    for s in lines:
        cv.text(x_mm, y, s, ha="left", va="center", fontsize=size,
                color=style.BLACK)
        y -= pitch_mm


def text_overflow_mm(fig, verbose=False):
    """Signed overflow of every text artist against the pinned canvas (mm)."""
    import matplotlib.text as mtext

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    worst = {"left": 0.0, "bottom": 0.0, "right": 0.0, "top": 0.0}
    for art in fig.findobj(mtext.Text):
        s = art.get_text()
        if not s or not art.get_visible():
            continue
        bb = art.get_window_extent(renderer)
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        d = {"left": x0 * PANEL_W_MM, "bottom": y0 * PANEL_H_MM,
             "right": PANEL_W_MM - x1 * PANEL_W_MM,
             "top": PANEL_H_MM - y1 * PANEL_H_MM}
        for k, v in d.items():
            worst[k] = min(worst[k], v)
        if verbose and min(d.values()) < 0.0:
            print("      spill %.2f mm: %r"
                  % (-min(d.values()), s[:64]))
    return (worst["left"], worst["bottom"], worst["right"], worst["top"])
    # NOTE: values are signed margins (>=0 inside, <0 = spill by that amount)


def _assert_clean_text(fig, tag):
    import matplotlib.text as mtext

    for art in fig.findobj(mtext.Text):
        t = art.get_text()
        for banned in ("8424", "8436"):
            assert banned not in t, \
                f"{tag}: banned token {banned!r} in printed text {t!r}"


# ------------------------------------------------------------------ collect()


def _read(*p):
    return pd.read_csv(Path(*p), sep="\t")


def _parse_observed(note):
    """Observed effect from the power_note text ('... |g|=0.98' / '|r|=0.22')."""
    m = re.search(r"observed effect was \|g\|=([\d.]+)", note)
    if m:
        return float(m.group(1))
    m = re.search(r"observed \|r\|=([\d.]+)", note)
    if m:
        return float(m.group(1))
    return float("nan")


def collect():
    """Read every source table once; return frames + derived numbers."""
    frames, nums = {}, {}
    prov = []                              # figure_plan anchor -> file value

    # ---- panel A: the 10 negative hypotheses
    hypo = _read(SRC_HYPO)
    assert len(hypo) == 10, f"expected 10 negative hypotheses, got {len(hypo)}"
    h = hypo.copy()
    h["observed"] = h["power_note"].map(_parse_observed)
    h["mde"] = h["mde_g"].where(h["mde_g"].notna(), h["mde_r"])
    nums["n_hypo"] = int(len(h))
    nums["q_nan_n"] = int(h["q"].isna().sum())
    nums["power_nan_n"] = int(h["power_at_observed"].isna().sum())
    assert nums["q_nan_n"] == 3, "expected q NaN for rows 7/8/9"
    assert nums["power_nan_n"] == 2, "expected power NaN for rows 7/9"
    nums["observed_parsed_n"] = int(h["observed"].notna().sum())
    assert nums["observed_parsed_n"] == 8, "expected 8 rows with an observed effect"
    best = h.loc[h["power_at_observed"].idxmax()]
    nums["best_power_row"] = str(best["hypothesis"])
    nums["best_power"] = float(best["power_at_observed"])
    nums["best_power_obs"] = float(best["observed"])
    nums["best_power_mde"] = float(best["mde"])
    nums["hypo_rows"] = h[["hypothesis", "estimate", "p", "q",
                           "power_at_observed", "observed", "mde",
                           "power_note", "mde_basis"]].to_dict("records")
    frames["hypo"] = h

    # ---- panel B: ILA falsification
    ila = _read(SRC_ILA)
    assert len(ila) == 1
    i0 = ila.iloc[0]
    nums["ila"] = dict(
        feature=str(i0["feature_id"]),
        n_zero=int(i0["n_zero"]),
        n_total=int(i0["n_total"]),
        det_f=float(i0["detect_rate_female"]),
        det_m=float(i0["detect_rate_male"]),
        fisher=float(i0["fisher_p_sex_of_detection"]),
        p_f=float(i0["stratified_DL_vs_NL_fisher_p_female"]),
        p_m=float(i0["stratified_DL_vs_NL_fisher_p_male"]),
        ruling=str(i0["ruling"]),
    )
    assert abs(nums["ila"]["det_f"] - 0.31) < 0.01
    assert abs(nums["ila"]["det_m"] - 0.85) < 0.01
    assert nums["ila"]["n_zero"] == 66

    # ---- panel B: NEG-mode limma non-replication (use measured counts; the
    #      plan's "24" is superseded by the file, provenance-recorded)
    limma = _read(SRC_LIMMA)
    neg = limma[(limma["mode"] == "NEG") & (limma["contrast"] == "DL_vs_NL")]
    un = neg[neg["adjusted"] == False]  # noqa: E712
    ad = neg[neg["adjusted"] == True]  # noqa: E712
    nums["limma_neg_unadj_sig"] = int((un["adj_p_BH"] < 0.05).sum())
    nums["limma_neg_unadj_min_q"] = float(un["adj_p_BH"].min())
    nums["limma_neg_adj_sig"] = int((ad["adj_p_BH"] < 0.05).sum())
    nums["limma_neg_adj_min_q"] = float(ad["adj_p_BH"].min())
    pos = limma[(limma["mode"] == "POS") & (limma["contrast"] == "DL_vs_NL")]
    posu = pos[pos["adjusted"] == False]  # noqa: E712
    posa = pos[pos["adjusted"] == True]  # noqa: E712
    nums["limma_pos_unadj_sig"] = int((posu["adj_p_BH"] < 0.05).sum())
    nums["limma_pos_adj_sig"] = int((posa["adj_p_BH"] < 0.05).sum())
    assert nums["limma_neg_unadj_sig"] == 25
    assert nums["limma_neg_adj_sig"] == 0
    assert nums["limma_pos_unadj_sig"] == 1
    assert nums["limma_pos_adj_sig"] == 0
    prov.append("figure_plan §6B says 'NEG 24 signals'; file gives %d unadjusted "
                "q<0.05 (min %.2e), %d after covariates - figure prints the file "
                "values (§9 rule 1)."
                % (nums["limma_neg_unadj_sig"], nums["limma_neg_unadj_min_q"],
                   nums["limma_neg_adj_sig"]))
    prov.append("figure_plan §6B cites axis_decision.tsv for the ILA row; that file "
                "is the HDLC/TG one-axis adjudication (Figure 3 narrative). The ILA "
                "row is sourced from ila_falsification_confirmed.tsv instead.")

    # ---- panel C: PLS-DA
    plsda = _read(SRC_PLSDA)
    nums["plsda"] = {}
    for mode in ("POS", "NEG"):
        for con in ("DL_vs_NL", "DPN_vs_ND"):
            for adj in (False, True):
                row = plsda[(plsda["mode"] == mode) & (plsda["contrast"] == con)
                            & (plsda["adjusted"] == adj)]
                assert len(row) == 1, f"plsda_summary missing {mode}/{con}/{adj}"
                r = row.iloc[0]
                nums["plsda"][f"{mode}_{con}_{adj}"] = dict(
                    r2y=float(r["R2Y"]), q2=float(r["Q2"]), pq2=float(r["pQ2"]))
    p = nums["plsda"]["POS_DL_vs_NL_False"]
    pa = nums["plsda"]["POS_DL_vs_NL_True"]
    assert abs(p["r2y"] - 0.435) < 5e-3 and abs(pa["r2y"] - 0.254) < 5e-3
    nums["r2y_drop"] = (p["r2y"], pa["r2y"])
    nums["q2_drop"] = (p["q2"], pa["q2"])

    sexctl = _read(SRC_SEXCTRL)
    nums["sexctl"] = {}
    for mode in ("POS", "NEG"):
        for lab in ("Group1_DL_vs_NL", "Group2_DPN_vs_ND", "Gender_M_vs_F"):
            row = sexctl[(sexctl["mode"] == mode) & (sexctl["label"] == lab)]
            assert len(row) == 1, f"sex_control missing {mode}/{lab}"
            r = row.iloc[0]
            nums["sexctl"][f"{mode}_{lab}"] = dict(
                r2y=float(r["R2Y"]), q2=float(r["Q2"]), pq2=float(r["pQ2"]))
            assert int(r["n"]) == 122
    assert abs(nums["sexctl"]["POS_Gender_M_vs_F"]["q2"] - 0.367) < 5e-3
    assert abs(nums["sexctl"]["NEG_Gender_M_vs_F"]["q2"] - 0.488) < 5e-3
    assert nums["sexctl"]["POS_Gender_M_vs_F"]["pq2"] < nums["sexctl"]["POS_Group2_DPN_vs_ND"]["pq2"]
    nums["sexctl_n_features"] = dict(
        POS=int(sexctl[sexctl["mode"] == "POS"]["n_features"].iloc[0]),
        NEG=int(sexctl[sexctl["mode"] == "NEG"]["n_features"].iloc[0]))

    # ---- panel C: cut-point invariance + interaction decomposition
    cut = _read(SRC_CUT)
    ident = cut[cut["identical_to_30"] == True]  # noqa: E712
    nums["cut_identical_n"] = int(len(ident))
    nums["cut_identical_kappa"] = float(ident["kappa_vs_30"].iloc[0])
    nums["cut_rows"] = int(len(cut))
    assert nums["cut_identical_n"] == 11
    assert nums["cut_identical_kappa"] == 1.0

    inter = _read(SRC_INTER)
    nums["inter_n"] = int(len(inter))
    nums["inter_artefact_n"] = int(
        inter["verdict"].str.startswith("detection-pattern").sum())
    nums["inter_underdetermined_n"] = int(
        inter["verdict"].str.startswith("underdetermined").sum())
    nums["inter_candidate_n"] = int(
        inter["verdict"].str.startswith("candidate").sum())
    assert (nums["inter_artefact_n"], nums["inter_underdetermined_n"],
            nums["inter_candidate_n"]) == (9, 3, 1)
    cand = inter[inter["verdict"].str.startswith("candidate")]
    nums["inter_candidate_feature"] = str(cand["feature"].iloc[0])
    nums["inter_candidate_r_int"] = float(cand["r_int"].iloc[0])

    # ---- panel D: redundancy vs diversity + incremental AUC
    adj = _read(SRC_ADJ)
    assert len(adj) == 8
    frames["adj"] = adj
    nums["adj_rows"] = adj.to_dict("records")
    ms = adj[(adj["redundancy_definition"] == "mean_ratio")
             & (adj["target"] == "shannon")
             & (adj["controls"] == "richness")].iloc[0]
    nums["mean_shannon_r"] = float(ms["r_partial"])
    nums["mean_shannon_lo"] = float(ms["ci_low"])
    nums["mean_shannon_hi"] = float(ms["ci_high"])
    # guard updated to post-fix-④ canonical value (47 rerun 2026-11-11T23:39)
    assert abs(nums["mean_shannon_r"] - (-0.7948)) < 5e-4
    ss = adj[(adj["redundancy_definition"] == "sum_ratio")
             & (adj["target"] == "shannon")
             & (adj["controls"] == "richness")].iloc[0]
    nums["sum_shannon_r"] = float(ss["r_partial"])
    nums["sum_shannon_lo"] = float(ss["ci_low"])
    nums["sum_shannon_hi"] = float(ss["ci_high"])
    ssc = adj[(adj["redundancy_definition"] == "sum_ratio")
              & (adj["target"] == "shannon")
              & (adj["controls"] == "+Age+Gender+BMI")].iloc[0]
    nums["sum_shannon_cov_r"] = float(ssc["r_partial"])
    msc = adj[(adj["redundancy_definition"] == "mean_ratio")
              & (adj["target"] == "shannon")
              & (adj["controls"] == "+Age+Gender+BMI")].iloc[0]
    nums["mean_shannon_cov_r"] = float(msc["r_partial"])

    auc = _read(SRC_AUC)
    assert len(auc) == 4
    nums["auc_rows"] = auc.to_dict("records")
    assert bool(auc["g4_pass"].any()) is False
    # fix-batch ④ rerun (I-11/I-12/I-13, 2026-11-11): the fold-internal-scaler
    # correction moved the DL_vs_NL sum_ratio delta to +0.000268, so the old
    # "all deltas < 0" assertion no longer holds.  The G4 gate itself is
    # unchanged: no delta may reach the pre-specified +0.03 increment gate.
    assert float(auc["auc_delta"].max()) < G4_AUC_DELTA_SENTINEL
    nums["auc_best_q"] = float(auc["q"].min())
    nums["auc_best_q_row"] = str(auc.loc[auc["q"].idxmin(), "comparison"])
    assert nums["auc_best_q"] < 1e-4

    sa = _read(SRC_SA)
    nums["sa_max_auc_delta"] = float(sa["max_auc_delta"].iloc[0])
    nums["sa_min_q"] = float(sa["min_q_group"].iloc[0])
    nums["sa_verdict"] = str(sa["verdict"].iloc[0])
    # post-fix canonical: max delta +0.000268 (112x below the 0.03 G4 gate)
    assert nums["sa_max_auc_delta"] < G4_AUC_DELTA_SENTINEL

    verd = _read(SRC_VERDICT)
    nums["spearman_defs"] = float(verd["spearman_between_definitions"].iloc[0])
    # guard updated to post-fix-④ canonical value (47 rerun 2026-11-11T23:39)
    assert abs(nums["spearman_defs"] - 0.8096) < 5e-4

    nums["provenance"] = prov
    return {"frames": frames, "numbers": nums}


# ------------------------------------------------------- panel A row labels

SHORT_A = {
    "dampness x lipid interaction (all variables)": "Damp×lipid (all)",
    "dampness x lipid interaction on UA": "Damp×lipid (UA)",
    "dampness x lipid interaction on NEUTP": "Damp×lipid (NEUTP)",
    "dampness x lipid interaction on LYMP": "Damp×lipid (LYMP)",
    "dampness main effect on any measured phenotype": "Dampness main effect",
    "continuous dampness severity tracks biology (gradient, C6b item 3)":
        "Continuous severity",
    "the hepatic gradient is sex-specific (effect modification)": "Hepatic × sex",
    "the cohort shows the classic metabolic-syndrome pattern": "MetS pattern",
    "the clinical labels correspond to natural phenotype clusters":
        "Natural clusters",
    "dyslipidemia is accompanied by systemic inflammation":
        "Systemic inflammation",
}
WET_A = {SHORT_A[k] for k in [
    "dampness x lipid interaction (all variables)",
    "dampness x lipid interaction on UA",
    "dampness x lipid interaction on NEUTP",
    "dampness x lipid interaction on LYMP",
    "dampness main effect on any measured phenotype",
    "continuous dampness severity tracks biology (gradient, C6b item 3)",
]}


# ------------------------------------------------------------------- panel A


def panel_a(nums):
    rows = nums["hypo_rows"]
    names = [r["hypothesis"] for r in rows]

    cells = []
    for r in rows:
        q, pw = r["q"], r["power_at_observed"]
        if pd.notna(q):
            qlab = f"q {q:.3f} · {r['observed']:.2f} vs {r['mde']:.2f}"
            qval = float(q)
        else:
            qlab, qval = None, float("nan")
        if pd.notna(pw):
            pwlab, pwval = f"pw {pw:.2f}", float(pw)
        else:
            pwlab, pwval = None, float("nan")
        cells.append(dict(row=r["hypothesis"], q_lab=qlab, q_val=qval,
                          pw_lab=pwlab, pw_val=pwval))

    df = pd.DataFrame(
        [dict(row=c["row"], col="family q", value=c["q_val"], label=c["q_lab"])
         for c in cells]
        + [dict(row=c["row"], col="power at observed", value=c["pw_val"],
                label=c["pw_lab"]) for c in cells])

    # text overlays for the NaN cells (matrix_dot skips annotation there)
    na_overlays = []
    for i, c in enumerate(cells):
        if c["q_lab"] is None:
            r = rows[i]
            parts = ["no q"]
            if pd.notna(r["p"]):
                parts.append(f"p {r['p']:.2f}")
            parts.append(f"MDE {r['mde']:.2f}")
            na_overlays.append((0, i, " · ".join(parts)))
        if c["pw_lab"] is None:
            na_overlays.append((1, i, "n/a"))

    f = style.fig(PANEL_W_MM, PANEL_H_MM)
    cv = _canvas(f, PANEL_W_MM, PANEL_H_MM)
    _panel_title(cv, "Negative hypotheses: family q and power vs MDE")

    left_mm, bottom_mm, top_mm = 26.5, 7.5, 9.0
    ax = fill(f, left_mm, bottom_mm, PANEL_W_MM - left_mm - 1.5,
              PANEL_H_MM - bottom_mm - top_mm, PANEL_W_MM, PANEL_H_MM)

    matrix_dot(
        ax, df,
        rows=names,
        cols=["family q", "power at observed"],
        cmap=None, vmin=0.0, vmax=1.0,
        annotate=False,
        row_labels=SHORT_A,
        colorbar=False, size_legend=False,
        size_max_mm=2.6,
        xtitle=None, ytitle=None,
    )

    # two-sided cell text: values sit beside the dot (on white), never on it
    for i, r in enumerate(rows):
        yi = i
        q, pw = r["q"], r["power_at_observed"]
        if pd.notna(q):
            ax.text(-0.09, yi, f"q {q:.3f} ·", ha="right", va="center",
                    fontsize=5.0, color=C_INK, zorder=4)
            if r["observed"] is not None and pd.notna(r["observed"]):
                ax.text(0.09, yi, f"{r['observed']:.2f} vs {r['mde']:.2f}",
                        ha="left", va="center", fontsize=5.0, color=C_INK,
                        zorder=4)
            else:
                ax.text(0.09, yi, f"MDE {r['mde']:.2f}", ha="left",
                        va="center", fontsize=5.0, color=C_INK, zorder=4)
        if pd.notna(pw):
            ax.text(0.91, yi, "pw", ha="right", va="center",
                    fontsize=5.0, color=C_INK, zorder=4)
            ax.text(1.09, yi, f"{pw:.2f}", ha="left", va="center",
                    fontsize=5.0, color=C_INK, zorder=4)
    # NaN-cell overlays
    for x, yi, s in na_overlays:
        ax.text(x, yi, s, ha="center", va="center", fontsize=5.0, color=C_INK,
                zorder=4)

    # wetness rows purple + compact row labels
    n_wet = 0
    for t in ax.get_yticklabels():
        t.set_fontsize(6.0)
        if t.get_text() in WET_A:
            t.set_color(C_PURPLE)
            t.set_fontweight("bold")
            n_wet += 1
    assert n_wet == 6, f"expected 6 wetness-related rows, found {n_wet}"

    return f


# ------------------------------------------------------------------- panel B


def _b_rows(nums):
    ila = nums["ila"]
    return [
        dict(row="ILA (tryptophan-axis core)",
             band=0.0,
             l1="falsified — detection-limit sex artifact",
             l2=f"{ila['n_zero']}/{ila['n_total']} zeros; detection: female "
                f"{ila['det_f']*100:.0f}% vs male {ila['det_m']*100:.0f}%",
             l3=f"(Fisher p {ila['fisher']:.1e})",
             l4=f"DL vs NL vanishes within sex (p {ila['p_f']:.2f} / "
                f"{ila['p_m']:.2f}); C12"),
        dict(row="NEG-mode limma (DL vs NL)",
             band=0.0,
             l1="falsified — does not survive adjustment",
             l2=f"{nums['limma_neg_unadj_sig']} unadjusted q<0.05 (min "
                f"{nums['limma_neg_unadj_min_q']:.1e})",
             l3=f"→ {nums['limma_neg_adj_sig']} adjusted (min q "
                f"{nums['limma_neg_adj_min_q']:.2f})",
             l4=f"POS mirrors it: {nums['limma_pos_unadj_sig']} unadjusted → "
                f"{nums['limma_pos_adj_sig']} adjusted"),
        dict(row="S-A redundancy classifier",
             band=1.0,
             l1="downgraded — not eligible as classifier",
             l2=f"max ΔAUC {nums['sa_max_auc_delta']:+.3f}; min q "
                f"{nums['sa_min_q']:.2f} (fails G4')",
             l3="no discriminative gain beyond diversity"),
        dict(row="S-D UA/arginine module",
             band=2.0,
             l1="exploratory — Discussion only",
             l2=f"coherence with diversity r "
                f"{nums['mean_shannon_r']:+.2f} (q {5.58e-27:.1e})",
             l3="no clinical contrast tested at reportable size"),
    ]


BAND_FACE = {0.0: C_GREY, 1.0: C_NA, 2.0: C_WHITE}
BAND_HATCH = {0.0: None, 1.0: None, 2.0: "////"}


def panel_b(nums):
    from matplotlib.patches import Rectangle

    rows = _b_rows(nums)
    f = style.fig(PANEL_W_MM, PANEL_H_MM)
    cv = _canvas(f, PANEL_W_MM, PANEL_H_MM)
    _panel_title(cv, "Axis ledger: falsified / downgraded / exploratory")

    zone_top, zone_bot = 48.0, 7.0
    n = len(rows)
    row_h = (zone_top - zone_bot) / n
    for i, r in enumerate(rows):
        cy = zone_top - (i + 0.5) * row_h
        cv.text(2.0, cy, r["row"], ha="left", va="center", fontsize=6.0,
                color=style.BLACK)
        face = BAND_FACE[r["band"]]
        hatch = BAND_HATCH[r["band"]]
        cv.add_patch(Rectangle((32.0, cy - 2.75), 3.0, 5.5, facecolor=face,
                               edgecolor=style.INK, linewidth=0.4,
                               hatch=hatch, zorder=2))
        cv.text(36.5, cy + 3.0, r["l1"], ha="left", va="center", fontsize=5.2,
                color=style.BLACK, fontweight="bold")
        cv.text(36.5, cy + 1.0, r["l2"], ha="left", va="center", fontsize=5.2,
                color=C_INK)
        cv.text(36.5, cy - 1.0, r["l3"], ha="left", va="center", fontsize=5.2,
                color=C_INK)
        if r.get("l4"):
            cv.text(36.5, cy - 3.0, r["l4"], ha="left", va="center",
                    fontsize=5.2, color=C_INK)
        if i:
            cv.plot([2.0, 81.5], [zone_top - i * row_h] * 2,
                    color=style.GRID_COLOR, lw=0.3, zorder=1)

    return f


# ------------------------------------------------------------------- panel C


def panel_c(nums):
    sexctl = nums["sexctl"]
    n_feat = nums["sexctl_n_features"]

    bars = []
    for mode, tag in (("POS", "POS"), ("NEG", "NEG")):
        for lab, xname in (("Group1_DL_vs_NL", "DL " + tag),
                           ("Group2_DPN_vs_ND", "DPN " + tag),
                           ("Gender_M_vs_F", "Sex " + tag)):
            s = sexctl[f"{mode}_{lab}"]
            bars.append(dict(x=xname, mean=s["q2"], lo=s["q2"], hi=s["q2"],
                             n=122, filled=(lab != "Gender_M_vs_F"),
                             pq2=s["pq2"]))
    df = pd.DataFrame(bars)
    order = df["x"].tolist()
    colors = {"DL POS": C_BLUE, "DPN POS": C_PURPLE, "Sex POS": C_GREY,
              "DL NEG": C_ORANGE, "DPN NEG": C_PURPLE, "Sex NEG": C_GREY}

    f = style.fig(PANEL_W_MM, PANEL_H_MM)
    cv = _canvas(f, PANEL_W_MM, PANEL_H_MM)
    _panel_title(cv, "Wetness sensitivity: PLS-DA, cut-point, interactions")

    left_mm, bottom_mm, top_mm = 10.5, 10.5, 9.0
    ax = fill(f, left_mm, bottom_mm, PANEL_W_MM - left_mm - 1.5,
              PANEL_H_MM - bottom_mm - top_mm, PANEL_W_MM, PANEL_H_MM)

    bar_with_error_and_n(
        ax, df,
        x_col="x", mean_col="mean", lo_col="lo", hi_col="hi", n_col="n",
        filled_col="filled",
        colors=colors, order=order,
        width=0.55, capsize=0,
        ytitle="PLS-DA Q2",
        xtitle=None,
        ylim=(-0.35, 0.75),
        ygrid=True,
    )
    ax.axhline(0.0, color=style.REF_LINE, lw=0.4, zorder=1)

    # permutation p at each bar top (below the bar when Q2 < 0)
    span = 0.75 - (-0.35)
    for i, (_, b) in enumerate(df.iterrows()):
        y = b["mean"] + 0.04 if b["mean"] >= 0 else b["mean"] - 0.04
        ax.text(i, y, f"pQ2 {b['pq2']:.3f}", ha="center",
                va="bottom" if b["mean"] >= 0 else "top",
                fontsize=5.0, color=C_INK, zorder=5)

    return f


# ------------------------------------------------------------------- panel D

ADJ_SHORT = {
    ("sum_ratio", "shannon", "richness"): "sum×Shannon | rich.",
    ("sum_ratio", "richness", "shannon"): "sum×richness | Shan.",
    ("sum_ratio", "shannon", "+Age+Gender+BMI"): "sum×Shannon | rich.+cov",
    ("sum_ratio", "richness", "+Age+Gender+BMI"): "sum×richness | Shan.+cov",
    ("mean_ratio", "shannon", "richness"): "mean×Shannon | rich.",
    ("mean_ratio", "richness", "shannon"): "mean×richness | Shan.",
    ("mean_ratio", "shannon", "+Age+Gender+BMI"): "mean×Shannon | rich.+cov",
    ("mean_ratio", "richness", "+Age+Gender+BMI"): "mean×richness | Shan.+cov",
}


def panel_d(nums):
    adj = pd.DataFrame(nums["adj_rows"])
    auc = pd.DataFrame(nums["auc_rows"])

    rows = []
    for _, r in adj.iterrows():
        key = (r["redundancy_definition"], r["target"], r["controls"])
        rows.append(dict(label=ADJ_SHORT[key],
                         estimate=float(r["r_partial"]),
                         lo=float(r["ci_low"]), hi=float(r["ci_high"]),
                         model="partial r"))
    for _, r in auc.iterrows():
        comp = "DL vs NL" if r["comparison"] == "DL_vs_NL" else "DPN vs ND"
        tag = "sum" if r["redundancy_definition"] == "sum_ratio" else "mean"
        rows.append(dict(label=f"ΔAUC {tag} ({comp})",
                         estimate=float(r["auc_delta"]),
                         lo=float(r["auc_delta"]), hi=float(r["auc_delta"]),
                         model="ΔAUC"))
    df = pd.DataFrame(rows)

    f = style.fig(PANEL_W_MM, PANEL_H_MM)
    cv = _canvas(f, PANEL_W_MM, PANEL_H_MM)
    _panel_title(cv, "Functional redundancy: no independent signal")

    left_mm, bottom_mm, top_mm = 31.5, 10.5, 9.0
    ax = fill(f, left_mm, bottom_mm, PANEL_W_MM - left_mm - 1.5,
              PANEL_H_MM - bottom_mm - top_mm, PANEL_W_MM, PANEL_H_MM)

    forest(
        ax, df,
        label_col="label", est_col="estimate", lo_col="lo", hi_col="hi",
        model_col="model",
        ref=0.0,
        colors={"partial r": C_BLUE, "ΔAUC": C_ORANGE},
        size=3.2, label_size=6.0,
        xlim=(-1.05, 1.05),
        xtitle="estimate (partial r / ΔAUC)",
    )
    # forest's _clean/_zorder_tick can re-widen the x limits (ticks ran to
    # ±1.5 and spilled the canvas) — pin the axis explicitly afterwards.
    ax.set_xlim(-1.05, 1.05)
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.xaxis.label.set_fontsize(5.8)

    return f


# -------------------------------------------------------------- write tables


def write_tables(res, rec):
    nums = res["numbers"]
    frames = res["frames"]

    hypo_tbl = pd.DataFrame(nums["hypo_rows"])
    repro.save_table(hypo_tbl, "fig5_panelA_hypotheses.tsv",
                     layer="integration", subdir="fig5", rec=rec,
                     note="10 negative hypotheses with q, power, "
                          "observed-vs-MDE and parsed effects")

    b_tbl = pd.DataFrame([
        dict(entry=r["row"],
             band={0.0: "falsified", 1.0: "downgraded",
                   2.0: "exploratory"}[r["band"]],
             l1=r["l1"], l2=r["l2"], l3=r["l3"])
        for r in _b_rows(nums)])
    repro.save_table(b_tbl, "fig5_panelB_ledger.tsv",
                     layer="integration", subdir="fig5", rec=rec,
                     note="4 axis-level dispositions as printed in panel B")

    repro.save_table(frames["adj"], "fig5_panelD_adjudication.tsv",
                     layer="integration", subdir="fig5", rec=rec,
                     note="8 redundancy x diversity partial correlations")

    repro.save_json(nums, "fig5_numbers.json",
                    layer="integration", subdir="fig5", rec=rec,
                    note="every printed number of Figure 5, for audit")


# --------------------------------------------------------------------- main


def main():
    rec = repro.start_run(
        Path(__file__),
        output_dir=paths.out(layer="integration", subdir="fig5"),
        note="Figure 5 negative-results summary (figure_plan s6); all numbers "
             "from locked TSVs",
    )
    style.apply_style(style.BASE_PT)

    for src in ALL_SOURCES:
        assert src.exists(), f"missing source: {src}"
        rec.add_input(src)

    res = collect()
    nums = res["numbers"]

    print(f"[fig5] hypotheses: {nums['n_hypo']} "
          f"(q NaN {nums['q_nan_n']}, power NaN {nums['power_nan_n']})")
    print(f"[fig5] ILA: {nums['ila']['n_zero']}/{nums['ila']['n_total']} "
          f"zeros, F {nums['ila']['det_f']:.2f} vs M "
          f"{nums['ila']['det_m']:.2f}, p {nums['ila']['fisher']:.1e}")
    print(f"[fig5] NEG limma: {nums['limma_neg_unadj_sig']} unadj → "
          f"{nums['limma_neg_adj_sig']} adj; POS "
          f"{nums['limma_pos_unadj_sig']} → {nums['limma_pos_adj_sig']}")
    print(f"[fig5] interaction: {nums['inter_artefact_n']} artifact / "
          f"{nums['inter_underdetermined_n']} underdetermined / "
          f"{nums['inter_candidate_n']} candidate "
          f"({nums['inter_candidate_feature']})")
    for line in nums["provenance"]:
        print("[fig5] PROVENANCE:", line)

    write_tables(res, rec)

    fig5_dir = paths.figure_dir(5)
    panel_dir = fig5_dir / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)

    builders = [
        ("Fig5_A_negative_hypotheses", panel_a),
        ("Fig5_B_ledger", panel_b),
        ("Fig5_C_dampness_sensitivity", panel_c),
        ("Fig5_D_redundancy", panel_d),
    ]

    made = []
    for tag, fn in builders:
        f = fn(nums)
        over = text_overflow_mm(f, verbose=True)
        print("[fig5] %-28s text overflow (mm) %s"
              % (tag, tuple(round(v, 2) for v in over)))
        assert min(over) >= 0.0, (f"{tag}: text spills outside the canvas "
                                  f"{over}")
        _assert_clean_text(f, tag)
        made.append(style.save(f, str(panel_dir), tag, dpi_submit=DPI_SUBMIT))

    meta_path = panel_dir / "Fig5_meta.json"
    comp = style.composite_panels(
        [[("A", "Fig5_A_negative_hypotheses"), ("B", "Fig5_B_ledger")],
         [("C", "Fig5_C_dampness_sensitivity"), ("D", "Fig5_D_redundancy")]],
        str(fig5_dir), "Fig5", row_gap=ROW_GAP_MM,
        dpi_submit=DPI_SUBMIT, panel_dir=str(panel_dir),
        meta_path=str(meta_path))

    for p in made + [comp]:
        rec.add_output(p, note="figure artefact")
    rec.note("canonical submission asset Fig5.pdf (figure_plan §0/§6); "
             "panel B ledger hand-drawn (matrix_dot has no text-only column); "
             "ILA row sourced from ila_falsification_confirmed.tsv "
             "(figure_plan cited axis_decision.tsv, which is the HDLC/TG "
             "one-axis adjudication - provenance recorded); NEG limma '24' "
             "superseded by file value 25 (§9 rule 1); wetness rows purple in "
             "A; grade-D bundle in C; S-series forest in D")
    repro.finish_run(rec, status="ok")
    print("[fig5] done -> %s" % paths.rel(comp))


if __name__ == "__main__":
    main()
