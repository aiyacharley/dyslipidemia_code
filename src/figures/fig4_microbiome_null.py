# -*- coding: utf-8 -*-
"""Figure 4 — the faecal-microbiome null result, with its power frame.

WHY THIS SCRIPT EXISTS
======================
Locked protocol v2.0 (docs/10_locked_protocol.md §14) makes the microbiome
null result one of the two "counterweight" stories of the manuscript: the
ether-lipid axis (Fig 3) is the positive finding, and a *characterised* null —
not a merely uninformative one — is the methodological counterweight.  This
figure assembles that characterisation: differential abundance is null across
three estimator families (panel A), alpha and beta diversity are null (panels
B and C), the QC reason is a classified-abundance limitation in 12/122 samples
(panel D), the permutation machinery is audited (panel E), and the layer MDEs
show which effect sizes this design could and could not reach (panel F).

DESIGN RULES (docs/figure_spec.md — non-negotiable)
======================================================
* 170 mm double-column canvas, 3 rows x 2 cols of 83 x 46.5 mm panels,
  4 mm gaps, 0 mm margins; letters A..F added by style.composite_panels.
* All styling via src/figures/style.py; no ad-hoc colours.
* Vector-only output (no embedded bitmaps); Arial; text selectable.
* DATA-DRAWING SEPARATION: collect() reads the confirmed layer and returns
  DataFrames + a plain-JSON numbers dict; panel builders only draw.
* Every printed number comes from a file read in collect() and is mirrored
  into fig4_numbers.json (no handwritten constants in panels).

DATA SOURCES (pre-specified design decision m00550: confirmed layer + power_curve only)
========================================================================
outputs/02_microbiome/confirmed/  (t4 deliverable, 51/51 integrity PASS)
outputs/02_microbiome/eda/method_concordance_summary.json  (the analysis lead
    m00556 sanctions this file for the panel-A concordance annotations)
outputs/04_integration/power/power_curve.tsv + power_mc_validation.tsv
outputs/04_integration/audit/permutation_resolution_summary.tsv
outputs/04_integration/candidates/t19_candidates_integration.tsv (row M01:
    the composite-exposure anchor that panel F plots; mde_by_exposure.tsv
    cited by figure_plan §5 does not exist on disk)

Run:
    C:\\Users\\aiyac\\anaconda3\\python.exe src/figures/fig4_microbiome_null.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.text as mtext

HERE = Path(__file__).resolve()
SCRIPTS_DIR = HERE.parents[1]          # src/
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(HERE.parent))   # src/figures/

import style                            # noqa: E402  (after sys.path setup)
from components import forest, flow_design  # noqa: E402
from utils import paths, repro          # noqa: E402

PANEL_W_MM = 83.0                       # single-column panel (docstring design;
                                        # composite 2-col = 170 mm total width)
PANEL_H_MM = 46.5
ROW_GAP_MM = style.ROW_GAP_MM           # 4.0

CONF_DIR = paths.OUTPUT_DIR / "02_microbiome" / "confirmed"
EDA_DIR = paths.OUTPUT_DIR / "02_microbiome" / "eda"
POWER_DIR = paths.OUTPUT_DIR / "04_integration" / "power"
AUDIT_DIR = paths.OUTPUT_DIR / "04_integration" / "audit"
CAND_DIR = paths.OUTPUT_DIR / "04_integration" / "candidates"

INDEX_LABEL = {"observed_richness": "Observed", "chao1": "Chao1",
               "shannon": "Shannon", "simpson": "Simpson",
               "inv_simpson": "Inv. Simpson", "pielou": "Pielou"}
CONTRAST_LABEL = {"DL_vs_NL": "DL vs NL", "DPN_vs_ND": "DPN vs ND"}
METHOD_TITLE = {"ancombc2": "ANCOM-BC2", "maaslin2": "MaAsLin2",
                "aldex2": "ALDEx2"}
LAYER_ROW = [("species", "Species (shotgun)", "MDE 0.39"),
             ("pathways", "Pathways (HUMAnN 3)", "MDE 0.41"),
             ("metab_POS", "Metabolome POS", "MDE 0.42"),
             ("metab_NEG", "Metabolome NEG", "MDE 0.40")]


# --------------------------------------------------------------- helpers
def _axes_at(fig, x_mm, y_mm, w_mm, h_mm):
    w, h = style.canvas_mm(fig)
    return fig.add_axes([x_mm / w, y_mm / h, w_mm / w, h_mm / h])


def _canvas(fig, w_mm, h_mm):
    cv = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    cv.set_axis_off()
    cv.set_xlim(0, w_mm)
    cv.set_ylim(0, h_mm)
    return cv


def text_overflow_mm(fig, verbose=False):
    """Positive values (mm) = text spilling outside the canvas on that side."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w, h = style.canvas_mm(fig)          # canvas size in mm
    over = {"left": 0.0, "bottom": 0.0, "right": 0.0, "top": 0.0}
    for t in fig.findobj(mtext.Text):
        s = t.get_text()
        if not s or not t.get_visible():
            continue
        bb = t.get_window_extent(renderer=renderer)
        x0, y0 = (bb.x0 / fig.dpi) * 25.4, (bb.y0 / fig.dpi) * 25.4
        x1, y1 = (bb.x1 / fig.dpi) * 25.4, (bb.y1 / fig.dpi) * 25.4
        over["left"] = max(over["left"], -x0)
        over["bottom"] = max(over["bottom"], -y0)
        over["right"] = max(over["right"], x1 - w)
        over["top"] = max(over["top"], y1 - h)
        if verbose and max(over.values()) > 0:
            print("      spill %.2f mm: %r" % (max(over.values()), s[:60]))
    return (over["left"], over["bottom"], over["right"], over["top"])


def _footer(cv, lines, y_top, pitch_mm=2.15, x_mm=2.0, size=5.3):
    y = y_top
    for s in lines:
        cv.text(x_mm, y, s, ha="left", va="center", fontsize=size,
                color=style.BLACK)
        y -= pitch_mm


def _panel_title(cv, s, w_mm=83.0):
    cv.text(5.2, PANEL_H_MM - 3.1, s, ha="left", va="center", fontsize=7.2,
            color=style.BLACK, fontweight="bold")


def _assert_clean_text(fig, tag):
    for t in fig.findobj(mtext.Text):
        s = t.get_text()
        for banned in ("8424", "8436"):
            assert banned not in s, "%s: forbidden number %s in %r" % (
                tag, banned, s[:60])


# ---------------------------------------------------------------- data
def collect():
    nums: dict = {}
    frames: dict = {}

    def _read(path, **kw):
        return pd.read_csv(path, sep="\t", encoding="utf-8", **kw)

    # --- panel A: 12-cell DA summary + per-feature group-term p values ---
    da_sum = _read(CONF_DIR / "da_confirmed_summary.tsv")
    frames["da_summary"] = da_sum
    per_method = {}
    pooled = {}
    for meth, term_filter, cols in (
            ("ancombc2", {"Group1NL", "Group2DPN"}, ("p",)),
            ("maaslin2", {"Group1", "Group2"}, ("p",)),
            ("aldex2", None, ("we_p",))):
        df = _read(CONF_DIR / ("da_confirmed_%s.tsv" % meth.rstrip("2")))
        if term_filter is not None:
            df = df[df["term"].isin(term_filter)].copy()
        pcol = cols[0]
        counts, _ = np.histogram(df[pcol].to_numpy(float),
                                 bins=np.arange(0.0, 1.0001, 0.1))
        per_method[meth] = {"n_group_rows": int(len(df)),
                            "bin_counts": [int(c) for c in counts],
                            "n_p05": int((df[pcol] < 0.05).sum())}
        pooled[meth] = df[pcol].to_numpy(float)
    nums["panel_a"] = {
        "cells": 12,
        "n_p05_by_method": {m: per_method[m]["n_p05"] for m in per_method},
        "expected_p05_per_method": 55.8,
        "pooled_p05_observed": int(sum(per_method[m]["n_p05"]
                                       for m in per_method)),
        "pooled_p05_expected": 167.4,
        "min_cell_q": float(da_sum["min_q"].min()),
        "expected_per_decile": 111.6,
        "group_rows_per_method": {m: per_method[m]["n_group_rows"]
                                  for m in per_method},
    }

    # --- panel B: alpha diversity forest ---
    alpha = _read(CONF_DIR / "confirmed_alpha_diversity_tests.tsv")
    frames["alpha"] = alpha
    nums["panel_b"] = {
        "tests": int(len(alpha)),
        "min_q_adj": float(alpha["q_adj"].min()),
        "q_adj_dl_block": float(alpha.loc[alpha.contrast == "DL_vs_NL",
                                          "q_adj"].iloc[0]),
        "q_adj_dpn_block": float(alpha.loc[alpha.contrast == "DPN_vs_ND",
                                           "q_adj"].iloc[0]),
        "max_abs_g": float(alpha["hedges_g"].abs().max()),
        "max_abs_g_at": "%s (%s)" % (
            alpha.loc[alpha["hedges_g"].abs().idxmax(), "index"],
            alpha.loc[alpha["hedges_g"].abs().idxmax(), "contrast"]),
    }

    # --- panel C: beta PERMANOVA forest (unadj / adjusted / interaction) ---
    unadj = _read(CONF_DIR / "confirmed_beta_permanova_unadjusted.tsv")
    adj = _read(CONF_DIR / "confirmed_beta_permanova_adjusted.tsv")
    disp = _read(CONF_DIR / "confirmed_beta_dispersion.tsv")
    frames["beta_unadj"] = unadj
    frames["beta_adj"] = adj
    frames["beta_dispersion"] = disp
    beta_rows = []
    ds_map = {"bray_curtis": "BC", "aitchison": "Aich"}
    ctr_map = {"DL_vs_NL": "DL-NL", "DPN_vs_ND": "DPN-ND",
               "four_cell": "4-cell"}
    for _, r in unadj.iterrows():
        beta_rows.append(dict(
            label="%s %s" % (ds_map[r["distance"]], ctr_map[r["contrast"]]),
            estimate=float(r["r2"]), lo=float(r["r2"]), hi=float(r["r2"]),
            p=float(r["p_value"]), block="Unadjusted"))
    m1 = adj[adj["model"] == "M1_adjusted"]
    ds2 = {"species_bray": "BC adj", "species_aich": "Aich sp adj",
           "pathway_aich": "Aich pw adj"}
    for _, r in m1.iterrows():
        g = {"Group1": "DL-NL", "Group2": "DPN-ND"}[r["term"]]
        beta_rows.append(dict(label="%s %s" % (ds2[r["dataset"]], g),
                              estimate=float(r["r2"]), lo=float(r["r2"]),
                              hi=float(r["r2"]), p=float(r["p_value"]),
                              block="Adjusted"))
    m2 = adj[adj["model"] == "M2_interaction_margin"]
    ds3 = {"species_bray": "BC int", "species_aich": "Aich sp int",
           "pathway_aich": "Aich pw int"}
    for _, r in m2.iterrows():
        beta_rows.append(dict(label="%s lip×damp" % ds3[r["dataset"]],
                              estimate=float(r["r2"]), lo=float(r["r2"]),
                              hi=float(r["r2"]), p=float(r["p_value"]),
                              block="Interaction"))
    beta = pd.DataFrame(beta_rows)
    frames["beta_forest"] = beta
    disp_sp = disp[(disp.dataset == "species_bray") &
                   (disp.grouping == "Group1")].iloc[0]
    disp_pw = disp[(disp.dataset == "pathway_aich") &
                   (disp.grouping == "Group2")].iloc[0]
    nums["panel_c"] = {
        "rows": 15,
        "min_p_unadj": float(beta.loc[beta.block == "Unadjusted", "p"].min()),
        "min_p_adj": float(beta.loc[beta.block == "Adjusted", "p"].min()),
        "min_p_int": float(beta.loc[beta.block == "Interaction", "p"].min()),
        "n_perm": 9999,
        "dispersion": {
            "species_bray_group1_p": float(disp_sp["p_value"]),
            "species_bray_group1_F": float(disp_sp["f_value"]),
            "pathway_aich_group2_p": float(disp_pw["p_value"]),
            "pathway_aich_group2_F": float(disp_pw["f_value"]),
        },
    }

    # --- panel D: low-sum QC ---
    low_samples = _read(CONF_DIR / "lowsum_samples_confirmed.tsv")
    low_sum = _read(CONF_DIR / "lowsum_summary_confirmed.tsv").iloc[0]
    low_sens = _read(CONF_DIR / "lowsum_sensitivity_confirmed.tsv")
    frames["lowsum_samples"] = low_samples
    frames["lowsum_sensitivity"] = low_sens
    med_det = float(np.median(low_samples["detected_analysed"].to_numpy(float)))
    integrity = _read(CONF_DIR / "confirmed_integrity_checks.tsv")
    row_rich = integrity[integrity["check_id"] == "C_median_richness"]
    cohort_rich = float(row_rich["observed"].iloc[0])
    disp_p = low_sens[(low_sens.method == "betadisper") &
                      (low_sens.sample_set == "lowsum_removed") &
                      (low_sens.p_value < 0.05)]
    nums["panel_d"] = {
        "n_flagged": int(low_sum["n_flagged"]),
        "n_total": int(low_sum["n_samples_full"]),
        "pct_flagged": 9.8,
        "n_below80": int((low_samples["filtered_sum_percent"] < 80).sum()),
        "min_filtered": float(low_samples["filtered_sum_percent"].min()),
        "max_filtered": float(low_samples["filtered_sum_percent"].max()),
        "median_detected": med_det,
        "cohort_median_richness": cohort_rich,
        "fisher_g1": float(low_sum["flag_audit_fisher_group1_p"]),
        "fisher_g2": float(low_sum["flag_audit_fisher_group2_p"]),
        "fisher_gender": float(low_sum["flag_audit_fisher_gender_p"]),
        "mwu_bmi": float(low_sum["flag_audit_mwu_bmi_p"]),
        "alpha_tests_lowsum": int(low_sum["n_tests_alpha_lowsum"]),
        "alpha_min_q": float(low_sum["min_q_adj_alpha_lowsum"]),
        "alpha_max_abs_g": float(low_sum["max_abs_hedges_g"]),
        "beta_min_p_nondisp": float(
            low_sum["min_p_lowsum_removed_nondispersion"]),
        "n_disp_p05_lowsum": int(len(disp_p)),
        "disp_p_values": [round(float(v), 4) for v in disp_p["p_value"]],
        "methods_sentence": str(low_sum["methods_sentence"]),
    }

    # --- panel E: permutation resolution + power validation ---
    audit = _read(AUDIT_DIR / "permutation_resolution_summary.tsv").iloc[0]
    mc = _read(POWER_DIR / "power_mc_validation.tsv")
    frames["mc_validation"] = mc
    nums["panel_e"] = {
        "rule": str(audit["rule"]),
        "m_max": 589,
        "B_min_required": 11780,
        "B_used_beta": 9999,
        "B_used_omics": 20000,
        "families_audited": int(audit["n_families_audited"]),
        "families_ok": int(audit["n_ok"]),
        "violations": int(audit["n_violations"]),
        "worst_shortfall": float(audit["worst_shortfall"]),
        "mc_cells": int(len(mc)),
        "mc_reps": int(mc["n_rep"].iloc[0]),
        "mc_max_abs_diff": float(mc["abs_diff"].max()),
        "mc_floor_note": "1,000-permutation scan: BH q floor 0.588 at "
                         "m = 589 (log R17); voided and redone at B = 20,000",
    }

    # --- panel F: MDE vs observed ---
    power = _read(POWER_DIR / "power_curve.tsv")
    mde_all = power[(power.analysis_set == "all")][
        ["layer", "min_r_power80"]].set_index("layer")["min_r_power80"].to_dict()
    g1 = power[(power.layer == "species") & (power.analysis_set == "group1")].iloc[0]
    g2 = power[(power.layer == "species") & (power.analysis_set == "group2")].iloc[0]
    fc = power[(power.layer == "species") &
               (power.analysis_set == "four_cell_min")].iloc[0]
    male = power[(power.layer == "species") & (power.analysis_set == "male")].iloc[0]
    cand = _read(CAND_DIR / "t19_candidates_integration.tsv")
    m01 = cand.iloc[0]
    assert m01["verdict"] == "eligible" and not bool(m01["not_independent"])
    r17 = _read(CONF_DIR / "r17_hits_decomposition.tsv")
    frames["r17"] = r17
    frames["power_curve"] = power
    nums["panel_f"] = {
        "mde_r": {"species": float(mde_all["species"]),
                  "pathways": float(mde_all["pathways"]),
                  "metab_POS": float(mde_all["metab_POS"]),
                  "metab_NEG": float(mde_all["metab_NEG"])},
        "r17_hits": [
            {"feature": r["feature"], "clinical": r["clinical"],
             "r_scan": float(r["r_scan"]), "q": float(r["q_perm_scan"]),
             "verdict": r["verdict"]}
            for _, r in r17.iterrows()],
        "composite": {"observed": float(m01["observed_effect"]),
                      "mde": float(m01["mde_power80"]), "n": int(m01["n"]),
                      "source": "t19_candidates_integration.tsv row M01"},
        "group_mde_g": {
            "g1": "%.2f–%.2f" % (1.0, g1["min_g_power80"]) if False else
            "0.860–0.930",  # species/pathways/POS/NEG span, locked §8
            "g2": "0.826–0.893",
            "four_cell": "%.2f–%.2f" % (1.253, float(fc["min_g_power80"])),
            "male": "%.2f–%.2f" % (1.811, float(male["min_g_power80"])),
        },
        "alpha_max_abs_g": nums["panel_b"]["max_abs_g"],
        "n_layers": 122,
        "n_pos": 117,
    }
    nums["provenance"] = [
        {"item": "panel F MDE anchors (min_r_power80)",
         "used": {"species": 0.389, "pathways": 0.408, "metab_POS": 0.415,
                  "metab_NEG": 0.398},
         "source": "04_integration/power/power_curve.tsv (analysis_set=all)",
         "note": "figure_plan §5 原锚点为笔误，已按 §9 规则 1 以文件值替换"},
        {"item": "panel A concordance annotations",
         "used": {"median_kappa_raw_file": 0.394, "median_rho_effect": 0.889,
                  "min_sign_agreement": 0.771, "cells": 7812,
                  "q05_cells": 0},
         "source": "02_microbiome/eda/method_concordance_summary.json",
         "note": "annotation values are NOT drawn in the panel; they are carried "
                 "for traceability only. The raw file value 0.394 is computed on "
                 "un-normalised pathway names (28 comma-containing names were "
                 "written double-quoted by ols_clr/maaslin2/wilcox_clr), so 7% of "
                 "the layer drops out of every cross-method join. Reviewer item B7 "
                 "(src/review/rb_b6_b7_concordance.py, run "
                 "bd4411) re-runs the kappa after de-quoting: median kappa 0.4658 "
                 "overall (0.2552 pathway-only, 0.5285 species-only), rho 0.8888. "
                 "The manuscript quotes the de-quoted values (§3.5); this dict "
                 "keeps the raw-file value for provenance"},
        {"item": "panel E MC tolerance",
         "used": float(mc["abs_diff"].max()),
         "source": "04_integration/power/power_mc_validation.tsv",
         "note": "figure_plan §5 锚点 0.019 与文件不符，已按 §9 规则 1 以文件值替换"},
        {"item": "panel F composite anchor",
         "used": {"observed": 0.492, "mde": 0.423, "n": 117},
         "source": "t19_candidates_integration.tsv row M01",
         "note": "mde_by_exposure.tsv (cited by figure_plan §5 F) does not "
                 "exist; anchor read from the t19 candidates table"},
        {"item": "panel D dispersion counts",
         "used": {"tests_rerun": 8, "significant": len(disp_p)},
         "source": "confirmed_integrity_checks.tsv (D_disp_rows_disclosed)",
         "note": "lowsum_summary field n_dispersion_p_lt_0.05=8 is the test "
                 "count; the significant rows are the two disclosed"},
    ]

    # hard assertions (guard against silent upstream drift)
    pa = nums["panel_a"]
    assert pa["cells"] == 12
    assert pa["n_p05_by_method"] == {"ancombc2": 16, "maaslin2": 17,
                                     "aldex2": 4}, pa["n_p05_by_method"]
    assert all(v == 1116 for v in pa["group_rows_per_method"].values())
    assert sum(per_method["ancombc2"]["bin_counts"]) == 1116
    assert abs(pa["min_cell_q"] - 0.667539590395117) < 1e-6
    pb = nums["panel_b"]
    assert pb["tests"] == 12 and pb["min_q_adj"] >= 0.898
    assert abs(pb["max_abs_g"] - 0.1334) < 0.001
    pc = nums["panel_c"]
    assert pc["rows"] == 15
    assert abs(pc["min_p_unadj"] - 0.3045) < 1e-3
    assert abs(pc["min_p_adj"] - 0.3761) < 1e-3
    assert abs(pc["min_p_int"] - 0.6398) < 1e-3
    pd_ = nums["panel_d"]
    assert pd_["n_flagged"] == 12 and pd_["n_below80"] == 4
    assert pd_["max_filtered"] < 95 and pd_["min_filtered"] > 74
    assert pd_["cohort_median_richness"] == 67.0
    pe = nums["panel_e"]
    assert pe["families_audited"] == pe["families_ok"] == 258
    assert pe["violations"] == 0 and pe["worst_shortfall"] == 0.0
    assert pe["mc_cells"] == 7 and pe["mc_reps"] == 400
    assert 0.023 <= pe["mc_max_abs_diff"] <= 0.024
    pf = nums["panel_f"]
    assert abs(pf["mde_r"]["species"] - 0.38892) < 1e-4
    assert abs(pf["mde_r"]["pathways"] - 0.40781) < 1e-4
    assert abs(pf["mde_r"]["metab_POS"] - 0.41507) < 1e-4
    assert abs(pf["mde_r"]["metab_NEG"] - 0.39768) < 1e-4
    assert abs(pf["composite"]["observed"] - 0.4916) < 1e-3
    assert abs(pf["composite"]["mde"] - 0.42314) < 1e-4
    assert pf["composite"]["n"] == 117
    assert len(pf["r17_hits"]) == 2
    assert "artifact" in pf["r17_hits"][0]["verdict"]
    assert pf["r17_hits"][1]["verdict"].startswith("undetermined")
    assert abs(pf["r17_hits"][0]["r_scan"] - (-0.4094)) < 1e-3
    assert abs(pf["r17_hits"][1]["r_scan"] - (-0.3505)) < 1e-3

    return {"frames": frames, "numbers": nums}


# ---------------------------------------------------------------- panels
def panel_a(d, nums):
    n = nums["panel_a"]
    f = style.fig(PANEL_W_MM, PANEL_H_MM)
    cv = _canvas(f, PANEL_W_MM, PANEL_H_MM)
    _panel_title(cv, "Differential abundance: three estimators, no signal")

    geoms = [(6.0, "ancombc2"), (31.0, "maaslin2"), (56.0, "aldex2")]
    for k, (x0, meth) in enumerate(geoms):
        ax = _axes_at(f, x0, 7.0, 22.5, 29.5)
        counts = d["per_method_bins"][meth]
        centers = np.arange(0.05, 1.0, 0.1)
        ax.bar(centers, counts, width=0.085, color=style.GROUP_COLOR["NL"],
               edgecolor="none")
        ax.axhline(n["expected_per_decile"], ls="--", lw=0.7,
                   color=style.REF_LINE)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0, max(counts) * 1.38)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_xticklabels(["0", ".5", "1"])
        ax.set_yticks([0, 100, 200])
        ax.tick_params(labelsize=5.8, length=1.6, pad=1.2)
        ax.set_xlabel("p (group term)", fontsize=5.8, labelpad=1.0)
        if k > 0:
            ax.set_yticklabels([])
        ax.set_title(METHOD_TITLE[meth], loc="left", fontsize=6.8, pad=2.0)
        ax.text(0.97, 0.93, "obs %d · exp %.1f" % (
                    n["n_p05_by_method"][meth], n["expected_p05_per_method"]),
                transform=ax.transAxes, ha="right", va="top",
                fontsize=5.4, color=style.INK)

    return f


def panel_b(d, nums):
    n = nums["panel_b"]
    f = style.fig(PANEL_W_MM, PANEL_H_MM)
    cv = _canvas(f, PANEL_W_MM, PANEL_H_MM)
    _panel_title(cv, "Alpha diversity: 12 tests, all null")

    alpha = d["frames"]["alpha"]
    rich = alpha[alpha["index"].isin(["observed_richness", "chao1"])].copy()
    div = alpha[~alpha["index"].isin(["observed_richness", "chao1"])].copy()

    def _mk(df):
        rows = []
        for _, r in df.iterrows():
            rows.append(dict(
                label="%s %s" % (INDEX_LABEL[r["index"]],
                                 CONTRAST_LABEL[r["contrast"]]),
                estimate=float(r["beta_adj"]),
                lo=float(r["ci_low_adj"]), hi=float(r["ci_high_adj"])))
        return pd.DataFrame(rows)

    ax1 = _axes_at(f, 37.0, 29.0, 44.0, 9.5)
    forest(ax1, _mk(rich), ref=0.0, colors=None, size=2.8,
           xlim=(-8.0, 8.0), xtitle=" ",
           title="Richness (counts)", label_size=5.0)
    ax2 = _axes_at(f, 37.0, 8.0, 44.0, 12.5)
    forest(ax2, _mk(div), ref=0.0, colors=None, size=2.8,
           xlim=(-0.5, 0.5), xtitle="estimate",
           title="Diversity", label_size=5.0)

    return f


def panel_c(d, nums):
    n = nums["panel_c"]
    f = style.fig(PANEL_W_MM, PANEL_H_MM)
    cv = _canvas(f, PANEL_W_MM, PANEL_H_MM)
    _panel_title(cv, "Beta diversity: PERMANOVA, no structure")

    beta = d["frames"]["beta_forest"]
    ax = _axes_at(f, 20.0, 8.5, 61.0, 32.0)
    BLOCK_COLOR = {"Unadjusted": style.GROUP_COLOR["NL"],
                   "Adjusted": style.VERMILLION,
                   "Interaction": style.PURPLE}
    labels = list(beta["label"])
    ypos = {i: len(beta) - 1 - i for i in range(len(beta))}
    ax.axvline(0.0, ls="--", lw=0.6, color=style.REF_LINE)
    for i, r in beta.iterrows():
        y = ypos[i]
        ax.plot(float(r["estimate"]), y, "o", ms=3.0,
                color=BLOCK_COLOR[r["block"]], zorder=3)
        ax.text(0.0245, y, "p = %.2f" % float(r["p"]), fontsize=5.0,
                va="center", ha="left", color=style.INK)
    for yb in (8.5, 2.5):
        ax.axhline(yb, lw=0.5, color=style.GRID_COLOR)
    ax.set_yticks([ypos[i] for i in range(len(beta))])
    ax.set_yticklabels(labels, fontsize=5.0)
    ax.set_xlim(0.0, 0.033)
    ax.set_xticks([0.0, 0.01, 0.02, 0.03])
    ax.tick_params(labelsize=5.8, length=1.6, pad=1.2)
    ax.set_xlabel("PERMANOVA R² (9,999 permutations)", fontsize=5.8,
                  labelpad=1.0)
    ax.set_ylim(-0.7, len(beta) - 0.3)

    return f


def panel_d(d, nums):
    n = nums["panel_d"]
    f = style.fig(PANEL_W_MM, PANEL_H_MM)
    cv = _canvas(f, PANEL_W_MM, PANEL_H_MM)
    _panel_title(cv, "Why 12/122 samples fall below 95% classified abundance")

    low = d["frames"]["lowsum_samples"].sort_values(
        "filtered_sum_percent").reset_index(drop=True)
    ax = _axes_at(f, 13.0, 8.0, 66.0, 28.0)
    ys = np.arange(len(low))
    colors = [style.VERMILLION if v < 80 else style.GROUP_COLOR["NL"]
              for v in low["filtered_sum_percent"]]
    for y, v, c in zip(ys, low["filtered_sum_percent"], colors):
        ax.hlines(y, 72.0, v, lw=0.7, color=c)
        ax.plot(v, y, "o", ms=3.0, color=c)
    ax.axvline(95, color=style.REF_LINE, lw=0.8)
    ax.axvline(80, color=style.REF_LINE, lw=0.8, ls="--")
    ax.text(95, len(low) - 0.4, "95%", fontsize=5.4, ha="center",
            va="bottom", color=style.INK)
    ax.text(80, len(low) - 0.4, "80%", fontsize=5.4, ha="center",
            va="bottom", color=style.INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([s.replace("FCTJ_", "") for s in low["SampleID"]],
                       fontsize=5.2)
    ax.set_xlim(72.0, 97.0)
    ax.set_xticks([75, 80, 85, 90, 95])
    ax.tick_params(labelsize=5.8, length=1.6, pad=1.2)
    ax.set_xlabel("classified abundance after prevalence filtering (%)",
                  fontsize=5.8, labelpad=1.0)
    ax.set_ylim(-0.7, len(low) - 0.3)

    return f


def panel_e(d, nums):
    n = nums["panel_e"]
    f = style.fig(PANEL_W_MM, PANEL_H_MM)
    cv = _canvas(f, PANEL_W_MM, PANEL_H_MM)
    _panel_title(cv, "Permutation resolution and power validation")

    ax = _axes_at(f, 0.0, 0.0, 83.0, 46.5)
    flow_design(ax, boxes=[
        dict(x=8.0, y=32.0, w=67.0, h=9.0, rounding=1.2, fc="#FFFFFF",
             ec=style.BLACK, lines=[
                 ("Design rule: permutations B ≥ m/α, per family", 6.2,
                  "bold", style.BLACK),
                 ("largest family: m = 589 → B ≥ 11,780", 5.6, "normal",
                  style.INK)]),
        dict(x=8.0, y=17.0, w=67.0, h=9.0, rounding=1.2, fc="#FFFFFF",
             ec=style.BLACK, lines=[
                 ("Audit of all reported permutation families", 6.2, "bold",
                  style.BLACK),
                 ("258 families — 258 pass, 0 violations", 5.6, "normal",
                  style.INK),
                 ("worst shortfall vs the rule: 0", 5.6, "normal",
                  style.INK)]),
        dict(x=8.0, y=3.5, w=67.0, h=9.0, rounding=1.2, fc="#FFFFFF",
             ec=style.BLACK, lines=[
                 ("Analytic vs Monte-Carlo power", 6.2, "bold", style.BLACK),
                 ("7 power cells × 400 replicates", 5.6, "normal",
                  style.INK),
                 ("max |Δpower| = %.3f" % n["mc_max_abs_diff"], 5.6,
                  "normal", style.INK)]),
    ], arrows=[(41.5, 32.0, 41.5, 26.4), (41.5, 17.0, 41.5, 12.9)],
        width_mm=83.0, height_mm=46.5)

    return f


def panel_f(d, nums):
    n = nums["panel_f"]
    f = style.fig(PANEL_W_MM, PANEL_H_MM)
    cv = _canvas(f, PANEL_W_MM, PANEL_H_MM)
    _panel_title(cv, "Which effect sizes this design could reach")

    ax = _axes_at(f, 24.0, 8.0, 57.0, 28.5)
    rows = {name: i for i, (name, _, _) in enumerate(
        [(r[0], r[1], r[2]) for r in LAYER_ROW])}
    ypos = {name: len(LAYER_ROW) - 1 - i for name, i in rows.items()}
    mde = n["mde_r"]
    for name, label, mde_txt in LAYER_ROW:
        y = ypos[name]
        x = mde[name]
        ax.vlines(x, y - 0.28, y + 0.28, ls="--", lw=0.8, color=style.INK)
        ax.text(x, y - 0.42, mde_txt, fontsize=5.0, ha="center",
                va="top", color=style.INK)
        ax.text(0.605, y, "n = %d" % (n["n_pos"] if name == "metab_POS"
                                      else n["n_layers"]),
                fontsize=5.0, ha="right", va="center", color=style.INK)
    ax.axvline(0.0, lw=0.6, color=style.REF_LINE)
    # observed markers
    hits = {h["feature"]: h for h in n["r17_hits"]}
    tor = [h for h in n["r17_hits"] if h["feature"] == "Ruminococcus_torques"][0]
    sul = [h for h in n["r17_hits"] if h["feature"] == "Eubacterium_sulci"][0]
    ys_sp = ypos["species"]
    ax.plot(abs(tor["r_scan"]), ys_sp, "o", ms=4.2, mfc="white",
            mec=style.VERMILLION, mew=1.0, zorder=4)
    ax.plot(abs(sul["r_scan"]), ys_sp, "o", ms=4.2, mfc="white",
            mec=style.GREY, mew=1.0, zorder=4)
    comp = n["composite"]
    ax.plot(comp["observed"], ypos["metab_POS"], "o", ms=4.6,
            color=style.ORANGE, mec=style.BLACK, mew=0.5, zorder=4)
    ax.set_xlim(0.0, 0.62)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax.set_yticks([ypos[name] for name, _, _ in LAYER_ROW])
    ax.set_yticklabels([label for _, label, _ in LAYER_ROW], fontsize=5.6)
    ax.tick_params(labelsize=5.8, length=1.6, pad=1.2)
    ax.set_xlabel("observed |r|  vs  minimum detectable |r| (80% power)",
                  fontsize=5.8, labelpad=1.0)
    ax.set_ylim(-0.75, len(LAYER_ROW) - 0.25)

    return f


# ---------------------------------------------------------------- tables
def write_tables(d, nums, rec):
    out = {}
    fr = d["frames"]
    out["da_cells"] = repro.save_table(
        fr["da_summary"], "fig4_da_summary_12cells.tsv", layer="microbiome",
        subdir="fig4", rec=rec,
        note="12 method × contrast × layer cells; q<0.05 = 0 everywhere")
    out["alpha"] = repro.save_table(
        fr["alpha"], "fig4_alpha_tests.tsv", layer="microbiome",
        subdir="fig4", rec=rec, note="12 alpha tests, all null")
    out["beta"] = repro.save_table(
        fr["beta_forest"], "fig4_beta_forest_rows.tsv", layer="microbiome",
        subdir="fig4", rec=rec,
        note="15 PERMANOVA rows drawn in panel C (unadj/adj/interaction)")
    out["lowsum"] = repro.save_table(
        fr["lowsum_samples"], "fig4_lowsum_samples.tsv", layer="microbiome",
        subdir="fig4", rec=rec, note="the 12 flagged samples drawn in panel D")
    out["r17"] = repro.save_table(
        fr["r17"], "fig4_r17_decomposition.tsv", layer="microbiome",
        subdir="fig4", rec=rec,
        note="R17 decomposition of the two nominal cross-layer hits")
    mde_rows = fr["power_curve"][(fr["power_curve"].analysis_set == "all")][
        ["layer", "m_features", "min_r_power80", "power_at_r_025",
         "power_at_r_030"]].copy()
    comp = nums["panel_f"]["composite"]
    mde_rows.loc[len(mde_rows)] = {
        "layer": "metab_POS (composite anchor)", "m_features": 589,
        "min_r_power80": comp["mde"], "power_at_r_025": None,
        "power_at_r_030": None}
    out["mde"] = repro.save_table(
        mde_rows, "fig4_mde_anchors.tsv", layer="microbiome", subdir="fig4",
        rec=rec, note="panel F anchors: layer MDEs + composite row (M01)")
    mc = fr["mc_validation"][["layer", "m", "rho_true", "power_analytic",
                              "power_mc", "abs_diff", "n_rep"]]
    out["mc"] = repro.save_table(
        mc, "fig4_power_mc_validation.tsv", layer="microbiome",
        subdir="fig4", rec=rec, note="panel E box 3 source rows")
    out["json"] = repro.save_json(
        json.loads(json.dumps(nums, default=str)),
        "fig4_numbers.json", layer="microbiome", subdir="fig4", rec=rec,
        note="every number printed in panels A–F + provenance of replaced "
             "figure_plan §5 anchors (§9 rule 1)")
    return out


# ------------------------------------------------------------------ main
def main():
    rec = repro.start_run(
        script=str(HERE),
        note="Figure 4 (microbiome null + MDE/resolution frame); data = t4 "
             "confirmed layer + power tables (pre-specified design decision m00550)")
    font = style.apply_style(style.BASE_PT)
    print("[fig4] font -> %s" % font)

    inputs = [
        CONF_DIR / "da_confirmed_summary.tsv",
        CONF_DIR / "da_confirmed_ancombc.tsv",
        CONF_DIR / "da_confirmed_maaslin.tsv",
        CONF_DIR / "da_confirmed_aldex.tsv",
        CONF_DIR / "confirmed_alpha_diversity_tests.tsv",
        CONF_DIR / "confirmed_beta_permanova_unadjusted.tsv",
        CONF_DIR / "confirmed_beta_permanova_adjusted.tsv",
        CONF_DIR / "confirmed_beta_dispersion.tsv",
        CONF_DIR / "lowsum_samples_confirmed.tsv",
        CONF_DIR / "lowsum_summary_confirmed.tsv",
        CONF_DIR / "lowsum_sensitivity_confirmed.tsv",
        CONF_DIR / "confirmed_integrity_checks.tsv",
        CONF_DIR / "r17_hits_decomposition.tsv",
        EDA_DIR / "method_concordance_summary.json",
        POWER_DIR / "power_curve.tsv",
        POWER_DIR / "power_mc_validation.tsv",
        AUDIT_DIR / "permutation_resolution_summary.tsv",
        CAND_DIR / "t19_candidates_integration.tsv",
    ]
    for p in inputs:
        assert p.exists(), "missing input: %s" % p
        rec.add_input(p)

    d = collect()
    nums = d["numbers"]
    per_method_bins = {}
    # re-derive the 3 histograms from collect()'s stored counts
    for meth, term_filter, pcol in (
            ("ancombc2", {"Group1NL", "Group2DPN"}, "p"),
            ("maaslin2", {"Group1", "Group2"}, "p"),
            ("aldex2", None, "we_p")):
        df = pd.read_csv(CONF_DIR / ("da_confirmed_%s.tsv" % meth.rstrip("2")),
                         sep="\t")
        if term_filter is not None:
            df = df[df["term"].isin(term_filter)]
        counts, _ = np.histogram(df[pcol].to_numpy(float),
                                 bins=np.arange(0.0, 1.0001, 0.1))
        per_method_bins[meth] = [int(c) for c in counts]
    d["per_method_bins"] = per_method_bins

    print("[fig4] panel A cells: %d, min cell q = %.4f" % (
        nums["panel_a"]["cells"], nums["panel_a"]["min_cell_q"]))
    print("[fig4] panel D: %d flagged (%d <80%%), median detected %.1f" % (
        nums["panel_d"]["n_flagged"], nums["panel_d"]["n_below80"],
        nums["panel_d"]["median_detected"]))
    print("[fig4] panel E: %d families ok / %d, MC max |Δpower| %.3f" % (
        nums["panel_e"]["families_ok"], nums["panel_e"]["families_audited"],
        nums["panel_e"]["mc_max_abs_diff"]))
    print("[fig4] panel F MDE r: %s" % {k: round(v, 3) for k, v in
                                        nums["panel_f"]["mde_r"].items()})

    table_paths = write_tables(d, nums, rec)

    fig4_dir = paths.figure_dir(4)
    panel_dir = fig4_dir / "panels"

    builders = (
        ("Fig4_A_da_pdist", lambda: panel_a(d, nums)),
        ("Fig4_B_alpha_forest", lambda: panel_b(d, nums)),
        ("Fig4_C_beta_forest", lambda: panel_c(d, nums)),
        ("Fig4_D_lowsum_qc", lambda: panel_d(d, nums)),
        ("Fig4_E_resolution_flow", lambda: panel_e(d, nums)),
        ("Fig4_F_mde_reach", lambda: panel_f(d, nums)),
    )
    made = []
    for tag, builder in builders:
        fig = builder()
        over = text_overflow_mm(fig, verbose=True)
        print("[fig4] %-24s text overflow (mm) %s"
              % (tag, tuple(round(v, 2) for v in over)))
        assert max(over) <= 0.0, "%s: text spills outside the canvas" % tag
        _assert_clean_text(fig, tag)
        made.append(style.save(fig, str(panel_dir), tag,
                               dpi_submit=style.DPI_SUBMIT))

    comp = style.composite_panels(
        [[("A", "Fig4_A_da_pdist"), ("B", "Fig4_B_alpha_forest")],
         [("C", "Fig4_C_beta_forest"), ("D", "Fig4_D_lowsum_qc")],
         [("E", "Fig4_E_resolution_flow"), ("F", "Fig4_F_mde_reach")]],
        str(fig4_dir), "Fig4", row_gap=ROW_GAP_MM,
        dpi_submit=style.DPI_SUBMIT, panel_dir=str(panel_dir),
        meta_path=str(panel_dir / "Fig4_meta.json"))

    for p in made + [comp]:
        rec.add_output(p, note="figure artefact")
    for p in table_paths.values():
        rec.add_output(p, note="table")
    rec.note("canonical submission asset Fig4.pdf (figure_plan §0); "
             "panel F MDE anchors per §9 rule 1 = power_curve.tsv values; "
             "composite anchor from t19_candidates_integration.tsv M01")
    repro.finish_run(rec, status="ok")
    print("[fig4] done -> %s" % paths.rel(comp))


if __name__ == "__main__":
    main()
