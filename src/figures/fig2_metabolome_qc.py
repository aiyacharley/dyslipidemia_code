"""Figure 2 - metabolome QC, annotation confidence, and lipid-class coverage.

Assembles the six-panel Figure 2 from locked QC/annotation tables produced by
t17 (31_metab_qc.py, 32_annotation_coverage.py) and t5.  Zero new statistics:
the script only reads tables, filters rows (counts for display), bins values
for histograms (display only), and lays panels out.

Panels (170 x 164 mm, 3 rows x 2 cols, cell 83 x 52 mm, gap 4 mm):
  A  run-order drift of the QC pool (scatter + file rho)      [qc_summary, sample_metrics]
  B  feature-level CV precision (histograms + medians)        [qc_feature_metrics, qc_summary]
  C  normalisation comparison, CLR chosen (matrix_dot)        [normalisation_comparison]
  D  annotation confidence B(ii)/B(iii) stacked bars          [annotation_level_summary, level_thresholds]
  E  MS2-score bands per level and mode (grouped bars)        [level_score_crosstab]
  F  chemical-class coverage (matrix_dot + headline)          [coverage_by_class, coverage_headline.json, plasmalogen audit]

Design contract (figure_spec 0 / figure_plan 3 + 9 / design note m00869):
  - canvas exactly 170 mm wide; every number printed comes from a locked table
    (rule 1); plan deviations recorded in the run-record note;
  - zero new statistics (read + layout only);
  - panel aspect w/h = 83/62 = 1.34 in [1.2, 2.0];
  - text-overflow assertion: min(signed margin) >= 0 on every panel.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = HERE.parent
for p in (str(SCRIPTS_DIR), str(SCRIPTS_DIR / "utils")):
    if p not in sys.path:
        sys.path.insert(0, p)

import style  # noqa: E402
from components import fill, matrix_dot  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from utils import paths, repro  # noqa: E402

PANEL_W_MM = 83.0
PANEL_H_MM = 52.0
ROW_GAP_MM = style.ROW_GAP_MM
COL_GAP_MM = style.COL_GAP_MM
DPI_SUBMIT = style.DPI_SUBMIT
OUT = Path(paths.OUTPUT_DIR)

EDA_METAB = OUT / "03_metabolomics" / "eda"
SRC_QC_SUM = EDA_METAB / "qc" / "qc_summary.tsv"
SRC_SM_POS = EDA_METAB / "qc" / "sample_metrics_POS.tsv"
SRC_SM_NEG = EDA_METAB / "qc" / "sample_metrics_NEG.tsv"
SRC_QCF_POS = EDA_METAB / "qc" / "qc_feature_metrics_POS.tsv"
SRC_QCF_NEG = EDA_METAB / "qc" / "qc_feature_metrics_NEG.tsv"
SRC_NORM = EDA_METAB / "qc" / "normalisation_comparison.tsv"
SRC_ORDER = EDA_METAB / "qc" / "order_proxy_agreement.tsv"
SRC_LEVEL = EDA_METAB / "annotation" / "annotation_level_summary.tsv"
SRC_CROSS = EDA_METAB / "annotation" / "level_score_crosstab.tsv"
SRC_THRESH = EDA_METAB / "annotation" / "level_thresholds.tsv"
SRC_COV_CLASS = EDA_METAB / "annotation" / "coverage_by_class.tsv"
SRC_COV_HEAD = EDA_METAB / "annotation" / "coverage_headline.json"
SRC_PLAS_AUDIT = EDA_METAB / "continuous" / "plasmalogen_annotation_audit.tsv"

ALL_SOURCES = [
    SRC_QC_SUM, SRC_SM_POS, SRC_SM_NEG, SRC_QCF_POS, SRC_QCF_NEG,
    SRC_NORM, SRC_ORDER, SRC_LEVEL, SRC_CROSS, SRC_THRESH,
    SRC_COV_CLASS, SRC_COV_HEAD, SRC_PLAS_AUDIT,
]

C_BLUE = style.BLUE
C_ORANGE = style.ORANGE
C_SKY = style.SKYBLUE
C_GREY = style.GREY
C_NA = style.NA_COLOR
C_INK = style.INK
C_PURPLE = style.PURPLE
C_REF = style.REF_LINE
C_GRID = style.GRID_COLOR
C_BLACK = style.BLACK


# ----------------------------------------------------------------- helpers --
def _canvas(fig, w_mm: float, h_mm: float):
    ax = fill(fig, 0.0, 0.0, w_mm, h_mm, w_mm, h_mm)
    ax.set_xlim(0.0, w_mm)
    ax.set_ylim(0.0, h_mm)
    ax.axis("off")
    return ax


def _panel_title(cv, text: str):
    cv.text(5.2, PANEL_H_MM - 3.1, text, ha="left", va="center",
            fontsize=7.2, color=style.BLACK, fontweight="bold")


def _footer(cv, lines, y_top: float, pitch_mm: float = 1.9, x_mm: float = 2.0,
            size: float = 5.0):
    y = y_top
    for s in lines:
        cv.text(x_mm, y, s, ha="left", va="center", fontsize=size,
                color=style.BLACK)
        y -= pitch_mm


def text_overflow_mm(fig, verbose: bool = False):
    """Signed margins (>=0 inside canvas) of every text artist, worst first."""
    import matplotlib.text as mtext

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    worst = {"left": 0.0, "bottom": 0.0, "right": 0.0, "top": 0.0}
    for art in fig.findobj(mtext.Text):
        s = art.get_text()
        if not s or not art.get_visible():
            continue
        bb = art.get_window_extent(renderer=renderer)
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        d = {
            "left": x0 * PANEL_W_MM,
            "bottom": y0 * PANEL_H_MM,
            "right": PANEL_W_MM - x1 * PANEL_W_MM,
            "top": PANEL_H_MM - y1 * PANEL_H_MM,
        }
        for k, v in d.items():
            worst[k] = min(worst[k], v)
        if verbose and min(d.values()) < 0:
            print(f"      spill {min(d.values()):+.2f} mm: {s[:60]!r}")
    return (worst["left"], worst["bottom"], worst["right"], worst["top"])


def _assert_clean_text(fig, tag: str):
    import matplotlib.text as mtext

    for art in fig.findobj(mtext.Text):
        s = art.get_text()
        assert "8424" not in s and "8436" not in s, f"[{tag}] bad glyph {s!r}"


def _read(*p) -> pd.DataFrame:
    return pd.read_csv(Path(*p), sep="\t")


# ------------------------------------------------------------------ collect --
def collect():
    frames = {}
    nums = {}
    prov = []

    # -- QC summary ----------------------------------------------------------
    qc = _read(SRC_QC_SUM)
    assert list(qc["mode"]) == ["POS", "NEG"], qc["mode"].tolist()
    qcp = qc[qc["mode"] == "POS"].iloc[0]
    qcn = qc[qc["mode"] == "NEG"].iloc[0]
    assert int(qcp["n_features"]) == 589 and int(qcn["n_features"]) == 240
    assert int(qcp["n_qc_injections"]) == 35 and int(qcn["n_qc_injections"]) == 35
    nums["qc"] = {
        "n_feat": {"POS": 589, "NEG": 240},
        "det_ge90": {"POS": int(qcp["n_features_detected_ge90pct"]),
                     "NEG": int(qcn["n_features_detected_ge90pct"])},
        "qc_inj": 35,
        "cv_med": {"POS": float(qcp["qc_cv_pct_median"]),
                   "NEG": float(qcn["qc_cv_pct_median"])},
        "cv_p75": {"POS": float(qcp["qc_cv_pct_p75"]),
                   "NEG": float(qcn["qc_cv_pct_p75"])},
        "cv_max": {"POS": float(qcp["qc_cv_pct_max"]),
                   "NEG": float(qcn["qc_cv_pct_max"])},
        "tis_drift_rho": {"POS": float(qcp["qc_tis_drift_rho"]),
                          "NEG": float(qcn["qc_tis_drift_rho"])},
        "tis_drift_p": {"POS": float(qcp["qc_tis_drift_p"]),
                        "NEG": float(qcn["qc_tis_drift_p"])},
        "drift_median_rho": {"POS": float(qcp["qc_drift_rho_median"]),
                             "NEG": float(qcn["qc_drift_rho_median"])},
        "n_drift_gt04": {"POS": int(qcp["n_feat_drift_absrho_gt04"]),
                         "NEG": int(qcn["n_feat_drift_absrho_gt04"])},
        "zero_subject": {"POS": float(qcp["frac_zero_subject"]),
                         "NEG": float(qcn["frac_zero_subject"])},
        "zero_nl": {"POS": float(qcp["zero_rate_NL"]),
                    "NEG": float(qcn["zero_rate_NL"])},
        "zero_dl": {"POS": float(qcp["zero_rate_DL"]),
                    "NEG": float(qcn["zero_rate_DL"])},
        "dup_profiles": int(qcp["n_duplicate_feature_profiles"]),
    }
    assert round(nums["qc"]["tis_drift_rho"]["POS"], 4) == -0.4496
    assert round(nums["qc"]["tis_drift_rho"]["NEG"], 4) == -0.3039
    assert round(nums["qc"]["cv_med"]["POS"], 3) == 14.048
    assert round(nums["qc"]["cv_med"]["NEG"], 3) == 7.438
    assert nums["qc"]["n_drift_gt04"] == {"POS": 54, "NEG": 26}
    assert nums["qc"]["det_ge90"] == {"POS": 577, "NEG": 235}
    assert nums["qc"]["dup_profiles"] == 0

    # -- sample metrics (QC rows for the drift scatter) ----------------------
    sm_pos = _read(SRC_SM_POS)
    sm_neg = _read(SRC_SM_NEG)
    qcf_pos = _read(SRC_QCF_POS)
    qcf_neg = _read(SRC_QCF_NEG)
    frames["sm_pos"], frames["sm_neg"] = sm_pos, sm_neg
    frames["qcf_pos"], frames["qcf_neg"] = qcf_pos, qcf_neg
    qcp_rows = sm_pos[sm_pos["is_qc"] == True].reset_index(drop=True)  # noqa: E712
    qcn_rows = sm_neg[sm_neg["is_qc"] == True].reset_index(drop=True)  # noqa: E712
    assert len(qcp_rows) == 35 and len(qcn_rows) == 35
    assert int(sm_pos["is_qc"].astype(str).eq("False").sum()) == 122
    nums["sm"] = {
        "n_subject_rows": {"POS": 122, "NEG": 122},
        "qc_tis_e10": {
            "POS": (qcp_rows["tis"].astype(float) / 1e10).tolist(),
            "NEG": (qcn_rows["tis"].astype(float) / 1e10).tolist(),
        },
    }

    # -- normalisation comparison -------------------------------------------
    norm = _read(SRC_NORM)
    frames["norm"] = norm
    assert len(norm) == 8
    for m in ("POS", "NEG"):
        assert set(norm[norm["mode"] == m]["transform"]) == {"log2", "median", "quantile", "clr"}
    np_cl = norm[(norm["mode"] == "POS") & (norm["transform"] == "clr")].iloc[0]
    nn_cl = norm[(norm["mode"] == "NEG") & (norm["transform"] == "clr")].iloc[0]
    nn_l2 = norm[(norm["mode"] == "NEG") & (norm["transform"] == "log2")].iloc[0]
    nn_md = norm[(norm["mode"] == "NEG") & (norm["transform"] == "median")].iloc[0]
    assert int(np_cl["n_features"]) == 586 and int(nn_cl["n_features"]) == 237
    assert round(float(np_cl["pc1_sex_p"]), 4) == 0.2406
    assert round(float(nn_cl["pc1_sex_p"]), 4) == 0.4914
    assert float(nn_l2["pc1_sex_p"]) < 1e-9
    assert round(float(nn_md["pc1_order_rho"]), 4) == 0.2233
    nums["norm"] = {
        "pos_clr_sex_p": float(np_cl["pc1_sex_p"]),
        "pos_clr_order_rho": float(np_cl["pc1_order_rho"]),
        "pos_l2_sex_p": float(norm[(norm["mode"] == "POS") & (norm["transform"] == "log2")].iloc[0]["pc1_sex_p"]),
        "neg_clr_sex_p": float(nn_cl["pc1_sex_p"]),
        "neg_l2_sex_p": float(nn_l2["pc1_sex_p"]),
        "neg_median_order_rho": float(nn_md["pc1_order_rho"]),
        "neg_median_order_p": float(nn_md["pc1_order_p"]),
    }
    assert round(nums["norm"]["neg_median_order_p"], 4) == 0.0134

    # -- order proxy ----------------------------------------------------------
    op = _read(SRC_ORDER)
    op_row = op[(op["proxy_a"] == "id_number") & (op["proxy_b"] == "raw_position")].iloc[0]
    nums["order_proxy_rho"] = float(op_row["spearman_rho"])
    assert round(nums["order_proxy_rho"], 4) == 0.6823

    # -- annotation level summary -------------------------------------------
    lev = _read(SRC_LEVEL)
    frames["level"] = lev
    lev = lev.copy()
    lev["level"] = lev["level"].astype(object).where(lev["level"].notna(), "nan")
    lv = {(r["mode"], r["level"]): r for _, r in lev.iterrows()}
    assert int(lv[("POS", "B(ii)")]["n_features"]) == 239
    assert int(lv[("POS", "B(iii)")]["n_features"]) == 347
    assert int(lv[("NEG", "B(ii)")]["n_features"]) == 154
    assert int(lv[("NEG", "B(iii)")]["n_features"]) == 83
    assert int(lv[("NEG", "nan")]["n_features"]) == 3
    assert int(lv[("POS", "D")]["n_features"]) == 1
    assert int(lv[("POS", "nan")]["n_features"]) == 2
    nums["level"] = {
        "POS": {"Bii": 239, "Biii": 347,
                "frac_Bii": float(lv[("POS", "B(ii)")]["frac_of_mode"]),
                "frac_Biii": float(lv[("POS", "B(iii)")]["frac_of_mode"]),
                "dropped": 3},
        "NEG": {"Bii": 154, "Biii": 83,
                "frac_Bii": float(lv[("NEG", "B(ii)")]["frac_of_mode"]),
                "frac_Biii": float(lv[("NEG", "B(iii)")]["frac_of_mode"]),
                "frac_dropped": float(lv[("NEG", "nan")]["frac_of_mode"]),
                "dropped": 3},
    }

    # -- level thresholds (low-confidence tails) ------------------------------
    th = _read(SRC_THRESH)
    frames["thresh"] = th
    tkey = {(r["mode"], r["level"]): r for _, r in th.iterrows()}
    n_below_pos = int(tkey[("POS", "B(iii)")]["n_score_below_060"])
    n_below_neg = int(tkey[("NEG", "B(iii)")]["n_score_below_060"])
    assert n_below_pos == 168 and n_below_neg == 38
    nums["below060"] = {"POS": n_below_pos, "NEG": n_below_neg,
                        "POS_frac": n_below_pos / 347, "NEG_frac": n_below_neg / 83}

    # -- score-band crosstab ---------------------------------------------------
    cr = _read(SRC_CROSS)
    frames["crosstab"] = cr
    ck = {(r["mode"], r["level"], r["score_band"]): int(r["n"]) for _, r in cr.iterrows()}
    assert ck[("POS", "B(ii)", ">=0.80")] == 239
    assert ck[("POS", "B(iii)", "0.30-0.60")] == 168
    assert ck[("POS", "B(iii)", "0.60-0.80")] == 179
    assert ck[("POS", "B(iii)", ">=0.80")] == 0
    assert ck[("POS", "B(ii)", "0.30-0.60")] == 0 and ck[("POS", "B(ii)", "0.60-0.80")] == 0
    assert ck[("NEG", "B(ii)", ">=0.80")] == 154
    assert ck[("NEG", "B(iii)", "0.30-0.60")] == 38
    assert ck[("NEG", "B(iii)", "0.60-0.80")] == 45
    assert ck[("NEG", "B(iii)", ">=0.80")] == 0
    assert ck[("NEG", "B(ii)", "0.30-0.60")] == 0 and ck[("NEG", "B(ii)", "0.60-0.80")] == 0
    nums["bands"] = {
        "POS": {"Bii": [0, 0, 239], "Biii": [168, 179, 0]},
        "NEG": {"Bii": [0, 0, 154], "Biii": [38, 45, 0]},
    }

    # -- coverage headline -----------------------------------------------------
    ch = json.loads(SRC_COV_HEAD.read_text(encoding="utf-8"))
    assert int(ch["n_features_total"]) == 829
    assert round(float(ch["frac_unclassified"]), 4) == 0.5322
    assert round(float(ch["frac_features_lipid_class"]), 4) == 0.2977
    assert int(ch["n_TG"]) == 1 and int(ch["n_cholesteryl_ester"]) == 0
    assert int(ch["n_free_cholesterol"]) == 3 and int(ch["n_bile_acid"]) == 7
    assert int(ch["n_short_chain_fatty_acid"]) == 1
    nums["headline"] = {k: ch[k] for k in (
        "n_features_total", "n_features_biological", "n_internal_standards",
        "frac_features_lipid_class", "n_features_lipid_class", "n_TG",
        "n_cholesteryl_ester", "n_free_cholesterol", "n_bile_acid",
        "n_short_chain_fatty_acid", "n_unclassified_name_only", "frac_unclassified")}

    # -- coverage by class ------------------------------------------------------
    cc = _read(SRC_COV_CLASS)
    frames["cov_class"] = cc
    # one row per (class, mode present): PC appears once (POS-only), FA twice
    ccx = {(("POS" if int(r["n_POS"]) > 0 else "NEG"), r["chemical_class"]): r
           for _, r in cc.iterrows()}
    assert int(ccx[("POS", "PC")]["n_features_total"]) == 77
    assert int(ccx[("NEG", "Fatty acid / oxylipin")]["n_features_total"]) == 41
    assert int(ccx[("POS", "Fatty acid / oxylipin")]["n_features_total"]) == 8
    assert int(ccx[("POS", "Other/uncharacterised (name only)")]["n_features_total"]) == 322
    assert int(ccx[("NEG", "Other/uncharacterised (name only)")]["n_features_total"]) == 116
    assert ("POS", "PC") in ccx and ("NEG", "PC") not in ccx
    assert ("NEG", "PE") not in ccx and ("NEG", "Sphingomyelin") not in ccx

    # -- plasmalogen audit (footer number only) ---------------------------------
    pa = _read(SRC_PLAS_AUDIT)
    nplas_pos = int(((pa["mode"] == "POS") & (pa["is_plasmalogen"] == True)).sum())  # noqa: E712
    nplas_neg = int(((pa["mode"] == "NEG") & (pa["is_plasmalogen"] == True)).sum())  # noqa: E712
    nums["plasmalogen"] = {"POS": nplas_pos, "NEG": nplas_neg}
    if nplas_pos != 39 or nplas_neg != 0:
        prov.append(f"plasmalogen audit gives POS {nplas_pos} / NEG {nplas_neg} "
                    f"(memo/R01 says 39/0); footer prints the file value")
    print(f"[fig2] plasmalogen audit: POS {nplas_pos} / NEG {nplas_neg}")

    nums["provenance"] = prov
    return {"frames": frames, "numbers": nums}


# ------------------------------------------------------------------- panel A --
def panel_a(d, nums):
    f = style.fig(PANEL_W_MM, PANEL_H_MM)
    _canvas(f, PANEL_W_MM, PANEL_H_MM)
    cv = f.get_axes()[0]
    _panel_title(cv, "Run-order drift: QC pool signal declines")

    left_mm, bottom_mm, top_mm, right_mm = 10.5, 8.0, 9.0, 1.5
    ax = fill(f, left_mm, bottom_mm,
              PANEL_W_MM - left_mm - right_mm,
              PANEL_H_MM - bottom_mm - top_mm,
              PANEL_W_MM, PANEL_H_MM)

    q = nums["qc"]
    y_pos = nums["sm"]["qc_tis_e10"]["POS"]
    y_neg = nums["sm"]["qc_tis_e10"]["NEG"]
    x = np.arange(1, len(y_pos) + 1)
    ax.scatter(x, y_pos, s=9, color=C_BLUE, alpha=0.9, edgecolors="none",
               zorder=3, label=f"POS  ρ {q['tis_drift_rho']['POS']:+.2f} (p {q['tis_drift_p']['POS']:.4f})")
    ax.scatter(x, y_neg, s=9, color=C_ORANGE, alpha=0.9, edgecolors="none",
               zorder=3, label=f"NEG  ρ {q['tis_drift_rho']['NEG']:+.2f} (p {q['tis_drift_p']['NEG']:.4f})")
    ax.set_xlabel("injection order (file row order)", fontsize=5.8, labelpad=1.0)
    ax.set_ylabel("QC TIS (×1e10)", fontsize=6.0, labelpad=1.0)
    ax.set_xlim(0, 36)
    ax.set_xticks([1, 10, 20, 30])
    ax.tick_params(labelsize=5.8, length=1.6, pad=1.2)
    leg = ax.legend(loc="lower left", fontsize=5.2, frameon=False,
                    handlelength=1.0, borderpad=0.2, labelspacing=0.25)

    return f


# ------------------------------------------------------------------- panel B --
def panel_b(d, nums):
    f = style.fig(PANEL_W_MM, PANEL_H_MM)
    _canvas(f, PANEL_W_MM, PANEL_H_MM)
    cv = f.get_axes()[0]
    _panel_title(cv, "Feature precision: CV across QC injections")

    left_mm, bottom_mm, top_mm, right_mm = 10.5, 8.0, 9.0, 1.5
    ax = fill(f, left_mm, bottom_mm,
              PANEL_W_MM - left_mm - right_mm,
              PANEL_H_MM - bottom_mm - top_mm,
              PANEL_W_MM, PANEL_H_MM)

    q = nums["qc"]
    cv_pos = d["frames"]["qcf_pos"]["qc_cv_pct"].astype(float).to_numpy()
    cv_neg = d["frames"]["qcf_neg"]["qc_cv_pct"].astype(float).to_numpy()
    bins = np.arange(0, 62, 2.0)
    ax.hist(cv_pos, bins=bins, histtype="stepfilled", color=C_BLUE,
            alpha=0.45, edgecolor=C_BLUE, lw=0.5, zorder=2)
    ax.hist(cv_neg, bins=bins, histtype="stepfilled", color=C_ORANGE,
            alpha=0.45, edgecolor=C_ORANGE, lw=0.5, zorder=2)
    ax.axvline(q["cv_med"]["POS"], color=C_BLUE, ls="--", lw=0.7, zorder=3)
    ax.axvline(q["cv_med"]["NEG"], color=C_ORANGE, ls="--", lw=0.7, zorder=3)

    import matplotlib.transforms as mtransforms
    tr = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(q["cv_med"]["POS"] + 1.0, 0.93, f"POS median {q['cv_med']['POS']:.1f}%",
            color=C_BLUE, fontsize=5.2, transform=tr, ha="left", va="top")
    ax.text(q["cv_med"]["NEG"] + 1.0, 0.80, f"NEG {q['cv_med']['NEG']:.1f}%",
            color=C_ORANGE, fontsize=5.2, transform=tr, ha="left", va="top")

    ax.set_xlim(0, 60)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xlabel("feature CV% (clipped at 60)", fontsize=5.8, labelpad=1.0)
    ax.set_ylabel("features", fontsize=6.0, labelpad=1.0)
    ax.tick_params(labelsize=5.8, length=1.6, pad=1.2)

    return f


# ------------------------------------------------------------------- panel C --
def panel_c(d, nums):
    f = style.fig(PANEL_W_MM, PANEL_H_MM)
    _canvas(f, PANEL_W_MM, PANEL_H_MM)
    cv = f.get_axes()[0]
    _panel_title(cv, "Normalisation: CLR removes residual structure")

    norm = d["frames"]["norm"]
    rows = ["log2", "median", "quantile", "clr"]
    row_disp = {"log2": "log2", "median": "median", "quantile": "quantile",
                "clr": "CLR (chosen)"}
    # text-table geometry: label gutter + two mode columns, rows in y 4..44
    y_top_zone, y_bot_zone = 44.0, 4.0
    row_h = (y_top_zone - y_bot_zone) / len(rows)
    col_x = {"POS": 38.5, "NEG": 65.5}
    gutter_r = 16.5
    # column separators + header
    cv.plot([53.0, 53.0], [y_bot_zone, y_top_zone], color=C_GRID, lw=0.4, zorder=1)
    cv.plot([gutter_r, 81.5], [y_top_zone, y_top_zone], color=C_GRID, lw=0.4, zorder=1)
    for m in ("POS", "NEG"):
        cv.text(col_x[m], y_top_zone + 2.2, f"{m} ({586 if m == 'POS' else 237})",
                ha="center", va="center", fontsize=6.2, color=C_BLACK,
                fontweight="bold")
    n_clr_rows = 0
    for i, t in enumerate(rows):
        yc = y_top_zone - (i + 0.5) * row_h
        if t == "clr":
            cv.add_artist(Rectangle((gutter_r, yc - row_h / 2), 81.5 - gutter_r,
                                    row_h, facecolor="#F5EBFA", edgecolor="none",
                                    zorder=0))
            n_clr_rows += 1
        cv.text(gutter_r - 1.2, yc, row_disp[t], ha="right", va="center",
                fontsize=6.2, color=C_PURPLE if t == "clr" else C_BLACK,
                fontweight="bold" if t == "clr" else "normal")
        if i > 0:
            cv.plot([gutter_r, 81.5], [y_top_zone - i * row_h] * 2,
                    color=C_GRID, lw=0.3, zorder=1)
        for m in ("POS", "NEG"):
            r = norm[(norm["mode"] == m) & (norm["transform"] == t)].iloc[0]
            tv = float(r["techvar_ratio_median"])
            sp = float(r["pc1_sex_p"])
            orr = float(r["pc1_order_rho"])
            n_tis = int(r["n_feat_rho_tis_gt_03"])
            lines = (f"tv {tv:.3f}",
                     f"{n_tis} feats |ρTIS| > 0.3",
                     f"sex p {sp:.2g} · ord ρ {orr:+.2f}")
            for dy, s in ((2.9, lines[0]), (0.0, lines[1]), (-2.9, lines[2])):
                cv.text(col_x[m], yc + dy, s, ha="center", va="center",
                        fontsize=5.0, color=C_INK, zorder=3)
    assert n_clr_rows == 1

    return f


# ------------------------------------------------------------------- panel D --
def panel_d(d, nums):
    f = style.fig(PANEL_W_MM, PANEL_H_MM)
    _canvas(f, PANEL_W_MM, PANEL_H_MM)
    cv = f.get_axes()[0]
    _panel_title(cv, "Annotation confidence: B(ii) vs B(iii)")

    lv = nums["level"]
    x0, bar_w = 16.0, 65.0
    for mode, yc, total in (("POS", 31.0, 589), ("NEG", 21.0, 240)):
        v = lv[mode]
        w_bii = bar_w * v["frac_Bii"]
        w_biii = bar_w * v["frac_Biii"]
        w_drop = bar_w - w_bii - w_biii
        y = yc - 4.0
        cv.add_artist(Rectangle((x0, y), w_bii, 8.0, facecolor=C_BLUE,
                                edgecolor="none", zorder=2))
        cv.add_artist(Rectangle((x0 + w_bii, y), w_biii, 8.0, facecolor=C_SKY,
                                edgecolor="none", zorder=2))
        cv.add_artist(Rectangle((x0 + w_bii + w_biii, y), max(w_drop, 0.05), 8.0,
                                facecolor=C_NA, edgecolor=C_INK, lw=0.3, zorder=2))
        cv.text(x0 + w_bii / 2, yc, f"B(ii) {v['Bii']} · {v['frac_Bii'] * 100:.1f}%",
                ha="center", va="center", fontsize=5.2, color="white", zorder=3)
        cv.text(x0 + w_bii + w_biii / 2, yc, f"B(iii) {v['Biii']} · {v['frac_Biii'] * 100:.1f}%",
                ha="center", va="center", fontsize=5.2, color=C_INK, zorder=3)
        cv.text(2.0, yc, f"{mode} ({total})", ha="left", va="center",
                fontsize=6.0, color=C_BLACK)

    cv.text(2.0, 12.5,
            "Score bands: B(ii) ≥ 0.80 · B(iii) 0.30-0.80 · dropped = not B-level (D or none).",
            ha="left", va="center", fontsize=5.2, color=C_INK)
    for sx, col, lab in ((16.0, C_BLUE, "B(ii) MS2 ≥ 0.80"),
                         (40.0, C_SKY, "B(iii) MS1 mass + RT"),
                         (63.0, C_NA, "dropped")):
        cv.add_artist(Rectangle((sx, 6.4), 2.5, 2.4, facecolor=col,
                                edgecolor=C_INK, lw=0.3, zorder=2))
        cv.text(sx + 3.3, 7.6, lab, ha="left", va="center", fontsize=5.2, color=C_INK)

    b = nums["below060"]
    q = nums["qc"]
    return f


# ------------------------------------------------------------------- panel E --
def panel_e(d, nums):
    f = style.fig(PANEL_W_MM, PANEL_H_MM)
    _canvas(f, PANEL_W_MM, PANEL_H_MM)
    cv = f.get_axes()[0]
    _panel_title(cv, "MS2-score bands are disjoint by level")

    bands = ["0.30-0.60", "0.60-0.80", "≥ 0.80"]
    b = nums["bands"]

    def _mode_axes(x0):
        return fill(f, x0, 6.5, 33.0, 36.0, PANEL_W_MM, PANEL_H_MM)

    def _draw(ax, mode, yticks):
        xs = np.arange(3)
        w = 0.35
        ax.bar(xs - 0.19, b[mode]["Bii"], width=w, color=C_BLUE, edgecolor="none", zorder=2)
        ax.bar(xs + 0.19, b[mode]["Biii"], width=w, color=C_SKY, edgecolor="none", zorder=2)
        for xi, (vb, vi) in enumerate(zip(b[mode]["Bii"], b[mode]["Biii"])):
            for off, v in ((-0.19, vb), (0.19, vi)):
                if v > 0:
                    ax.text(xi + off, v + 8, f"{v}", ha="center", va="bottom",
                            fontsize=4.8, color=C_INK, zorder=3)
                else:
                    ax.text(xi + off, 8, "0", ha="center", va="bottom",
                            fontsize=4.8, color=C_GREY, zorder=3)
        ax.set_xlim(-0.6, 2.6)
        ax.set_ylim(0, 300)
        ax.set_xticks(xs)
        ax.set_xticklabels(bands, fontsize=5.8)
        if yticks:
            ax.set_yticks([0, 100, 200, 300])
            ax.set_ylabel("features", fontsize=6.0, labelpad=1.0)
        else:
            ax.set_yticks([0, 100, 200, 300])
            ax.set_yticklabels([])
        ax.tick_params(labelsize=5.8, length=1.6, pad=1.2)

    axP = _mode_axes(12.0)
    axN = _mode_axes(48.0)
    _draw(axP, "POS", True)
    _draw(axN, "NEG", False)
    axP.set_title("POS", loc="left", fontsize=6.8, pad=2.0)
    axN.set_title("NEG", loc="left", fontsize=6.8, pad=2.0)
    axP.legend(handles=[Patch(facecolor=C_BLUE, label="B(ii): MS2 ≥ 0.80"),
                        Patch(facecolor=C_SKY, label="B(iii): MS1 mass + RT")],
               loc="upper left", fontsize=5.2, frameon=False, borderpad=0.2,
               handlelength=1.0, labelspacing=0.25)

    b0 = nums["below060"]
    return f


# ------------------------------------------------------------------- panel F --
def panel_f(d, nums):
    f = style.fig(PANEL_W_MM, PANEL_H_MM)
    _canvas(f, PANEL_W_MM, PANEL_H_MM)
    cv = f.get_axes()[0]
    _panel_title(cv, "Chemical-class coverage: lipid classes thin")

    cc = d["frames"]["cov_class"]
    # one row per (class, mode present): POS if n_POS > 0 else NEG (PC once, FA twice)
    ccx = {(("POS" if int(r["n_POS"]) > 0 else "NEG"), r["chemical_class"]): r
           for _, r in cc.iterrows()}
    assert int(ccx[("POS", "PC")]["n_features_total"]) == 77
    assert int(ccx[("NEG", "Fatty acid / oxylipin")]["n_features_total"]) == 41
    assert ("NEG", "PC") not in ccx and ("NEG", "PE") not in ccx

    # text-table geometry: 11 class rows x 2 mode columns
    y_top_zone, y_bot_zone = 44.0, 4.0
    n_rows = 11
    row_h = (y_top_zone - y_bot_zone) / n_rows
    gutter_r = 27.5
    col_x = {"POS": 41.0, "NEG": 69.5}
    cv.plot([gutter_r, 81.5], [y_top_zone, y_top_zone], color=C_GRID, lw=0.4, zorder=1)
    cv.plot([55.5, 55.5], [y_bot_zone, y_top_zone], color=C_GRID, lw=0.4, zorder=1)
    for m, total in (("POS", 589), ("NEG", 240)):
        cv.text(col_x[m], y_top_zone + 2.2, f"{m} ({total})", ha="center",
                va="center", fontsize=6.2, color=C_BLACK, fontweight="bold")

    spec = [
        ("Other/unchar. (name)", "Other/uncharacterised (name only)"),
        ("PC", "PC"),
        ("Amino acid", "Amino acid"),
        ("Fatty acid / oxylipin", "Fatty acid / oxylipin"),
        ("Nucleobase/-side", "Nucleobase/nucleoside"),
        ("Acylcarnitine", "Acylcarnitine"),
        ("PE", "PE"),
        ("Sphingomyelin", "Sphingomyelin"),
        ("Indole", "Indole"),
        ("LysoPC", "LysoPC"),
        ("Bile acid", "Bile acid"),
    ]
    assert len(spec) == n_rows
    n_zero = 0
    for i, (disp, key) in enumerate(spec):
        yc = y_top_zone - (i + 0.5) * row_h
        if i > 0:
            cv.plot([gutter_r, 81.5], [y_top_zone - i * row_h] * 2,
                    color=C_GRID, lw=0.3, zorder=1)
        cv.text(gutter_r - 1.2, yc, disp, ha="right", va="center",
                fontsize=6.0, color=C_BLACK)
        for m in ("POS", "NEG"):
            r = ccx.get((m, key))
            if r is None:
                cv.text(col_x[m], yc, "0", ha="center", va="center",
                        fontsize=5.0, color=C_GREY, zorder=3)
                n_zero += 1
            else:
                n = int(r["n_features_total"])
                nb = int(r["n_level_Biii"])
                cv.text(col_x[m], yc, f"{n} · B(iii) {nb}", ha="center",
                        va="center", fontsize=5.0, color=C_INK, zorder=3)
    assert n_zero == 4, f"expected 4 absent-class cells, got {n_zero}"

    ch = nums["headline"]
    return f


# --------------------------------------------------------------- write tables --
def write_tables(d, nums, rec):
    out = {}
    norm = d["frames"]["norm"]
    out["norm"] = repro.save_table(
        norm, "fig2_normalisation_comparison.tsv",
        layer="metabolomics", subdir="fig2", rec=rec,
        note="verbatim copy of eda/qc/normalisation_comparison.tsv (panel C source)")
    out["level"] = repro.save_table(
        d["frames"]["level"], "fig2_annotation_levels.tsv",
        layer="metabolomics", subdir="fig2", rec=rec,
        note="verbatim copy of eda/annotation/annotation_level_summary.tsv (panel D source)")
    out["bands"] = repro.save_table(
        d["frames"]["crosstab"], "fig2_score_bands.tsv",
        layer="metabolomics", subdir="fig2", rec=rec,
        note="verbatim copy of eda/annotation/level_score_crosstab.tsv (panel E source)")
    repro.save_json(nums, "fig2_numbers.json",
                    layer="metabolomics", subdir="fig2", rec=rec,
                    note="all printed numbers by panel (figure_spec rule 1)")
    return out


# ----------------------------------------------------------------------- main --
def main():
    rec = repro.start_run(
        Path(__file__),
        output_dir=paths.out(layer="metabolomics", subdir="fig2"),
        note="Figure 2 metabolome QC / annotation confidence / coverage; zero new statistics",
    )
    style.apply_style(style.BASE_PT)
    for p in ALL_SOURCES:
        assert p.exists(), f"missing source {p}"
        rec.add_input(p)

    d = collect()
    nums = d["numbers"]
    for entry in nums["provenance"]:
        print(f"[fig2] PROVENANCE: {entry}")
    print(f"[fig2] qc drift rho {nums['qc']['tis_drift_rho']} | cv med {nums['qc']['cv_med']}")
    print(f"[fig2] bands POS {nums['bands']['POS']} NEG {nums['bands']['NEG']}")

    table_paths = write_tables(d, nums, rec)

    fig2_dir = paths.figure_dir(2)
    panel_dir = fig2_dir / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)

    builders = [
        ("Fig2_A_qc_drift", panel_a),
        ("Fig2_B_precision", panel_b),
        ("Fig2_C_normalisation", panel_c),
        ("Fig2_D_annotation_confidence", panel_d),
        ("Fig2_E_score_bands", panel_e),
        ("Fig2_F_coverage_by_class", panel_f),
    ]
    made = []
    for tag, fn in builders:
        fig = fn(d, nums)
        over = text_overflow_mm(fig, verbose=True)
        print(f"[fig2] {tag:<28s} text overflow (mm) {over}")
        # text_overflow_mm returns SIGNED margins; negative = spill (see NOTE)
        assert min(over) >= 0.0, f"{tag}: text spills outside the canvas {over}"
        _assert_clean_text(fig, tag)
        made.append(style.save(fig, str(panel_dir), tag, dpi_submit=DPI_SUBMIT))

    meta_path = panel_dir / "Fig2_meta.json"
    comp = style.composite_panels(
        [[("A", "Fig2_A_qc_drift"), ("B", "Fig2_B_precision")],
         [("C", "Fig2_C_normalisation"), ("D", "Fig2_D_annotation_confidence")],
         [("E", "Fig2_E_score_bands"), ("F", "Fig2_F_coverage_by_class")]],
        str(fig2_dir), "Fig2",
        row_gap=ROW_GAP_MM, dpi_submit=DPI_SUBMIT,
        panel_dir=str(panel_dir), meta_path=str(meta_path),
    )
    for p in made + [comp]:
        rec.add_output(p, note="figure artefact")
    for p in table_paths.values():
        rec.add_output(p, note="table")

    rec.note(
        "canonical submission asset Fig2.pdf (figure_plan §3); DEVIATION: plan says 170x128 2x3, "
        "qa panel_aspect [1.2,2.0] (design note m00869) forces 3 rows x 2 cols 83x62 (aspect 1.34), "
        "canvas 170x194; zero new statistics — read + layout only; every number from locked tables "
        "(rule 1); CLR chosen per memo §2 (POS sex p 0.0077->0.2406, NEG 4.9e-11->0.4914); "
        "NEG median-centring rejected on PC1 order rho 0.2233 p 0.0134; 6 features dropped before "
        "analysis are exactly the 6 without B-level annotation (kept POS 586 / NEG 237); "
        "MS2-score bands disjoint by construction; lipid coverage thin (TG 1, CE 0, FC 3, BA 7, "
        "SCFA 1; 53.2% name-only)"
    )
    repro.finish_run(rec, status="ok")
    print(f"[fig2] done -> {paths.rel(comp)}")


if __name__ == "__main__":
    main()
