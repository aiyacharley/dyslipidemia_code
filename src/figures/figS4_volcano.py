"""Figure S4 - metabolome volcano plots: lipid global-FDR (POS) vs the
NEG mode as a structural control.

Supplementary item S7 (supports sections 3.2 and 4.2).  Zero new
statistics: the script only reads locked tables, filters rows, applies
the display transform -log10(q), and lays the panels out.

Panels (170 x 69 mm, 1 row x 2 cols, cell 83 x 69 mm, gap 4 mm):
  A  POS metabolites: 2356 lipid-association tests (589 features x 4
     lipid exposures) from lipid_global_fdr.tsv; x = beta, y =
     -log10(q_global); colour = exposure; open black rings = the 37
     tests with q_global < 0.05; grey triangles = plasmalogen/ether
     features (producer's own name rule from
     src/99_lead_check_lipid_plasmalogen.py).
  B  NEG metabolites: 237 limma tests (mode NEG, contrast DL_vs_NL,
     adjusted) from differential_confirmed.tsv; x = logFC, y =
     -log10(q_limma); 0 / 237 reach q < 0.05 - the structural-control
     null that the POS panel is read against.
Cross-check: the 237 rows shown equal the limma_all.tsv rows with the
same filter (asserted in collect()).
"""
from __future__ import annotations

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
from components import volcano  # noqa: E402
import matplotlib.text as mtext  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from utils import paths, repro  # noqa: E402

PANEL_W_MM = 83.0
PANEL_H_MM = 69.0
ROW_GAP_MM = style.ROW_GAP_MM
COL_GAP_MM = style.COL_GAP_MM
DPI_SUBMIT = style.DPI_SUBMIT

OUT = Path(paths.OUTPUT_DIR)
SRC_GFD = OUT / "99_repro" / "lead_check" / "lipid_global_fdr.tsv"
METAB_CONF = OUT / "03_metabolomics" / "confirmed"
SRC_DC = METAB_CONF / "differential_confirmed.tsv"
LM_DIR = OUT / "03_metabolomics" / "eda" / "limma"
lm_files = sorted(LM_DIR.glob("limma_all*.tsv"))
assert len(lm_files) == 1, "expected exactly one limma_all table, found %s" % (
    [p.name for p in lm_files],)
SRC_LM = lm_files[0]
ALL_SOURCES = [SRC_GFD, SRC_DC, SRC_LM]

SUP = Path(paths.FIGURE_DIR) / "supplementary"
PANELS = SUP / "panels"
# 2026-11-12 consolidation: this script produces the A/B panels of the MERGED
# FigS3_metabolome_power (see figS_assemble_merged.py).  Its own composite is
# an intermediate build artefact (int_ prefix, NOT canonical, NOT packaged).
COMP_NAME = "int_figS4_volcano"
TAG_A = "FigS3_A_pos_volcano"
TAG_B = "FigS3_B_neg_control"

EXPOSURE_COLOR = {"TC": style.BLUE, "TG": style.VERMILLION,
                  "LDLC": style.GREEN, "HDLC": style.PURPLE}
PLAS_RE = r"\(P-|\bP-"          # producer's own rule (99_lead_check script)
C_NS = style.DIRECTION_COLOR["ns"]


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
    w, h = style.canvas_mm(fig)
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


def _panel_title(cv, s):
    cv.text(5.2, PANEL_H_MM - 3.1, s, ha="left", va="center", fontsize=7.2,
            color=style.BLACK, fontweight="bold")


def _assert_clean_text(fig, tag):
    for t in fig.findobj(mtext.Text):
        s = t.get_text()
        for banned in ("8424", "8436"):
            assert banned not in s, "%s: forbidden number %s in %r" % (
                tag, banned, s[:60])


def _read(path, **kw):
    return pd.read_csv(path, sep="\t", encoding="utf-8", **kw)


# ---------------------------------------------------------------- data
def collect():
    nums: dict = {}

    gf = _read(SRC_GFD)
    assert list(gf.columns) == ["feature", "beta", "se", "p", "q", "n",
                                "exposure", "q_global"], \
        "unexpected lipid_global_fdr columns: %s" % list(gf.columns)
    assert len(gf) == 2356
    gf["is_pl"] = gf["feature"].astype(str).str.contains(PLAS_RE, regex=True)
    gf["global_sig"] = gf["q_global"].astype(float) < 0.05
    nums["n_tests_pos"] = int(len(gf))
    nums["n_features_pos"] = int(gf["feature"].nunique())
    nums["n_sig_pos"] = int(gf["global_sig"].sum())
    nums["n_sig_pos_by_exposure"] = {
        k: int(v) for k, v in
        gf[gf["global_sig"]]["exposure"].value_counts().to_dict().items()}
    nums["beta_min"] = float(gf["beta"].min())
    nums["beta_max"] = float(gf["beta"].max())
    nums["q_global_min"] = float(gf["q_global"].min())
    nums["n_pl_features_pos"] = int(
        gf.loc[gf["exposure"] == "TC", "is_pl"].sum())
    nums["n_pl_among_sig"] = int(
        (gf["is_pl"] & gf["global_sig"]).sum())

    dc = _read(SRC_DC)
    assert "feature_id" in dc.columns and "logFC" in dc.columns \
        and "q_limma" in dc.columns and "mode" in dc.columns \
        and "contrast" in dc.columns and "adjusted" in dc.columns \
        and "is_plasmalogen" in dc.columns and "chemical_class" in dc.columns, \
        "unexpected differential_confirmed columns: %s" % list(dc.columns)
    adj = dc["adjusted"].astype(str).isin(["True"])
    neg = dc[(dc["mode"] == "NEG") & (dc["contrast"] == "DL_vs_NL") & adj]
    lm = _read(SRC_LM)
    assert len(lm) == 3292
    lmadj = lm["adjusted"].astype(str).isin(["True"])
    lmneg = lm[(lm["mode"] == "NEG") & (lm["contrast"] == "DL_vs_NL") & lmadj]
    nums["limma_crosscheck_neg_rows"] = int(len(lmneg))
    assert len(neg) == len(lmneg), \
        "cross-check failed: differential_confirmed NEG rows %d != limma_all %d" \
        % (len(neg), len(lmneg))
    nums["n_tests_neg"] = int(len(neg))
    nums["n_sig_neg"] = int((neg["q_limma"].astype(float) < 0.05).sum())
    nums["neg_min_q_limma"] = float(neg["q_limma"].astype(float).min())
    nums["neg_logfc_min"] = float(neg["logFC"].min())
    nums["neg_logfc_max"] = float(neg["logFC"].max())
    nums["n_plasmalogen_neg"] = int(
        neg["is_plasmalogen"].astype(str).isin(["True"]).sum())
    nums["neg_top_chemical_class"] = {
        str(k): int(v) for k, v in
        neg["chemical_class"].value_counts().head(4).to_dict().items()}
    return gf, neg, nums


def _pin_ticks(ax):
    """Drop out-of-view ticks (locator emits them beyond the view limits and
    their labels render outside the axes - same pitfall as components.forest)."""
    x0, x1 = ax.get_xlim()
    ax.set_xticks([t for t in ax.get_xticks() if x0 <= t <= x1])
    y0, y1 = ax.get_ylim()
    ax.set_yticks([t for t in ax.get_yticks() if y0 <= t <= y1])


# ---------------------------------------------------------------- panels
def build_panel_a(gf):
    fig = style.fig(PANEL_W_MM, PANEL_H_MM)
    cv = _canvas(fig, PANEL_W_MM, PANEL_H_MM)
    _panel_title(cv, "POS metabolites (lipid associations)")
    ax = _axes_at(fig, 16.0, 11.5, PANEL_W_MM - 16.0 - 2.8,
                  PANEL_H_MM - 11.5 - 7.0)
    n = len(gf)
    n_sig = int(gf["global_sig"].sum())
    volcano(ax, gf, feature_col="feature", x_col="beta", q_col="q_global",
            category_col="exposure", highlight_col="global_sig",
            colors=EXPOSURE_COLOR, size=2.2, alpha=0.55, label_top=0,
            legend=False, xtitle=r"$\beta$ for log(lipid)",
            ytitle=r"$-\log_{10}q$")
    _pin_ticks(ax)
    # plasmalogen / ether overlay: same positions, triangle markers
    for cat in EXPOSURE_COLOR:
        m = gf["is_pl"] & (gf["exposure"] == cat)
        if m.any():
            ax.scatter(gf.loc[m, "beta"],
                       -np.log10(gf.loc[m, "q_global"].astype(float)),
                       marker="^", s=6.0, color=EXPOSURE_COLOR[cat],
                       edgecolor="none", zorder=4)
    handles = [Line2D([], [], ls="", marker="o", ms=3.0, color=c, label=e)
               for e, c in EXPOSURE_COLOR.items()]
    handles.append(Line2D([], [], ls="", marker="^", ms=3.0,
                          color=style.GREY, label="Plasmalogen"))
    ax.legend(handles=handles, loc="upper left", handlelength=0.8,
              handletextpad=0.4, borderaxespad=0.2, labelspacing=0.22,
              prop={"size": 5.5})
    ax.text(0.97, 0.955, "%d / %d q<0.05" % (n_sig, n), transform=ax.transAxes,
            ha="right", va="top", fontsize=5.5, color=style.INK)
    # label the threshold line just above it at the right edge (blended
    # transform keeps it glued to the line whatever the y range)
    import matplotlib.transforms as mtransforms
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(0.99, -np.log10(0.05) + 0.06, "q = 0.05", transform=trans,
            ha="right", va="bottom", fontsize=5.0, color=style.REF_LINE)
    return fig


def build_panel_b(neg):
    fig = style.fig(PANEL_W_MM, PANEL_H_MM)
    cv = _canvas(fig, PANEL_W_MM, PANEL_H_MM)
    _panel_title(cv, "NEG metabolites (structural control)")
    ax = _axes_at(fig, 16.0, 11.5, PANEL_W_MM - 16.0 - 2.8,
                  PANEL_H_MM - 11.5 - 7.0)
    n = len(neg)
    n_sig = int((neg["q_limma"].astype(float) < 0.05).sum())
    volcano(ax, neg, feature_col="feature_id", x_col="logFC",
            q_col="q_limma", category_col="_not_a_column_",
            highlight_col="_not_a_column_", point_color=C_NS,
            size=2.6, alpha=0.9, label_top=0, legend=False,
            ylim=(0, 3.0), xtitle=r"$\log_2$ fold change",
            ytitle=r"$-\log_{10}q$")
    _pin_ticks(ax)
    ax.text(0.03, 0.955, "%d / %d q<0.05" % (n_sig, n), transform=ax.transAxes,
            ha="left", va="top", fontsize=5.5, color=style.INK)
    return fig


# ---------------------------------------------------------------- main
def main() -> None:
    for p in ALL_SOURCES:
        assert p.exists(), "missing source table: %s" % p
    style.apply_style(style.BASE_PT)
    PANELS.mkdir(parents=True, exist_ok=True)

    rec = repro.start_run(
        script=Path(__file__).name, output_dir=str(SUP), seeds={},
        note=("FigS4 metabolome volcano panels (supplementary item S7; "
              "supports sections 3.2 and 4.2). Zero new statistics: "
              "read-only layout; y = -log10(q) display transform only. "
              "Panel A: all 2356 lipid-association tests (589 POS features "
              "x 4 lipid exposures) from 99_repro/lead_check/"
              "lipid_global_fdr.tsv (q_global is per feature x exposure, "
              "the 'most conservative' pooled BH q from the producer "
              "script 99_lead_check_lipid_plasmalogen.py); colour = "
              "exposure; open rings = q_global<0.05; grey triangles = "
              "plasmalogen/ether features by the producer's own name rule. "
              "Panel B: 237 NEG limma tests (mode NEG, contrast DL_vs_NL, "
              "adjusted) from 03_metabolomics/confirmed/"
              "differential_confirmed.tsv, cross-checked row-for-row "
              "against limma_all.tsv (asserted); 0/237 reach q<0.05 and 0 "
              "are plasmalogen - shown as the structural-control null, no "
              "plasmalogen overlay drawn there. Canvas 170 x 69 mm, two "
              "83 mm panels (brief said ~75 mm; height set with the "
              "panel-aspect guard w/h=1.20)."))
    for p in ALL_SOURCES:
        rec.add_input(p)

    gf, neg, nums = collect()
    repro.save_json(nums, "figS4_numbers.json", layer="metabolomics",
                    subdir="figS4", rec=rec,
                    note="all displayed/derived layout numbers for FigS4")

    for tag, fig in ((TAG_A, build_panel_a(gf)),
                     (TAG_B, build_panel_b(neg))):
        over = text_overflow_mm(fig, verbose=True)
        assert max(over) <= 0.0, "%s text overflow %s" % (tag, (over,))
        _assert_clean_text(fig, tag)
        style.save(fig, str(PANELS), tag, dpi_submit=DPI_SUBMIT)

    style.composite_panels(
        [[("A", TAG_A), ("B", TAG_B)]], str(SUP), COMP_NAME,
        row_gap=ROW_GAP_MM, col_gap=COL_GAP_MM, dpi=style.DPI_PREVIEW,
        dpi_submit=DPI_SUBMIT, panel_dir=str(PANELS),
        meta_path=str(PANELS / (COMP_NAME + "_meta.json")))

    for tag in (TAG_A, TAG_B):
        for p in sorted(PANELS.glob(tag + "*")):
            rec.add_output(p)
    for p in sorted(SUP.glob(COMP_NAME + "*")):
        rec.add_output(p)

    rec.note("Displayed numbers: Panel A %d tests / %d features, %d "
             "q_global<0.05 (by exposure %s), beta range %.3g..%.3g, "
             "q_global min %.4g, %d plasmalogen features marked, %d "
             "plasmalogen among the significant. Panel B %d tests, %d "
             "q_limma<0.05 (min q %.4g), logFC range %.3g..%.3g, %d "
             "plasmalogen features (none drawn); top chemical classes %s. "
             "limma_all cross-check: %d NEG rows."
             % (nums["n_tests_pos"], nums["n_features_pos"],
                nums["n_sig_pos"], nums["n_sig_pos_by_exposure"],
                nums["beta_min"], nums["beta_max"], nums["q_global_min"],
                nums["n_pl_features_pos"], nums["n_pl_among_sig"],
                nums["n_tests_neg"], nums["n_sig_neg"],
                nums["neg_min_q_limma"], nums["neg_logfc_min"],
                nums["neg_logfc_max"], nums["n_plasmalogen_neg"],
                nums["neg_top_chemical_class"],
                nums["limma_crosscheck_neg_rows"]))
    repro.finish_run(rec, status="ok")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        _rec = repro.current_run()
        if _rec is not None:
            repro.fail_run(exc, _rec)
        raise
