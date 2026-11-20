"""Figure S5 - power curves and Monte-Carlo validation of the power model.

Supplementary item S12 (supports section 2.4, Fig 4-E/F).  Zero new
statistics: the script only reads the locked power tables and lays the
panels out; every displayed number (power values, m, thresholds, n, MC
points) comes from the source tables.

Panels (170 x 69 mm, 1 row x 2 cols, cell 83 x 69 mm, gap 4 mm):
  A  power vs effect size r (analysis_set = "all"): one line per
     outcome family from power_curve.tsv (power_at_r_025/030/050);
     80% power reference and the G4 threshold r = 0.25.
  B  Monte-Carlo validation: predicted (power_analytic) vs simulated
     (power_mc) power from power_mc_validation.tsv with the identity
     line; one labelled point per validation row.

Deviations recorded in the run note: the group-contrast power columns
(min_g_power80, Cohen-g family) are not plottable on the r axis and are
omitted from panel A; the min_r_power80 markers (4 values clustered
within 0.8 mm on the 80% line) are recorded in the numbers JSON instead
of being drawn.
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
import matplotlib.text as mtext  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from utils import paths, repro  # noqa: E402

PANEL_W_MM = 83.0
PANEL_H_MM = 69.0
ROW_GAP_MM = style.ROW_GAP_MM
COL_GAP_MM = style.COL_GAP_MM
DPI_SUBMIT = style.DPI_SUBMIT

OUT = Path(paths.OUTPUT_DIR)
POWER_DIR = OUT / "04_integration" / "power"
pc_files = sorted(POWER_DIR.glob("power_curve*.tsv"))
mc_files = sorted(POWER_DIR.glob("power_mc_validation*.tsv"))
assert len(pc_files) == 1, "expected one power_curve table, found %s" % (
    [p.name for p in pc_files],)
assert len(mc_files) == 1, "expected one power_mc_validation table, found %s" % (
    [p.name for p in mc_files],)
SRC_PC = pc_files[0]
SRC_MC = mc_files[0]
ALL_SOURCES = [SRC_PC, SRC_MC]

SUP = Path(paths.FIGURE_DIR) / "supplementary"
PANELS = SUP / "panels"
# 2026-11-12 consolidation: this script produces the C/D panels of the MERGED
# FigS3_metabolome_power (see figS_assemble_merged.py).  Its own composite is
# an intermediate build artefact (int_ prefix, NOT canonical, NOT packaged);
# its letters follow the merged scheme (C/D).
COMP_NAME = "int_figS5_power_mc"
TAG_A = "FigS3_C_power_curves"
TAG_B = "FigS3_D_mc_validation"

SHORT = {"species": "Species", "pathways": "Pathways",
         "metab_POS": "POS", "metab_NEG": "NEG"}
LAYER_STYLE = {
    "species": (style.LAYER_COLOR["species"], "o", "-"),
    "pathways": (style.LAYER_COLOR["pathways"], "s", "-"),
    "metab_POS": (style.ORANGE, "^", "-"),
    "metab_NEG": (style.ORANGE, "D", "--"),
}
# per-point label offsets (points): (dx, dy, ha) - tuned to the actual
# point positions so labels never overlap the identity line or each other
LABEL_OFFSET = {
    "pathways@0.2": (5, -1, "left"),
    "pathways@0.3": (5, -6, "left"),
    "pathways@0.5": (-5, -4, "right"),
    "metab_POS@0.3": (-5, -2, "right"),
    "species@0.3": (5, -1, "left"),
    "metab_POS@0.25": (5, 3, "left"),
    "pathways@0.44": (-5, 2, "right"),
}
R_COLS = [("power_at_r_025", 0.25), ("power_at_r_030", 0.30),
          ("power_at_r_050", 0.50)]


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

    pc = _read(SRC_PC)
    assert list(pc.columns) == [
        "layer", "layer_label", "analysis_set", "analysis_set_label",
        "m_features", "alpha", "n_continuous", "n1", "n2", "n_covariates",
        "bh_threshold_p", "min_r_alpha", "min_r_power80", "power_at_r_025",
        "power_at_r_030", "power_at_r_050", "min_g_alpha", "min_g_power80",
        "g4_effect_threshold", "can_reach_g4_at_80pct"], \
        "unexpected power_curve columns: %s" % list(pc.columns)
    assert len(pc) == 28
    allr = pc[pc["analysis_set"] == "all"].copy()
    assert len(allr) == 4, "expected 4 'all' rows, got %d" % len(allr)
    assert set(allr["layer"]) == set(LAYER_STYLE), \
        "unexpected layers: %s" % sorted(allr["layer"])
    n1r, n2r, ncr = allr["n1"].iloc[0], allr["n2"].iloc[0], \
        allr["n_continuous"].iloc[0]
    n1v = int(n1r) if pd.notna(n1r) else 0
    n2v = int(n2r) if pd.notna(n2r) else 0
    ncv = int(ncr) if pd.notna(ncr) else 0
    n_val = (n1v + n2v) if (n1v + n2v) else ncv
    assert n_val == 122, "cohort n changed: %s" % n_val
    nums["n_cohort"] = n_val
    nums["power_all"] = {}
    for _, r in allr.iterrows():
        layer = str(r["layer"])
        assert float(r["g4_effect_threshold"]) == 0.25
        nums["power_all"][layer] = dict(
            m_features=int(r["m_features"]),
            bh_threshold_p=float(r["bh_threshold_p"]),
            min_r_alpha=float(r["min_r_alpha"]),
            min_r_power80=float(r["min_r_power80"]),
            power_at_r_025=float(r["power_at_r_025"]),
            power_at_r_030=float(r["power_at_r_030"]),
            power_at_r_050=float(r["power_at_r_050"]),
            min_g_alpha=float(r["min_g_alpha"]),
            min_g_power80=float(r["min_g_power80"]),
            g4_effect_threshold=float(r["g4_effect_threshold"]),
            can_reach_g4_at_80pct=bool(r["can_reach_g4_at_80pct"]))

    mc = _read(SRC_MC)
    assert list(mc.columns) == [
        "layer", "n", "m", "rho_true", "n_covariates", "point",
        "power_analytic", "power_mc", "abs_diff", "mean_r_hat", "sd_r_hat",
        "n_rep", "interpretation"], \
        "unexpected power_mc_validation columns: %s" % list(mc.columns)
    assert len(mc) == 7
    assert (mc["n_rep"].astype(int) == 400).all()
    assert (mc["n"].astype(int) == n_val).all()
    nums["mc_n_rep"] = 400
    nums["mc_max_abs_diff"] = float(mc["abs_diff"].max())
    nums["mc_rows"] = [
        dict(layer=str(r["layer"]), m=int(r["m"]),
             rho_true=float(r["rho_true"]), point_label=str(r["point"]),
             power_analytic=float(r["power_analytic"]),
             power_mc=float(r["power_mc"]),
             abs_diff=float(r["abs_diff"]))
        for _, r in mc.iterrows()]
    for _, r in mc.iterrows():
        key = "%s@%g" % (r["layer"], float(r["rho_true"]))
        assert key in LABEL_OFFSET, "no label offset for %s" % key
    return pc, allr, mc, nums


# ---------------------------------------------------------------- panels
def build_panel_a(allr, n_val):
    fig = style.fig(PANEL_W_MM, PANEL_H_MM)
    cv = _canvas(fig, PANEL_W_MM, PANEL_H_MM)
    _panel_title(cv, "Power vs effect size (n = %d)" % n_val)
    ax = _axes_at(fig, 14.0, 10.5, PANEL_W_MM - 14.0 - 2.8,
                  PANEL_H_MM - 10.5 - 7.0)
    xs = [r for _, r in R_COLS]
    for layer in ("species", "pathways", "metab_POS", "metab_NEG"):
        row = allr[allr["layer"] == layer].iloc[0]
        ys = [float(row[c]) for c, _ in R_COLS]
        col, marker, ls = LAYER_STYLE[layer]
        ax.plot(xs, ys, color=col, marker=marker, ls=ls, lw=1.0, ms=2.6,
                markeredgecolor=style.BLACK, markeredgewidth=0.2, zorder=3)
    ax.axhline(0.8, color=style.REF_LINE, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.axvline(0.25, color=style.REF_LINE, lw=0.5, ls=(0, (3, 2)), zorder=1)
    handles = []
    for layer in ("species", "pathways", "metab_POS", "metab_NEG"):
        m = int(allr.loc[allr["layer"] == layer, "m_features"].iloc[0])
        col, marker, ls = LAYER_STYLE[layer]
        handles.append(Line2D([], [], color=col, marker=marker, ls=ls, lw=1.0,
                              ms=2.6, label="%s (m = %d)" % (SHORT[layer], m)))
    handles.append(Line2D([], [], color=style.REF_LINE, ls=(0, (3, 2)), lw=0.5,
                          label="80% power"))
    handles.append(Line2D([], [], color=style.REF_LINE, ls=(0, (3, 2)), lw=0.5,
                          label="G4 r = 0.25"))
    ax.legend(handles=handles, loc="upper left", handlelength=1.4,
              borderaxespad=0.3, labelspacing=0.22, prop={"size": 5.0})
    ax.set_xlim(0.235, 0.52)
    ax.set_ylim(0, 1.04)
    ax.set_xticks(xs)
    ax.set_xticklabels(["0.25", "0.30", "0.50"])
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("Effect size r")
    ax.set_ylabel("Power")
    return fig


def build_panel_b(mc):
    fig = style.fig(PANEL_W_MM, PANEL_H_MM)
    cv = _canvas(fig, PANEL_W_MM, PANEL_H_MM)
    _panel_title(cv, "Monte-Carlo validation")
    ax = _axes_at(fig, 14.0, 10.5, PANEL_W_MM - 14.0 - 2.8,
                  PANEL_H_MM - 10.5 - 7.0)
    ax.plot([0, 1], [0, 1], color=style.REF_LINE, lw=0.6, ls=(0, (3, 2)),
            zorder=1)
    for layer in dict.fromkeys(mc["layer"].tolist()):
        sub = mc[mc["layer"] == layer]
        col = LAYER_STYLE[layer][0]
        ax.scatter(sub["power_analytic"].astype(float),
                   sub["power_mc"].astype(float), s=10, color=col,
                   edgecolor=style.BLACK, linewidth=0.25, zorder=3)
    for _, r in mc.iterrows():
        key = "%s@%g" % (r["layer"], float(r["rho_true"]))
        dx, dy, ha = LABEL_OFFSET[key]
        label = "%s $\\rho$=%g" % (SHORT[str(r["layer"])],
                                   float(r["rho_true"]))
        ax.annotate(label, xy=(float(r["power_analytic"]),
                               float(r["power_mc"])),
                    xytext=(dx, dy), textcoords="offset points", ha=ha,
                    va="center", fontsize=5.0, color=style.INK, zorder=5)
    handles = [Line2D([], [], ls="", marker="o", ms=3.0,
                      color=LAYER_STYLE[lay][0], label=SHORT[lay])
               for lay in dict.fromkeys(mc["layer"].tolist())]
    handles.append(Line2D([], [], color=style.REF_LINE, ls=(0, (3, 2)),
                          lw=0.6, label="x = y"))
    ax.legend(handles=handles, loc="lower right", handlelength=0.8,
              borderaxespad=0.3, labelspacing=0.22, prop={"size": 5.0})
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("Analytic power (predicted)")
    ax.set_ylabel("Monte-Carlo power (n_rep = 400)")
    return fig


# ---------------------------------------------------------------- main
def main() -> None:
    for p in ALL_SOURCES:
        assert p.exists(), "missing source table: %s" % p
    style.apply_style(style.BASE_PT)
    PANELS.mkdir(parents=True, exist_ok=True)

    rec = repro.start_run(
        script=Path(__file__).name, output_dir=str(SUP), seeds={},
        note=("FigS5 power curves + Monte-Carlo validation (supplementary "
              "item S12; supports section 2.4, Fig 4-E/F). Zero new "
              "statistics: read-only layout of power_curve.tsv (28 rows, "
              "analysis_set='all' shown) and power_mc_validation.tsv (7 "
              "rows). Panel A: power vs effect size r from the "
              "power_at_r_025/030/050 columns, one line per outcome "
              "family; 80% power line and the table's G4 threshold r=0.25. "
              "Panel B: predicted (power_analytic) vs simulated (power_mc) "
              "power with the identity line, one labelled point per "
              "validation row. Deviations: group-contrast power columns "
              "(min_g_power80, Cohen-g) are not plottable on the r axis "
              "and are omitted from panel A; min_r_power80 values cluster "
              "within 0.8 mm on the 80% line so they are recorded in the "
              "numbers JSON instead of being drawn. Canvas 170 x 69 mm "
              "(brief said ~75 mm; height set with the panel-aspect guard "
              "w/h=1.20)."))
    for p in ALL_SOURCES:
        rec.add_input(p)

    pc, allr, mc, nums = collect()
    repro.save_json(nums, "figS5_numbers.json", layer="integration",
                    subdir="figS5", rec=rec,
                    note="all displayed/derived layout numbers for FigS5")

    for tag, fig in ((TAG_A, build_panel_a(allr, nums["n_cohort"])),
                     (TAG_B, build_panel_b(mc))):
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

    pa = nums["power_all"]
    rec.note("Displayed numbers: panel A powers at r=0.25/0.30/0.50 - "
             "species %.2f/%.2f/%.2f, pathways %.2f/%.2f/%.2f, metab_POS "
             "%.2f/%.2f/%.2f, metab_NEG %.2f/%.2f/%.2f; min_r_power80 "
             "(recorded, not drawn): species %.3f, pathways %.3f, "
             "metab_POS %.3f, metab_NEG %.3f. Panel B: %d MC rows, "
             "max |predicted - simulated| = %.3f (n_rep = 400)."
             % (pa["species"]["power_at_r_025"], pa["species"]["power_at_r_030"],
                pa["species"]["power_at_r_050"],
                pa["pathways"]["power_at_r_025"], pa["pathways"]["power_at_r_030"],
                pa["pathways"]["power_at_r_050"],
                pa["metab_POS"]["power_at_r_025"], pa["metab_POS"]["power_at_r_030"],
                pa["metab_POS"]["power_at_r_050"],
                pa["metab_NEG"]["power_at_r_025"], pa["metab_NEG"]["power_at_r_030"],
                pa["metab_NEG"]["power_at_r_050"],
                pa["species"]["min_r_power80"], pa["pathways"]["min_r_power80"],
                pa["metab_POS"]["min_r_power80"], pa["metab_NEG"]["min_r_power80"],
                len(nums["mc_rows"]), nums["mc_max_abs_diff"]))
    repro.finish_run(rec, status="ok")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        _rec = repro.current_run()
        if _rec is not None:
            repro.fail_run(exc, _rec)
        raise
