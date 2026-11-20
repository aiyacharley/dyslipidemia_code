"""Figure S2 - rank-abundance curves, species and metabolic pathways.

Supplementary item S5 (supports section 3.5; background of Fig 4-A).
Zero new statistics: the script only reads the locked EDA rank-abundance
tables and lays the curves out; every displayed number comes from the
source tables (mean curve, q25-q75 ribbon for species, n, log-y ticks).

Panels (170 x 68 mm, 1 row x 2 cols, cell 83 x 68 mm, gap 4 mm):
  A  species rank-abundance curve, log y + IQR ribbon  [rank_abundance_species.tsv]
  B  pathway rank-abundance curve, log y               [rank_abundance_pathways.tsv]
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
import matplotlib.ticker as mticker  # noqa: E402
from utils import paths, repro  # noqa: E402

PANEL_W_MM = 83.0
PANEL_H_MM = 68.0
ROW_GAP_MM = style.ROW_GAP_MM
COL_GAP_MM = style.COL_GAP_MM
DPI_SUBMIT = style.DPI_SUBMIT

OUT = Path(paths.OUTPUT_DIR)
EDA_MB = OUT / "02_microbiome" / "eda"
SRC_SPECIES = EDA_MB / "rank_abundance_species.tsv"
SRC_PATHWAYS = EDA_MB / "rank_abundance_pathways.tsv"
ALL_SOURCES = [SRC_SPECIES, SRC_PATHWAYS]

SUP = Path(paths.FIGURE_DIR) / "supplementary"
PANELS = SUP / "panels"
# 2026-11-12 consolidation: this script produces the A/B panels of the MERGED
# FigS2_microbiome_diagnostics (see figS_assemble_merged.py).  Its own
# composite is an intermediate build artefact (int_ prefix, NOT canonical,
# NOT packaged).
COMP_NAME = "int_figS2_rank_abundance"
TAG_A = "FigS2_A_rank_abundance_species"
TAG_B = "FigS2_B_rank_abundance_pathways"

C_SPECIES = style.LAYER_COLOR["species"]
C_PATHWAYS = style.LAYER_COLOR["pathways"]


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

    sp = _read(SRC_SPECIES)
    pw = _read(SRC_PATHWAYS)
    assert list(sp.columns) == ["rank", "species", "mean_percent",
                                "q25_percent", "q75_percent", "prevalence"], \
        "unexpected species columns: %s" % list(sp.columns)
    assert list(pw.columns) == ["rank", "pathway", "mean_rel_ab", "prevalence"], \
        "unexpected pathway columns: %s" % list(pw.columns)
    assert len(sp) == 156 and len(pw) == 402, \
        "unexpected table sizes: species %d, pathways %d" % (len(sp), len(pw))
    for df, name in ((sp, "species"), (pw, "pathways")):
        assert (df["rank"].diff().dropna() > 0).all(), \
            "%s table not sorted by ascending rank" % name
        assert int(df["rank"].iloc[0]) == 1
        assert (df["prevalence"] > 0).all() and (df["prevalence"] <= 1).all()

    nums["n_species"] = int(len(sp))
    nums["n_pathways"] = int(len(pw))
    nums["species_rank1"] = dict(
        name=str(sp["species"].iloc[0]),
        mean_percent=float(sp["mean_percent"].iloc[0]),
        q25_percent=float(sp["q25_percent"].iloc[0]),
        q75_percent=float(sp["q75_percent"].iloc[0]),
        prevalence=float(sp["prevalence"].iloc[0]))
    nums["species_mean_percent_min"] = float(sp["mean_percent"].min())
    nums["species_mean_percent_max"] = float(sp["mean_percent"].max())
    nums["species_prevalence_min"] = float(sp["prevalence"].min())
    nums["species_prevalence_max"] = float(sp["prevalence"].max())
    nums["pathways_rank1"] = dict(
        name=str(pw["pathway"].iloc[0]),
        mean_rel_ab=float(pw["mean_rel_ab"].iloc[0]),
        prevalence=float(pw["prevalence"].iloc[0]))
    nums["pathways_mean_rel_ab_min"] = float(pw["mean_rel_ab"].min())
    nums["pathways_mean_rel_ab_max"] = float(pw["mean_rel_ab"].max())
    nums["pathways_prevalence_min"] = float(pw["prevalence"].min())
    nums["pathways_prevalence_max"] = float(pw["prevalence"].max())
    return sp, pw, nums


# ---------------------------------------------------------------- panels
def build_panel_species(sp):
    fig = style.fig(PANEL_W_MM, PANEL_H_MM)
    cv = _canvas(fig, PANEL_W_MM, PANEL_H_MM)
    _panel_title(cv, "Species")
    ax = _axes_at(fig, 14.0, 11.5, PANEL_W_MM - 14.0 - 2.8,
                  PANEL_H_MM - 11.5 - 7.0)
    x = sp["rank"].to_numpy(float)
    y = sp["mean_percent"].to_numpy(float)
    ax.fill_between(x, sp["q25_percent"], sp["q75_percent"], color=C_SPECIES,
                    alpha=0.16, linewidth=0, zorder=2, label="IQR (q25-q75)")
    ax.plot(x, y, color=C_SPECIES, lw=0.9, marker="o", ms=1.7,
            markeredgecolor="none", zorder=3, label="Mean")
    ax.set_yscale("log")
    ax.set_yticks([0.001, 0.01, 0.1, 1, 10])
    ax.set_yticklabels(["0.001", "0.01", "0.1", "1", "10"])
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xticks([1, 50, 100, 150])
    ax.set_xlim(0, float(x.max()) * 1.03)
    ax.set_xlabel("Species rank")
    ax.set_ylabel("Mean relative abundance (%)")
    ax.text(0.03, 0.05, "n = %d species" % len(sp), transform=ax.transAxes,
            ha="left", va="bottom", fontsize=5.5, color=style.INK)
    ax.legend(loc="upper right", handlelength=1.4, borderaxespad=0.3,
              labelspacing=0.25, prop={"size": 5.5})
    return fig


def build_panel_pathways(pw):
    fig = style.fig(PANEL_W_MM, PANEL_H_MM)
    cv = _canvas(fig, PANEL_W_MM, PANEL_H_MM)
    _panel_title(cv, "Metabolic pathways")
    ax = _axes_at(fig, 14.0, 11.5, PANEL_W_MM - 14.0 - 2.8,
                  PANEL_H_MM - 11.5 - 7.0)
    x = pw["rank"].to_numpy(float)
    y = pw["mean_rel_ab"].to_numpy(float)
    ax.plot(x, y, color=C_PATHWAYS, lw=0.9, marker="o", ms=1.5,
            markeredgecolor="none", zorder=3)
    ax.set_yscale("log")
    ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2])
    ax.set_yticklabels([r"$10^{-5}$", r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$"])
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xticks([1, 100, 200, 300, 400])
    ax.set_xlim(0, float(x.max()) * 1.03)
    ax.set_xlabel("Pathway rank")
    ax.set_ylabel("Mean relative abundance")
    ax.text(0.03, 0.05, "n = %d pathways" % len(pw), transform=ax.transAxes,
            ha="left", va="bottom", fontsize=5.5, color=style.INK)
    return fig


# ---------------------------------------------------------------- main
def main() -> None:
    for p in ALL_SOURCES:
        assert p.exists(), "missing source table: %s" % p
    style.apply_style(style.BASE_PT)
    PANELS.mkdir(parents=True, exist_ok=True)

    rec = repro.start_run(
        script=Path(__file__).name, output_dir=str(SUP), seeds={},
        note=("FigS2 rank-abundance curves (supplementary item S5; supports "
              "section 3.5, background of Fig 4-A). Zero new statistics: "
              "read-only layout of rank_abundance_species.tsv (156 rows) and "
              "rank_abundance_pathways.tsv (402 rows). Log-y rank curves; the "
              "species panel shows the table's q25-q75 IQR ribbon (pathway "
              "table has no quartile columns). Canvas 170x68 mm, two 83 mm "
              "panels (brief said ~70 mm; height set with the panel-aspect "
              "guard w/h=1.22). Tables carry no per-group columns, so each "
              "panel is a single curve with n annotated, per brief."))
    for p in ALL_SOURCES:
        rec.add_input(p)

    sp, pw, nums = collect()
    repro.save_json(nums, "figS2_numbers.json", layer="microbiome",
                    subdir="figS2", rec=rec,
                    note="all displayed/derived layout numbers for FigS2")

    for tag, fig in ((TAG_A, build_panel_species(sp)),
                     (TAG_B, build_panel_pathways(pw))):
        over = text_overflow_mm(fig, verbose=True)
        assert max(over) <= 0.0, "%s text overflow %s" % (tag, (over,))
        _assert_clean_text(fig, tag)
        style.save(fig, str(PANELS), tag, dpi_submit=DPI_SUBMIT)

    style.composite_panels(
        [[("A", TAG_A), ("B", TAG_B)]], str(SUP), COMP_NAME,
        row_gap=ROW_GAP_MM, col_gap=COL_GAP_MM, dpi=style.DPI_PREVIEW,
        dpi_submit=DPI_SUBMIT, panel_dir=str(PANELS),
        meta_path=str(PANELS / (COMP_NAME + "_meta.json")))

    for p in sorted(PANELS.glob(TAG_A + "*")):
        rec.add_output(p)
    for p in sorted(PANELS.glob(TAG_B + "*")):
        rec.add_output(p)
    for p in sorted(SUP.glob(COMP_NAME + "*")):
        rec.add_output(p)

    rec.note("Displayed numbers: n=156 species / n=402 pathways (table row "
             "counts); y axes span the tabulated mean abundance ranges "
             "(species %.4g-%.4g%%, pathways %.4g-%.4g); IQR ribbon from "
             "q25_percent/q75_percent columns."
             % (nums["species_mean_percent_min"], nums["species_mean_percent_max"],
                nums["pathways_mean_rel_ab_min"], nums["pathways_mean_rel_ab_max"]))
    repro.finish_run(rec, status="ok")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        _rec = repro.current_run()
        if _rec is not None:
            repro.fail_run(exc, _rec)
        raise
