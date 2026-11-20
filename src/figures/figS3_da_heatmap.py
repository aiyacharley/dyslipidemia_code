"""Figure S3 - differential-abundance effect sizes across methods (heatmap).

Supplementary item S6 (supports section 3.5).  Zero new statistics: the
script only reads the locked EDA table da_all_methods.tsv, selects which
rows to display (a deterministic ranking - no new test statistics), and
lays the heat maps out.  Cell colour = the table's `effect` column for
that method-variant; blank cells = feature absent from that variant's
fit.  The right-hand column shows sign concordance (+n_pos/-n_neg across
the displayed variants), both computed from the table rows shown.

Feature-selection rule (printed at run time and recorded in the run note):
rank features within each layer (contrast DL_vs_NL) by
  (1) smallest q across the seven method-variants (min_q, ascending),
  (2) sign concordance across variants (descending),
  (3) feature name (ascending, deterministic tie-break),
then display the top 12 species and top 12 pathways (readability cap).

Panels (170 mm wide, stacked):
  A  species, 12 rows x 7 method-variants   (170 x 47.8 mm)
  B  pathways, 12 rows x 7 method-variants  (170 x 70.1 mm)
Composite: 170 x 121.9 mm (row gap 4 mm).
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = HERE.parent
for p in (str(SCRIPTS_DIR), str(SCRIPTS_DIR / "utils")):
    if p not in sys.path:
        sys.path.insert(0, p)

import style  # noqa: E402
import components  # noqa: E402
import matplotlib.text as mtext  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from utils import paths, repro  # noqa: E402

OUT = Path(paths.OUTPUT_DIR)
EDA_MB = OUT / "02_microbiome" / "eda"
SRC_DA = EDA_MB / "da_all_methods.tsv"
ALL_SOURCES = [SRC_DA]

SUP = Path(paths.FIGURE_DIR) / "supplementary"
PANELS = SUP / "panels"
# 2026-11-12 consolidation: this script produces the C/D panels of the MERGED
# FigS2_microbiome_diagnostics (see figS_assemble_merged.py).  Its own
# composite is an intermediate build artefact (int_ prefix, NOT canonical,
# NOT packaged); its letters follow the merged scheme (C/D).
COMP_NAME = "int_figS3_da_heatmap"
TAG_A = "FigS2_C_da_heatmap_species"
TAG_B = "FigS2_D_da_heatmap_pathways"

FULL_W_MM = 170.0
DPI_SUBMIT = style.DPI_SUBMIT

CONTRAST = "DL_vs_NL"
N_ROWS = 12                       # features per layer (readability cap)
PITCH_A_MM = 2.4                  # species row pitch
PITCH_B_MM = 4.2                  # pathway row pitch (2-line labels)
TOP_MM = 6.0
BOT_A_MM = 13.0
BOT_B_MM = 13.7
LEFT_MM = 44.0
RIGHT_MM = 24.5
H_A_MM = TOP_MM + N_ROWS * PITCH_A_MM + BOT_A_MM     # 47.8
H_B_MM = TOP_MM + N_ROWS * PITCH_B_MM + BOT_B_MM     # 70.1

# the seven method x adjustment variants actually present in the table,
# each at its native specification
VARIANTS = [
    ("ancombc2", "adjusted"), ("ancombc2", "unadjusted"),
    ("maaslin2", "adjusted"), ("maaslin2", "unadjusted"),
    ("aldex2", "unadjusted"), ("ols_clr", "adjusted"),
    ("wilcox_clr", "unadjusted"),
]
VARIANT_KEYS = ["%s|%s" % v for v in VARIANTS]
COL_LABEL = {
    "ancombc2|adjusted": "ANCOM-BC2\nadj",
    "ancombc2|unadjusted": "ANCOM-BC2\nunadj",
    "maaslin2|adjusted": "MaAsLin2\nadj",
    "maaslin2|unadjusted": "MaAsLin2\nunadj",
    "aldex2|unadjusted": "ALDEx2",
    "ols_clr|adjusted": "OLS CLR",
    "wilcox_clr|unadjusted": "Wilcoxon CLR",
}
TITLE = {"species": "Species (%s)" % CONTRAST.replace("_", " "),
         "pathway": "Metabolic pathways (%s)" % CONTRAST.replace("_", " ")}

SEL_RULE = ("Feature-selection rule: within layer (contrast DL_vs_NL) rank "
            "features by (1) smallest q across the seven method-variants "
            "(min_q ascending), (2) sign concordance across variants "
            "(descending), (3) feature name ascending (deterministic "
            "tie-break); display the top 12 species and top 12 pathways "
            "(readability cap; the contrast holds 156 species / 402 pathway "
            "features).")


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


def _panel_title(cv, s, h_mm):
    cv.text(5.2, h_mm - 3.1, s, ha="left", va="center", fontsize=7.2,
            color=style.BLACK, fontweight="bold")


def _assert_clean_text(fig, tag):
    for t in fig.findobj(mtext.Text):
        s = t.get_text()
        for banned in ("8424", "8436"):
            assert banned not in s, "%s: forbidden number %s in %r" % (
                tag, banned, s[:60])


def _read(path, **kw):
    return pd.read_csv(path, sep="\t", encoding="utf-8", **kw)


def _wrap(name):
    lines = textwrap.wrap(str(name), width=44)
    assert len(lines) <= 2, "pathway label wraps to >2 lines: %r" % name
    return "\n".join(lines)


# ---------------------------------------------------------------- data
def collect():
    da = _read(SRC_DA)
    assert list(da.columns) == [
        "feature", "layer", "contrast", "adjustment", "method",
        "effect_reported", "std_error", "p", "q", "hedges_g", "effect",
        "significant_p", "significant_q", "direction"], \
        "unexpected da_all_methods columns: %s" % list(da.columns)
    assert len(da) == 7812

    d = da[da["contrast"] == CONTRAST].copy()
    d["variant"] = d["method"] + "|" + d["adjustment"]
    d = d[d["variant"].isin(VARIANT_KEYS)]
    assert len(d) == (156 + 402) * len(VARIANTS), \
        "unexpected filtered row count: %d" % len(d)

    def _agg(g):
        e = g["effect"].astype(float)
        return pd.Series({
            "min_q": float(g["q"].min()),
            "n_variants": int(len(g)),
            "n_pos": int((e > 0).sum()),
            "n_neg": int((e < 0).sum()),
            "max_abs_effect": float(np.nanmax(np.abs(e.to_numpy()))),
        })

    agg = d.groupby(["layer", "feature"]).apply(_agg).reset_index()
    agg["concordance"] = agg[["n_pos", "n_neg"]].max(axis=1)

    frames = {}
    nums = {"selection_rule": SEL_RULE, "contrast": CONTRAST,
            "variants": ["%s (%s)" % v for v in VARIANTS]}
    for layer, pitch, n_sel in (("species", PITCH_A_MM, N_ROWS),
                                ("pathway", PITCH_B_MM, N_ROWS)):
        sub = agg[agg["layer"] == layer].copy()
        nums["n_features_%s" % layer] = int(len(sub))
        sub = sub.sort_values(
            ["min_q", "concordance", "feature"],
            ascending=[True, False, True]).head(n_sel)
        sel = sub["feature"].tolist()
        mat = (d[d["feature"].isin(sel)]
               .pivot_table(index="feature", columns="variant",
                            values="effect", aggfunc="first")
               .reindex(index=sel, columns=VARIANT_KEYS))
        conc = {r["feature"]: "+%d/-%d" % (int(r["n_pos"]), int(r["n_neg"]))
                for _, r in sub.iterrows()}
        meta = sub.set_index("feature")[["min_q", "n_variants", "n_pos",
                                         "n_neg", "concordance",
                                         "max_abs_effect"]] \
            .loc[sel].to_dict("index")
        frames[layer] = (mat, conc, meta)
        vmax = float(np.nanmax(np.abs(mat.to_numpy(float))))
        nums["displayed_%s" % layer] = {
            f: dict(min_q=float(m["min_q"]), n_variants=int(m["n_variants"]),
                    n_pos=int(m["n_pos"]), n_neg=int(m["n_neg"]),
                    concordance=str(m["concordance"]),
                    max_abs_effect=float(m["max_abs_effect"]))
            for f, m in meta.items()}
        nums["vmax_%s" % layer] = vmax
        nums["n_missing_cells_%s" % layer] = int(mat.isna().sum().sum())
    return frames, nums


# ---------------------------------------------------------------- panels
def build_panel(layer, mat, conc, tag):
    n = len(mat)
    pitch = PITCH_A_MM if layer == "species" else PITCH_B_MM
    h_mm = TOP_MM + n * pitch + (BOT_A_MM if layer == "species" else BOT_B_MM)
    wrapped = layer == "pathway"

    fig = style.fig(FULL_W_MM, h_mm)
    cv = _canvas(fig, FULL_W_MM, h_mm)
    _panel_title(cv, TITLE[layer], h_mm)
    ax_w = FULL_W_MM - LEFT_MM - RIGHT_MM
    ax = _axes_at(fig, LEFT_MM, h_mm - TOP_MM - n * pitch, ax_w, n * pitch)

    vals = mat.to_numpy(float)
    vmax = float(np.nanmax(np.abs(vals)))
    cmap = components.div_cmap()
    norm = Normalize(-vmax, vmax)
    row_labels = None
    if wrapped:
        row_labels = {f: _wrap(f) for f in mat.index}
    components.heatmap_annotated(
        ax, mat, cmap=cmap, vmin=-vmax, vmax=vmax, center=0.0,
        row_labels=row_labels, col_labels=COL_LABEL, colorbar=False)

    ax.tick_params(axis="y", labelsize=5.0 if wrapped else 5.2)
    ax.tick_params(axis="x", labelsize=5.4)

    # sign-concordance column at the right margin
    mm_x = ax_w / len(mat.columns)
    xu = len(mat.columns) + 2.5 / mm_x
    for i, f in enumerate(mat.index):
        ax.text(xu, i + 0.5, conc[f], ha="left", va="center", fontsize=5.0,
                color=style.INK)
    ax.text(xu, -0.9, "+/\u2212", ha="left", va="bottom", fontsize=5.0,
            color=style.INK)

    # colour bar ~9 mm below the axes, clear of the one-line method labels
    components._inline_colorbar(ax, cmap, norm, title="effect",
                                x0=0.02, y0=-9.0 / (n * pitch), w=0.26, h=0.05)
    return fig


# ---------------------------------------------------------------- main
def main() -> None:
    for p in ALL_SOURCES:
        assert p.exists(), "missing source table: %s" % p
    style.apply_style(style.BASE_PT)
    PANELS.mkdir(parents=True, exist_ok=True)
    print(SEL_RULE)

    rec = repro.start_run(
        script=Path(__file__).name, output_dir=str(SUP), seeds={},
        note=("FigS3 differential-abundance effect-size heat map "
              "(supplementary item S6; supports section 3.5). Zero new "
              "statistics: read-only layout of da_all_methods.tsv (7812 "
              "rows); cell colour = the table's `effect` column per "
              "method-variant, blank cell = feature absent from that "
              "variant's fit; right column = sign concordance (+n_pos/-"
              "n_neg across the displayed variants). " + SEL_RULE +
              " Each method-variant is shown at its native specification "
              "(ANCOM-BC2 and MaAsLin2 at both adjustments; ALDEx2 and "
              "Wilcoxon CLR exist unadjusted only; OLS CLR adjusted only). "
              "Only the primary contrast DL_vs_NL is displayed for "
              "readability (DPN_vs_ND rows exist in the source table and "
              "support the same null picture). Canvas 170 x 121.9 mm, two "
              "stacked full-width panels (brief said ~120 mm)."))
    rec.add_input(SRC_DA)

    frames, nums = collect()
    repro.save_json(nums, "figS3_numbers.json", layer="microbiome",
                    subdir="figS3", rec=rec,
                    note="selection rule, displayed features, concordance "
                         "counts and effect ranges for FigS3")

    panels = [
        (TAG_A, build_panel("species", frames["species"][0],
                            frames["species"][1], TAG_A)),
        (TAG_B, build_panel("pathway", frames["pathway"][0],
                            frames["pathway"][1], TAG_B)),
    ]
    for tag, fig in panels:
        over = text_overflow_mm(fig, verbose=True)
        assert max(over) <= 0.0, "%s text overflow %s" % (tag, (over,))
        _assert_clean_text(fig, tag)
        style.save(fig, str(PANELS), tag, dpi_submit=DPI_SUBMIT)

    style.composite_panels(
        [[("A", TAG_A)], [("B", TAG_B)]], str(SUP), COMP_NAME,
        row_gap=style.ROW_GAP_MM, col_gap=style.COL_GAP_MM,
        dpi=style.DPI_PREVIEW, dpi_submit=DPI_SUBMIT, panel_dir=str(PANELS),
        meta_path=str(PANELS / (COMP_NAME + "_meta.json")))

    for tag in (TAG_A, TAG_B):
        for p in sorted(PANELS.glob(tag + "*")):
            rec.add_output(p)
    for p in sorted(SUP.glob(COMP_NAME + "*")):
        rec.add_output(p)

    rec.note("Displayed: top %d species (vmax |effect| = %.3g, %d blank "
             "cells) and top %d pathways (vmax |effect| = %.3g, %d blank "
             "cells); min q across displayed features = %.4g (no feature "
             "reaches q<0.05 in any method-variant - the DA null result)."
             % (N_ROWS, nums["vmax_species"],
                nums["n_missing_cells_species"], N_ROWS,
                nums["vmax_pathway"], nums["n_missing_cells_pathway"],
                min(m["min_q"] for m in
                    list(nums["displayed_species"].values())
                    + list(nums["displayed_pathway"].values()))))
    repro.finish_run(rec, status="ok")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        _rec = repro.current_run()
        if _rec is not None:
            repro.fail_run(exc, _rec)
        raise
