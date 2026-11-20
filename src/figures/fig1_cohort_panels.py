#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Figure 1, panels A and B -- the two "story-independent" core panels.

WHY THIS SCRIPT EXISTS
----------------------
Panel A (study design / sample flow) and panel B (cohort structure) are the two
panels of Figure 1 that do not depend on which story the manuscript ends up
telling.  Every possible version of Figure 1 has to answer "who was studied, how
are the two stratifications defined, how many samples reached each assayed
layer" (A) and "what is structurally peculiar about this cohort" (B), so they are
built here and can be imported unchanged by the story-locked Figure 1.

DESIGN RULES (from docs/figure_spec.md, non-negotiable)
----------------------------------------------------------
* both panels are 170.0 mm wide -- one full row of the A4 text block each, so
  they compose without any rescaling;
* ``style.fig()`` pins page == canvas, so every artist must sit inside it: all
  geometry below is given in MILLIMETRES and every panel is checked with
  :func:`text_overflow_mm` before it is saved;
* no panel letter is drawn here -- ``composite_panels`` inserts A/B/C;
* superscripts are mathtext, never unicode (Arial has no U+207B);
* nothing is encoded by colour alone: the four-cell mosaic carries a hatch on
  every hollow cell, the sex split carries a hatch on every male segment, and
  the Shi-score histogram separates its two bands by hue *and* by the grey
  "empty interval" band, so all three survive grey-scale printing.

DATA / DRAWING SEPARATION
-------------------------
:func:`collect` turns the processed tables into small serialisable frames and
writes them under ``outputs/01_phenotype/fig1/``.  The ``panel_*`` /
``draw_*`` functions take only those frames and a plain-numbers dict -- never
the raw metadata -- so a panel can be re-laid-out without touching the data
logic (t7 reuses them as they are).

Run with the Anaconda interpreter::

    $env:PYTHONIOENCODING='utf-8'
    C:\\Users\\aiyac\\anaconda3\\python.exe src/figures/fig1_cohort_panels.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
SCRIPTS_DIR = HERE.parents[1]                 # .../src
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(HERE.parent))          # .../src/figures

from matplotlib.patches import FancyBboxPatch, Patch, Rectangle  # noqa: E402
import matplotlib.text as mtext                                   # noqa: E402

from utils import io, paths, repro                                # noqa: E402
import style                                                      # noqa: E402

# ---------------------------------------------------------------- constants
CUTOFF_SHI = 30.0                     # DPN iff Shi_score >= 30
PANEL_W_MM = style.DOUBLE_MM          # 170.0 -- one full row each
PANEL_A_H_MM = 64.0
PANEL_B_H_MM = 66.0
ROW_GAP_MM = style.ROW_GAP_MM         # 4.0

#: Lipid criteria that rebuild Group1 from the lab values alone (122/122).
LIPID_CRITERIA = (("TC", ">=", 5.2), ("TG", ">=", 1.7),
                  ("LDLC", ">=", 3.4), ("HDLC", "<", 1.0))

FOUR_ORDER = ("NLND", "NLDPN", "DLND", "DLDPN")

#: Clearance (mm) between the two counts on one baseline in a stage-2 box.
PAIR_GAP_MM = 7.0

#: Short stage-4 titles.  The microbiome layers are SHOTGUN metagenomics
#: (MetaPhlAn 4 / HUMAnN 3), *not* 16S -- see data_dictionary.md.  The
#: long form lives in style.LAYER_LABEL; here the box is only 30 mm wide.
LAYER_SHORT = {
    "species": "Species (shotgun)",
    "pathways": "Pathways (HUMAnN 3)",
    "metab_pos": "LC-MS metabolome",
}

#: Layer counts used ONLY if ``outputs/00_qc/analysis_layer_n.tsv`` is absent,
#: so the panel can never silently print a wrong n.  At run time everything is
#: read from that table; see :func:`read_layers`.
#: TODO(t21): re-run this script after t21 refreshes analysis_layer_n.tsv.
FALLBACK_LAYERS = {
    "species": dict(n_samples=122, n_features=506, n_primary=156,
                    rule="≥10% prevalence"),
    "pathways": dict(n_samples=122, n_features=474, n_primary=402,
                     rule="≥10% prevalence"),
    "metab_pos": dict(n_samples=122, n_features=589, n_primary=589,
                      rule="no filter"),
    "metab_neg": dict(n_samples=122, n_features=240, n_primary=240,
                      rule="no filter"),
}


# ---------------------------------------------------------------- geometry
def _axes_at(fig, x_mm, y_mm, w_mm, h_mm):
    """An axes whose rectangle is given in millimetres from the bottom-left."""
    W, H = style.canvas_mm(fig)
    return fig.add_axes([x_mm / W, y_mm / H, w_mm / W, h_mm / H])


def text_overflow_mm(fig, verbose=False):
    """How far any text artist spills outside the canvas, in mm (<=0 == fine).

    ``style.save(exact=True)`` clips at the canvas edge, so an overflowing label
    would be lost silently unless somebody measures it first.  Returns
    ``(left, bottom, right, top)``, positive only where text escapes.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    W, H = fig.get_size_inches()
    worst = {"left": -1e9, "bottom": -1e9, "right": -1e9, "top": -1e9}
    bad = []
    for t in fig.findobj(mtext.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(renderer)
        over = {"left": -(bb.x0 / fig.dpi) * 25.4,
                "bottom": -(bb.y0 / fig.dpi) * 25.4,
                "right": ((bb.x1 / fig.dpi) - W) * 25.4,
                "top": ((bb.y1 / fig.dpi) - H) * 25.4}
        for k, v in over.items():
            worst[k] = max(worst[k], v)
        if max(over.values()) > 0:
            bad.append((t.get_text()[:44].replace("\n", " "),
                        round(max(over.values()), 2)))
    if verbose and bad:
        for txt, mm in sorted(bad, key=lambda z: -z[1])[:8]:
            print("   text overflow %.2f mm: %r" % (mm, txt))
    return tuple(worst[k] for k in ("left", "bottom", "right", "top"))


# ---------------------------------------------------------------- data
def read_layers():
    """Assayed-layer sample/feature counts from the QC table (or the fallback)."""
    tsv = paths.OUTPUT_SUBDIRS["qc"] / "analysis_layer_n.tsv"
    if not tsv.is_file():                                  # pragma: no cover
        return dict(FALLBACK_LAYERS), False
    t = pd.read_csv(tsv, sep="\t")
    t = t[t["n_features"].notna()]

    # (key, layer, tag in scenario, scenario of the primary row).  Only the two
    # microbial layers carry a prevalence filter; the metabolome has none, so
    # its n_primary == n_features and the panel must not claim otherwise.
    specs = [
        ("species", "species", None, "10% prevalence filter"),
        ("pathways", "pathways", None, "10% prevalence filter"),
        ("metab_pos", "metabolomics", "POS", None),
        ("metab_neg", "metabolomics", "NEG", None),
    ]
    out = {}
    for key, layer, tag, primary in specs:
        sub = t[t.layer == layer]
        if tag:
            sub = sub[sub.scenario.str.contains(tag)]
        allrow = sub[sub.scenario.str.contains("all cohort samples")].iloc[0]
        if primary:
            prow = sub[sub.scenario.str.contains(primary, regex=False)].iloc[0]
            prim = int(prow["n_features"])
            rule = "≥10% prevalence"
        else:
            prim = int(allrow["n_features"])
            rule = "no filter"
        out[key] = dict(n_samples=int(allrow["n"]),
                        n_features=int(allrow["n_features"]),
                        n_primary=prim, rule=rule)
    return out, True


def read_qc_clean_n():
    """Samples that passed QC in every layer, from ``study_population.json``.

    This number used to be typed into the panel as a literal.  It is read here
    instead: a QC rule change would otherwise leave a stale figure that still
    looks authoritative -- the exact failure mode this project cannot afford.
    """
    js = paths.OUTPUT_SUBDIRS["qc"] / "study_population.json"
    if not js.is_file():                                   # pragma: no cover
        return None
    with open(js, encoding="utf-8") as fh:
        return int(json.load(fh)["availability"]["complete_and_qc_clean"])


def collect():
    """Everything both panels need: small frames + a scalar dict of numbers."""
    md = io.read_metadata()

    g1 = md["Group1"].value_counts().reindex(["NL", "DL"])
    g2 = md["Group2"].value_counts().reindex(["ND", "DPN"])
    four_n = md["four_cell"].value_counts().reindex(list(FOUR_ORDER))

    four = pd.DataFrame({
        "four_cell": list(FOUR_ORDER),
        "group1": [k[:2] for k in FOUR_ORDER],
        "group2": [k[2:] for k in FOUR_ORDER],
        "n": [int(four_n[k]) for k in FOUR_ORDER],
    })
    four["pct_of_cohort"] = 100.0 * four["n"] / len(md)
    four["pct_of_group1"] = [100.0 * r.n / g1[r.group1] for r in four.itertuples()]
    four["pct_of_group2"] = [100.0 * r.n / g2[r.group2] for r in four.itertuples()]
    four["female_n"] = [int(((md.four_cell == k) & (md.Gender == 0)).sum())
                        for k in FOUR_ORDER]
    four["male_n"] = [int(((md.four_cell == k) & (md.Gender == 1)).sum())
                      for k in FOUR_ORDER]

    # -- sex split ---------------------------------------------------------
    rows = []

    def _sex(label, mask, stratum):
        g = md.loc[mask, "Gender"]
        n = int(g.notna().sum())
        nf, nm = int((g == 0).sum()), int((g == 1).sum())
        rows.append(dict(stratum=stratum, level=label, n=n, female_n=nf,
                         female_pct=100.0 * nf / n, male_n=nm,
                         male_pct=100.0 * nm / n))

    _sex("all", md.index == md.index, "cohort")
    for k in ("NL", "DL"):
        _sex(k, md.Group1 == k, "Group1")
    for k in ("ND", "DPN"):
        _sex(k, md.Group2 == k, "Group2")
    for k in FOUR_ORDER:
        _sex(k, md.four_cell == k, "four_cell")
    gender = pd.DataFrame(rows)

    from scipy import stats as sps
    tab = pd.crosstab(md["Group1"], md["Gender"]).reindex(
        index=["NL", "DL"], columns=[0.0, 1.0])
    fisher_or, fisher_p = sps.fisher_exact(tab.values)
    chi2, chi2_p, _, _ = sps.chi2_contingency(tab.values, correction=False)

    # -- orthogonality -----------------------------------------------------
    cross = pd.crosstab(md["Group1"], md["Group2"])
    chi2_g, p_g, _, exp_g = sps.chi2_contingency(cross.values, correction=False)
    cramers_v = float(np.sqrt(chi2_g / (len(md) * (min(cross.shape) - 1))))

    # -- Shi_score ---------------------------------------------------------
    vc = md["Shi_score"].value_counts().sort_index()
    grid = np.arange(int(md["Shi_score"].min()), int(md["Shi_score"].max()) + 1)
    shi = pd.DataFrame({"shi_score": grid,
                        "n": [int(vc.get(v, 0)) for v in grid]})
    shi["band"] = np.where(shi["shi_score"] >= CUTOFF_SHI, "DPN", "ND")
    below = [v for v in vc.index if v < CUTOFF_SHI]
    above = [v for v in vc.index if v >= CUTOFF_SHI]
    gap_lo, gap_hi = float(max(below)), float(min(above))
    unobserved = [int(v) for v in grid if gap_lo < v < gap_hi and vc.get(v, 0) == 0]

    # -- lipid criteria ----------------------------------------------------
    crit_hits, hits = {}, []
    for col, op, thr in LIPID_CRITERIA:
        hit = ((md[col] >= thr) if op == ">=" else (md[col] < thr)).fillna(False)
        crit_hits["%s %s %g" % (col, op, thr)] = int(hit.sum())
        hits.append(hit.astype(int))
    n_crit = sum(hits)
    crit_rebuild_ok = bool((n_crit == md["n_lipid_criteria"]).all())
    dl_from_lipids = bool(((n_crit > 0).astype(int) ==
                           (md["Group1"] == "DL").astype(int)).all())

    layers, layers_from_qc = read_layers()
    qc_clean = read_qc_clean_n()

    male = {k: int(four.set_index("four_cell").loc[k, "male_n"])
            for k in FOUR_ORDER}
    numbers = dict(
        n_total=int(len(md)),
        group1={k: int(g1[k]) for k in ("NL", "DL")},
        group2={k: int(g2[k]) for k in ("ND", "DPN")},
        four_cell={k: int(four_n[k]) for k in FOUR_ORDER},
        sex=dict(female=int((md.Gender == 0).sum()),
                 male=int((md.Gender == 1).sum()),
                 fisher_or=float(fisher_or), fisher_p=float(fisher_p),
                 chi2=float(chi2), chi2_p=float(chi2_p),
                 male_nl=male["NLND"] + male["NLDPN"],
                 male_dl=male["DLND"] + male["DLDPN"]),
        orthogonality=dict(chi2=float(chi2_g), p=float(p_g),
                           expected_min=float(exp_g.min()),
                           cramers_v=cramers_v),
        shi_score=dict(n=int(md.Shi_score.notna().sum()),
                       min=float(md.Shi_score.min()),
                       max=float(md.Shi_score.max()),
                       median=float(md.Shi_score.median()),
                       cutoff=CUTOFF_SHI, gap_lo=gap_lo, gap_hi=gap_hi,
                       n_unobserved_between=int(len(unobserved)),
                       n_at_cutoff=int((md.Shi_score == CUTOFF_SHI).sum()),
                       n_below=int((md.Shi_score < CUTOFF_SHI).sum()),
                       n_at_or_above=int((md.Shi_score >= CUTOFF_SHI).sum())),
        lipid_criteria=dict(hits=crit_hits, rebuilt_matches=crit_rebuild_ok,
                            dl_from_lipids_matches=dl_from_lipids,
                            n_with_missing_TG=int(md.TG.isna().sum())),
        layers=layers, layers_from_qc=bool(layers_from_qc),
        qc_clean_n=qc_clean,
    )
    return dict(four=four, gender=gender, shi=shi, layers=layers,
                numbers=numbers)


# ---------------------------------------------------------------- drawing kit
def _lines_h_mm(lines):
    """Height (mm) of a stack of (text, size_pt, weight, colour) lines."""
    return sum(sz * 25.4 / 72.0 * 1.55 for _, sz, *_ in lines)


def _box(ax, x, y, w, h, lines, fc="white", ec=style.BLACK, lw=0.6,
         rounding=1.4, hatch=None, zorder=2):
    """Rounded box with vertically centred, centred text lines.

    A textured (hollow) cell draws its hatch in two passes -- a pale thin stroke
    (``style.hatch_color``, 0.35 pt) and a border-only patch in the full group
    colour -- then the text ON TOP of it.  The legibility of that text is a
    colour decision, not a plate: ``style.INK`` (#333333) on the pale hatch is
    5.4:1, while the annotation grey REF_LINE (#666666) that used to be there is
    2.45:1 -- which is exactly why the name and the percent were mush at 100 %
    while the black count was fine.  A white plate was tried and rejected: at this
    cell size it either covers the hatch entirely or chops it into dashes.
    """
    boxstyle_ = "round,pad=0,rounding_size=%g" % rounding
    if hatch:
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=boxstyle_, facecolor="white",
            edgecolor="none", linewidth=0, mutation_aspect=1.0, zorder=zorder))
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=boxstyle_, facecolor="none",
            edgecolor=style.hatch_color(ec), linewidth=0.35, hatch=hatch,
            mutation_aspect=1.0, zorder=zorder + 1))
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=boxstyle_, facecolor="none",
            edgecolor=ec, linewidth=lw, mutation_aspect=1.0, zorder=zorder + 3))
    else:
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=boxstyle_, facecolor=fc, edgecolor=ec,
            linewidth=lw, mutation_aspect=1.0, zorder=zorder))
    stack_h = _lines_h_mm(lines)
    cursor = y + h / 2.0 + stack_h / 2.0
    for text, size, weight, colour in lines:
        step = size * 25.4 / 72.0 * 1.55
        if text:
            ax.text(x + w / 2.0, cursor - step / 2.0, text, ha="center",
                    va="center", fontsize=size, fontweight=weight,
                    color=colour, zorder=zorder + 2)
        cursor -= step


def _strat_box(ax, x, y, w, h, title, pair, foot, ec,
               lw=0.7, rounding=1.4):
    """A stage-2 box: title on top, two counts on one baseline, note below.

    The counts are two separate right/left aligned texts around the box centre
    with a fixed ``PAIR_GAP_MM`` between them, so the clearance is the same
    either side and between the numbers -- a single formatted string with
    spaces looks like one word at print size.
    """
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=%g" % rounding,
        facecolor="white", edgecolor=ec, linewidth=lw, mutation_aspect=1.0,
        zorder=2))
    cy = y + h / 2.0
    ax.text(x + w / 2.0, cy + 4.9, title, ha="center", va="center",
            fontsize=6.5, color=style.REF_LINE, zorder=3)
    (lab_l, val_l), (lab_r, val_r) = pair
    half = PAIR_GAP_MM / 2.0
    ax.text(x + w / 2.0 - half, cy, "%s %s" % (lab_l, val_l), ha="right",
            va="center", fontsize=7.5, fontweight="bold", color=style.BLACK,
            zorder=3)
    ax.text(x + w / 2.0 + half, cy, "%s %s" % (lab_r, val_r), ha="left",
            va="center", fontsize=7.5, fontweight="bold", color=style.BLACK,
            zorder=3)
    ax.text(x + w / 2.0, cy - 4.9, foot, ha="center", va="center",
            fontsize=6.0, color=style.REF_LINE, zorder=3)


def _arrow(ax, x0, x1, y, lw=0.6, colour=style.BLACK):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=lw,
                                mutation_scale=5, shrinkA=0, shrinkB=0),
                zorder=3)


# ---------------------------------------------------------------- panel A
def panel_a(nums, width_mm=PANEL_W_MM, height_mm=PANEL_A_H_MM):
    """Study design and sample flow, laid out entirely in millimetres."""
    f = style.fig(width_mm, height_mm)
    ax = f.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, width_mm)
    ax.set_ylim(0, height_mm)
    ax.set_axis_off()

    n = nums["n_total"]
    g1, g2, four = nums["group1"], nums["group2"], nums["four_cell"]
    lay = nums["layers"]

    x1, w1 = 2.0, 28.0
    x2, w2 = 36.0, 50.0
    x3, w3 = 92.0, 40.0
    x4, w4 = 138.0, 30.0
    head_y = height_mm - 4.0
    mid_y = 32.0
    y_lipid, y_damp = 46.0, 20.0      # centres of the two stage-2 boxes

    # NB: circled digits (U+2460..) are absent from Arial -- use plain text.
    for xc, w, label in ((x1, w1, "Stage 1: cohort"),
                         (x2, w2, "Stage 2: stratification"),
                         (x3, w3, "Stage 3: cross-classification"),
                         (x4, w4, "Stage 4: assayed layers")):
        ax.text(xc + w / 2.0, head_y, label, ha="center", va="center",
                fontsize=6.0, color=style.REF_LINE)

    # stage 1: cohort -----------------------------------------------------
    qc_clean = nums.get("qc_clean_n")
    cohort_lines = [("Study cohort", 7.5, "bold", style.BLACK),
                    ("n = %d" % n, 7.5, "bold", style.BLACK),
                    ("", 4.0, "normal", style.BLACK),
                    ("all %d multi-omics" % n, 6.0, "normal", style.REF_LINE)]
    if qc_clean is not None:
        # read from 00_qc/study_population.json -- never hard-coded (see
        # read_qc_clean_n); it is also written into fig1_numbers.json.
        cohort_lines.append(("%d QC-clean" % qc_clean, 6.0, "normal",
                             style.REF_LINE))
    _box(ax, x1, mid_y - 17.0, w1, 34.0, cohort_lines)

    # stage 2: the two stratifications ------------------------------------
    _strat_box(ax, x2, y_lipid - 11.0, w2, 22.0,
               "Lipid status (Group1)",
               (("NL", g1["NL"]), ("DL", g1["DL"])),
               "4 lab criteria", style.GROUP_COLOR["NL"])
    _strat_box(ax, x2, y_damp - 11.0, w2, 22.0,
               "Dampness (Group2)",
               (("ND", g2["ND"]), ("DPN", g2["DPN"])),
               "Shi score $\\geq$ %d" % CUTOFF_SHI, style.GROUP_COLOR["DPN"])
    for y in (y_lipid, y_damp):
        _arrow(ax, x1 + w1 + 0.8, x2 - 0.8, y)

    # stage 3: the 2x2 -----------------------------------------------------
    # A hollow cell is hatched, a filled cell is dark.  The hatch is a tinted,
    # thin texture (style.hatch_color) so the printed label reads on top of it
    # with no plate; the secondary line switches to white on a filled cell.
    # Either way the number never fights the fill for contrast -- the reason
    # figure_spec forbids encoding one fact by colour alone.
    cw, chh, cgap = 19.0, 12.0, 2.0
    for i, key in enumerate(FOUR_ORDER):
        col, row = i % 2, i // 2
        cx = x3 + col * (cw + cgap)
        cy = mid_y + cgap / 2.0 if not row else mid_y - chh - cgap / 2.0
        st = style.fourcell_style(key)
        filled = st["facecolor"] != "white"
        # Colour is decided by FILL, never by group (style.segment_text_color):
        # white on a filled cell, INK on the pale hatch.  REF_LINE grey on the
        # hatch is only 2.45:1 and was unreadable at 100 %.
        minor = style.segment_text_color(filled)
        count_colour = minor
        _box(ax, cx, cy, cw, chh, [
            (key, 6.0, "normal", minor),
            ("n = %d" % four[key], 8.0, "bold", count_colour),
            ("%.0f%% of %s" % (100.0 * four[key] / g1[key[:2]], key[:2]),
             6.0, "normal", minor),
        ], fc=st["facecolor"], ec=st["edgecolor"], hatch=st["hatch"] or None,
            lw=0.7)
    ax.text(x3 + w3 / 2.0, mid_y - chh - cgap - 4.5,
            "orthogonal: $\\chi^2$ = %.2f, p = %.2f, V = %.2f"
            % (nums["orthogonality"]["chi2"], nums["orthogonality"]["p"],
               nums["orthogonality"]["cramers_v"]),
            ha="center", va="center", fontsize=6.0, color=style.REF_LINE)
    for y in (mid_y + 9.0, mid_y - 9.0):
        _arrow(ax, x2 + w2 + 0.8, x3 - 0.8, y)

    # stage 4: assayed layers ----------------------------------------------
    boxes = [("species", lay["species"]),
             ("pathways", lay["pathways"]),
             ("metab_pos", lay["metab_pos"])]
    bh, bgap = 13.5, 2.5
    y0 = mid_y - (3 * bh + 2 * bgap) / 2.0
    for i, (key, info) in enumerate(boxes):
        by = y0 + (2 - i) * (bh + bgap)
        if key == "metab_pos":
            second = "POS %d / NEG %d" % (info["n_features"],
                                          lay["metab_neg"]["n_features"])
        else:
            second = "%d features" % info["n_features"]
        if key == "metab_pos":
            third = "%d/%d samples" % (info["n_samples"], n)
        else:
            third = "%d after %s" % (info["n_primary"], info["rule"])
        _box(ax, x4, by, w4, bh, [
            (LAYER_SHORT[key], 6.5, "bold", style.BLACK),
            (second, 6.5, "normal", style.BLACK),
            (third, 6.0, "normal", style.REF_LINE),
        ])
    _arrow(ax, x3 + w3 + 0.8, x4 - 0.8, mid_y)

    # footer ----------------------------------------------------------------
    # Two short lines instead of one 170 mm line: at 6 pt the single sentence
    # ran edge to edge and left no clearance above the stage-3 note.
    ax.text(width_mm / 2.0, 7.2,
            "One sample set throughout: every assayed layer holds %d/%d "
            "samples." % (n, n),
            ha="center", va="center", fontsize=6.0, color=style.REF_LINE)
    ax.text(width_mm / 2.0, 3.4,
            "Species and pathways additionally report the count kept by the "
            "primary prevalence filter.",
            ha="center", va="center", fontsize=6.0, color=style.REF_LINE)
    return f


# ---------------------------------------------------------------- panel B
def draw_b_i_mosaic(ax, four, nums):
    """(i) The 2x2 as a mosaic: cell width is proportional to the column n."""
    g1, g2 = nums["group1"], nums["group2"]
    t = four.set_index("four_cell")
    x0 = {"NL": 0.0, "DL": float(g1["NL"])}
    for key in FOUR_ORDER:
        col, row = key[:2], key[2:]
        left = x0[col]
        bottom = 0.0 if row == "ND" else 1.0
        st = style.fourcell_style(key)
        # Same two-pass hatch as _box(): tinted thin texture, then the crisp
        # border in the full group colour, so the counts read on top of it.
        if st["hatch"]:
            ax.add_patch(Rectangle((left, bottom), g1[col], 1.0,
                                   facecolor=st["facecolor"],
                                   edgecolor=style.hatch_color(st["edgecolor"]),
                                   hatch=st["hatch"], linewidth=0.35, zorder=2))
            ax.add_patch(Rectangle((left, bottom), g1[col], 1.0,
                                   facecolor="none",
                                   edgecolor=st["edgecolor"],
                                   linewidth=0.7, zorder=3))
        else:
            ax.add_patch(Rectangle((left, bottom), g1[col], 1.0,
                                   facecolor=st["facecolor"],
                                   edgecolor=st["edgecolor"],
                                   linewidth=0.7, zorder=2))
        ax.text(left + g1[col] / 2.0, bottom + 0.63,
                "n = %d" % t.loc[key, "n"], ha="center", va="center",
                fontsize=7.0, fontweight="bold", zorder=4,
                color=style.segment_text_color(st["facecolor"] != "white"))
        ax.text(left + g1[col] / 2.0, bottom + 0.33,
                "%.0f%% of %s" % (t.loc[key, "pct_of_group1"], col),
                ha="center", va="center", fontsize=6.0, zorder=4,
                color=style.segment_text_color(st["facecolor"] != "white"))

    ax.set_xlim(0, float(g1["NL"] + g1["DL"]))
    ax.set_ylim(0, 2)
    ax.set_xticks([g1["NL"] / 2.0, g1["NL"] + g1["DL"] / 2.0])
    ax.set_xticklabels(["NL\n(n = %d)" % g1["NL"], "DL\n(n = %d)" % g1["DL"]])
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(["ND\n(n = %d)" % g2["ND"], "DPN\n(n = %d)" % g2["DPN"]])
    # Two-line tick labels at the default 1.2 leading put the second line's box
    # 0.04 mm inside the first (2026-11-12 PyMuPDF audit); 1.35 clears it.
    for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        lab.set_linespacing(1.35)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, pad=1.5)
    ax.set_title("Lipid $\\times$ dampness", pad=2.0, loc="left")


def draw_b_ii_sex(ax, gender, nums):
    """(ii) Sex split: solid = women, hatched = men (grey-scale legible)."""
    rows = gender[gender.stratum == "Group1"].set_index("level")
    order = ["NL", "DL"]
    x = np.arange(len(order))
    female = np.array([rows.loc[k, "female_n"] for k in order], float)
    male = np.array([rows.loc[k, "male_n"] for k in order], float)
    ax.bar(x, female, width=0.56, color=[style.GROUP_COLOR[k] for k in order],
           edgecolor=style.BLACK, linewidth=0.4, zorder=2)
    # Same two-pass hatch as _box(): tinted thin texture + crisp full-colour
    # border, so the "M n" label needs no white plate over it.
    ax.bar(x, male, width=0.56, bottom=female, facecolor="white",
           edgecolor=[style.hatch_color(style.GROUP_COLOR[k]) for k in order],
           hatch="////", linewidth=0.35, zorder=2)
    ax.bar(x, male, width=0.56, bottom=female, facecolor="none",
           edgecolor=[style.GROUP_COLOR[k] for k in order], linewidth=0.7,
           zorder=3)

    # A two-line 6 pt label is ~5.3 mm tall; the men segment of NL is 11 of 98
    # units = 4.0 mm, so a stacked label cannot fit inside it and used to spill
    # over the top border.  Short segments get one line placed in the free space
    # above the bar (clear of both the "n =" caption and the legend at upper
    # right) instead of being shrunk below the 4.8 pt floor.
    label_mm = 2 * 6.0 * 25.4 / 72.0 * 1.35
    seg_scale_mm = 36.0 / 98.0
    for i, k in enumerate(order):
        nf, nm = female[i], male[i]
        tot = nf + nm
        fits = nm * seg_scale_mm >= label_mm
        # Colour comes from FILL through one helper (white on solid, INK on the
        # pale hatch).  Spelling it per segment is what produced white "M 11" on
        # a white hatched segment, and there is no per-segment exception here.
        # linespacing 1.35 rather than matplotlib's default 1.2: at 6 pt the
        # default makes the two line boxes touch (0.054 mm of bbox overlap,
        # flagged by the 2026-11-12 PyMuPDF audit even though the glyphs clear
        # each other); the taller leading removes the touch without shrinking
        # the type.  Both labels still fit their segments (tallest needed
        # ~4.7 mm against an 8.4 mm DL men segment).
        ax.text(i - 0.15, nf / 2.0, "F %d\n%.0f%%" % (nf, 100 * nf / tot),
                ha="center", va="center", fontsize=6.0, zorder=4,
                linespacing=1.35, color=style.segment_text_color(True))
        if fits:
            ax.text(i + 0.15, nf + nm / 2.0,
                    "M %d\n%.0f%%" % (nm, 100 * nm / tot),
                    ha="center", va="center", fontsize=6.0, zorder=4,
                    linespacing=1.35, color=style.segment_text_color(False))
            ax.text(i, tot + 3.0, "n = %d" % int(tot), ha="center",
                    va="bottom", fontsize=6.5, color=style.BLACK)
        else:
            # total first, then the sub-count it breaks down into.
            # The +11.5 gap keeps the 6.5 pt total clear of the 6.0 pt
            # male-count label below it (audit 2026-11-12: a +9.0 gap left
            # 0.44 pt of vertical overlap between "n = 78" and "M 11 (14%)").
            ax.text(i, tot + 11.5, "n = %d" % int(tot), ha="center",
                    va="bottom", fontsize=6.5, color=style.BLACK)
            ax.text(i + 0.15, tot + 3.0,
                    "M %d (%.0f%%)" % (nm, 100 * nm / tot),
                    ha="center", va="bottom", fontsize=6.0, zorder=4,
                    color=style.INK)

    ax.set_xlim(-0.62, 1.62)
    ax.set_ylim(0, 98)
    ax.set_xticks(x)
    ax.set_xticklabels(["NL", "DL"])
    ax.set_ylabel("Samples (n)", labelpad=1.5)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_title("Sex imbalance", pad=2.0, loc="left")
    # The swatches are neutral grey on purpose: inside the bars the FILL is the
    # group and the pattern is the sex, so a grey key reads as a mnemonic
    # ("solid = women, hatched = men") instead of as a third group.
    ax.legend(handles=[Patch(facecolor=style.GREY, edgecolor=style.BLACK,
                             linewidth=0.4, label="women (solid)"),
                       Patch(facecolor="white",
                             edgecolor=style.hatch_color(style.GREY),
                             hatch="////", linewidth=0.35,
                             label="men (hatched)")],
              loc="upper right", handlelength=1.2, handleheight=0.9,
              borderaxespad=0.1, labelspacing=0.25,
              title="p = %.1e" % nums["sex"]["fisher_p"],
              title_fontsize=6.0)


def draw_b_iii_shi(ax, shi, nums):
    """(iii) Shi_score with the EMPTY interval (19, 30) and the cut-off 30."""
    info = nums["shi_score"]
    s = shi.set_index("shi_score")["n"]
    lo, hi = info["gap_lo"], info["gap_hi"]

    ax.axvspan(lo + 0.5, hi - 0.5, color=style.NA_COLOR, zorder=0, lw=0)
    ax.bar(s.index[s.index < CUTOFF_SHI], s[s.index < CUTOFF_SHI], width=0.78,
           color=style.GROUP_COLOR["ND"], edgecolor="none", zorder=2)
    ax.bar(s.index[s.index >= CUTOFF_SHI], s[s.index >= CUTOFF_SHI], width=0.78,
           color=style.GROUP_COLOR["DPN"], edgecolor="none", zorder=2)

    ymax = float(s.max())
    ytop = ymax * 1.55
    ax.set_ylim(0, ytop)
    ax.axvline(hi - 0.5, color=style.REF_LINE, lw=0.6, ls=(0, (3, 2)), zorder=1)
    # linespacing keeps the two 6 pt lines from touching (default 1.2 put the
    # line boxes 0.011 mm inside each other at 6 pt -- flagged by the
    # 2026-11-12 PyMuPDF audit although the glyphs themselves clear).
    ax.text((lo + hi) / 2.0, ymax + ytop * 0.06,
            "0 samples\n%.0f\u2013%.0f" % (lo + 1, hi - 1),
            ha="center", va="bottom", fontsize=6.0, color=style.BLACK, zorder=4,
            linespacing=1.35)
    ax.annotate("cut-off %d\n(%d samples)" % (CUTOFF_SHI, info["n_at_cutoff"]),
                xy=(hi - 0.5, ymax * 0.98), xytext=(hi + 5.0, ymax * 1.30),
                fontsize=6.0, color=style.REF_LINE, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=style.REF_LINE, lw=0.5),
                linespacing=1.35, zorder=4)

    ax.set_xlim(-0.6, float(s.index.max()) + 2.0)
    ax.set_xlabel("Shi score")
    ax.set_ylabel("Samples (n)")
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60, 70])
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_title("Dampness score: an empty band", pad=2.0, loc="left")
    ax.legend(handles=[Patch(facecolor=style.GROUP_COLOR["ND"], label="ND"),
                       Patch(facecolor=style.GROUP_COLOR["DPN"], label="DPN")],
              loc="upper right", handlelength=1.0, handleheight=0.8,
              borderaxespad=0.1, labelspacing=0.25)


def panel_b(nums, four, gender, shi, width_mm=PANEL_W_MM,
            height_mm=PANEL_B_H_MM):
    """Cohort structure: four-cell mosaic | sex split | Shi_score distribution."""
    f = style.fig(width_mm, height_mm)
    # x1 leaves room for the rotated y tick labels of the mosaic ("ND (n = 61)"
    # needs ~7 mm at 6.5 pt).  gap1 is wider than gap2 on purpose: the sex panel
    # carries a rotated "Samples (n)" ylabel that otherwise sits on the mosaic's
    # right-hand cell.
    w1, w2, w3 = 44.0, 42.0, 52.0
    gap1, gap2 = 12.0, 9.0
    y_ax, h_ax = 19.0, 36.0
    x1 = 9.0
    x2 = x1 + w1 + gap1
    x3 = x2 + w2 + gap2
    ax1 = _axes_at(f, x1, y_ax, w1, h_ax)
    ax2 = _axes_at(f, x2, y_ax, w2, h_ax)
    ax3 = _axes_at(f, x3, y_ax, w3, h_ax)

    draw_b_i_mosaic(ax1, four, nums)
    draw_b_ii_sex(ax2, gender, nums)
    draw_b_iii_shi(ax3, shi, nums)

    canvas = f.add_axes([0.0, 0.0, 1.0, 1.0])
    canvas.set_axis_off()
    canvas.set_xlim(0, width_mm)
    canvas.set_ylim(0, height_mm)
    info = nums["shi_score"]
    canvas.text(x1, 9.4,
                "No sample scores between %.0f and %.0f, so every cut-off in "
                "(%.0f, %.0f] yields the identical split (%d ND vs %d DPN): "
                "the exact value of %d is immaterial."
                % (info["gap_lo"], info["gap_hi"], info["gap_lo"],
                   info["gap_hi"], info["n_below"], info["n_at_or_above"],
                   CUTOFF_SHI),
                ha="left", va="center", fontsize=6.0, color=style.BLACK)
    canvas.text(x1, 4.2,
                "Sex: men %d/%d (%.0f%%) in DL vs %d/%d (%.0f%%) in NL; "
                "Fisher OR = %.2f, p = %.1e ($\\chi^2$ = %.1f, df = 1)."
                % (nums["sex"]["male_dl"], nums["group1"]["DL"],
                   100.0 * nums["sex"]["male_dl"] / nums["group1"]["DL"],
                   nums["sex"]["male_nl"], nums["group1"]["NL"],
                   100.0 * nums["sex"]["male_nl"] / nums["group1"]["NL"],
                   nums["sex"]["fisher_or"], nums["sex"]["fisher_p"],
                   nums["sex"]["chi2"]),
                ha="left", va="center", fontsize=6.0, color=style.BLACK)
    return f


# ---------------------------------------------------------------- outputs
def write_tables(data, rec):
    out = {}
    out["fourcell"] = repro.save_table(
        data["four"].round(4), "fig1_fourcell_counts.tsv", layer="phenotype",
        subdir="fig1", rec=rec,
        note="2x2 counts with cohort / row / column percents and sex split")
    out["gender"] = repro.save_table(
        data["gender"].round(4), "fig1_gender_by_group.tsv", layer="phenotype",
        subdir="fig1", rec=rec, note="sex split per stratum")
    out["shi"] = repro.save_table(
        data["shi"], "fig1_shi_score_distribution.tsv", layer="phenotype",
        subdir="fig1", rec=rec,
        note="full integer grid 1..75 including the zero-count gap")
    out["layers"] = repro.save_table(
        pd.DataFrame([dict(layer=k, **v) for k, v in data["layers"].items()]),
        "fig1_layer_n.tsv", layer="phenotype", subdir="fig1", rec=rec,
        note="assayed layers: samples and feature counts")
    out["json"] = repro.save_json(
        json.loads(json.dumps(dict(fourcell=data["four"].to_dict("records"),
                                   gender=data["gender"].to_dict("records"),
                                   numbers=data["numbers"]), default=str)),
        "fig1_numbers.json", layer="phenotype", subdir="fig1", rec=rec,
        note="every number printed in panels A and B")
    return out


def main():
    rec = repro.start_run(script=str(HERE),
                          note="Figure 1 panels A (design flow) and B (cohort "
                               "structure); story-independent core panels")
    font = style.apply_style(style.BASE_PT)
    print("[fig1] font -> %s" % font)
    rec.add_input(paths.PROCESSED_FILES["metadata"])
    rec.add_input(paths.SHA256_MANIFEST)

    data = collect()
    nums = data["numbers"]
    print("[fig1] n=%d  Group1=%s  Group2=%s  4-cell=%s"
          % (nums["n_total"], nums["group1"], nums["group2"],
             nums["four_cell"]))
    print("[fig1] sex  %s" % {k: nums["sex"][k] for k in
                              ("male_nl", "male_dl", "fisher_or", "fisher_p")})
    print("[fig1] shi  gap (%.0f, %.0f), unobserved=%d, at cut-off=%d"
          % (nums["shi_score"]["gap_lo"], nums["shi_score"]["gap_hi"],
             nums["shi_score"]["n_unobserved_between"],
             nums["shi_score"]["n_at_cutoff"]))
    print("[fig1] lipid criteria rebuilt=%s, DL from lipids=%s, layers from QC=%s"
          % (nums["lipid_criteria"]["rebuilt_matches"],
             nums["lipid_criteria"]["dl_from_lipids_matches"],
             nums["layers_from_qc"]))
    assert nums["n_total"] == io.EXPECTED_N_SAMPLES
    assert nums["group1"] == dict(io.EXPECTED_GROUP_COUNTS["Group1"])
    assert nums["group2"] == dict(io.EXPECTED_GROUP_COUNTS["Group2"])
    assert nums["lipid_criteria"]["dl_from_lipids_matches"]

    # Every fill that carries white text must clear WCAG AA for bold >= 14 pt
    # (3:1).  Asserted, not eyeballed: "white on blue" is only a defensible rule
    # if the blue is actually dark enough, and a future palette edit could break
    # it silently.  NB the check is scoped to the fills that really do carry
    # white text -- ND (#999999, 2.85:1) is a bar fill with no label on it, so
    # it is deliberately NOT in this list; giving it white text would fail.
    checks = [("Group1 NL", style.GROUP_COLOR["NL"]),
              ("Group1 DL", style.GROUP_COLOR["DL"])]
    checks += [(k, style.FOURCELL_COLOR[k]) for k in style.FOURCELL_ORDER
               if style.FOURCELL_FACE[k] != "white"]
    ratios = {}
    for name, col in checks:
        cr = style.contrast_ratio("#FFFFFF", col)
        ratios[name] = round(cr, 2)
        print("[fig1] contrast white on %-12s %s = %.2f:1" % (name, col, cr))
        assert cr >= 3.0, "%s: white text on %s is %.2f:1" % (name, col, cr)
    live = {"text_on_fill": ratios, "note":
            "WCAG contrast of #FFFFFF on each fill that carries white text; "
            "floor 3.0 (AA, bold >= 14 pt). ND #999999 excludes itself."}
    nums["contrast"] = live

    table_paths = write_tables(data, rec)
    fig1_dir = paths.figure_dir(1)
    panel_dir = fig1_dir / "panels"

    made = []
    for tag, builder in (("Fig1_A_design_flow", lambda: panel_a(nums)),
                         ("Fig1_B_cohort_structure",
                          lambda: panel_b(nums, data["four"], data["gender"],
                                          data["shi"]))):
        fig = builder()
        over = text_overflow_mm(fig, verbose=True)
        print("[fig1] %-22s text overflow (mm) %s"
              % (tag, tuple(round(v, 2) for v in over)))
        assert max(over) <= 0.0, "%s: text spills outside the canvas" % tag
        made.append(style.save(fig, str(panel_dir), tag,
                               dpi_submit=style.DPI_SUBMIT))

    comp = style.composite_panels(
        [[("A", "Fig1_A_design_flow")], [("B", "Fig1_B_cohort_structure")]],
        str(fig1_dir), "Fig1", row_gap=ROW_GAP_MM,
        dpi_submit=style.DPI_SUBMIT, panel_dir=str(panel_dir),
        meta_path=str(panel_dir / "Fig1_meta.json"))

    for p in made + [comp]:
        rec.add_output(p, note="figure artefact")
    for p in table_paths.values():
        rec.add_output(p, note="table")
    rec.note("canonical submission asset Fig1.pdf (figure_plan §0); "
             "Fig1_preview.* from t22 stay on disk as superseded previews")
    repro.finish_run(rec, status="ok")
    print("[fig1] done -> %s" % paths.rel(comp))


if __name__ == "__main__":
    main()
