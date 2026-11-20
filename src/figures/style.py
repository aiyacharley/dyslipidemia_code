# -*- coding: utf-8 -*-
"""Shared plotting style for the dyslipidaemia x dampness manuscript.

Ported line-by-line from the reference project's
``MMInt/Manuscripts/01_scripts/figures/style.py`` (read in full before porting;
the architecture, the rcParams block, the font-fallback rule, the mathtext
workaround, the panel-letter auto-placement and the vector compositor are the
same code).  Deliberate deviations are listed in ``docs/figure_spec.md``
section 9 and repeated at each site below.

DESIGN CONTRACT (single-panel, assembly-friendly)
-------------------------------------------------
Every sub-figure is rendered as ONE panel, with no panel letter (a/b/c), no
suptitle and no outer margin.  ``composite_panels()`` assembles them later, so:

  * figure size is EXACT -- the saved page is the canvas (``fig``/``save`` with
    ``exact=True``), so a panel requested at 83.0 mm prints at 83.0 mm and the
    170 mm composite is exact rather than calibrated
  * panel letters are NOT drawn here -- they are inserted at assembly time
  * font sizes are ABSOLUTE (points), so a panel keeps its true typographic
    scale when composited; this is what lets 300 panels share one figure
    without any "is this 6 pt or 7 pt?" ambiguity for the journal
  * because nothing is cropped, every artist must sit inside the canvas: place
    axes with explicit ``add_axes`` fractions, and ``save`` will report any
    overflow instead of silently clipping it

Sizes (A4 text block, Elsevier / Springer two-column):
  single column 85 mm | double column 170 mm | row gap 4 mm | column gap 4 mm

Colour rule
-----------
"One concept, one colour, everywhere."  ``GROUP_COLOR`` (NL/DL, ND/DPN),
``FOURCELL_*`` (the 2x2), ``LAYER_COLOR`` (omics layer) and ``DIRECTION_COLOR``
are the single source of truth; no script may hard-code a hex string that
already has a name here.  See ``docs/figure_spec.md`` section 2 for the
biological mapping and section 3 for why every one of them is colour-blind
safe (Okabe-Ito base).
"""
from __future__ import annotations

import os
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

# ---------------------------------------------------------------- palette
# Okabe-Ito (colour-blind safe).  Order fixed: the same group / dataset always
# gets the same colour across every panel of the paper.
OKABE_ITO = {
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#000000",
    "grey": "#999999",
}

BLUE = OKABE_ITO["blue"]
VERMILLION = OKABE_ITO["vermillion"]
GREEN = OKABE_ITO["green"]
SKYBLUE = OKABE_ITO["skyblue"]
ORANGE = OKABE_ITO["orange"]
PURPLE = OKABE_ITO["purple"]
GREY = OKABE_ITO["grey"]
BLACK = OKABE_ITO["black"]

# --- grouping variables -----------------------------------------------------
# Group1 = lipid status (the primary exposure of this manuscript).
# Group2 = dampness (Shi_score >= 30).  Deliberately OUTSIDE the blue/orange
# lipid hues: grey = neither, purple = present.  Because dampness is demoted to
# a covariate / sensitivity variable, its colours must never be mistakable for
# the lipid contrast at a glance.
GROUP_COLOR = {
    "NL": BLUE,
    "DL": VERMILLION,
    "ND": GREY,
    "DPN": PURPLE,
}
GROUP_LABEL = {
    "NL": "NL (normal lipids)",
    "DL": "DL (dyslipidaemia)",
    "ND": "ND (no dampness)",
    "DPN": "DPN (dampness)",
}

# The 2x2 (Group1 x Group2).  HUE encodes lipid status so a four-cell panel
# reads consistently with the marginal panels next to it; FILL encodes dampness
# (open = absent, solid = present).  Bars, boxes and points all use
# ``fourcell_style()`` so the encoding cannot drift between panels.
FOURCELL_ORDER = ["NLND", "NLDPN", "DLND", "DLDPN"]
FOURCELL_COLOR = {
    "NLND": BLUE, "NLDPN": BLUE,
    "DLND": VERMILLION, "DLDPN": VERMILLION,
}
FOURCELL_FACE = {
    "NLND": "white", "NLDPN": BLUE,
    "DLND": "white", "DLDPN": VERMILLION,
}
FOURCELL_LABEL = {
    "NLND": "NL\u00b7ND", "NLDPN": "NL\u00b7DPN",
    "DLND": "DL\u00b7ND", "DLDPN": "DL\u00b7DPN",
}

# --- data layers ------------------------------------------------------------
# One colour per omics layer, used by the workflow figure and by any panel that
# mixes layers.  POS/NEG ion modes are NOT colours (the palette has no room left
# for two more chromatograms); they are marker fill: POS filled, NEG open.
LAYER_ORDER = ["species", "pathways", "metabolome", "integration"]
LAYER_COLOR = {
    "species": GREEN,
    "pathways": SKYBLUE,
    "metabolome": ORANGE,
    "integration": BLACK,
}
LAYER_LABEL = {
    # NB: the microbiome data of this project is SHOTGUN metagenomics
    # (MetaPhlAn 4 for taxonomy, HUMAnN 3 / MetaCyc for pathways).  The 16S
    # data in the previous project directory was never used here, so calling
    # these layers "16S" would misstate the assay -- see data_dictionary.md.
    "species": "Metagenomic species (MetaPhlAn 4)",
    "pathways": "Community pathways (HUMAnN 3)",
    "metabolome": "LC-MS metabolome",
    "integration": "multi-omic integration",
}

# --- direction / significance ----------------------------------------------
# Intentionally the SAME pair as DL / NL: a direction panel never shows group
# colours, and "red = higher in DL" is the reading every reviewer already has.
# State it in the caption of any panel that uses it.
DIRECTION_COLOR = {"up": VERMILLION, "down": BLUE, "ns": "#CCCCCC"}
DIRECTION_LABEL = {"up": "higher in DL", "down": "higher in NL", "ns": "n.s."}

# --- structural greys -------------------------------------------------------
NA_COLOR = "#E8E8E8"        # not measured / below detection
GRID_COLOR = "#E5E5E5"
REF_LINE = "#666666"
INK = "#333333"             # label colour on a pale/textured background


def segment_text_color(filled: bool) -> str:
    """Label colour for a bar segment, decided by FILL, never by group.

    The rule is one line, and it has to be one line because breaking it is what
    produced the two worst legibility faults of this figure: white text on a
    white hatched segment (invisible), and grey text on a pale hatched cell
    (mush at 100 % zoom).  Per-group or per-panel colour choices re-introduce
    both.  Solid fill -> white; hollow / textured -> INK.

    >>> ax.text(..., color=style.segment_text_color(bool(hatch)))
    """
    return "#FFFFFF" if filled else INK


def fourcell_style(key: str) -> dict:
    """Keyword args that draw one four-cell group consistently everywhere.

    >>> ax.bar(x, y, **style.fourcell_style("DLDPN"))
    """
    if key not in FOURCELL_COLOR:
        raise KeyError(f"unknown four-cell key {key!r}; expected {FOURCELL_ORDER}")
    return dict(facecolor=FOURCELL_FACE[key], edgecolor=FOURCELL_COLOR[key],
                hatch="" if FOURCELL_FACE[key] != "white" else "////",
                linewidth=0.7)


HATCH_TINT = 0.45            # how far a hatch is blended toward white


def _luminance(colour: str) -> float:
    """WCAG relative luminance of a ``#RRGGBB`` colour."""
    h = colour.lstrip("#")
    ch = []
    for i in (0, 2, 4):
        v = int(h[i:i + 2], 16) / 255.0
        ch.append(v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
    return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]


def contrast_ratio(fg: str, bg: str) -> float:
    """WCAG contrast ratio between two ``#RRGGBB`` colours (1.0 .. 21.0).

    Labels on a filled bar are white throughout this project, because a per-panel
    "black here, white there" choice reads as a defect inside one 2x2 grid.  That
    rule is only defensible if every fill actually carries white text, so panels
    assert it rather than eyeball it: WCAG AA needs 4.5:1 for small text and 3:1
    for text >= 14 pt bold, hence the >= 3.0 floor used below.

    >>> assert style.contrast_ratio("#FFFFFF", style.GROUP_COLOR["DL"]) >= 3.0
    """
    a, b = _luminance(fg), _luminance(bg)
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)


def hatch_color(colour: str) -> str:
    """A pale version of ``colour`` for hatching, so text can sit on the hatch.

    A hatch is a *texture*, not a stripe: drawn in the full-strength group colour
    at 0.7 pt over a 19 x 12 mm cell it is four thick bands, and any white plate
    put behind the label chops those bands into dashes that read as a rendering
    fault.  Tinting the hatch and thinning it (``hatch.linewidth`` 0.35) keeps the
    texture visible -- it is still the grey-scale channel that colour-independence
    needs -- while black 7 pt text stays readable with no plate at all.

    >>> patches: hatch patch uses edgecolor=style.hatch_color(c), then a second
    >>> border-only patch restores the crisp outline in the full colour.
    """
    h = colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    mix = [int(round(v + (255 - v) * HATCH_TINT)) for v in (r, g, b)]
    return "#%02X%02X%02X" % tuple(mix)


# ---------------------------------------------------------------- sizes
MM = 1.0 / 25.4              # mm -> inch
PT_PER_MM = 72.0 / 25.4      # mm -> PDF point

SINGLE_MM = 85.0             # single column (A4, 170 mm text block)
DOUBLE_MM = 170.0            # double column == full text block
ROW_GAP_MM = 4.0
COL_GAP_MM = 4.0

BASE_PT = 7.0                # body text of the whole manuscript
FONT_STACK = ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans"]

PAD_IN = 0.02                       # savefig.pad_inches (matplotlib default 0.1)
PAD_MM = 2.0 * PAD_IN * 25.4        # 1.016 mm total: added to a tight bbox

#: PNG preview / submission resolutions demanded by the figure spec.
DPI_PREVIEW = 300
DPI_SUBMIT = 600


# ---------------------------------------------------------------- fonts
def _pick_font(candidates):
    """Return the first candidate font actually installed."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            return name
    return None


def apply_style(base_size=BASE_PT):
    """Apply the shared rcParams. Fails loudly if no sans font is present,
    because a silent fallback to DejaVu would change glyph metrics and make
    panels visually inconsistent with the rest of the manuscript."""
    font = _pick_font(FONT_STACK)
    if font is None:
        raise RuntimeError(
            "No journal-grade sans-serif font found (looked for "
            + " / ".join(FONT_STACK) + "). Install one, then re-run.")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [font, "DejaVu Sans"],
        "font.size": base_size,
        # mathtext pinned to the SAME face as body text.  Arial lacks the
        # precomposed glyph U+207B (superscript minus), so the unicode string
        # "h\u207b\u00b9" silently renders as "h\u00b9" with the minus dropped.
        # Mathtext typesets the minus separately, so $^{-1}$ is the only
        # reliable spelling; pointing mathtext at Arial keeps the PDF free of
        # DejaVu, which is what a default mathtext.fontset would inject.
        "mathtext.fontset": "custom",
        "mathtext.rm": font,
        "mathtext.it": "%s:italic" % font,
        "mathtext.bf": "%s:bold" % font,
        "mathtext.default": "regular",
        "axes.titlesize": base_size + 0.5,
        "axes.labelsize": base_size,
        "xtick.labelsize": base_size - 0.5,
        "ytick.labelsize": base_size - 0.5,
        "legend.fontsize": base_size - 0.5,
        "axes.linewidth": 0.6,
        # A hatch must read as texture, not as a few fat stripes: 0.35 pt lines
        # leave black 7 pt labels legible on top of them (see hatch_color()).
        "hatch.linewidth": 0.35,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        # ASCII hyphen-minus for tick labels: tick text is plain text (not
        # mathtext), so a missing U+2212 in a fallback face would be a silent
        # tofu box instead of a thin minus.
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,   # TrueType outlines, editable in Illustrator
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": PAD_IN,
        "savefig.transparent": False,
        "figure.dpi": 110,
    })
    return font


# ---------------------------------------------------------------- figures
def fig(width_mm=SINGLE_MM, height_mm=60, exact=True):
    """Create a figure of exact physical size.

    ``exact=True`` (default here) means the saved PDF page IS the canvas, to the
    micrometre: ``save(..., exact=True)`` passes an explicit inch bbox with
    ``pad_inches=0`` instead of ``bbox_inches="tight"``.  So the printed size is
    ``1.000 * canvas + 0.000`` -- no two-point fit, no drift when a label
    changes.  Two consequences the caller owns:

      * every artist must sit INSIDE the canvas (use explicit ``add_axes``
        rectangles in figure fractions, as the reference panels do, rather than
        letting matplotlib guess a layout), and
      * :func:`layout_overflow_mm` must come out non-positive; ``save`` warns if
        it does not, so nothing is silently clipped.

    ``exact=False`` reproduces the reference project's behaviour: the page is
    the content extent plus the 1.016 mm ``pad_inches`` margin, i.e.
    ``out = a*canvas + b`` with a<1 and b set by the outward labels (they
    measured e.g. ``A: out = 0.6550*canvas + 18.869``).  That is what
    :mod:`calib` exists to invert, and it is worth using only when a panel's
    content extent is genuinely unknown up front.
    """
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def canvas_mm(f):
    """(w_mm, h_mm) of a figure's canvas."""
    w, h = f.get_size_inches()
    return (w * 25.4, h * 25.4)


def layout_overflow_mm(f, renderer=None):
    """How far the content spills BEYOND the canvas, in mm (<=0 means none).

    Returns ``(left, bottom, right, top)``, each positive only where an artist
    (a long tick label, a legend placed outside the axes) crosses the canvas
    edge.  A negative entry means the content stops that far *inside* the edge,
    which is normal and harmless -- only a positive value would be clipped by
    ``save(exact=True)``, and the sign matters: reading an inset of +8 mm as an
    overflow would send a perfectly good panel down the tight-crop fallback and
    quietly destroy its exact width.
    """
    if renderer is None:
        f.canvas.draw()
        renderer = f.canvas.get_renderer()
    tb = f.get_tightbbox(renderer)          # inches, origin bottom-left
    W, H = f.get_size_inches()
    return (-(tb.x0 * 25.4), -(tb.y0 * 25.4),
            ((tb.x1 - W) * 25.4), ((tb.y1 - H) * 25.4))


def _panel_mm(pdf_path):
    """Physical size of a one-page PDF, read from its page box."""
    import fitz
    doc = fitz.open(pdf_path)
    r = doc[0].rect
    size = (r.width / PT_PER_MM, r.height / PT_PER_MM)
    doc.close()
    return size


def save(fig_obj, outdir, name, also_png=True, dpi=DPI_PREVIEW,
         dpi_submit=None, exact=True, verbose=True):
    """Save as vector PDF (+ PNG preview, + optional 600 dpi PNG).

    The PDF is the artefact that goes to the journal; PNG exists only so the
    figure can be eyeballed without a PDF viewer.  Returns the PDF path.

    ``exact=True``  page == canvas (see :func:`fig`); pad is 0 and the bbox is
                    pinned, so the printed size equals the requested size.
    ``exact=False`` reference behaviour: tight bbox + ``pad_inches``, size is
                    content-driven and must be calibrated.

    The PNG is rendered from the figure, not by rasterising the PDF, so it is
    the same artist tree -- but its pixel count is checked by
    ``calib.audit_png`` against the PDF page size, which is the only claim about
    resolution that matters.
    """
    os.makedirs(outdir, exist_ok=True)
    pdf = os.path.join(outdir, name + ".pdf")
    if exact:
        W, H = fig_obj.get_size_inches()
        over = layout_overflow_mm(fig_obj)
        if verbose and max(over) > 0.01:
            print("WARNING: %s spills %.2f mm outside its canvas "
                  "(left %.2f, bottom %.2f, right %.2f, top %.2f); the tight "
                  "crop is used instead" % (name, max(over), *over))
            exact = False
        else:
            fig_obj.savefig(pdf, format="pdf", bbox_inches=Bbox.from_bounds(
                0.0, 0.0, W, H), pad_inches=0.0)
    if not exact:
        fig_obj.savefig(pdf, format="pdf")
    if also_png:
        fig_obj.savefig(os.path.join(outdir, name + ".png"),
                        format="png", dpi=dpi)
    if dpi_submit:
        fig_obj.savefig(os.path.join(outdir, name + "@%ddpi.png" % dpi_submit),
                        format="png", dpi=dpi_submit)
    if verbose:
        w, h = _panel_mm(pdf)
        print("wrote %s  (%.2f x %.2f mm)" % (pdf, w, h))
    plt.close(fig_obj)
    return pdf


# ---------------------------------------------------------------- composite
# The panels are written as standalone files (the convention above), but a
# figure that is submitted as one image still has to exist as one image. Rather
# than paste bitmaps, the panel PDFs are placed page-on-page with PyMuPDF's
# show_pdf_page, which keeps every curve and glyph as vector and reuses the
# embedded font subsets. Panel letters are added as real text, so the result has
# 0 embedded images and the text stays selectable in Illustrator.
def arial_bold_path():
    """Path to an Arial Bold file, so composite letters match the panels.

    Returns None on a machine without it; the caller then falls back to
    PyMuPDF's built-in Helvetica-Bold rather than refusing to build.
    """
    cand = r"C:\Windows\Fonts\arialbd.ttf"
    if os.path.exists(cand):
        return cand
    try:
        return font_manager.findfont(
            font_manager.FontProperties(family="Arial", weight="bold"))
    except Exception:
        return None


def _letter_box_mm(letter_pt):
    """(width, height) in mm of the clearance box a panel letter occupies.

    Measured off the reference: 11 pt bold capitals need 2.9 x 3.1 mm, i.e.
    0.264 / 0.282 mm per point; a 15 % pad absorbs the anti-aliased edge that
    ``_corner_is_clear`` would otherwise count as artwork.
    """
    return (0.264 * letter_pt * 1.15, 0.282 * letter_pt * 1.15)


def _corner_is_clear(png_path, w_mm, h_mm, dx, baseline, lw=2.9, lh=3.1):
    """True if the box a panel letter would occupy holds no artwork.

    The panels are drawn with bbox_inches="tight", so their own top-left corner
    is rarely empty -- a tick label or a legend swatch often starts a few mm in.
    Measuring the PNG is the only way to place the letter without moving the
    calibrated panel size.
    """
    try:
        import matplotlib.image as mpimg
        import numpy as np
    except Exception:
        return False
    if not os.path.exists(png_path):
        return False
    img = mpimg.imread(png_path)
    g = img[:, :, :3].mean(axis=2) if img.ndim == 3 else img
    h, w = g.shape
    sy, sx = h / h_mm, w / w_mm
    y0, y1 = int(max(0.0, baseline - lh) * sy), int(baseline * sy)
    x0, x1 = int(dx * sx), int((dx + lw) * sx)
    if y1 <= y0 or x1 <= x0:
        return False
    return float((g[y0:y1, x0:x1] < 0.93).mean()) < 0.002


def _letter_anchor(png_path, w_mm, h_mm, prefer=(0.8, 3.9), lw=2.9, lh=3.1):
    """Pick the top-left (dx, baseline) that a letter fits into."""
    if _corner_is_clear(png_path, w_mm, h_mm, prefer[0], prefer[1], lw, lh):
        return prefer
    # same sweep as the reference (baseline 2.4 -> 8.4 mm in 0.2 mm steps at
    # 11 pt), expressed relative to the box height so it follows letter_pt
    for baseline in [round(0.774 * lh + 0.2 * i, 1) for i in range(31)]:
        for dx in (0.6, 0.8, 1.1, 1.4):
            if _corner_is_clear(png_path, w_mm, h_mm, dx, baseline, lw, lh):
                return (dx, baseline)
    return prefer


def composite_panels(rows, outdir, name, row_gap=ROW_GAP_MM, col_gap=COL_GAP_MM,
                     margin=0.0, letter=True, letter_pt=9.0,
                     dpi=DPI_PREVIEW, dpi_submit=None, align="center",
                     meta_path=None, png=True, panel_dir=None):
    """Assemble standalone panel PDFs into one figure.

    rows     : [[("A", "Fig2_A_alpha_div"), ("B", "Fig2_B_pcoa")], ...]
               An empty letter ("") draws no letter -- use it when one logical
               panel is delivered as two files.
    col_gap  : horizontal gap between panels in a row. Keep it 0 when the row
               widths were calibrated to be equal -- any gap would make one row
               wider than the others and the stack would stop lining up.
    letter   : draw A/B/C... inside each panel's own top-left corner. No band is
               reserved above the rows, so the letters never change the layout.
    margin   : blank frame around the whole page.  DEFAULT 0.0 (the reference
               used 0.5) so that page width == widest row width exactly, which
               is what lets the acceptance test assert "row width 170.0 mm".
               The panel PDFs already carry their own 0.508 mm tight-bbox pad,
               so nothing sits flush against the trimmed edge.
    align    : "center" centres every row; "left" flushes them to the left
               margin, which is what a two-column figure needs so that a wide
               panel in one row lines up with the narrower pair above it.
    meta_path: optional JSON sidecar with the exact page/row/panel geometry and
               the letter anchors -- read by the acceptance test and by
               ``calib.audit_pdf`` instead of re-deriving them from pixels.
    panel_dir: directory holding the panel PDFs/PNGs. Defaults to ``outdir``
               (the reference behaviour). Pass it when the panels live in an
               ``outdir/panels/`` subfolder but the composed figure belongs in
               ``outdir`` itself -- see docs/figure_spec.md section 5.

    Output is <name>.pdf plus a <dpi> PNG preview and, when ``dpi_submit`` is
    given, a 600 dpi PNG for submission. Returns the PDF path.
    """
    import fitz

    src_dir = panel_dir or outdir
    flat = [item for row in rows for item in row]
    size = {n: _panel_mm(os.path.join(src_dir, n + ".pdf")) for _, n in flat}

    lw, lh = _letter_box_mm(letter_pt)
    # letters are placed per panel: the free strip at the top-left differs a lot
    # between a bar chart (a tick label sits ~4 mm in) and a scatter with a
    # legend, so one shared offset would collide on some panels.
    anchor, clear = {}, {}
    if letter:
        for lab, n in flat:
            if not lab:
                continue
            prefer = (0.8, round(0.355 * letter_pt, 1))
            anchor[n] = _letter_anchor(os.path.join(src_dir, n + ".png"),
                                       size[n][0], size[n][1], prefer, lw, lh)
            clear[n] = _corner_is_clear(os.path.join(src_dir, n + ".png"),
                                        size[n][0], size[n][1],
                                        anchor[n][0], anchor[n][1], lw, lh)
            if not clear[n]:
                print("WARNING: %s -- no clear top-left corner for letter %r; "
                      "the letter may overlap artwork" % (n, lab))

    inner_w = max(sum(size[n][0] for _, n in row) + col_gap * (len(row) - 1)
                  for row in rows)
    row_h = [max(size[n][1] for _, n in row) for row in rows]
    W = inner_w + 2 * margin
    H = sum(row_h) + row_gap * (len(rows) - 1) + 2 * margin

    doc = fitz.open()
    page = doc.new_page(width=W * PT_PER_MM, height=H * PT_PER_MM)
    font_file = arial_bold_path()
    if letter:
        if font_file:
            page.insert_font(fontname="arialbd", fontfile=font_file)
        else:
            font_file = None

    placements = []
    y = margin
    for ri, (row, rh) in enumerate(zip(rows, row_h)):
        total = sum(size[n][0] for _, n in row) + col_gap * (len(row) - 1)
        if align == "left":
            x = margin
        else:
            x = margin + (inner_w - total) / 2.0    # every row centred
        for lab, n in row:
            w, ph = size[n]
            src = fitz.open(os.path.join(src_dir, n + ".pdf"))
            page.show_pdf_page(
                fitz.Rect(x * PT_PER_MM, y * PT_PER_MM,
                          (x + w) * PT_PER_MM, (y + ph) * PT_PER_MM), src, 0)
            src.close()
            if letter and lab:
                dx, dy = anchor[n]
                page.insert_text(((x + dx) * PT_PER_MM,
                                  (y + dy) * PT_PER_MM), lab,
                                 fontsize=letter_pt,
                                 fontname="arialbd" if font_file else "hebo",
                                 color=(0, 0, 0))
            placements.append({
                "row": ri, "letter": lab, "panel": n,
                "x_mm": round(x, 4), "y_mm": round(y, 4),
                "w_mm": round(w, 4), "h_mm": round(ph, 4),
                "letter_anchor_mm": (list(anchor[n]) if (letter and lab) else None),
                "letter_box_mm": ({"w": round(lw, 3), "h": round(lh, 3)}
                                  if (letter and lab) else None),
                "letter_clear": bool(clear.get(n, False)) if (letter and lab)
                                else None,
            })
            x += w + col_gap
        y += rh + row_gap

    os.makedirs(outdir, exist_ok=True)
    pdf = os.path.join(outdir, name + ".pdf")
    doc.save(pdf, garbage=3, deflate=True)
    if png:
        doc[0].get_pixmap(dpi=dpi).save(os.path.join(outdir, name + ".png"))
    if dpi_submit:
        doc[0].get_pixmap(dpi=dpi_submit).save(
            os.path.join(outdir, name + "@%ddpi.png" % dpi_submit))
    written_w, written_h = (doc[0].rect.width / PT_PER_MM,
                            doc[0].rect.height / PT_PER_MM)
    doc.close()

    meta = {
        "name": name, "pdf": os.path.abspath(pdf),
        "panel_dir": os.path.abspath(src_dir),
        "page_mm": [round(written_w, 4), round(written_h, 4)],
        "inner_w_mm": round(inner_w, 4),
        "row_gap_mm": row_gap, "col_gap_mm": col_gap, "margin_mm": margin,
        "letter": bool(letter), "letter_pt": letter_pt,
        "align": align,
        "rows": [{"index": i,
                  "total_mm": round(sum(size[n][0] for _, n in row)
                                    + col_gap * (len(row) - 1), 4),
                  "height_mm": round(rh, 4)}
                 for i, (row, rh) in enumerate(zip(rows, row_h))],
        "placements": placements,
        "dpi_preview": dpi, "dpi_submit": dpi_submit,
    }
    if meta_path:
        os.makedirs(os.path.dirname(os.path.abspath(meta_path)), exist_ok=True)
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2, ensure_ascii=False)
    print("wrote %s (%.1f x %.1f mm)" % (pdf, written_w, written_h))
    return pdf


# ---------------------------------------------------------------- self-test
def palette_table():
    """Rows (concept, key, hex, meaning) for the colour table in figure_spec."""
    rows = []
    for k in ("NL", "DL", "ND", "DPN"):
        rows.append(("group", k, GROUP_COLOR[k], GROUP_LABEL[k]))
    for k in FOURCELL_ORDER:
        rows.append(("four-cell", k, FOURCELL_COLOR[k] + "/" + FOURCELL_FACE[k],
                     FOURCELL_LABEL[k] + " (hue=lipids, fill=dampness)"))
    for k in LAYER_ORDER:
        rows.append(("layer", k, LAYER_COLOR[k], LAYER_LABEL[k]))
    for k in ("up", "down", "ns"):
        rows.append(("direction", k, DIRECTION_COLOR[k], DIRECTION_LABEL[k]))
    rows.append(("structural", "NA", NA_COLOR, "not measured"))
    return rows


if __name__ == "__main__":  # pragma: no cover - manual diagnostics
    font = apply_style(BASE_PT)
    print("font resolved : %s" % font)
    print("mathtext.rm   : %s" % plt.rcParams["mathtext.rm"])
    print("pdf.fonttype  : %s" % plt.rcParams["pdf.fonttype"])
    print("single/double : %.1f / %.1f mm" % (SINGLE_MM, DOUBLE_MM))
    print("pad           : %.3f mm (%.3f in)" % (PAD_MM, PAD_IN))
    print("arial bold    : %s" % arial_bold_path())
    print()
    for kind, key, hexv, meaning in palette_table():
        print("  %-11s %-9s %-20s %s" % (kind, key, hexv, meaning))
