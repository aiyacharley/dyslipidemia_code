"""Reusable panel components: DataFrame in, vector panel PDF out.

Every component here follows ONE contract, and panels in Figures 1-5 are
expected to follow it too:

    def some_component(ax, df, **kw) -> matplotlib.figure.Figure

* **Data in, nothing else.**  A component never opens a file, never filters,
  never runs a test and never decides what is significant.  If it needs a
  p-value, the caller passes one.  This is what lets t7-t10 reuse a component
  without inheriting someone else's statistics.
* **Draws into an axes you give it.**  The caller owns layout: it builds the
  figure with :func:`style.fig` (which pins the page to the canvas) and places
  axes with an explicit ``f.add_axes([...])`` so that mm geometry is known.
  For a one-component panel use :func:`panel`, which does both.
* **Colour only from :mod:`style`.**  No new hex codes.  Text sitting on a
  filled shape gets its colour from ``style.segment_text_color(filled)``,
  never from the group it belongs to -- a white label on a white hatched
  segment is invisible, and that bug was already shipped once.
* **Texture only from ``style.hatch_color()``** (pale), never the full-strength
  colour: at print size a saturated 0.7 pt hatch cuts every glyph in half.
* **Superscripts only through mathtext** (``$^{-1}$``, ``$\\chi^2$``):
  Arial has no U+207B, and matplotlib drops the minus *silently*, so
  ``"h\\u207b\\u00b9"`` renders as ``h\u00b9`` -- a wrong number, not a broken glyph.

``python components.py`` draws every component with synthetic data, saves the
PDFs to ``outputs/99_repro/figures_selftest/components/`` and asserts the
three things that got the last submission rejected for figure quality:
no missing glyphs, no layout overflow, no embedded bitmaps.
"""

from __future__ import annotations

import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Ellipse, FancyBboxPatch, Patch, Rectangle  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import style  # noqa: E402

style.apply_style(style.BASE_PT)


# ---------------------------------------------------------------- schemas
#: Expected input columns per component.  Kept next to the code because the
#: awkward part of a component library is never the drawing -- it is that two
#: people disagree on what the input looks like.  Column names are fixed here;
#: a caller that wants different ones passes the ``*_col`` keyword.
SCHEMAS = {
    "stacked_bar": "x, segment, value  (+ optional filled: bool, label: str)",
    "mosaic_2x2": "2x2 DataFrame, index = row labels, columns = column labels",
    "histogram_with_gap": "value, count",
    "matrix_dot": "row, col, value, p  (+ optional label: str, row_group: str)",
    "volcano": "feature, effect, q  (+ optional category: str, highlight: bool)",
    "forest": "label, estimate, lo, hi  (+ optional model: str, group: str)",
    "box_with_points": "group, value  (+ optional subject: str for paired lines)",
    "diversity_curve": "x, y  (+ optional group: str, lo, hi)",
    "network_panel": "nodes: node, x, y, group; edges: source, target, weight",
    "pcoa_scatter": "PC1, PC2, group",
    "heatmap_annotated": "rows x cols value matrix (+ optional stars matrix)",
    "flow_design": "boxes: x, y, w, h, lines; arrows: x0, y0, x1, y1",
    "corr_bubble": "square rho matrix (+ optional p matrix)",
    "bar_with_error_and_n": "x, mean, lo, hi, n  (+ optional filled: bool)",
}


# ---------------------------------------------------------------- tiny kit
def _h_mm(size_pt, leading=1.55):
    """Line height in mm for a given point size (matches fig1's stack maths)."""
    return size_pt * 25.4 / 72.0 * leading


def _lines_h_mm(lines):
    return sum(_h_mm(sz) for _, sz, *_ in lines)


def fill(fig, left_mm, bottom_mm, width_mm, height_mm, fig_w, fig_h):
    """An axes placed by millimetre rectangle inside a pinned-canvas figure."""
    return fig.add_axes([
        left_mm / fig_w, bottom_mm / fig_h,
        width_mm / fig_w, height_mm / fig_h,
    ])


def panel(fn, data, width_mm=None, height_mm=58.0, left_mm=13.0,
          right_mm=2.5, bottom_mm=11.0, top_mm=3.0, figsize=None):
    """Standalone single-component panel: pinned canvas + one axes + ``fn``.

    Margins default to something that survives axis labels on both sides at
    7 pt; pass explicit ones when a long y label or a rotated tick needs more.
    """
    w = float(style.SINGLE_MM if width_mm is None else width_mm)
    h = float(height_mm)
    f = style.fig(w, h)
    ax = fill(f, left_mm, bottom_mm, w - left_mm - right_mm,
              h - bottom_mm - top_mm, w, h)
    fn(ax, data)
    return f


# ---------------------------------------------------------------- colormaps
def seq_cmap(colour, name="seq", lo="#FFFFFF"):
    """White -> ``colour``.  Build every sequential map from a style colour."""
    return LinearSegmentedColormap.from_list(name, [lo, colour])


def div_cmap(low=None, high=None, name="div", mid="#FFFFFF"):
    """Blue (low) -> white -> vermillion (high), i.e. the DL/NL colour axis."""
    return LinearSegmentedColormap.from_list(
        name, [low or style.BLUE, mid, high or style.VERMILLION])


def _zorder_tick(ax):
    """Keep ticks/labels above the artwork but below any annotation."""
    ax.set_axisbelow(True)


def text_on(cmap, norm, value, dark=None, light="#FFFFFF"):
    """Black-or-white label colour for a value drawn through ``cmap``.

    Choosing by the raw fraction (``v > 0.55``) is wrong for any *diverging*
    map: its midpoint is white, so mid-range values get white text on a white
    cell.  This picks whichever of the two ink colours has the higher WCAG
    contrast against the actual rendered colour, so the rule keeps holding when
    someone swaps the colormap.
    """
    dark = dark or style.INK
    try:
        bg = cmap(norm(float(value)))[:3]
    except Exception:
        return dark
    bg_hex = "#%02X%02X%02X" % tuple(int(round(c * 255)) for c in bg)
    try:
        cd = style.contrast_ratio(dark, bg_hex)
        cl = style.contrast_ratio(light, bg_hex)
    except Exception:
        return dark
    return dark if cd >= cl else light


def _mm_per_data(ax, n_x, n_y):
    """Physical size of one data step, as ``(mm_x, mm_y)``.

    Margin bars are specified in millimetres; without this the "1.5 mm" side
    bar is 1.5 *cells* wide, i.e. a slab that dwarfs the whole heat map.
    """
    f = ax.figure
    fig_w_mm = f.get_size_inches()[0] * 25.4
    fig_h_mm = f.get_size_inches()[1] * 25.4
    pos = ax.get_position()
    ax_w_mm = pos.width * fig_w_mm
    ax_h_mm = pos.height * fig_h_mm
    return (ax_w_mm / max(n_x, 1), ax_h_mm / max(n_y, 1))


def _max_tick_width_pt(ax, labels):
    """Width in points of the widest tick label, measured not guessed."""
    try:
        fig = ax.figure
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        best = 0.0
        for t in ax.get_yticklabels():
            bb = t.get_window_extent(renderer=r)
            best = max(best, bb.width * 72.0 / fig.dpi)
        return best
    except Exception:
        # rough fallback: 6 pt Arial averages ~0.52 em per glyph
        return max((len(str(s)) for s in labels), default=4) * 6.0 * 0.52


def _clean(ax, left=True, bottom=True, title=None, title_color=None):
    for name, sp in ax.spines.items():
        sp.set_visible((name == "left" and left) or (name == "bottom" and bottom))
    if title:
        ax.set_title(title, loc="left", pad=2.0, color=title_color or style.BLACK)


# ---------------------------------------------------------------- 1. stacked bar
def stacked_bar(ax, df, x_col="x", seg_col="segment", val_col="value",
                filled_col="filled", label_col="label", colors=None,
                width=0.56, seg_gap_mm=0.0, show_total=True, total_fmt="n = %d",
                total_dy_pt=3.0, label_size=6.0, total_size=6.5,
                label_min_mm=4.2, edge=style.BLACK, legend=True,
                legend_title=None, xtitle=None, ytitle=None, title=None,
                ylim=None):
    """Stacked bars with hatched segments, in-segment labels and a total above.

    ``filled=False`` segments are drawn as pale hatch + full-colour border, and
    their text colour comes from ``segment_text_color(False)``.  That pairing is
    the whole point of this component: the two must never be chosen separately.

    A segment shorter than ``label_min_mm`` gets no label (it would be unreadable
    anyway); the caller can annotate those in the caption or use a callout.
    """
    xs = list(dict.fromkeys(df[x_col].tolist()))
    segs = list(dict.fromkeys(df[seg_col].tolist()))
    pos = {v: i for i, v in enumerate(xs)}
    has_filled = filled_col in df.columns
    filled_of = {}
    for _, r in df.iterrows():
        filled_of.setdefault(r[seg_col], bool(r[filled_col]) if has_filled else True)
    colors = colors or {}
    base = np.zeros(len(xs))
    if ylim is None:
        tot = df.groupby(x_col)[val_col].sum()
        ylim = (0.0, float(tot.max()) * 1.16)

    for seg in segs:
        sub = df[df[seg_col] == seg].set_index(x_col)[val_col]
        vals = np.array([float(sub.get(x, 0.0)) for x in xs])
        col = colors.get(seg, style.GREY)
        if filled_of[seg]:
            ax.bar(np.arange(len(xs)), vals, width=width, bottom=base,
                   color=col, edgecolor=edge, linewidth=0.4, zorder=2,
                   label=str(seg))
        else:
            ax.bar(np.arange(len(xs)), vals, width=width, bottom=base,
                   facecolor="white", edgecolor=style.hatch_color(col),
                   hatch="////", linewidth=0.35, zorder=2, label=str(seg))
            ax.bar(np.arange(len(xs)), vals, width=width, bottom=base,
                   facecolor="none", edgecolor=col, linewidth=0.7, zorder=3)
        base = base + vals

    # ---- labels, after the physical scale is known
    f = ax.figure
    fig_h_mm = f.get_size_inches()[1] * 25.4
    axes_h_mm = ax.get_position().height * fig_h_mm
    scale_mm = axes_h_mm / (ylim[1] - ylim[0])

    for seg in segs:
        sub = df[df[seg_col] == seg].set_index(x_col)[val_col]
        col = colors.get(seg, style.GREY)
        colour = style.segment_text_color(filled_of[seg])
        for i, xv in enumerate(xs):
            v = float(sub.get(xv, 0.0))
            if v <= 0 or v * scale_mm < label_min_mm:
                continue
            bottom = float(
                df[(df[x_col] == xv) &
                   (df[seg_col].isin(segs[:segs.index(seg)]))][val_col].sum())
            lab = None
            if label_col in df.columns:
                hit = df[(df[x_col] == xv) & (df[seg_col] == seg)]
                if len(hit) and isinstance(hit.iloc[0][label_col], str):
                    lab = hit.iloc[0][label_col]
            ax.text(i, bottom + v / 2.0, lab if lab else "%d" % round(v),
                    ha="center", va="center", fontsize=label_size,
                    color=colour, zorder=4)

    if show_total:
        tot = df.groupby(x_col)[val_col].sum()
        for i, xv in enumerate(xs):
            ax.text(i, float(tot.get(xv, 0.0)) +
                    total_dy_pt * 25.4 / 72.0 / scale_mm,
                    total_fmt % round(float(tot.get(xv, 0.0))),
                    ha="center", va="bottom", fontsize=total_size,
                    color=style.BLACK)

    ax.set_xlim(-0.62, len(xs) - 0.38)
    ax.set_ylim(*ylim)
    ax.set_xticks(np.arange(len(xs)))
    ax.set_xticklabels([str(v) for v in xs])
    if xtitle:
        ax.set_xlabel(xtitle)
    if ytitle:
        ax.set_ylabel(ytitle)
    _clean(ax, title=title)
    _zorder_tick(ax)
    if legend and len(segs) > 1:
        handles = []
        for seg in segs:
            col = colors.get(seg, style.GREY)
            if filled_of[seg]:
                handles.append(Patch(facecolor=col, edgecolor=edge,
                                     linewidth=0.4, label=str(seg)))
            else:
                handles.append(Patch(facecolor="white",
                                     edgecolor=style.hatch_color(col),
                                     hatch="////", linewidth=0.35,
                                     label=str(seg)))
        ax.legend(handles=handles, loc="upper right", handlelength=1.1,
                  handleheight=0.85, borderaxespad=0.15, labelspacing=0.22,
                  title=legend_title, title_fontsize=6.0)
    return ax.figure


# ---------------------------------------------------------------- 2. mosaic
def mosaic_2x2(ax, table, styles=None, count_fmt="n = %d", note_fmt=None,
               col_labels=None, row_labels=None, title=None, label_size=7.0,
               note_size=6.0, show_note=True, edge_default=style.BLACK):
    """2x2 mosaic: column width = column total, height = 1 per row.

    ``table`` is a 2x2 DataFrame (index = row order bottom-up, columns = left to
    right).  ``styles`` maps cell key (``"<col><row>"``) to a dict with
    ``facecolor``/``edgecolor``/``hatch``; passing ``style.fourcell_style``
    values keeps Fig1's colour language.
    """
    rows = list(table.index)
    cols = list(table.columns)
    styles = styles or {}
    x0 = np.cumsum([0] + [float(table[c].sum()) for c in cols[:-1]])
    for ci, c in enumerate(cols):
        for ri, r in enumerate(rows):
            n = float(table.loc[r, c])
            if n <= 0:
                continue
            key = "%s%s" % (c, r)
            st = styles.get(key, dict(facecolor="white",
                                      edgecolor=edge_default, hatch=""))
            filled = st.get("facecolor", "white") != "white"
            if st.get("hatch"):
                ax.add_patch(Rectangle(
                    (x0[ci], ri), n, 1.0, facecolor="white",
                    edgecolor=style.hatch_color(st["edgecolor"]),
                    hatch=st["hatch"], linewidth=0.35, zorder=2))
                ax.add_patch(Rectangle(
                    (x0[ci], ri), n, 1.0, facecolor="none",
                    edgecolor=st["edgecolor"], linewidth=0.7, zorder=3))
            else:
                ax.add_patch(Rectangle(
                    (x0[ci], ri), n, 1.0, facecolor=st["facecolor"],
                    edgecolor=st["edgecolor"], linewidth=0.7, zorder=2))
            colour = style.segment_text_color(filled)
            ax.text(x0[ci] + n / 2.0, ri + 0.62, count_fmt % round(n),
                    ha="center", va="center", fontsize=label_size,
                    fontweight="bold", color=colour, zorder=4)
            if show_note and note_fmt:
                ax.text(x0[ci] + n / 2.0, ri + 0.30,
                        note_fmt(r, c, n, table), ha="center", va="center",
                        fontsize=note_size, color=colour, zorder=4)

    total = float(table.values.sum())
    ax.set_xlim(0, total)
    ax.set_ylim(0, len(rows))
    ax.set_xticks(x0 + np.array([float(table[c].sum()) for c in cols]) / 2.0)
    ax.set_xticklabels([(col_labels or {}).get(c, c) for c in cols])
    ax.set_yticks(np.arange(len(rows)) + 0.5)
    ax.set_yticklabels([(row_labels or {}).get(r, r) for r in rows])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, pad=1.5)
    _clean(ax, title=title)
    return ax.figure


# ---------------------------------------------------------------- 3. histogram + gap
def histogram_with_gap(ax, df, value_col="value", count_col="count",
                       gap=None, cutoff=None, band_colors=None,
                       gap_color=None, gap_label="0 samples\n%.0f\u2013%.0f",
                       cutoff_label="cut-off %g", width=0.78,
                       bar_colour=None, xticks=None, title=None,
                       xlabel=None, ylabel="Samples (n)", gap_label_size=6.0,
                       annotate_gap=True, cutoff_note=None, headroom=1.55):
    """Histogram with an EMPTY interval shaded and the cut-off drawn.

    This is the "the cut-off is not arbitrary" figure: if no observation falls
    inside ``gap``, then every threshold in the gap gives the identical split,
    and that is a fact about the data, not a modelling choice.  Shading the gap
    (rather than mentioning it in the caption) is what makes that land.
    """
    v = df[value_col].to_numpy(float)
    n = df[count_col].to_numpy(float)
    gap_color = gap_color or style.NA_COLOR
    if gap is not None:
        lo, hi = float(gap[0]), float(gap[1])
        ax.axvspan(lo + 0.5, hi - 0.5, color=gap_color, zorder=0, lw=0)
    if cutoff is not None:
        ax.axvline(float(cutoff) - 0.5, color=style.REF_LINE, lw=0.6,
                   ls=(0, (3, 2)), zorder=1)

    if band_colors is not None and cutoff is not None:
        cut = float(cutoff)
        for sel, colour in band_colors:
            m = sel(v)
            if m.any():
                ax.bar(v[m], n[m], width=width, color=colour,
                       edgecolor="none", zorder=2)
    else:
        ax.bar(v, n, width=width, color=bar_colour or style.GREY,
               edgecolor="none", zorder=2)

    ymax = float(n.max()) if len(n) else 1.0
    ytop = ymax * headroom
    ax.set_ylim(0, ytop)
    if gap is not None and annotate_gap:
        ax.text((lo + hi) / 2.0, ymax + ytop * 0.06,
                gap_label % (lo + 1, hi - 1), ha="center", va="bottom",
                fontsize=gap_label_size, color=style.BLACK, zorder=4)
    if cutoff is not None:
        txt = cutoff_label % float(cutoff)
        if cutoff_note:
            txt = txt + "\n" + cutoff_note
        ax.annotate(txt, xy=(float(cutoff) - 0.5, ymax * 0.98),
                    xytext=(float(cutoff) + 5.0, ymax * 1.30),
                    fontsize=gap_label_size, color=style.REF_LINE,
                    ha="left", va="center", zorder=4,
                    arrowprops=dict(arrowstyle="-", color=style.REF_LINE,
                                    lw=0.5))
    ax.set_xlim(float(v.min()) - 1.0, float(v.max()) + 2.0)
    if xticks is not None:
        ax.set_xticks(xticks)
    ax.set_xlabel(xlabel if xlabel is not None else "score")
    ax.set_ylabel(ylabel)
    _clean(ax, title=title)
    _zorder_tick(ax)
    return ax.figure


# ---------------------------------------------------------------- 4. matrix dot
def matrix_dot(ax, df, row_col="row", col_col="col", value_col="value",
               p_col="p", rows=None, cols=None, row_group=None,
               cmap=None, vmin=0.0, vmax=1.0, size_min_mm=0.5,
               size_max_mm=3.2, size_ref=None, annotate=False,
               annot_fmt="{:.2f}", label_col="label", annot_size=5.2,
               group_gap=0.55, group_titles=None, na_color=None,
               row_labels=None, col_labels=None, title=None, xtitle=None,
               ytitle=None, colorbar=True, cbar_title=None, size_legend=True,
               size_legend_vals=None, rotated_xticks=0.0, grid=True):
    """Row x column dot matrix: colour = proportion, area = -log10 p.

    Built for the two places where the argument lives in the *pattern*, not in
    any single cell:

    * Figure 3A  -- the 40-cell acetaldehyde/plasmalogen robustness grid
      (4 lipid traits x 5 pipelines x 2 transforms).  Two rows must be
      saturated and two nearly empty; that contrast has to be visible at a
      glance, which is why area carries the evidence strength and colour
      carries the proportion of the significant set.
    * Figure 2A  -- ANCOM-BC2 / Maaslin2 / ALDEx2 agreement across contrasts.

    ``row_group`` maps row -> group label; groups are separated by
    ``group_gap`` and can carry a title, because 40 unbroken cells read as
    noise no matter how good the colours are.

    Sizing uses points, not data units, so a cell's dot is the same physical
    size in a 40 mm panel and a 170 mm panel.
    """
    rows = list(rows) if rows is not None else list(dict.fromkeys(df[row_col]))
    cols = list(cols) if cols is not None else list(
        dict.fromkeys(df[col_col]))
    row_group = row_group or {}
    cmap = cmap or seq_cmap(style.BLUE, "matrix_seq")
    na_color = na_color or style.NA_COLOR

    # ---- y positions, with a gap between groups
    ypos, y = {}, 0.0
    prev = None
    for r in rows:
        g = row_group.get(r)
        if prev is not None and g is not None and g != prev:
            y += group_gap
        ypos[r] = y
        y += 1.0
        prev = g if g is not None else prev
    y_hi = y - 1.0 + 0.5

    # ---- sizes: area-proportional in points^2
    sizes = None
    if p_col in df.columns:
        pv = df[p_col].astype(float).to_numpy()
        with np.errstate(divide="ignore"):
            nl = -np.log10(np.clip(pv, 1e-300, 1.0))
        nl = np.nan_to_num(nl, nan=0.0, posinf=0.0)
        if size_ref is not None:
            nl = np.clip(nl, 0.0, float(size_ref))
        top = float(nl.max()) if nl.size and nl.max() > 0 else 1.0
        frac = nl / top
        # area proportional to value; radius in mm therefore ~ sqrt
        r_mm = size_min_mm + (size_max_mm - size_min_mm) * np.sqrt(frac)
        sizes = (r_mm / 25.4 * 72.0) ** 2      # points^2 for scatter
    else:
        sizes = np.full(len(df), (size_max_mm / 25.4 * 72.0) ** 2)

    norm = Normalize(vmin=vmin, vmax=vmax)
    xs = np.array([cols.index(c) for c in df[col_col]])
    ys = np.array([ypos[r] for r in df[row_col]])
    vals = df[value_col].astype(float).to_numpy()

    # empty cells first, so the reader sees "no data" and not "zero"
    missing = np.isnan(vals)
    if missing.any():
        ax.scatter(xs[missing], ys[missing], s=sizes[missing],
                   facecolor="none", edgecolor=na_color, linewidth=0.5,
                   zorder=2)
    ok = ~missing
    sc = ax.scatter(xs[ok], ys[ok], s=sizes[ok], c=vals[ok], cmap=cmap,
                    norm=norm, edgecolor=style.INK, linewidth=0.25, zorder=3)

    if annotate:
        for _, r in df.iterrows():
            v = r[value_col]
            if pd.isna(v):
                continue
            txt = (r[label_col] if isinstance(r.get(label_col), str)
                   else annot_fmt.format(float(v)))
            ax.text(cols.index(r[col_col]), ypos[r[row_col]], txt,
                    ha="center", va="center", fontsize=annot_size,
                    color=text_on(cmap, norm, float(v)), zorder=4)

    # ---- guides
    if grid:
        for c in range(len(cols) + 1):
            ax.axvline(c - 0.5, color=style.GRID_COLOR, lw=0.3, zorder=0)
        for r in rows:
            ax.axhline(ypos[r] - 0.5, color=style.GRID_COLOR, lw=0.3, zorder=0)

    ax.set_xlim(-0.6, len(cols) - 0.4)
    ax.set_ylim(y_hi + 0.4, -0.6)      # inverted: first row on top
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([(col_labels or {}).get(c, c) for c in cols],
                       rotation=rotated_xticks,
                       ha="right" if rotated_xticks else "center")
    ax.set_yticks([ypos[r] for r in rows])
    ax.set_yticklabels([(row_labels or {}).get(r, r) for r in rows])
    ax.tick_params(length=0, pad=1.5)
    _clean(ax, title=title, left=False, bottom=False)
    if xtitle:
        ax.set_xlabel(xtitle)
    if ytitle:
        ax.set_ylabel(ytitle)

    # ---- group titles in a gutter LEFT of the tick labels
    # Placing them by an axes-fraction offset put them on top of the row
    # labels (both are drawn in the same band), so the gutter width is measured
    # from the real tick-label extent and the titles go before it in points.
    if group_titles:
        widest_pt = _max_tick_width_pt(ax, rows)
        groups_seen = []
        for r in rows:
            g = row_group.get(r)
            if g is None or g not in group_titles or g in groups_seen:
                continue
            groups_seen.append(g)
            members = [rr for rr in rows if row_group.get(rr) == g]
            yc = float(np.mean([ypos[m] for m in members]))
            ax.annotate(group_titles[g], xy=(0, yc),
                        xycoords=("axes fraction", "data"),
                        xytext=(-(widest_pt + 2.2), 0),
                        textcoords="offset points",
                        ha="right", va="center", fontsize=5.5,
                        color=style.REF_LINE, rotation=90,
                        annotation_clip=False)

    # ---- inline legends (vector rectangles + scatter, no inset axes)
    if colorbar:
        _inline_colorbar(ax, cmap, norm, title=cbar_title)
    if size_legend and p_col in df.columns:
        _inline_size_legend(ax, df, p_col, size_min_mm, size_max_mm, size_ref,
                            size_legend_vals)
    return ax.figure


def _inline_colorbar(ax, cmap, norm, title=None, n=24, x0=0.72, y0=-0.30,
                     w=0.26, h=0.055):
    """A stepped colour bar drawn in axes-fraction coords (stays vector)."""
    for i in range(n):
        f = i / float(n - 1)
        ax.add_patch(Rectangle((x0 + w * i / n, y0), w / n, h,
                               transform=ax.transAxes,
                               facecolor=cmap(norm(norm.vmin + f * (norm.vmax
                                                                   - norm.vmin))),
                               edgecolor="none", clip_on=False, zorder=5))
    ax.add_patch(Rectangle((x0, y0), w, h, transform=ax.transAxes,
                           facecolor="none", edgecolor=style.REF_LINE,
                           linewidth=0.3, clip_on=False, zorder=6))
    ax.text(x0, y0 - 0.045, "%.2g" % norm.vmin, transform=ax.transAxes,
            ha="left", va="top", fontsize=5.2, color=style.REF_LINE,
            clip_on=False, zorder=6)
    ax.text(x0 + w, y0 - 0.045, "%.2g" % norm.vmax, transform=ax.transAxes,
            ha="right", va="top", fontsize=5.2, color=style.REF_LINE,
            clip_on=False, zorder=6)
    if title:
        ax.text(x0 + w / 2.0, y0 + h + 0.03, title, transform=ax.transAxes,
                ha="center", va="bottom", fontsize=5.2, color=style.REF_LINE,
                clip_on=False, zorder=6)


def _inline_size_legend(ax, df, p_col, lo, hi, size_ref, vals=None, x0=0.03,
                        y0=-0.30):
    """Reference dots for the size channel: "area = evidence strength"."""
    pv = np.clip(df[p_col].astype(float).to_numpy(), 1e-300, 1.0)
    top = float((-np.log10(pv)).max())
    if size_ref is not None:
        top = min(top, float(size_ref))
    top = max(top, 1e-3)
    vals = vals or [0.25 * top, 0.6 * top, top]
    xs = np.linspace(x0 + 0.03, x0 + 0.26, len(vals))
    for xv, v in zip(xs, vals):
        frac = np.sqrt(max(v, 0) / top)
        r_mm = lo + (hi - lo) * frac
        ax.scatter([xv], [y0 + 0.03], transform=ax.transAxes,
                   s=(r_mm / 25.4 * 72.0) ** 2, facecolor=style.BLUE,
                   edgecolor=style.INK, linewidth=0.25, clip_on=False, zorder=6)
        ax.text(xv, y0 - 0.045, "%.1f" % v, transform=ax.transAxes,
                ha="center", va="top", fontsize=5.2, color=style.REF_LINE,
                clip_on=False, zorder=6)
    ax.text(x0 + 0.145, y0 + 0.09, r"$-\log_{10}p$", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=5.2, color=style.REF_LINE,
            clip_on=False, zorder=6)


# ---------------------------------------------------------------- 5. volcano
def volcano(ax, df, feature_col="feature", x_col="effect", q_col="q",
            category_col="category", highlight_col="highlight", colors=None,
            x_thr=0.0, q_thr=0.05, neg_log=True, size=3.0, alpha=0.85,
            label_top=0, label_size=5.2, label_pad_mm=0.6, xlim=None,
            ylim=None, xtitle=None, ytitle=None, title=None, legend=True,
            point_color=None, highlight_color=None,
            legend_loc="upper left"):
    """Effect size vs significance, coloured by category, top hits labelled.

    ``neg_log=True`` plots ``-log10(q)``.  Labels are placed with a fixed mm
    offset and a simple non-overlap pass, because a labelled top-hit that
    lands on top of its neighbour is worse than no label at all.
    """
    d = df.copy()
    y = -np.log10(np.clip(d[q_col].astype(float), 1e-300, 1.0)) if neg_log \
        else d[q_col].astype(float)
    ythr = -np.log10(q_thr) if neg_log else q_thr
    colors = colors or {}

    if category_col in d.columns:
        for cat in dict.fromkeys(d[category_col].tolist()):
            m = d[category_col] == cat
            ax.scatter(d.loc[m, x_col], y[m], s=size, alpha=alpha,
                       color=colors.get(cat, style.GREY),
                       edgecolor="none", label=str(cat), zorder=3)
    else:
        up = (d[x_col] > x_thr) & (y > ythr)
        down = (d[x_col] < -x_thr) & (y > ythr)
        ns = ~(up | down)
        base = point_color or style.DIRECTION_COLOR["ns"]
        ax.scatter(d.loc[ns, x_col], y[ns], s=size, color=base,
                   edgecolor="none", zorder=2, alpha=alpha)
        hi_c = highlight_color or style.DIRECTION_COLOR["up"]
        ax.scatter(d.loc[up, x_col], y[up], s=size, color=hi_c,
                   edgecolor="none", zorder=3)
        ax.scatter(d.loc[down, x_col], y[down], s=size,
                   color=style.DIRECTION_COLOR["down"], edgecolor="none",
                   zorder=3)

    if highlight_col in d.columns:
        m = d[highlight_col].astype(bool)
        if m.any():
            ax.scatter(d.loc[m, x_col], y[m], s=size * 3.0, facecolor="none",
                       edgecolor=style.BLACK, linewidth=0.5, zorder=4)

    ax.axhline(ythr, color=style.REF_LINE, lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.axvline(x_thr, color=style.REF_LINE, lw=0.4, ls=(0, (1, 2)), zorder=1)
    if x_thr:
        ax.axvline(-x_thr, color=style.REF_LINE, lw=0.4, ls=(0, (1, 2)),
                   zorder=1)

    if label_top:
        d2 = d.assign(_y=y).sort_values("_y", ascending=False)
        # Greedy de-collision: two top hits can sit within a couple of points of
        # each other vertically (L11 and L150 in the first draft) and the upper
        # label then covers the lower one.  Shift the later one down in steps
        # until it clears everything already placed.
        f = ax.figure
        axes_h_pt = ax.get_position().height * f.get_size_inches()[1] * 72.0
        ymax = float(np.nanmax(y)) * 1.18 or 1.0
        placed = []
        for _, r in d2.head(label_top).iterrows():
            xv, yv = float(r[x_col]), float(r["_y"])
            dx_pt, dy_pt = 0.0, label_pad_mm * 72.0 / 25.4
            step_pt = 0.052 * axes_h_pt
            for _ in range(8):
                clash = any(abs(dx_pt - px) < 0.20 * axes_h_pt * 0.62
                            and abs(dy_pt - py) < 0.052 * axes_h_pt
                            for px, py in placed)
                if not clash:
                    break
                dy_pt -= step_pt
            placed.append((dx_pt, dy_pt))
            ax.annotate(str(r[feature_col]), xy=(xv, yv),
                        xytext=(dx_pt, dy_pt), textcoords="offset points",
                        ha="center", va="bottom", fontsize=label_size,
                        color=style.INK, zorder=6, annotation_clip=False)

    ax.set_xlim(*(xlim if xlim else ax.get_xlim()))
    ax.set_ylim(*(ylim if ylim else (0, float(np.nanmax(y)) * 1.18)))
    ax.set_xlabel(xtitle or ("log$_2$ fold change" if neg_log is not None
                             else "effect"))
    ax.set_ylabel(ytitle or (r"$-\log_{10}q$" if neg_log
                             else "q"))
    _clean(ax, title=title)
    _zorder_tick(ax)
    if legend and category_col in d.columns:
        # A volcano is a V: the informative points crowd the top-right and
        # top-left corners depends on the comparison, but the upper-left is the
        # one corner that stays empty for a one-sided sweep.  Callers can move
        # it with ``legend_loc``.
        ax.legend(loc=legend_loc, handlelength=0.8, handletextpad=0.4,
                  borderaxespad=0.2, labelspacing=0.22)
    return ax.figure


# ---------------------------------------------------------------- 6. forest
def forest(ax, df, label_col="label", est_col="estimate", lo_col="lo",
           hi_col="hi", model_col="model", group_col="group", y_title=None,
           ref=0.0, log=False, colors=None, marker="o", size=3.2,
           model_offsets=None, xtitle=None, title=None, xlim=None,
           striph=None, label_size=6.0, annotate=None):
    """Forest plot: point + CI per row, several models side by side.

    Several ``model`` values per label are drawn on the same row with a small
    vertical offset, which is how the 9 nested-CV configurations get compared
    without nine separate panels.
    """
    rows = list(dict.fromkeys(df[label_col].tolist()))
    models = list(dict.fromkeys(df[model_col].tolist())) \
        if model_col in df.columns else [None]
    colors = colors or {}
    base_off = model_offsets or {
        m: (len(models) - 1) / 2.0 * 0.26 - i * 0.26
        for i, m in enumerate(models)}
    ypos = {r: float(len(rows) - 1 - i) for i, r in enumerate(rows)}

    for m in models:
        sub = df[df[model_col] == m] if m is not None else df
        dy = base_off.get(m, 0.0) if m is not None else 0.0
        col = colors.get(m, style.BLUE) if m is not None else style.BLUE
        ys = [ypos[r] + dy for r in sub[label_col]]
        x = sub[est_col].astype(float).to_numpy()
        lo = sub[lo_col].astype(float).to_numpy()
        hi = sub[hi_col].astype(float).to_numpy()
        ax.errorbar(x, ys, xerr=[x - lo, hi - x],
                    fmt=marker, ms=size, color=col, ecolor=col, elinewidth=0.6,
                    capsize=1.6, capthick=0.5, markerfacecolor=col,
                    markeredgecolor=style.BLACK, markeredgewidth=0.25,
                    zorder=3, label=str(m) if m is not None else None)

    ax.axvline(ref, color=style.REF_LINE, lw=0.6, ls=(0, (3, 2)), zorder=1)
    if log:
        ax.set_xscale("log")
    ax.set_yticks([ypos[r] for r in rows])
    ax.set_yticklabels([str(r) for r in rows], fontsize=label_size)
    ax.set_ylim(-0.7, len(rows) - 0.3 + (0.3 if len(models) > 1 else 0.0))
    if xlim:
        ax.set_xlim(*xlim)
        # Explicit xlim only changes the view limits: the auto tick locator has
        # already produced ticks from the wider default view, and out-of-view
        # ticks still render outside the axes (a stray '10' beyond the canvas).
        # Pin ticks to the requested span.
        ax.set_xticks([t for t in ax.get_xticks() if xlim[0] <= t <= xlim[1]])
    ax.set_xlabel(xtitle or "estimate")
    _clean(ax, title=title)
    _zorder_tick(ax)
    if y_title:
        ax.set_ylabel(y_title)
    if len(models) > 1 and models[0] is not None:
        ax.legend(loc="lower right", handlelength=1.0, borderaxespad=0.2,
                  labelspacing=0.22)
    return ax.figure


# ---------------------------------------------------------------- 7. box + points
def box_with_points(ax, df, group_col="group", value_col="value",
                    subject_col="subject", order=None, colors=None,
                    box_filled=True, point_color=None, jitter=0.055,
                    size=2.2, linked=True, link_color=None, ytitle=None,
                    xtitle=None, title=None, show_n=False, n_pos=0.02,
                    width=0.5, legend=False):
    """Box + individual points, optionally linked by subject (paired design).

    Paired lines matter: with n=22 per cell, "the same people got both
    measurements" is a different claim from "two independent samples", and the
    line is what tells the reader which one was tested.
    """
    groups = order or list(dict.fromkeys(df[group_col].tolist()))
    colors = colors or {}
    rng = np.random.default_rng(20261111)      # deterministic jitter
    pos = {g: i for i, g in enumerate(groups)}

    data = [df.loc[df[group_col] == g, value_col].dropna().to_numpy(float)
            for g in groups]
    bp = ax.boxplot(data, positions=[pos[g] for g in groups], widths=width,
                    showfliers=False, patch_artist=True, whis=1.5,
                    medianprops=dict(color=style.BLACK, lw=0.7),
                    whiskerprops=dict(color=style.BLACK, lw=0.5),
                    capprops=dict(color=style.BLACK, lw=0.5),
                    boxprops=dict(lw=0.5, edgecolor=style.BLACK))
    for i, patch in enumerate(bp["boxes"]):
        g = groups[i]
        col = colors.get(g, style.GREY)
        if box_filled:
            patch.set_facecolor(col)
            patch.set_alpha(0.28)
        else:
            patch.set_facecolor("white")
            patch.set_edgecolor(col)

    if linked and subject_col in df.columns:
        wide = df.pivot_table(index=subject_col, columns=group_col,
                              values=value_col, aggfunc="first")
        lc = link_color or style.GREY
        for _, r in wide.iterrows():
            xs, ys = [], []
            for g in groups:
                if g in wide.columns and pd.notna(r.get(g)):
                    xs.append(pos[g] + rng.normal(0, jitter * 0.6))
                    ys.append(float(r[g]))
            if len(xs) > 1:
                ax.plot(xs, ys, color=lc, lw=0.35, alpha=0.55, zorder=2)

    for i, g in enumerate(groups):
        v = data[i]
        pc = point_color or colors.get(g, style.GREY)
        ax.scatter(pos[g] + rng.normal(0, jitter, len(v)), v, s=size,
                   color=pc, edgecolor=style.BLACK, linewidth=0.2,
                   alpha=0.9, zorder=3)
        if show_n:
            # Same lesson as bar_with_error_and_n: a data-unit offset lands on
            # the whisker cap whenever the range is small, so the n caption is
            # pinned to the axis in points instead.
            ax.annotate("n = %d" % len(v), xy=(pos[g], 0),
                        xycoords=("data", "axes fraction"),
                        xytext=(0, -11.0), textcoords="offset points",
                        ha="center", va="top", fontsize=5.5,
                        color=style.REF_LINE, annotation_clip=False)

    ax.set_xticks([pos[g] for g in groups])
    ax.set_xticklabels([str(g) for g in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    if xtitle:
        ax.set_xlabel(xtitle)
    ax.set_ylabel(ytitle or "value")
    _clean(ax, title=title)
    _zorder_tick(ax)
    if legend:
        ax.legend(handles=[Patch(facecolor=colors.get(g, style.GREY),
                                 alpha=0.3, edgecolor=style.BLACK,
                                 label=str(g)) for g in groups],
                  loc="upper right", borderaxespad=0.2)
    return ax.figure


# ---------------------------------------------------------------- 8. diversity
def diversity_curve(ax, df, x_col="x", y_col="y", group_col="group",
                    lo_col="lo", hi_col="hi", colors=None, order=None,
                    marker="o", size=2.0, lw=0.8, band=True, ytitle=None,
                    xtitle=None, title=None, ref=None, ref_label=None,
                    legend=True, log_x=False):
    """Rarefaction / alpha-diversity curve: a line per group, optional ribbon.

    ``lo``/``hi`` are *already computed* by the caller (a bootstrap or a
    subsampling distribution); this component does no resampling.
    """
    colors = colors or {}
    groups = order or list(dict.fromkeys(df[group_col].tolist())) \
        if group_col in df.columns else [None]
    if log_x:
        ax.set_xscale("log")
    for g in groups:
        sub = df[df[group_col] == g] if g is not None else df
        sub = sub.sort_values(x_col)
        col = colors.get(g, style.BLUE)
        if band and lo_col in sub.columns:
            ax.fill_between(sub[x_col], sub[lo_col], sub[hi_col], color=col,
                            alpha=0.16, linewidth=0, zorder=2)
        ax.plot(sub[x_col], sub[y_col], color=col, lw=lw, marker=marker,
                ms=size, markeredgecolor=style.BLACK, markeredgewidth=0.2,
                zorder=3, label=None if g is None else str(g))
    if ref is not None:
        ax.axhline(ref, color=style.REF_LINE, lw=0.5, ls=(0, (3, 2)),
                   zorder=1)
        if ref_label:
            ax.text(ax.get_xlim()[1], ref, ref_label, ha="right", va="bottom",
                    fontsize=5.5, color=style.REF_LINE)
    ax.set_xlabel(xtitle or "sequencing depth")
    ax.set_ylabel(ytitle or "diversity")
    _clean(ax, title=title)
    _zorder_tick(ax)
    if legend and groups[0] is not None and len(groups) > 1:
        ax.legend(loc="lower right", handlelength=1.0, borderaxespad=0.2,
                  labelspacing=0.22)
    return ax.figure


# ---------------------------------------------------------------- 9. network
def network_panel(ax, nodes, edges, node_col="node", x_col="x", y_col="y",
                  group_col="group", colors=None, edge_w_col="weight",
                  node_size=14.0, w_max_mm=0.9, w_min_mm=0.18,
                  edge_color=None, edge_alpha=0.45, labels=True,
                  label_size=5.2, legend=True, title=None, hull=False,
                  margin=0.06):
    """Node-link panel from a precomputed layout.

    The layout is an *input*, not something this component computes: a spring
    layout is stochastic, and a figure whose node positions move between runs
    cannot be checked against the manuscript text.  t7/t8 should fix the
    coordinates once (seeded) and pass them in.
    """
    colors = colors or {}
    pos = {r[node_col]: (float(r[x_col]), float(r[y_col]))
           for _, r in nodes.iterrows()}
    w = edges[edge_w_col].astype(float).to_numpy() if len(edges) else np.array([])
    if len(w):
        lo, hi = float(w.min()), float(w.max())
        span = max(hi - lo, 1e-9)
    for i, r in edges.reset_index(drop=True).iterrows():
        s, t = r["source"], r["target"]
        if s not in pos or t not in pos:
            continue
        wid = w_min_mm + (w_max_mm - w_min_mm) * (
            (float(r[edge_w_col]) - lo) / span) if len(w) else w_min_mm
        ax.plot([pos[s][0], pos[t][0]], [pos[s][1], pos[t][1]],
                color=edge_color or style.GREY,
                lw=wid * 72.0 / 25.4, alpha=edge_alpha, zorder=1,
                solid_capstyle="round")

    for g in dict.fromkeys(nodes[group_col].tolist()) \
            if group_col in nodes.columns else [None]:
        sub = nodes[nodes[group_col] == g] if g is not None else nodes
        col = colors.get(g, style.BLUE)
        ax.scatter(sub[x_col], sub[y_col], s=node_size, color=col,
                   edgecolor=style.BLACK, linewidth=0.3, zorder=3,
                   label=None if g is None else str(g))
    if labels:
        for _, r in nodes.iterrows():
            ax.annotate(str(r[node_col]), xy=pos[r[node_col]],
                        xytext=(0, 2.2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=label_size,
                        color=style.INK, zorder=4)

    xs = np.array([p[0] for p in pos.values()]) if pos else np.array([0, 1])
    ys = np.array([p[1] for p in pos.values()]) if pos else np.array([0, 1])
    padx = max((xs.max() - xs.min()) * margin, 0.05)
    pady = max((ys.max() - ys.min()) * margin, 0.05)
    ax.set_xlim(xs.min() - padx, xs.max() + padx)
    ax.set_ylim(ys.min() - pady, ys.max() + pady)
    ax.set_xticks([])
    ax.set_yticks([])
    _clean(ax, title=title, left=False, bottom=False)
    if legend and group_col in nodes.columns:
        ax.legend(loc="upper right", handlelength=0.9, borderaxespad=0.1,
                  labelspacing=0.22)
    return ax.figure


# ---------------------------------------------------------------- 10. PCoA
def pcoa_scatter(ax, df, x_col="PC1", y_col="PC2", group_col="group",
                 colors=None, order=None, size=3.2, ellipse=True,
                 ellipse_lw=0.6, ellipse_alpha=0.16, note=None,
                 note_loc="upper left", xtitle=None, ytitle=None, title=None,
                 legend=True, label_groups=True):
    """Ordination scatter with a 95 % normal-theory ellipse per group.

    ``note`` is where the PERMANOVA R^2 / p goes.  Keep it inside the axes:
    a methods number in the caption is not read, the same number next to the
    cloud is.
    """
    colors = colors or {}
    groups = order or list(dict.fromkeys(df[group_col].tolist()))
    for g in groups:
        sub = df[df[group_col] == g]
        col = colors.get(g, style.GREY)
        ax.scatter(sub[x_col], sub[y_col], s=size, color=col,
                   edgecolor=style.BLACK, linewidth=0.2, alpha=0.9,
                   zorder=3, label=str(g) if label_groups else None)
        if ellipse and len(sub) >= 4:
            _confidence_ellipse(ax, sub[x_col].to_numpy(float),
                                sub[y_col].to_numpy(float), col,
                                lw=ellipse_lw, alpha=ellipse_alpha)
    if note:
        loc = {"upper left": (0.02, 0.98, "left", "top"),
               "upper right": (0.98, 0.98, "right", "top"),
               "lower left": (0.02, 0.02, "left", "bottom"),
               "lower right": (0.98, 0.02, "right", "bottom")}[note_loc]
        ax.text(loc[0], loc[1], note, transform=ax.transAxes, ha=loc[2],
                va=loc[3], fontsize=5.5, color=style.INK, zorder=5)
    ax.set_xlabel(xtitle or "PCoA 1")
    ax.set_ylabel(ytitle or "PCoA 2")
    _clean(ax, title=title)
    _zorder_tick(ax)
    if legend and len(groups) > 1:
        ax.legend(loc="best", handlelength=0.9, borderaxespad=0.15,
                  labelspacing=0.22)
    return ax.figure


def _confidence_ellipse(ax, x, y, colour, n_std=2.0, lw=0.6, alpha=0.16):
    """Ellipse from the sample covariance; ``n_std=2`` ~ 95 % normal theory."""
    if x.size < 3:
        return
    cov = np.cov(x, y)
    if not np.all(np.isfinite(cov)):
        return
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    if vals[0] <= 0:
        return
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(np.maximum(vals, 0))
    ax.add_patch(Ellipse((float(np.mean(x)), float(np.mean(y))), width,
                         height, angle=angle, facecolor=colour,
                         edgecolor=colour, alpha=alpha, lw=0, zorder=1))
    ax.add_patch(Ellipse((float(np.mean(x)), float(np.mean(y))), width,
                         height, angle=angle, facecolor="none",
                         edgecolor=colour, lw=lw, zorder=2))


# ---------------------------------------------------------------- 11. heatmap
def heatmap_annotated(ax, matrix, stars=None, cmap=None, vmin=None,
                      vmax=None, center=None, row_colors=None,
                      col_colors=None, row_labels=None, col_labels=None,
                      bar_mm=1.5, annotate=False, annot_fmt="{:.2f}",
                      annot_size=5.0, star_size=5.5, title=None, xtitle=None,
                      ytitle=None, grid_color=None, colorbar=True,
                      cbar_title=None, rotated_xticks=0.0):
    """Annotated heat map, drawn with ``pcolormesh`` so it stays vector.

    ``imshow`` would embed a bitmap; ``pcolormesh(..., rasterized=False)``
    emits one filled path per cell and therefore survives the "0 embedded
    images" audit at 600 dpi.  A 40-row heat map is ~1600 paths, which is
    nothing for a PDF.

    ``row_colors`` / ``col_colors`` are dicts label -> colour and are drawn as
    thin bars in the margin, which is how a grouped heat map stays readable
    without a second legend.
    """
    m = pd.DataFrame(matrix)
    rows, cols = list(m.index), list(m.columns)
    vals = m.to_numpy(float)
    if vmin is None:
        vmin = float(np.nanmin(vals))
    if vmax is None:
        vmax = float(np.nanmax(vals))
    if cmap is None:
        cmap = div_cmap() if center is not None else seq_cmap(style.BLUE)
    norm = Normalize(vmin, vmax)

    nr, nc = len(rows), len(cols)
    # Margin bars are sized in mm, then converted into data units per axis: a
    # bar is 1.5 mm wide/tall on paper regardless of how many cells there are.
    mm_x, mm_y = _mm_per_data(ax, nc, nr)
    rowh = (bar_mm / mm_x) if row_colors else 0.0          # in x (column) units
    colh = (bar_mm / mm_y) if col_colors else 0.0          # in y (row) units
    mesh = ax.pcolormesh(np.arange(nc + 1), np.arange(nr + 1), vals,
                         cmap=cmap, norm=norm, edgecolors=grid_color or "white",
                         linewidth=0.15, rasterized=False, shading="flat")
    if row_colors:
        for i, r in enumerate(rows):
            c = row_colors.get(r)
            if c:
                ax.add_patch(Rectangle((nc, i), rowh, 1.0, facecolor=c,
                                       edgecolor="none", clip_on=False,
                                       zorder=3))
    if col_colors:
        for j, c0 in enumerate(cols):
            c = col_colors.get(c0)
            if c:
                ax.add_patch(Rectangle((j, nr), 1.0, colh, facecolor=c,
                                       edgecolor="none", clip_on=False,
                                       zorder=3))

    if annotate or stars is not None:
        for i, r in enumerate(rows):
            for j, c0 in enumerate(cols):
                txt = None
                if stars is not None:
                    s = stars.loc[r, c0] if hasattr(stars, "loc") else stars[i, j]
                    if isinstance(s, str):
                        txt = s
                    elif s is not None and not (isinstance(s, float)
                                                and np.isnan(s)) and s:
                        txt = "*" * int(s)
                elif annotate:
                    txt = annot_fmt.format(float(vals[i, j]))
                if txt:
                    ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center",
                            fontsize=star_size if stars is not None
                            else annot_size,
                            color=text_on(cmap, norm, float(vals[i, j])),
                            zorder=4)

    ax.set_xlim(0, nc + rowh)
    ax.set_ylim(nr + colh, 0)          # inverted: first row on top
    ax.set_xticks(np.arange(nc) + 0.5)
    ax.set_xticklabels([(col_labels or {}).get(c, c) for c in cols],
                       rotation=rotated_xticks,
                       ha="right" if rotated_xticks else "center")
    ax.set_yticks(np.arange(nr) + 0.5)
    ax.set_yticklabels([(row_labels or {}).get(r, r) for r in rows])
    ax.tick_params(length=0, pad=1.5)
    _clean(ax, title=title, left=False, bottom=False)
    if xtitle:
        ax.set_xlabel(xtitle)
    if ytitle:
        ax.set_ylabel(ytitle)
    if colorbar:
        _inline_colorbar(ax, cmap, norm, title=cbar_title, y0=-0.22, x0=0.70,
                         w=0.28, h=0.05)
    return ax.figure


# ---------------------------------------------------------------- 12. flow
def flow_design(ax, boxes, arrows=(), stages=(), width_mm=170.0,
                height_mm=64.0, box_kw=None, arrow_lw=0.6,
                arrow_colour=style.BLACK, stage_size=6.0,
                stage_colour=style.REF_LINE):
    """Design / sample-flow diagram: rounded boxes, arrows, stage headings.

    Everything is positioned in millimetres, not axes fractions, because the
    boxes have to line up across columns and a flow diagram with 0.3 mm of
    misalignment looks broken.  ``boxes`` is a list of dicts:

        dict(x=, y=, w=, h=, lines=[(text, size, weight, colour), ...],
             fc=, ec=, hatch=, rounding=)

    ``arrows`` is a list of ``(x0, y0, x1, y1)``.  ``stages`` is a list of
    ``(x, w, label)`` headings drawn above the boxes.
    """
    ax.set_xlim(0, width_mm)
    ax.set_ylim(0, height_mm)
    ax.set_axis_off()
    bk = dict(fc="white", ec=style.BLACK, lw=0.6, rounding=1.4, hatch=None)
    if box_kw:
        bk.update(box_kw)

    for xc, w, label in stages:
        ax.text(xc + w / 2.0, height_mm - 4.0, label, ha="center",
                va="center", fontsize=stage_size, color=stage_colour)

    for b in boxes:
        cfg = dict(bk)
        cfg.update({k: v for k, v in b.items()
                    if k in ("fc", "ec", "lw", "rounding", "hatch")})
        _design_box(ax, b["x"], b["y"], b["w"], b["h"], b.get("lines", []),
                    **cfg)

    for a in arrows:
        ax.annotate("", xy=(a[2], a[3]), xytext=(a[0], a[1]),
                    arrowprops=dict(arrowstyle="-|>", color=arrow_colour,
                                    lw=arrow_lw, mutation_scale=5,
                                    shrinkA=0, shrinkB=0), zorder=3)
    return ax.figure


def _design_box(ax, x, y, w, h, lines, fc="white", ec=style.BLACK, lw=0.6,
                rounding=1.4, hatch=None):
    bs = "round,pad=0,rounding_size=%g" % rounding
    if hatch:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=bs,
                                    facecolor="white", edgecolor="none",
                                    mutation_aspect=1.0, zorder=2))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=bs,
                                    facecolor="none",
                                    edgecolor=style.hatch_color(ec),
                                    linewidth=0.35, hatch=hatch,
                                    mutation_aspect=1.0, zorder=3))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=bs,
                                    facecolor="none", edgecolor=ec,
                                    linewidth=lw, mutation_aspect=1.0,
                                    zorder=4))
    else:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=bs, facecolor=fc,
                                    edgecolor=ec, linewidth=lw,
                                    mutation_aspect=1.0, zorder=2))
    stack = _lines_h_mm(lines)
    cursor = y + h / 2.0 + stack / 2.0
    for text, size, weight, colour in lines:
        step = _h_mm(size)
        if text:
            ax.text(x + w / 2.0, cursor - step / 2.0, text, ha="center",
                    va="center", fontsize=size, fontweight=weight,
                    color=colour, zorder=5)
        cursor -= step


# ---------------------------------------------------------------- 13. corr bubble
def corr_bubble(ax, rho, p=None, cmap=None, vmin=-1.0, vmax=1.0,
                size_max_mm=3.0, size_min_mm=0.3, ns_size_scale=0.55,
                alpha=0.9, ns_marker=True, annotate=False,
                annot_fmt="{:.2f}", annot_size=5.0, row_labels=None,
                col_labels=None, title=None, diagonal=True, colorbar=True,
                cbar_title=None, rotated_xticks=45.0, ns_thr=0.05):
    """Correlation bubble matrix: hue = rho, area = |rho|, cross = n.s.

    Three channels for one number is deliberate.  A pure colour map is
    unreadable in greyscale and unusable for the ~8 % of men with red-green
    deficiency; area and the n.s. cross keep working when the hue does not.
    """
    m = pd.DataFrame(rho)
    rows, cols = list(m.index), list(m.columns)
    vals = m.to_numpy(float)
    cmap = cmap or div_cmap()
    norm = Normalize(vmin, vmax)
    pv = pd.DataFrame(p) if p is not None else None

    for i, r in enumerate(rows):
        for j, c0 in enumerate(cols):
            v = vals[i, j]
            if np.isnan(v):
                continue
            if not diagonal and i == j:
                continue
            sig = True
            if pv is not None:
                try:
                    pp = float(pv.loc[r, c0])
                    sig = (pp < ns_thr)
                except KeyError:
                    sig = True
            r_mm = size_min_mm + (size_max_mm - size_min_mm) * abs(v)
            if not sig:
                r_mm *= ns_size_scale
            ax.scatter([j], [i], s=(r_mm / 25.4 * 72.0) ** 2,
                       color=cmap(norm(v)), edgecolor=style.INK,
                       linewidth=0.25, alpha=alpha, zorder=3)
            if ns_marker and not sig:
                ax.scatter([j], [i], marker="x", s=(r_mm / 25.4 * 72.0) ** 2 * 1.1,
                           color=style.INK, linewidth=0.4, zorder=4)
            if annotate:
                ax.text(j, i, annot_fmt.format(v), ha="center", va="center",
                        fontsize=annot_size,
                        color=style.segment_text_color(abs(v) > 0.6),
                        zorder=5)

    ax.set_xlim(-0.6, len(cols) - 0.4)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels([(col_labels or {}).get(c, c) for c in cols],
                       rotation=rotated_xticks,
                       ha="right" if rotated_xticks else "center")
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels([(row_labels or {}).get(r, r) for r in rows])
    ax.tick_params(length=0, pad=1.5)
    _clean(ax, title=title, left=False, bottom=False)
    if colorbar:
        _inline_colorbar(ax, cmap, norm, title=cbar_title or r"$\rho$",
                         y0=-0.26, x0=0.62, w=0.34, h=0.05)
    return ax.figure


# ---------------------------------------------------------------- 14. bar + error
def bar_with_error_and_n(ax, df, x_col="x", mean_col="mean", lo_col="lo",
                         hi_col="hi", n_col="n", filled_col="filled",
                         colors=None, order=None, width=0.55,
                         error_lw=0.6, capsize=1.8, ytitle=None, xtitle=None,
                         title=None, brackets=None, bracket_dy_mm=1.2,
                         ylim=None, n_size=5.5, annotate_values=False,
                         value_fmt="%.2f", ygrid=False, zero_base=True):
    """Bars + error bars + n + optional significance brackets.

    All bars must share one physical scale: this is a comparison of groups on
    the SAME variable, not of three metrics.  For metrics with different units
    use one panel each (or normalise and say so in the caption).

    n sits under the tick label, not above the bar: with 22-78 per group the
    reader needs it to judge the CI, and above the bar it collides with the
    bracket.  It is placed with a point offset from the axis, so it lands below
    the tick label instead of on top of it whatever the y range is.
    ``brackets`` is a list of ``(i, j, label)`` using positions in ``order``.
    """
    order = order or list(dict.fromkeys(df[x_col].tolist()))
    colors = colors or {}
    filled_of = {}
    for _, r in df.iterrows():
        filled_of.setdefault(r[x_col], bool(r[filled_col])
                             if filled_col in df.columns else True)
    d = df.set_index(x_col)
    if ylim is None:
        tops = []
        for c in (hi_col, mean_col):
            if c in d.columns:
                tops.append(float(d[c].max()))
        top = max(tops) if tops else 1.0
        if zero_base:
            ylim = (0.0, top * 1.30)
        else:
            # Bars that all sit far from zero (e.g. Shannon ~6.3) are invisible
            # against a 0-7 axis.  Truncating the axis is a deliberate choice and
            # the caller must say so in the caption -- hence the explicit flag.
            bots = [float(d[c].min()) for c in (lo_col, mean_col)
                    if c in d.columns]
            bot = min(bots) if bots else 0.0
            pad = (top - bot) * 0.35 or abs(top) * 0.05 or 1.0
            ylim = (bot - pad, top + (top - bot) * 0.35 or top + abs(top) * 0.2)

    for i, k in enumerate(order):
        col = colors.get(k, style.GREY)
        m = float(d.loc[k, mean_col])
        fl = filled_of[k]
        if fl:
            ax.bar(i, m, width=width, color=col, edgecolor=style.BLACK,
                   linewidth=0.4, zorder=2)
        else:
            ax.bar(i, m, width=width, facecolor="white",
                   edgecolor=style.hatch_color(col), hatch="////",
                   linewidth=0.35, zorder=2)
            ax.bar(i, m, width=width, facecolor="none", edgecolor=col,
                   linewidth=0.7, zorder=3)
        if lo_col in d.columns and hi_col in d.columns:
            lo, hi = float(d.loc[k, lo_col]), float(d.loc[k, hi_col])
            ax.plot([i, i], [lo, hi], color=style.BLACK, lw=error_lw, zorder=4,
                    solid_capstyle="butt")
            for yv in (lo, hi):
                ax.plot([i - 0.045, i + 0.045], [yv, yv], color=style.BLACK,
                        lw=error_lw, zorder=4)
        if annotate_values:
            ax.text(i, m / 2.0, value_fmt % m, ha="center", va="center",
                    fontsize=5.5, color=style.segment_text_color(fl), zorder=5)
        if n_col in d.columns:
            # 1.5 pt under the tick label, via a blended transform: a data
            # offset would put "n = 61" on top of the tick label whenever the
            # y range is large (it was 12 units off in the first version).
            ax.annotate("n = %d" % int(d.loc[k, n_col]), xy=(i, 0),
                        xycoords=("data", "axes fraction"),
                        xytext=(0, -11.0), textcoords="offset points",
                        ha="center", va="top", fontsize=n_size,
                        color=style.REF_LINE, annotation_clip=False)

    if brackets:
        # Bracket height must be derived from the DATA, not from ylim: on a
        # truncated axis (zero_base=False) "0.94 * ylim[1]" lands in the middle
        # of the bars, which is exactly where the first n.s. bar went.
        top = max([float(d[c].max()) for c in (hi_col, mean_col)
                   if c in d.columns] or [ylim[1]])
        span = ylim[1] - ylim[0]
        step = max(span * 0.055, 1e-9)
        for bi, (i, j, lab) in enumerate(brackets):
            y = top + step * (bi + 0.6)
            ax.plot([i, i, j, j], [y, y + step * 0.28, y + step * 0.28, y],
                    color=style.BLACK, lw=0.5, clip_on=False, zorder=5)
            ax.text((i + j) / 2.0, y + step * 0.34, lab, ha="center",
                    va="bottom", fontsize=5.5, color=style.BLACK, zorder=5)
            ylim = (ylim[0], max(ylim[1], y + step * 1.1))

    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels([str(k) for k in order])
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(*ylim)
    if xtitle:
        ax.set_xlabel(xtitle)
    ax.set_ylabel(ytitle or "value")
    if ygrid:
        ax.grid(axis="y", color=style.GRID_COLOR, lw=0.3, zorder=0)
    _clean(ax, title=title)
    _zorder_tick(ax)
    return ax.figure


# ---------------------------------------------------------------- self-test
def _synthetic():
    """Deterministic synthetic inputs for the self-test (no project data)."""
    rng = np.random.default_rng(20261111)
    out = {}

    rows = []
    for xv, (nf, nm) in zip(["NL", "DL"], [(67, 11), (21, 23)]):
        rows.append(dict(x=xv, segment="women", value=nf,
                         filled=True, label="F %d" % nf))
        rows.append(dict(x=xv, segment="men", value=nm,
                         filled=False, label="M %d" % nm))
    out["stacked_bar"] = pd.DataFrame(rows)

    out["mosaic_2x2"] = pd.DataFrame(
        [[39, 39], [22, 22]], index=["ND", "DPN"],
        columns=["NL", "DL"])

    v = np.arange(0, 76)
    counts = np.where((v < 20), rng.integers(0, 3, len(v)),
                      np.where(v == 30, 6, rng.integers(0, 3, len(v))))
    counts = np.where((v > 19) & (v < 30), 0, counts)
    out["histogram_with_gap"] = pd.DataFrame(dict(value=v, count=counts))

    mrows = []
    for trait in ["HDL-C", "TG", "TC", "LDL-C"]:
        for pipe in ["P1", "P2", "P3", "P4", "P5"]:
            for tf in ["raw", "clr"]:
                frac = dict(**{"HDL-C": 0.85, "TG": 0.7}).get(trait, 0.08)
                mrows.append(dict(
                    row="%s %s" % (trait, tf), col=pipe, row_group=trait,
                    value=float(np.clip(rng.normal(frac, 0.06), 0, 1)),
                    p=float(10 ** (-rng.uniform(1.2, 4.5) if frac > 0.3
                                   else rng.uniform(0.0, 1.0)))))
    out["matrix_dot"] = pd.DataFrame(mrows)

    nfeat = 220
    eff = rng.normal(0, 0.8, nfeat)
    q = np.clip(10 ** (-np.abs(eff) * rng.uniform(0.2, 1.4, nfeat)), 1e-8, 1)
    out["volcano"] = pd.DataFrame(dict(
        feature=["L%03d" % i for i in range(nfeat)], effect=eff, q=q,
        category=np.where(np.abs(eff) > 1.2, "lipid", "other")))

    frows = []
    for lab in ["A", "B", "C", "D"]:
        for mod in ["clinical", "+layer", "full"]:
            est = rng.uniform(0.55, 0.78)
            frows.append(dict(label=lab, model=mod, estimate=est,
                              lo=est - rng.uniform(0.03, 0.08),
                              hi=est + rng.uniform(0.03, 0.08)))
    out["forest"] = pd.DataFrame(frows)

    brows = []
    for g in ["NL", "DL"]:
        for i in range(24):
            brows.append(dict(group=g, subject="S%02d" % i,
                              value=float(rng.normal(0.4, 0.12))))
    out["box_with_points"] = pd.DataFrame(brows)

    drow = []
    for g in ["ND", "DPN"]:
        for depth in range(500, 5001, 500):
            y = 6.5 + 1.2 * np.log10(depth / 500.0) + (0.2 if g == "DPN" else 0)
            drow.append(dict(x=depth, y=y, group=g, lo=y - 0.25, hi=y + 0.25,
                             ))
    out["diversity_curve"] = pd.DataFrame(drow)

    nodes = pd.DataFrame(dict(
        node=["S1", "S2", "S3", "S4", "S5", "S6"],
        x=[0.0, 0.9, 1.0, 2.0, 2.1, 1.5],
        y=[1.0, 1.6, 0.4, 1.2, 0.3, 1.0],
        group=["a", "a", "b", "b", "b", "a"]))
    edges = pd.DataFrame(dict(
        source=["S1", "S2", "S3", "S4", "S5"],
        target=["S6", "S6", "S6", "S6", "S6"],
        weight=[0.9, 0.5, 0.3, 0.7, 0.2]))
    out["network_panel"] = (nodes, edges)

    prow = []
    for g, off in [("NL", -0.6), ("DL", 0.6)]:
        for _ in range(40):
            prow.append(dict(PC1=rng.normal(off, 0.9),
                             PC2=rng.normal(off * 0.4, 0.8), group=g))
    out["pcoa_scatter"] = pd.DataFrame(prow)

    hm = np.array([[rng.normal(0, 1) for _ in range(6)] for _ in range(5)])
    out["heatmap_annotated"] = pd.DataFrame(
        hm, index=["P%d" % i for i in range(5)],
        columns=["S%d" % i for i in range(6)])

    out["flow_design"] = dict(
        boxes=[
            dict(x=2, y=14, w=26, h=30, lines=[("Cohort", 7.5, "bold", style.BLACK),
                                               ("n = 122", 7.5, "bold", style.BLACK)]),
            dict(x=40, y=20, w=34, h=18,
                 lines=[("Group1", 6.5, "normal", style.REF_LINE),
                        ("NL 78   DL 44", 7.5, "bold", style.BLACK)],
                 ec=style.GROUP_COLOR["NL"]),
            dict(x=90, y=20, w=30, h=18,
                 lines=[("Group2", 6.5, "normal", style.REF_LINE),
                        ("ND 61  DPN 61", 7.5, "bold", style.BLACK)],
                 ec=style.GROUP_COLOR["DPN"]),
        ],
        arrows=[(28, 29, 39, 29), (74, 29, 89, 29)],
        stages=[(2, 26, "Stage 1"), (40, 34, "Stage 2"), (90, 30, "Stage 3")],
        width_mm=170.0, height_mm=56.0)

    labs = ["IL27", "CRP", "TNF", "IL6", "WHR", "BMI"]
    rho = np.eye(len(labs))
    for i in range(len(labs)):
        for j in range(i):
            r = float(rng.uniform(-0.7, 0.7))
            rho[i, j] = rho[j, i] = r
    out["corr_bubble"] = dict(
        rho=pd.DataFrame(rho, index=labs, columns=labs),
        p=pd.DataFrame(rng.uniform(0, 0.2, rho.shape), index=labs,
                       columns=labs))

    arows = []
    for xv, m, fl in [("NL+ND", 6.30, True), ("NL+DPN", 6.41, True),
                      ("DL+ND", 6.22, False), ("DL+DPN", 6.35, False)]:
        arows.append(dict(x=xv, mean=m, lo=m - 0.12, hi=m + 0.12, n=61,
                          filled=fl))
    out["bar_with_error_and_n"] = pd.DataFrame(arows)
    return out


def _selftest(outdir=None):
    """Draw every component on synthetic data and audit the three failure modes."""
    root = style.FIGURE_DIR.parent if hasattr(style, "FIGURE_DIR") else None
    if outdir is None:
        base = os.path.join(_ROOT, "outputs", "99_repro",
                            "figures_selftest", "components")
        outdir = base
    os.makedirs(outdir, exist_ok=True)

    data = _synthetic()
    checks = []
    warnings.simplefilter("always")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        mspecs = [
            ("stacked_bar", lambda ax: stacked_bar(
                ax, data["stacked_bar"],
                colors={"women": style.GROUP_COLOR["NL"],
                        "men": style.GROUP_COLOR["NL"]},
                ylim=(0, 98), ytitle="Samples (n)", title="Sex split",
                legend_title="sex"), dict(left_mm=13.0)),
            ("mosaic_2x2", lambda ax: mosaic_2x2(
                ax, data["mosaic_2x2"],
                styles={k: style.fourcell_style(k)
                        for k in style.FOURCELL_ORDER},
                note_fmt=lambda r, c, n, t: "%.0f%% of %s"
                % (100 * n / float(t[c].sum()), c),
                title="Lipid x dampness"), dict(left_mm=13.0)),
            ("histogram_with_gap", lambda ax: histogram_with_gap(
                ax, data["histogram_with_gap"], gap=(19, 30), cutoff=30,
                band_colors=[(lambda v: v < 30, style.GROUP_COLOR["ND"]),
                             (lambda v: v >= 30, style.GROUP_COLOR["DPN"])],
                cutoff_note="(6 samples)", title="Empty band",
                xlabel="score"), dict(left_mm=13.0)),
            ("matrix_dot", lambda ax: matrix_dot(
                ax, data["matrix_dot"], rows=list(dict.fromkeys(
                    data["matrix_dot"]["row"])), cols=["P1", "P2", "P3", "P4",
                                                       "P5"],
                row_group=dict(zip(data["matrix_dot"]["row"],
                                   data["matrix_dot"]["row_group"])),
                group_titles={"HDL-C": "HDL-C", "TG": "TG", "TC": "TC",
                              "LDL-C": "LDL-C"},
                title="Robustness grid", cbar_title="fraction",
                size_max_mm=3.0), dict(left_mm=26.0, bottom_mm=16.0,
                                       right_mm=6.0)),
            ("volcano", lambda ax: volcano(
                ax, data["volcano"], label_top=6,
                colors={"lipid": style.VERMILLION, "other": style.GREY},
                title="Differential abundance"), dict(left_mm=14.0)),
            ("forest", lambda ax: forest(
                ax, data["forest"], colors={"clinical": style.GREY,
                                            "+layer": style.SKYBLUE,
                                            "full": style.BLUE},
                ref=0.5, xtitle="AUC", title="Nested CV"), dict(left_mm=18.0)),
            ("box_with_points", lambda ax: box_with_points(
                ax, data["box_with_points"],
                colors={"NL": style.GROUP_COLOR["NL"],
                        "DL": style.GROUP_COLOR["DL"]},
                ytitle="abundance", title="Feature", show_n=True),
                dict(left_mm=14.0)),
            ("diversity_curve", lambda ax: diversity_curve(
                ax, data["diversity_curve"],
                colors={"ND": style.GROUP_COLOR["ND"],
                        "DPN": style.GROUP_COLOR["DPN"]},
                xtitle="depth", ytitle="Shannon", title="Rarefaction"),
                dict(left_mm=14.0)),
            ("network_panel", lambda ax: network_panel(
                ax, data["network_panel"][0], data["network_panel"][1],
                colors={"a": style.GREEN, "b": style.SKYBLUE},
                title="Co-occurrence"), dict(left_mm=6.0)),
            ("pcoa_scatter", lambda ax: pcoa_scatter(
                ax, data["pcoa_scatter"],
                colors={"NL": style.GROUP_COLOR["NL"],
                        "DL": style.GROUP_COLOR["DL"]},
                note="PERMANOVA $R^2$ = 0.01, p = 0.72",
                title="beta diversity"), dict(left_mm=14.0)),
            ("heatmap_annotated", lambda ax: heatmap_annotated(
                ax, data["heatmap_annotated"],
                row_colors={"P0": style.BLUE, "P1": style.BLUE,
                            "P2": style.VERMILLION, "P3": style.VERMILLION,
                            "P4": style.GREY},
                col_colors={"S0": style.GREY, "S1": style.GREY,
                            "S2": style.GREY, "S3": style.PURPLE,
                            "S4": style.PURPLE, "S5": style.PURPLE},
                annotate=True, center=0, title="Heat map",
                rotated_xticks=45.0), dict(left_mm=14.0, bottom_mm=15.0)),
            ("flow_design", lambda ax: flow_design(
                ax, data["flow_design"]["boxes"],
                data["flow_design"]["arrows"], data["flow_design"]["stages"],
                width_mm=170.0, height_mm=56.0), dict(left_mm=0.0,
                                                      bottom_mm=0.0,
                                                      right_mm=0.0,
                                                      top_mm=0.0,
                                                      height_mm=56.0,
                                                      width_mm=170.0)),
            ("corr_bubble", lambda ax: corr_bubble(
                ax, data["corr_bubble"]["rho"], p=data["corr_bubble"]["p"],
                title="Correlations"), dict(left_mm=16.0, bottom_mm=16.0)),
            ("bar_with_error_and_n", lambda ax: bar_with_error_and_n(
                ax, data["bar_with_error_and_n"], brackets=[(0, 2, "n.s.")],
                colors={"NL+ND": style.BLUE, "NL+DPN": style.BLUE,
                        "DL+ND": style.VERMILLION, "DL+DPN": style.VERMILLION},
                zero_base=False, ytitle="Shannon", title="Alpha diversity"),
             dict(left_mm=16.0)),
        ]

        results = []
        for name, fn, kw in mspecs:
            w = kw.pop("width_mm", 85.0)
            h = kw.pop("height_mm", 56.0)
            fig = panel(lambda ax, _d, f=fn: f(ax), None, width_mm=w,
                        height_mm=h, **kw)
            over = style.layout_overflow_mm(fig)
            pdf = style.save(fig, outdir, "Comp_%s" % name, also_png=True,
                             dpi=style.DPI_PREVIEW, verbose=False)
            sys.path.insert(0, _HERE)
            import calib
            audit = calib.audit_pdf(pdf)
            results.append(dict(name=name, overflow_mm=[round(o, 3) for o in over],
                                n_images=audit["n_images"],
                                text_chars=audit["text_chars"],
                                fonts=audit["fonts"]))

    glyph = [str(w.message) for w in caught
             if "missing from current font" in str(w.message)]

    problems = []
    for r in results:
        if max(r["overflow_mm"]) > 0.001:
            problems.append("%s: layout overflows %s mm"
                            % (r["name"], r["overflow_mm"]))
        if r["n_images"] != 0:
            problems.append("%s: %d embedded bitmap(s)" % (r["name"], r["n_images"]))
        if r["text_chars"] < 3:
            problems.append("%s: no selectable text" % r["name"])
        bad = [f for f in r["fonts"] if "Arial" not in f]
        if bad:
            problems.append("%s: non-Arial font %s" % (r["name"], bad))
    if glyph:
        problems.append("missing glyphs: %s" % sorted(set(glyph)))

    print("\n%-24s %-22s %-8s %-6s %s"
          % ("component", "overflow (l,b,r,t) mm", "images", "chars", "fonts"))
    for r in results:
        print("%-24s %-22s %-8d %-6d %s"
              % (r["name"], r["overflow_mm"], r["n_images"],
                 r["text_chars"], ",".join(r["fonts"])))
    print("\n%d/%d components clean; %d problems"
          % (len(results) - len([p for p in problems
                                 if p.startswith(tuple(r["name"] for r in results))]),
             len(results), len(problems)))
    for p in problems:
        print("  FAIL", p)
    print("output ->", outdir)
    return results, problems


if __name__ == "__main__":
    _, probs = _selftest()
    sys.exit(1 if probs else 0)
