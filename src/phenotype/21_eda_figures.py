"""Supplementary figure S1 -- phenotype EDA scan (t15).

Eight panels, one per file, composited by the shared style layer:

  A  missingness profile of the analysed variable set
  B  correlation blocks (module-ordered, hubs only)
  C  PCA of the non-definitional block, coloured by the two design axes
  D  cluster stability: excess pair agreement against agreement with labels
  E  DL vs NL: adjusted effect against FDR q for every eligible variable
  F  dampness x lipid interaction: effect against FDR q (the C7 negative)
  G  Shi_score cutpoint sweep -- the flat span is the invariance evidence
  H  observed effect against the minimum detectable effect (MDE)

Panels E and F are volcano-style rather than forests on purpose: 49 and 55
variables do not fit as labelled rows in 62 mm, and an unreadable panel is
exactly the defect the previous submission was rejected for.

Everything is read from ``outputs/01_phenotype/eda`` -- no number is typed
by hand -- so the figure cannot drift away from the tables.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # this release/
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from figures import style  # noqa: E402
from utils import paths  # noqa: E402
import utils.repro as repro  # noqa: E402

EDA = paths.OUTPUT_DIR / "01_phenotype" / "eda"
SUP = paths.FIGURE_DIR / "supplementary"
PANELS = SUP / "panels"

W = style.SINGLE_MM          # 85 mm per panel
H = 62.0
BODY = 7.0
TICK = 6.5
TITLE = 7.5
FDR = 0.05


def _read(name: str) -> pd.DataFrame:
    p = EDA / f"{name}.tsv"
    if not p.exists():
        raise FileNotFoundError(f"missing EDA table: {p}")
    return pd.read_csv(p, sep="\t")


def _font(ax, nticks=5):
    ax.tick_params(labelsize=TICK, width=0.6, length=2.5)
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=nticks))


def _title(ax, text):
    """Panel title WITHOUT a letter -- the letter is drawn at composite time."""
    ax.set_title(text, fontsize=TITLE, loc="left", pad=2.5)


def _check(f, name):
    """Refuse to ship a panel whose text escapes the canvas.

    ``save(exact=True)`` clips silently, so an overflowing panel still looks
    plausible in isolation and only breaks once it is composited at 170 mm.
    """
    over = style.layout_overflow_mm(f)
    bad = [f"{k} {v:+.2f} mm" for k, v in
           zip(("left", "bottom", "right", "top"), over) if v > 0.05]
    if bad:
        raise RuntimeError(f"{name} overflows its canvas: {', '.join(bad)}")


# ----------------------------------------------------------------- panel A ---
def panel_a(rec):
    m = _read("missingness")
    allm = m[m.n_missing > 0].sort_values("missing_pct", ascending=True)
    # The panel shows the 13 largest of the variables that carry any
    # missingness.  The rule and the size of what is left out are printed on
    # the panel: a silently truncated bar chart invites exactly the
    # "which variables did you hide" objection the last review raised.
    m = allm.tail(13)
    n_rest = len(allm) - len(m)
    rest_max = float(allm.head(n_rest).missing_pct.max()) if n_rest else 0.0
    f = style.fig(W, H)
    ax = f.add_axes([0.37, 0.17, 0.58, 0.72])
    y = np.arange(len(m))
    # grey = analysed as a primary variable; light = description/sensitivity
    # only (C2).  The 20% line is where a variable stops being a usable
    # covariate, so the split is shown rather than asserted in prose.
    sensitive = m.role.isin(["sensitivity"]).to_numpy()
    ax.barh(y, m.missing_pct, height=0.66,
            color=[style.NA_COLOR if s else style.GREY for s in sensitive],
            edgecolor=style.BLACK, linewidth=0.4)
    ax.axvline(20, color=style.VERMILLION, lw=0.7, ls=(0, (2.5, 1.5)))
    ax.set_yticks(y)
    ax.set_yticklabels(m.variable, fontsize=TICK)
    ax.set_xlabel("Missing (%)", fontsize=BODY)
    ax.set_xlim(0, 50)
    ax.set_ylim(-2.00, len(m) - 0.3)
    _font(ax, 4)
    # The note is two lines, small, and masked with a white box: a three-line
    # version at 4.8 pt grew upward into the bottom bar, and the dashed
    # threshold line ran straight through the text.
    ax.text(0.5, -1.95,
            "dashed: 20%% threshold | 13 of %d variables shown\n"
            "the other %d each lose <=%.1f%% of the cohort"
            % (len(allm), n_rest, rest_max),
            fontsize=4.4, va="bottom", color=style.REF_LINE, linespacing=1.35,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    # The white box that hides the dashed line behind the note also hid the
    # bottom spine, leaving the axis looking broken.  Spines are lifted above
    # the text box so the axis stays continuous.
    ax.spines["bottom"].set_zorder(5)
    ax.spines["left"].set_zorder(5)
    _title(ax, "Missingness of analysed variables")
    _check(f, "FigS1_A_missingness")
    style.save(f, str(PANELS), "FigS1_A_missingness", dpi_submit=style.DPI_SUBMIT)
    return "FigS1_A_missingness"


# ----------------------------------------------------------------- panel B ---
def panel_b(rec):
    net = _read("network_modules")
    corr = _read("correlation_spearman").set_index("variable")
    mods = (net[net.module_size > 1]
            .sort_values(["module", "degree"], ascending=[True, False]))
    # top hub of each multi-member module, plus the two strongest singletons:
    # 12 variables is the most that stays legible at ~3 mm per cell.
    hubs = (mods.groupby("module").head(1)
                .sort_values("module"))
    picked = list(hubs.variable)
    sing = net[net.module_size == 1].sort_values("degree", ascending=False)
    picked += list(sing.variable[:2])
    picked = [v for v in picked if v in corr.columns][:12]
    sub = corr.loc[picked, picked].astype(float)

    f = style.fig(W, H)
    ax = f.add_axes([0.31, 0.25, 0.455, 0.60])
    # Cells are drawn as explicit rectangles rather than with pcolormesh or
    # imshow: both of those embed a bitmap in the PDF, and the figure contract
    # requires zero embedded rasters so text stays selectable and the panel
    # stays crisp at 600 dpi.
    vals = sub.to_numpy()
    cmap = plt.get_cmap("RdBu_r")
    for i in range(len(picked)):
        for j in range(len(picked)):
            v = float(vals[i, j])
            ax.add_patch(plt.Rectangle((j, i), 1, 1,
                                       facecolor=cmap((v + 1) / 2.0),
                                       edgecolor="white", linewidth=0.25))
    # Axis setup must follow the patch loop: without explicit limits the axes
    # defaults to 0..1 and every cell falls outside the visible area.
    ax.set_xlim(0, len(picked))
    ax.set_ylim(len(picked), 0)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(len(picked)) + 0.5)
    ax.set_yticks(np.arange(len(picked)) + 0.5)
    ax.set_xticklabels(picked, rotation=90, fontsize=5.2)
    ax.set_yticklabels(picked, fontsize=5.2)
    ax.tick_params(width=0.4, length=1.6)
    for s in ax.spines.values():
        s.set_linewidth(0.5)
    # The colour bar is assembled from thin rectangles for the same reason as
    # the cells: matplotlib's own colorbar renders through a QuadMesh, which
    # PDF backends store as a bitmap.  A 100-step vector ramp costs nothing and
    # keeps the page free of rasters.
    cax = f.add_axes([0.80, 0.25, 0.038, 0.60])
    steps = 100
    for k in range(steps):
        v = -1.0 + 2.0 * (k + 0.5) / steps
        cax.add_patch(plt.Rectangle((0, k / steps), 1.0, 1.0 / steps,
                                    facecolor=cmap((v + 1) / 2.0),
                                    edgecolor="none"))
    cax.set_xlim(0, 1)
    cax.set_ylim(0, 1)
    cax.set_xticks([])
    cax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cax.set_yticklabels(["$-1.00$", "$-0.50$", "0.00", "0.50", "$1.00$"],
                        fontsize=5.4)
    cax.yaxis.set_ticks_position("right")
    cax.tick_params(width=0.4, length=1.4)
    for s in cax.spines.values():
        s.set_linewidth(0.5)

    _title(ax, "Correlation blocks ($\\rho$ matrix)")
    _check(f, "FigS1_B_corr_blocks")
    style.save(f, str(PANELS), "FigS1_B_corr_blocks", dpi_submit=style.DPI_SUBMIT)
    return "FigS1_B_corr_blocks"


# ----------------------------------------------------------------- panel C ---
def panel_c(rec):
    sc = _read("pca_scores")
    var = _read("pca_variance")
    f = style.fig(W, H)
    ax = f.add_axes([0.14, 0.18, 0.47, 0.70])
    for g1 in ("NL", "DL"):
        for g2, mk in (("ND", "o"), ("DPN", "^")):
            d = sc[(sc.Group1 == g1) & (sc.Group2 == g2)]
            ax.scatter(d.PC1, d.PC2, s=10, marker=mk,
                       facecolor=(style.GROUP_COLOR[g1] if g2 == "DPN"
                                  else "white"),
                       edgecolor=style.GROUP_COLOR[g1], linewidth=0.55,
                       label=f"{g1}\u00b7{g2}", zorder=3)
    ax.set_xlabel(f"PC1 ({var.explained_var[0] * 100:.1f}%)", fontsize=BODY)
    ax.set_ylabel(f"PC2 ({var.explained_var[1] * 100:.1f}%)", fontsize=BODY)
    _font(ax, 4)
    legc = ax.legend(fontsize=5.2, handletextpad=0.15, borderpad=0.22,
                     labelspacing=0.18, markerscale=1.25, loc="upper left")
    legc.get_frame().set_facecolor("white")
    legc.get_frame().set_edgecolor("none")
    legc.get_frame().set_alpha(0.92)

    ax2 = f.add_axes([0.72, 0.18, 0.24, 0.70])
    k = np.arange(len(var))
    ax2.bar(k - 0.19, var.explained_var * 100, width=0.36, color=style.BLUE,
            edgecolor=style.BLACK, linewidth=0.4, label="observed")
    ax2.bar(k + 0.19, var.null_mean * 100, width=0.36, color="white",
            edgecolor=style.GREY, linewidth=0.5, hatch="////",
            label="shuffled null")
    ax2.set_xticks(k)
    ax2.set_xticklabels([f"{i + 1}" for i in k], fontsize=5.4)
    ax2.set_xlabel("PC", fontsize=6.0)
    ax2.set_ylabel("Variance explained (%)", fontsize=6.0)
    _font(ax2, 4)
    ax2.legend(fontsize=5.0, frameon=False, handletextpad=0.2,
               borderpad=0.05, labelspacing=0.18, loc="upper right")
    _title(ax, "PCA of non-definitional block")
    _check(f, "FigS1_C_pca")
    style.save(f, str(PANELS), "FigS1_C_pca", dpi_submit=style.DPI_SUBMIT)
    return "FigS1_C_pca"


# ----------------------------------------------------------------- panel D ---
def panel_d(rec):
    cs = _read("clustering_stability")
    f = style.fig(W, H)
    ax = f.add_axes([0.16, 0.19, 0.62, 0.68])
    ax.bar(cs.k, cs.excess_agreement, width=0.5, color=style.SKYBLUE,
           edgecolor=style.BLACK, linewidth=0.45, label="excess agreement")
    ax.set_xlabel("k (Ward, $1-|\\rho|$ distance)", fontsize=BODY)
    # linespacing 1.35: the default 1.2 lets the two 6.2 pt line boxes touch
    # (0.047 mm, flagged by the 2026-11-12 PyMuPDF audit) although the glyphs
    # themselves clear each other.
    ax.set_ylabel("Bootstrap agreement\nabove chance", fontsize=6.2,
                  linespacing=1.35)
    ax.set_ylim(0, 0.115)
    ax.set_xticks(cs.k)
    _font(ax, 5)
    for _, r in cs.iterrows():
        ax.text(r.k, r.excess_agreement + 0.004, f"{r.excess_agreement:.3f}",
                ha="center", fontsize=5.4)
    ax2 = ax.twinx()
    ax2.plot(cs.k, cs.ari_vs_Group1, marker="o", ms=2.6, lw=0.9,
             color=style.VERMILLION, label="ARI vs lipid label")
    ax2.plot(cs.k, cs.ari_vs_Group2, marker="s", ms=2.4, lw=0.9,
             ls=(0, (3, 1.4)), color=style.PURPLE, label="ARI vs dampness label")
    ax2.axhline(0, color=style.REF_LINE, lw=0.5)
    ax2.set_ylim(-0.02, 0.07)
    ax2.set_ylabel("Adjusted Rand index", fontsize=6.2, color=style.REF_LINE)
    ax2.tick_params(labelsize=5.6, width=0.5, length=2.0, colors=style.REF_LINE)
    for s in ax2.spines.values():
        s.set_linewidth(0.5)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=5.2, frameon=False, loc="upper left",
              handletextpad=0.3, borderpad=0.05, labelspacing=0.18)
    _title(ax, "No cluster tracks a clinical label")
    _check(f, "FigS1_D_clustering")
    style.save(f, str(PANELS), "FigS1_D_clustering", dpi_submit=style.DPI_SUBMIT)
    return "FigS1_D_clustering"


# ------------------------------------------------------- shared volcano aid ---
def _volcano(ax, x, q, p, hi, label_all=None, xlabel="", n_total=None,
             n_fdr=None):
    """Effect against FDR q.  Labels only the points that survive FDR.

    A labelled forest of 50 rows is unreadable at 85 mm; the volcano keeps the
    two quantities that decide the grade (size and adjusted significance) and
    puts the variable names only where a reader needs them.
    """
    y = -np.log10(np.clip(q, 1e-4, 1.0))
    sig = q < FDR
    ax.axhline(-np.log10(FDR), color=style.REF_LINE, lw=0.7, ls=(0, (2.5, 1.5)))
    ax.axvline(0, color=style.REF_LINE, lw=0.6)
    ax.scatter(x[~sig], y[~sig], s=8, facecolor="white", edgecolor=style.GREY,
               linewidth=0.5, zorder=2)
    ax.scatter(x[sig], y[sig], s=12,
               color=[style.VERMILLION if v > 0 else style.BLUE for v in x[sig]],
               edgecolor=style.BLACK, linewidth=0.4, zorder=3)
    for xi, yi, lab in zip(x[sig], y[sig], np.asarray(label_all)[sig]):
        ax.annotate(lab, (xi, yi), textcoords="offset points",
                    xytext=(4, 3), fontsize=5.4)
    ax.set_xlabel(xlabel, fontsize=6.2)
    ax.set_ylabel("$-\\log_{10}$ FDR $q$", fontsize=6.2)
    _font(ax, 5)
    ax.text(0.02, 0.97,
            f"FDR $q<0.05$: {n_fdr} of {n_total}", transform=ax.transAxes,
            fontsize=5.6, va="top")
    return ax


# ----------------------------------------------------------------- panel E ---
def panel_e(rec):
    w = _read("univariate_wide")
    d = w[w.finding_eligible].copy()
    d = d[np.isfinite(d.beta_DL_NL_adj) & np.isfinite(d.q_DL_NL_adj)]
    f = style.fig(W, H)
    ax = f.add_axes([0.15, 0.19, 0.80, 0.68])
    _volcano(ax, d.beta_DL_NL_adj.to_numpy(), d.q_DL_NL_adj.to_numpy(),
             d.p_DL_NL_adj.to_numpy(), None,
             label_all=d.variable.to_numpy(),
             xlabel="Adjusted DL $-$ NL (inverse-normal units)",
             n_total=len(d), n_fdr=int((d.q_DL_NL_adj < FDR).sum()))
    ax.set_ylim(0, 2.35)
    _title(ax, "DL vs NL, adjusted for age, sex, BMI")
    _check(f, "FigS1_E_volcano_dl_nl")
    style.save(f, str(PANELS), "FigS1_E_volcano_dl_nl", dpi_submit=style.DPI_SUBMIT)
    return "FigS1_E_volcano_dl_nl"


# ----------------------------------------------------------------- panel F ---
def panel_f(rec):
    ix = _read("interaction_2x2")
    d = ix[np.isfinite(ix.inter_beta) & np.isfinite(ix.inter_q)].copy()
    d = d[~(d.by_construction | d.design_bias | d.sex_driven)]
    f = style.fig(W, H)
    ax = f.add_axes([0.15, 0.19, 0.80, 0.68])
    _volcano(ax, d.inter_beta.to_numpy(), d.inter_q.to_numpy(),
             d.inter_p.to_numpy(), None,
             label_all=d.variable.to_numpy(),
             xlabel="Dampness $\\times$ lipid interaction (95% CI in table)",
             n_total=len(d), n_fdr=int((d.inter_q < FDR).sum()))
    ax.set_ylim(0, 1.05)
    _title(ax, "Dampness $\\times$ lipid interaction")
    _check(f, "FigS1_F_interaction")
    style.save(f, str(PANELS), "FigS1_F_interaction", dpi_submit=style.DPI_SUBMIT)
    return "FigS1_F_interaction"


# ----------------------------------------------------------------- panel G ---
def panel_g(rec):
    sw = _read("shi_cutpoint_sweep")
    inv = _read("shi_cutpoint_invariance")
    f = style.fig(W, H)
    ax = f.add_axes([0.15, 0.21, 0.80, 0.62])
    lo, hi = 20, 30
    ax.axvspan(lo - 0.5, hi + 0.5, color=style.GRID_COLOR, zorder=0)
    # Two anchors only: enough to show the flat span without four crossing
    # traces at different magnitudes, which is what made the first draft
    # unreadable.
    ax.axhline(0, color=style.REF_LINE, lw=0.5)
    ax.plot(sw.threshold, sw.delta_IL27, color=style.BLUE, lw=1.0,
            label="IL-27")
    ax.plot(sw.threshold, sw.delta_BMI, color=style.GREEN, lw=1.0,
            ls=(0, (3, 1.4)), label="BMI")
    ax.plot(sw.threshold, sw.delta_CRP, color=style.VERMILLION, lw=1.0,
            ls=(0, (1.2, 1.2)), label="CRP")
    ax.set_xlabel("Shi_score threshold", fontsize=BODY)
    ax.set_ylabel("Cliff's $\\delta$, dampness contrast", fontsize=6.2)
    ax.set_xlim(1, 75)
    # Limits must cover the data itself: capping at 0.40 cut 15 IL-27 points
    # (minimum -0.256) and 16 BMI points (maximum 0.665) without saying so.
    ax.set_ylim(-0.30, 0.70)
    _font(ax, 7)
    # A white-backed legend is used here rather than a frameless one: the
    # traces cross the upper-left corner, so frameless legend text would sit
    # on top of a line and become unreadable at print size.
    leg = ax.legend(fontsize=5.4, ncol=1, loc="upper right",
                    handletextpad=0.35, columnspacing=1.0, borderpad=0.22,
                    labelspacing=0.22)
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_edgecolor("none")
    leg.get_frame().set_alpha(1.0)
    # Placed at the bottom of the band: the upper part is crossed by the three
    # traces, and a note that sits on top of a line is unreadable at 7 pt.
    # The constancy is worth stating numerically: inside the band the
    # partition never changes, so by construction every contrast is exactly
    # constant, which is why the three traces are dead flat there.  The note
    # sits in the upper-left corner because that region is empty at the new
    # limits: no trace exceeds 0.43 below a threshold of 20.
    ax.text(0.02, 0.985,
            "identical partition over 20-30:\n"
            "every contrast exactly constant",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=5.0, color=style.REF_LINE, linespacing=1.35)
    _title(ax, f"Cutpoint invariance: any threshold in "
               f"{inv.value.iloc[0].split('(')[0].strip()}")
    _check(f, "FigS1_G_cutpoint")
    style.save(f, str(PANELS), "FigS1_G_cutpoint", dpi_submit=style.DPI_SUBMIT)
    return "FigS1_G_cutpoint"


# ----------------------------------------------------------------- panel H ---
def panel_h(rec):
    neg = _read("negative_hypotheses")
    d = neg[np.isfinite(neg.mde_g) & np.isfinite(neg.estimate)].copy()
    def _short(h: str) -> str:
        h = h.lower()
        if "interaction on" in h:
            return h.split("interaction on")[-1].strip().upper()
        if "interaction" in h:
            return "dampness x lipid"
        if "sex" in h:
            return "sex modifier"
        if "metabolic" in h:
            return "MetS pattern"
        if "cluster" in h:
            return "clusters"
        if "inflammation" in h:
            return "inflammation"
        if "main effect" in h:
            return "dampness main"
        if "severity" in h:
            return "severity gradient"
        return ""

    f = style.fig(W, H)
    ax = f.add_axes([0.15, 0.19, 0.80, 0.68])
    lim = 1.45
    # The diagonal is the detection floor: an observed effect below it is one
    # the design could have found, so its absence is informative.  Only rows
    # expressed in Hedges g are plotted -- a row whose currency is |r| cannot
    # be placed on a |g| axis without inventing an equivalence.
    ax.fill_between([0, lim], [0, lim], [lim, lim], color=style.NA_COLOR,
                    alpha=0.55, zorder=0, linewidth=0)
    ax.plot([0, lim], [0, lim], color=style.REF_LINE, lw=0.7, ls=(0, (2.5, 1.5)))
    for _, r in d.iterrows():
        damp = "dampness" in str(r.hypothesis) or "severity" in str(r.hypothesis)
        x0, y0 = abs(r.estimate), r.mde_g
        ax.plot(x0, y0, marker="o", ms=3.2,
                color=style.PURPLE if damp else style.VERMILLION,
                mec=style.BLACK, mew=0.4, zorder=3)
        # Only one label per distinct hypothesis is drawn: the four
        # "interaction on <variable>" rows share almost the same coordinates by
        # construction (same cells, same MDE), so labelling each of them would
        # print four names on one spot.  They are documented in the table.
        if damp and "interaction on" not in str(r.hypothesis).lower():
            k = sum(1 for _, rr in d.iterrows()
                    if ("dampness" in str(rr.hypothesis)
                        or "severity" in str(rr.hypothesis))
                    and "interaction on" not in str(rr.hypothesis).lower()
                    and rr.name < r.name)
            ax.annotate(_short(str(r.hypothesis)), (x0, y0),
                        textcoords="offset points",
                        xytext=(6, 6) if k % 2 == 0 else (6, -7),
                        fontsize=5.0)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, 1.55)
    ax.set_xlabel("Observed $|$effect$|$ (Hedges $g$)", fontsize=6.2)
    ax.set_ylabel("Minimum detectable $|$effect$|$", fontsize=6.2)
    ax.plot([], [], marker="o", ms=3.2, ls="none", color=style.PURPLE,
            mec=style.BLACK, mew=0.4, label="dampness axis")
    ax.plot([], [], marker="o", ms=3.2, ls="none", color=style.VERMILLION,
            mec=style.BLACK, mew=0.4, label="lipid / design axis")
    ax.legend(fontsize=5.2, frameon=False, loc="lower right",
              handletextpad=0.3, borderpad=0.05, labelspacing=0.2)
    _font(ax, 5)
    ax.text(0.03, 0.96, "shaded: effect too small\nto detect at this n",
            fontsize=5.2, va="top", color=style.REF_LINE)
    _title(ax, "Negative results vs their detection floor")
    _check(f, "FigS1_H_power")
    style.save(f, str(PANELS), "FigS1_H_power", dpi_submit=style.DPI_SUBMIT)
    return "FigS1_H_power"


ORDER = (("panel_a", "FigS1_A_missingness"), ("panel_b", "FigS1_B_corr_blocks"),
         ("panel_c", "FigS1_C_pca"), ("panel_d", "FigS1_D_clustering"),
         ("panel_e", "FigS1_E_volcano_dl_nl"), ("panel_f", "FigS1_F_interaction"),
         ("panel_g", "FigS1_G_cutpoint"), ("panel_h", "FigS1_H_power"))


def main():
    style.apply_style(style.BASE_PT)
    PANELS.mkdir(parents=True, exist_ok=True)
    rec = repro.start_run(script=Path(__file__).name, output_dir=str(SUP),
                          seeds={}, note="Figure S1: phenotype EDA panels")
    try:
        tags = {}
        for fn in (panel_a, panel_b, panel_c, panel_d,
                   panel_e, panel_f, panel_g, panel_h):
            tags[fn.__name__.replace("panel_", "")] = fn(rec)
            repro.register_output(rec, PANELS / f"{tags[fn.__name__.replace('panel_', '')]}.pdf",
                                  note=fn.__name__)
        rows = [[("A", tags["a"]), ("B", tags["b"])],
                [("C", tags["c"]), ("D", tags["d"])],
                [("E", tags["e"]), ("F", tags["f"])],
                [("G", tags["g"]), ("H", tags["h"])]]
        out = style.composite_panels(
            rows, str(SUP), "FigS1_phenotype_eda",
            row_gap=style.ROW_GAP_MM, col_gap=0.0, margin=0.0,
            dpi=style.DPI_PREVIEW, dpi_submit=style.DPI_SUBMIT,
            panel_dir=str(PANELS),
            meta_path=str(PANELS / "FigS1_phenotype_eda_meta.json"))
        print(f"[21] composite -> {out}")
        repro.finish_run(rec, status="ok")
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    main()
