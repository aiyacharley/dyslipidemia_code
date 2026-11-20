# -*- coding: utf-8 -*-
"""Acceptance test for the plotting infrastructure (run it, do not trust it).

What it proves, end to end, with fake data and no manuscript input:

  T1  three standalone panel PDFs are each exactly their requested physical size
      (``style.save(exact=True)``), with zero overflow outside the canvas
  T2  ``style.composite_panels`` assembles them into one pure-vector PDF whose
      page width is 170.0 mm and whose EVERY row measures 170.0 mm -- re-measured
      from the placement rectangles inside the delivered file, not from the
      builder's bookkeeping
  T3  the composite has 0 embedded bitmaps (no panel was rasterised, no panel was
      pasted as a screenshot) and its text is still real, selectable text
  T4  every embedded font is Arial -- i.e. no glyph fell back to DejaVu, and the
      panel letters are Arial Bold rather than a substituted face
  T5  the panel letters sit in clear corners (no letter overlaps artwork) and the
      300 dpi preview / 600 dpi submission PNGs really carry that many pixels for
      the page they depict
  T6  mathtext control: the reference project's workaround is reproduced -- the
      unicode superscript-minus string silently loses its minus, while
      ``$^{-1}$`` keeps it.  This is the regression that ``apply_style`` guards.

Usage
-----
    C:\\Users\\aiyac\\anaconda3\\python.exe selftest_acceptance.py [--keep]

Exit code 0 means every check passed; 1 means at least one failed (and the JSON
report says which).  Artefacts are written to
``outputs/99_repro/figures_selftest/`` so the run is inspectable afterwards.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from utils import paths  # noqa: E402

sys.path.insert(0, HERE)
import style  # noqa: E402
import calib  # noqa: E402

OUT = os.path.join(paths.OUTPUT_DIR, "99_repro", "figures_selftest")

# Two rows, each exactly 170.0 mm wide, using the spec's 4 mm column gap:
#   row 1:  A 83.0 + 4 + B 83.0 = 170.0
#   row 2:  C 170.0                     = 170.0
# If either row were allowed to differ, "the figure is 170 mm wide" would be a
# coincidence of the widest row rather than a property of the layout.
A_W, B_W, C_W = 83.0, 83.0, style.DOUBLE_MM
ROW_H = 60.0


# --------------------------------------------------------------------------- #
# fake data: shaped like the real panels, so the axes furniture is representative
# --------------------------------------------------------------------------- #
def _fake_groups(n=22, seed=0):
    rng = np.random.default_rng(seed)
    return {k: rng.normal(loc, 1.0, n)
            for k, loc in (("NL", 0.0), ("DL", 0.9), ("ND", 0.15), ("DPN", 0.55))}


def panel_a(canvas_w=A_W, canvas_h=ROW_H, outdir=OUT, name="FigT_A_alpha_bar"):
    """Bars: the 4-group palette + a mathtext axis label (the h^-1 case)."""
    style.apply_style(style.BASE_PT)
    f = style.fig(canvas_w, canvas_h)
    ax = f.add_axes([0.235, 0.235, 0.735, 0.685])
    data = _fake_groups()
    keys = ["NL", "DL", "ND", "DPN"]
    vals = [float(data[k].mean()) for k in keys]
    sds = [float(data[k].std(ddof=1)) for k in keys]
    ax.bar(range(len(keys)), vals, yerr=sds, capsize=1.6, width=0.62,
           color=[style.GROUP_COLOR[k] for k in keys],
           edgecolor="black", linewidth=0.5,
           error_kw=dict(lw=0.6, capthick=0.6))
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys)
    ax.set_ylabel("Shannon index (h$^{-1}$)")
    ax.set_ylim(-0.4, 1.8)
    ax.set_title("T1 bar", pad=2)
    style.save(f, outdir, name, dpi=style.DPI_PREVIEW, exact=True)
    return os.path.join(outdir, name + ".pdf")


def panel_b(canvas_w=B_W, canvas_h=ROW_H, outdir=OUT, name="FigT_B_box"):
    """Box + points: a legend inside the axes (the letter-avoidance stress case)."""
    style.apply_style(style.BASE_PT)
    f = style.fig(canvas_w, canvas_h)
    ax = f.add_axes([0.245, 0.235, 0.725, 0.685])
    data = _fake_groups(seed=1)
    keys = ["NL", "DL", "ND", "DPN"]
    bp = ax.boxplot([data[k] for k in keys], widths=0.55, patch_artist=True,
                    showfliers=False, medianprops=dict(lw=0.8, color="black"),
                    boxprops=dict(lw=0.6), whiskerprops=dict(lw=0.6),
                    capprops=dict(lw=0.6))
    for patch, k in zip(bp["boxes"], keys):
        patch.set_facecolor(style.GROUP_COLOR[k])
        patch.set_alpha(0.55)
        patch.set_edgecolor("black")
    for i, k in enumerate(keys, start=1):
        ax.scatter(np.full(data[k].size, i) + np.linspace(-0.16, 0.16, data[k].size),
                   data[k], s=3.0, color="black", alpha=0.55, linewidths=0)
    ax.set_xticklabels(keys)
    ax.set_xlabel("group")
    ax.set_ylabel("relative abundance (%)")
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], marker="o", linestyle="", markersize=3,
                      markerfacecolor=style.GROUP_COLOR["NL"], markeredgecolor="none"),
               Line2D([], [], marker="o", linestyle="", markersize=3,
                      markerfacecolor=style.GROUP_COLOR["DL"], markeredgecolor="none")],
              ["NL", "DL"], loc="upper left", handletextpad=0.3, borderpad=0.2)
    ax.set_title("T2 box", pad=2)
    style.save(f, outdir, name, dpi=style.DPI_PREVIEW, exact=True)
    return os.path.join(outdir, name + ".pdf")


def panel_c(canvas_w=C_W, canvas_h=ROW_H, outdir=OUT, name="FigT_C_line"):
    """Wide line panel: two rows of twin axes, i.e. the 'full-width' row."""
    style.apply_style(style.BASE_PT)
    f = style.fig(canvas_w, canvas_h)
    rng = np.random.default_rng(2)
    x = np.linspace(0, 10, 40)
    ax1 = f.add_axes([0.095, 0.235, 0.375, 0.685])
    ax2 = f.add_axes([0.575, 0.235, 0.375, 0.685])
    for ax, layer, tag in ((ax1, "species", "Species (shotgun)"),
                           (ax2, "metabolome", "LC-MS metabolome")):
        base = 0.6 + 0.1 * rng.random()
        y = base + 0.12 * np.sin(x / 1.4 + rng.random())
        ax.plot(x, y, color=style.LAYER_COLOR[layer], lw=0.9)
        ax.fill_between(x, y - 0.05, y + 0.05,
                        color=style.LAYER_COLOR[layer], alpha=0.20, linewidth=0)
        ax.set_xlabel("PCoA axis 1 (%)")
        ax.set_ylabel("score")
        ax.set_title("%s ($r^2$ = 0.04)" % tag, pad=2)
        ax.axhline(0, color=style.REF_LINE, lw=0.5, ls=(0, (4, 2)))
    style.save(f, outdir, name, dpi=style.DPI_PREVIEW, exact=True)
    return os.path.join(outdir, name + ".pdf")


def mathtext_control(outdir=OUT):
    """T6: the superscript-minus regression, measured rather than asserted.

    Arial has no precomposed U+207B, so the unicode spelling silently typesets as
    ``h1``: matplotlib raises ``UserWarning: Glyph 8315 (SUPERSCRIPT MINUS)
    missing from current font`` and draws nothing in its place.  That warning is
    the *only* reliable detector -- the text layer still carries the codepoint,
    so extracting text and looking for the character reports "present" while the
    printed page shows ``h\u00b9``.  Mathtext typesets the minus as its own glyph and
    raises no warning, which is exactly why ``apply_style`` pins
    ``mathtext.fontset=custom`` at the body face.
    """
    import warnings
    import fitz
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.transforms import Bbox

    style.apply_style(style.BASE_PT)
    rec = {}
    for tag, label in (("unicode", "h\u207b\u00b9"), ("mathtext", "h$^{-1}$")):
        f = style.fig(40, 12)
        ax = f.add_axes([0.02, 0.05, 0.96, 0.9])
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_visible(False)
        ax.text(0.02, 0.5, label, va="center", ha="left", fontsize=7,
                transform=ax.transAxes)
        path = os.path.join(outdir, "FigT_Z_math_%s.pdf" % tag)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            f.savefig(path, format="pdf",
                      bbox_inches=Bbox.from_bounds(0, 0, *f.get_size_inches()),
                      pad_inches=0.0)
        plt.close(f)
        missing = [str(w.message) for w in caught
                   if "missing from current font" in str(w.message)]
        doc = fitz.open(path)
        txt = doc[0].get_text("text").strip()
        fonts = sorted({x[3] for x in doc[0].get_fonts(full=True)})
        doc.close()
        os.remove(path)
        rec[tag] = {"label_src": label, "text_out": txt, "fonts": fonts,
                    # the glyph that actually got typeset, from the text layer
                    "minus_glyph_typeset": "\u2212" in txt,
                    "glyph_missing_warnings": missing}
    rec["ok"] = bool(
        rec["unicode"]["glyph_missing_warnings"]        # minus was dropped
        and not rec["mathtext"]["glyph_missing_warnings"]
        and rec["mathtext"]["minus_glyph_typeset"])     # minus was drawn
    return rec


def panel_ref(canvas_w, canvas_h=ROW_H, outdir=OUT, name="FigT_R_refstyle"):
    """A panel drawn the REFERENCE way: tight bbox, so size is content-driven.

    ``exact=False`` reproduces the reference project exactly -- the page is the
    content extent plus ``pad_inches``, hence ``out = a*canvas + b`` with a<1.
    It exists in the test to prove :func:`calib.calibrate` can still hit an exact
    width when a panel cannot be pinned (e.g. a legend that has to hang outside
    the axes), and to show the fitted coefficients the reference documented.
    """
    style.apply_style(style.BASE_PT)
    f = style.fig(canvas_w, canvas_h)
    ax = f.add_axes([0.20, 0.22, 0.76, 0.70])
    rng = np.random.default_rng(7)
    ax.scatter(rng.normal(0, 1, 90), rng.normal(0, 1, 90), s=4.0,
               color=style.LAYER_COLOR["species"], alpha=0.7, linewidths=0)
    ax.set_xlabel("PCoA axis 1 (%)")
    ax.set_ylabel("PCoA axis 2 (%)")
    style.save(f, outdir, name, dpi=None, exact=False, verbose=False)
    return os.path.join(outdir, name + ".pdf")


def calibration_control(target_w=83.0):
    """T7: the two-point fit still inverts to an exact width (exact=False path)."""
    rec = calib.calibrate(panel_ref, target_w_mm=target_w, ref_mm=(90.0, ROW_H),
                          name="FigT_R_refstyle", outdir=OUT,
                          scale_points=(1.0, 0.78), refine=1, quiet=False)
    calib._cleanup(OUT, "FigT_R_refstyle_calib")
    return rec


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #
def _check(rows, key, ok, detail):
    rows.append({"check": key, "status": "passed" if ok else "failed",
                 "detail": detail})
    print("  [%s] %-42s %s" % ("PASS" if ok else "FAIL", key, detail))
    return ok


def run(keep=True):
    os.makedirs(OUT, exist_ok=True)
    rows = []
    print("== plotting-infrastructure acceptance ==")
    print("output dir:", paths.rel(OUT))

    # ---- T1: panel sizes ---------------------------------------------------
    panels = [("A", panel_a()), ("B", panel_b()), ("C", panel_c())]
    expect_w = {"A": A_W, "B": B_W, "C": C_W}
    worst = 0.0
    for letter, pdf in panels:
        stem = os.path.splitext(os.path.basename(pdf))[0]
        w, h = calib.measure_pdf(pdf)
        worst = max(worst, abs(w - expect_w[letter]))
        _check(rows, "T1 size %s (%s)" % (letter, stem),
               abs(w - expect_w[letter]) <= calib.TOL_MM,
               "%.3f x %.3f mm, target %.1f (+/-%.2f)"
               % (w, h, expect_w[letter], calib.TOL_MM))
    _check(rows, "T1 worst panel width error", worst <= calib.TOL_MM,
           "%.4f mm (tol %.2f mm)" % (worst, calib.TOL_MM))

    # ---- T2: composite -----------------------------------------------------
    comp = style.composite_panels(
        [[("A", os.path.splitext(os.path.basename(panels[0][1]))[0]),
          ("B", os.path.splitext(os.path.basename(panels[1][1]))[0])],
         [("C", os.path.splitext(os.path.basename(panels[2][1]))[0])]],
        OUT, "FigT_composite", row_gap=style.ROW_GAP_MM,
        col_gap=style.COL_GAP_MM, margin=0.0, letter=True, letter_pt=9.0,
        dpi=style.DPI_PREVIEW, dpi_submit=style.DPI_SUBMIT,
        meta_path=os.path.join(OUT, "FigT_composite_meta.json"))

    page_w, page_h = calib.measure_pdf(comp)
    _check(rows, "T2 page width 170.0 mm", abs(page_w - style.DOUBLE_MM) <= calib.TOL_MM,
           "%.4f mm (tol %.2f)" % (page_w, calib.TOL_MM))

    widths = calib.row_widths_from_pdf(comp)          # measured from the PDF
    _check(rows, "T2 row count", len(widths) == 2, "rows measured: %d" % len(widths))
    for i, wid in enumerate(widths, start=1):
        _check(rows, "T2 row %d width 170.0 mm" % i,
               abs(wid - style.DOUBLE_MM) <= calib.TOL_MM,
               "%.4f mm (tol %.2f)" % (wid, calib.TOL_MM))

    layout = calib.extract_layout(comp)
    n_placed = len(layout["placements"])
    _check(rows, "T2 panels placed", n_placed == 3,
           "%d Form XObject placements: %s"
           % (n_placed, [p["name"] for p in layout["placements"]]))

    # ---- T3 / T4: vector purity, selectable text, fonts --------------------
    a = calib.audit_pdf(comp, expect_fonts=("Arial",), expect_text=True,
                        expect_w_mm=style.DOUBLE_MM, tol=calib.TOL_MM,
                        expect_letters=["A", "B", "C"])
    _check(rows, "T3 embedded bitmaps == 0", a["n_images"] == 0,
           "%d images (page has only Form XObjects)" % a["n_images"])
    _check(rows, "T3 text still selectable", a["text_chars"] > 0,
           "%d extractable chars, head=%r" % (a["text_chars"], a["text_head"][:60]))
    _check(rows, "T4 fonts all Arial", not any("font" in p for p in a["problems"]),
           "fonts=%s" % (a["fonts"],))
    _check(rows, "T4 panel letters are real text",
           not any("letter" in p for p in a["problems"]),
           "found=%s" % (a["letters_found"],))
    _check(rows, "T3 no audit problems", a["ok"], "; ".join(a["problems"]) or "none")

    # ---- T5: letter clearance + PNG resolution ----------------------------
    meta = json.load(open(os.path.join(OUT, "FigT_composite_meta.json"),
                          encoding="utf-8"))
    unclear = [p["panel"] for p in meta["placements"]
               if p.get("letter_clear") is False]
    _check(rows, "T5 letters avoid artwork (pre-assembly PNG probe)",
           not unclear,
           "clear on %d/%d panels%s"
           % (len(meta["placements"]) - len(unclear), len(meta["placements"]),
              ("; NOT CLEAR: %s" % unclear) if unclear else ""))

    # Independent, post-hoc check on the finished page: the pre-assembly probe
    # looks at pixels and can only guess; this reads the delivered text spans.
    coll = calib.letter_collisions(comp, letter_pt=9.0, letters=["A", "B", "C"])
    bad = [c for c in coll if c["hits"]]
    _check(rows, "T5 letters do not overlap any text (in the PDF)",
           len(coll) == 3 and not bad,
           "%d letters found, %d collide%s"
           % (len(coll), len(bad),
              ("; " + str([(c["letter"], c["hits"]) for c in bad])) if bad else ""))

    png_prev = calib.audit_png(os.path.join(OUT, "FigT_composite.png"),
                               page_mm=(page_w, page_h),
                               expected_dpi=style.DPI_PREVIEW)
    _check(rows, "T5 preview PNG >= 300 dpi", png_prev.get("dpi_ok", False),
           "%s px -> %s dpi" % (png_prev["px"], png_prev["dpi"]))

    png_sub = os.path.join(OUT, "FigT_composite@%ddpi.png" % style.DPI_SUBMIT)
    _check(rows, "T5 submission PNG written", os.path.exists(png_sub),
           os.path.basename(png_sub) if os.path.exists(png_sub) else "missing")
    if os.path.exists(png_sub):
        png_sub_r = calib.audit_png(png_sub, page_mm=(page_w, page_h),
                                    expected_dpi=style.DPI_SUBMIT)
        _check(rows, "T5 submission PNG >= 600 dpi", png_sub_r.get("dpi_ok", False),
               "%s px -> %s dpi" % (png_sub_r["px"], png_sub_r["dpi"]))

    # ---- T6: mathtext control --------------------------------------------
    mt = mathtext_control()
    _check(rows, "T6 unicode superscript-minus is DROPPED by the font",
           bool(mt["unicode"]["glyph_missing_warnings"]),
           "%r -> warnings: %s" % (mt["unicode"]["label_src"],
                                   mt["unicode"]["glyph_missing_warnings"] or "none"))
    _check(rows, "T6 mathtext draws the minus without warnings",
           bool(not mt["mathtext"]["glyph_missing_warnings"]
                and mt["mathtext"]["minus_glyph_typeset"]),
           "%r -> text %r, warnings: %s"
           % (mt["mathtext"]["label_src"], mt["mathtext"]["text_out"],
              mt["mathtext"]["glyph_missing_warnings"] or "none"))

    # ---- T7: the calibration path (exact=False) ---------------------------
    cal = calibration_control(target_w=A_W)
    _check(rows, "T7 calibration hits target width", cal["ok"],
           "fit a=%.4f b=%.3f -> out %.4f mm (target %.1f, err %+.4f)"
           % (cal["a"], cal["b"], cal["out_w"], cal["target_w_mm"], cal["err_mm"]))
    # The reference's own quoted coefficients are of exactly this shape
    # (A: 0.6550*canvas + 18.869), so a<1 and b>0 prove the port reproduces the
    # behaviour that made calibration necessary in the first place.
    _check(rows, "T7 tight-bbox path reproduces a<1, b>0",
           cal["a"] < 1.0 and cal["b"] > 0.0,
           "a=%.4f (<1 means the crop eats canvas), b=%.3f mm (label margin)"
           % (cal["a"], cal["b"]))

    # ---- report ------------------------------------------------------------
    n_fail = sum(1 for r in rows if r["status"] != "passed")
    report = {
        "ok": n_fail == 0,
        "n_checks": len(rows), "n_failed": n_fail,
        "checks": rows,
        "panels": [{"letter": l, "pdf": os.path.abspath(p),
                    "page_mm": list(calib.measure_pdf(p))} for l, p in panels],
        "composite": {"pdf": os.path.abspath(comp),
                      "page_mm": [round(page_w, 4), round(page_h, 4)],
                      "row_widths_mm": widths,
                      "placements": layout["placements"],
                      "audit": {k: a[k] for k in
                                ("fonts", "n_images", "text_chars",
                                 "letters_found", "problems", "ok")}},
        "mathtext_control": mt,
        "calibration": cal,
        "spec": {"single_mm": style.SINGLE_MM, "double_mm": style.DOUBLE_MM,
                 "row_gap_mm": style.ROW_GAP_MM, "col_gap_mm": style.COL_GAP_MM,
                 "base_pt": style.BASE_PT, "letter_pt": 9.0,
                 "font": style.apply_style(style.BASE_PT),
                 "tol_mm": calib.TOL_MM},
        "outputs_dir": os.path.abspath(OUT),
    }
    with open(os.path.join(OUT, "acceptance.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    lines = ["# 制图基础设施验收报告", "",
             "自动生成：`src/figures/selftest_acceptance.py`（勿手改）。", "",
             "结论：**%s**（%d 项，失败 %d）" % ("全部通过" if report["ok"]
                                              else "存在失败", len(rows), n_fail),
             "", "| 检查项 | 结果 | 证据 |", "|---|---|---|"]
    for r in rows:
        lines.append("| %s | %s | %s |" % (r["check"],
                                           "PASS" if r["status"] == "passed" else "FAIL",
                                           r["detail"].replace("|", "\\|")))
    with open(os.path.join(OUT, "acceptance.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    print("\n%d/%d checks passed" % (len(rows) - n_fail, len(rows)))
    print("report:", paths.rel(os.path.join(OUT, "acceptance.json")))
    print("preview:", paths.rel(os.path.join(OUT, "FigT_composite.png")))
    return report


if __name__ == "__main__":
    rep = run()
    raise SystemExit(0 if rep["ok"] else 1)
