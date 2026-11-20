# -*- coding: utf-8 -*-
"""Negative controls: prove every acceptance check can actually FAIL.

A check that cannot fail is decoration.  Each block below deliberately breaks one
property and asserts that the corresponding detector reports it.  Run separately
from the acceptance test so that nothing here can contaminate a passing run.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from utils import paths  # noqa: E402

import style  # noqa: E402
import calib  # noqa: E402

TMP = os.path.join(paths.OUTPUT_DIR, "99_repro", "figures_selftest", "_negctl")
rows = []


def rec(key, ok, detail):
    rows.append((key, ok, detail))
    print("  [%s] %-52s %s" % ("PASS" if ok else "FAIL", key, detail))


def make_panel(name, w=83.0, h=60.0, overflow=False):
    style.apply_style(style.BASE_PT)
    f = style.fig(w, h)
    ax = f.add_axes([0.23, 0.23, 0.74, 0.69])
    rng = np.random.default_rng(3)
    ax.bar([0, 1], [1.0, 1.6], color=[style.GROUP_COLOR["NL"],
                                      style.GROUP_COLOR["DL"]])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["NL", "DL"])
    ax.set_ylabel("value")
    if overflow:
        # a ylabel so far out that it leaves the canvas: the exact-size promise
        # cannot be kept, so save() must fall back to the tight crop and say so
        ax.set_ylabel("a very long axis label that cannot possibly fit inside "
                      "the canvas", labelpad=64)
    style.save(f, TMP, name, dpi=300, exact=True, verbose=True)
    return os.path.join(TMP, name + ".pdf")


print("== negative controls ==")
os.makedirs(TMP, exist_ok=True)

# N1: overflow must be detected and must cost the exact width ---------------
pdf_ovf = make_panel("Neg_overflow", overflow=True)
w_ovf, _ = calib.measure_pdf(pdf_ovf)
rec("N1 overflowing panel is caught (width drifts)",
    abs(w_ovf - 83.0) > calib.TOL_MM,
    "%.3f mm vs canvas 83.0 (fallback to tight crop)" % w_ovf)

# ...and a clean panel must NOT be falsely flagged
pdf_ok = make_panel("Neg_clean")
w_ok, _ = calib.measure_pdf(pdf_ok)
rec("N1 clean panel keeps exact width (no false alarm)",
    abs(w_ok - 83.0) <= calib.TOL_MM, "%.3f mm" % w_ok)

# N2: a letter planted on top of a label must be reported ------------------
comp = style.composite_panels([[("A", "Neg_clean")], [("B", "Neg_clean")]],
                             TMP, "Neg_letter", letter=True, letter_pt=9.0,
                             dpi=150)
clean = calib.letter_collisions(comp, letter_pt=9.0, letters=["A", "B"])
rec("N2 control composite: no collision to begin with",
    all(not c["hits"] for c in clean),
    "%d letters, %d colliding" % (len(clean), sum(1 for c in clean if c["hits"])))

# now insert a letter straight on top of the "NL" tick label
import fitz
doc = fitz.open(comp)
page = doc[0]
lbl = None
for blk in page.get_text("dict")["blocks"]:
    for ln in blk.get("lines", []):
        for sp in ln["spans"]:
            if sp["text"].strip() == "NL":
                lbl = fitz.Rect(sp["bbox"])
                break
if lbl is None:
    raise SystemExit("could not locate an 'NL' label to collide with")
font = style.arial_bold_path()
if font:
    page.insert_font(fontname="arialbd", fontfile=font)
page.insert_text((lbl.x0, lbl.y1), "Z", fontsize=9.0,
                 fontname="arialbd" if font else "hebo", color=(0, 0, 0))
bad_pdf = os.path.join(TMP, "Neg_letter_collided.pdf")
doc.save(bad_pdf)
doc.close()
collided = calib.letter_collisions(bad_pdf, letter_pt=9.0, letters=["Z"])
rec("N2 a planted letter IS reported as colliding",
    bool(collided and collided[0]["hits"]),
    "hits=%s" % (collided[0]["hits"] if collided else None))

# N3: a raster pasted into a page must raise the bitmap count --------------
doc = fitz.open(bad_pdf)
page = doc[0]
pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 40, 40))
pix.set_rect(pix.irect, (255, 0, 0))
page.insert_image(fitz.Rect(60, 60, 90, 90), pixmap=pix)
raster_pdf = os.path.join(TMP, "Neg_raster.pdf")
doc.save(raster_pdf)
doc.close()
a_raster = calib.audit_pdf(raster_pdf)
rec("N3 an embedded bitmap IS counted", a_raster["n_images"] > 0,
    "n_images=%d, problems=%s" % (a_raster["n_images"],
                                  [p for p in a_raster["problems"]
                                   if "bitmap" in p]))

# N4: a DejaVu glyph must break the font rule ------------------------------
style.apply_style(style.BASE_PT)
import matplotlib.pyplot as plt
f = style.fig(50, 20)
ax = f.add_axes([0, 0, 1, 1])
ax.set_axis_off()
ax.text(0.02, 0.5, "DejaVu check", fontsize=7, family="DejaVu Sans")
dejavu_pdf = os.path.join(TMP, "Neg_dejavu.pdf")
f.savefig(dejavu_pdf, format="pdf")
plt.close(f)
a_dj = calib.audit_pdf(dejavu_pdf, expect_fonts=("Arial",))
rec("N4 a DejaVu glyph IS a font violation", not a_dj["ok"],
    "fonts=%s" % (a_dj["fonts"],))

# N5: a wrong asserted width must fail ------------------------------------
a_w = calib.audit_pdf(pdf_ok, expect_w_mm=170.0)
rec("N5 a wrong expected width IS reported",
    any("width" in p for p in a_w["problems"]),
    [p for p in a_w["problems"] if "width" in p])

# N6: PNG lying about dpi is caught by measuring pixels -------------------
from PIL import Image
liar = os.path.join(TMP, "Neg_liar.png")
im = Image.fromarray(np.full((100, 140, 3), 255, np.uint8))
im.save(liar, dpi=(600, 600))          # pHYs claims 600 dpi, pixels say otherwise
a_png = calib.audit_png(liar, page_mm=(83.0, 60.0), expected_dpi=300)
rec("N6 a PNG claiming 600 dpi in metadata IS caught",
    a_png["dpi_min"] < 300 and not a_png.get("dpi_ok", True),
    "metadata says 600 dpi, measured %.1f dpi" % a_png["dpi_min"])

# N7: row-width measurement must react to a mis-sized row -----------------
short = style.composite_panels([[("A", "Neg_clean")], [("B", "Neg_clean")]],
                               TMP, "Neg_short", letter=False, dpi=None)
widths = calib.row_widths_from_pdf(short)
rec("N7 short rows are measured short (not silently 170)",
    all(abs(w - 83.0) < calib.TOL_MM for w in widths),
    "rows measured %s for 83 mm panels" % (widths,))

n_fail = sum(1 for _, ok, _ in rows if not ok)
print("\n%d/%d negative controls behaved as required" % (len(rows) - n_fail, len(rows)))
if n_fail:
    print("MISSING DETECTIONS:", [k for k, ok, _ in rows if not ok])
raise SystemExit(0 if n_fail == 0 else 1)
