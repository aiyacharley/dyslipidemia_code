# -*- coding: utf-8 -*-
"""Physical-size calibration and PDF audit for the figures.

Why this module exists
----------------------
``savefig(bbox_inches="tight")`` crops a panel to its *content* and then adds a
fixed ``savefig.pad_inches`` margin for the outward-facing labels, so the printed
width is NOT the canvas width.  It is affine in the canvas::

    out_mm = a * canvas_mm + b

with ``a < 1`` (the crop eats part of the canvas) and ``b`` roughly constant
(font sizes are absolute, so the label margin does not scale with the canvas).
The reference project measured coefficients of exactly this shape, e.g.
``A: out = 0.6550*canvas + 18.869`` and ``B: 0.8505*canvas + 6.981``
(``fig2_both_cases.py`` lines 155-157), and fitted them by rendering each panel
at two canvas widths (``tmp_scripts/calib_s1.py``).  This module is that
procedure, generalised:

    * :func:`calibrate` -- two-point fit + one Gauss-Seidel refinement, returns
      the canvas that makes a panel print at a target width, and caches it;
    * :func:`audit_pdf` -- page size in mm, embedded bitmap count, font list,
      whether the text is still real text, per-panel letter presence;
    * :func:`audit_png` -- EFFECTIVE dpi measured from pixel dimensions against
      the page size (not read from the PNG metadata, which can lie).

Two ways to hit a target width
------------------------------
1. ``style.fig(w, h)`` with ``style.save(..., exact=True)`` (the default) --
   the page box is pinned to the canvas, so ``a = 1.000`` and ``b = 0`` and the
   printed width IS the requested width.  No calibration is needed;
   :func:`verify_exact` just confirms it.  Use this for anything that must be
   exactly 85.0 or 170.0 mm.
2. :func:`calibrate` -- for a panel whose drawing routine only takes a canvas and
   whose content extent is what it is (the reference project's situation: it
   measured ``A: out = 0.6550*canvas + 18.869``).  Slower to reason about, but
   it needs no bbox pin and it reproduces the reference layout exactly.

Re-calibrate (or re-check ``verify_exact``) whenever a font size, a label string,
or the axes rectangle changes: all three move the content extent, hence ``b``,
hence the printed size.
"""
from __future__ import annotations

import json
import os
import struct

SINGLE_MM = 85.0
DOUBLE_MM = 170.0
PT_PER_MM = 72.0 / 25.4
TOL_MM = 0.15          # acceptance band for a calibrated width


# --------------------------------------------------------------------------- #
# measuring
# --------------------------------------------------------------------------- #
def measure_pdf(path):
    """(width_mm, height_mm) of page 1, read from the page box."""
    import fitz
    doc = fitz.open(path)
    r = doc[0].rect
    size = (r.width / PT_PER_MM, r.height / PT_PER_MM)
    doc.close()
    return size


def png_size(path):
    """(w_px, h_px) parsed straight out of the PNG IHDR chunk."""
    with open(path, "rb") as fh:
        head = fh.read(26)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("%s is not a PNG" % path)
    return struct.unpack(">II", head[16:24])


def audit_png(path, page_mm=None, expected_dpi=None, tol=1.0):
    """Effective dpi of a PNG, optionally against the page size it depicts.

    The pixel count is the only trustworthy statement about resolution: a PNG
    can carry a pHYs chunk claiming 600 dpi while holding 800x600 pixels.
    """
    w_px, h_px = png_size(path)
    out = {"path": os.path.abspath(path), "px": [w_px, h_px]}
    if page_mm is not None:
        w_mm, h_mm = page_mm
        dpi_x = w_px / (w_mm / 25.4)
        dpi_y = h_px / (h_mm / 25.4)
        out["page_mm"] = [round(w_mm, 4), round(h_mm, 4)]
        out["dpi"] = [round(dpi_x, 2), round(dpi_y, 2)]
        out["dpi_min"] = round(min(dpi_x, dpi_y), 2)
        if expected_dpi is not None:
            out["expected_dpi"] = expected_dpi
            out["dpi_ok"] = bool(min(dpi_x, dpi_y) >= expected_dpi - tol)
    return out


# --------------------------------------------------------------------------- #
# PDF audit
# --------------------------------------------------------------------------- #
def audit_pdf(path, expect_fonts=("Arial",), expect_text=True,
              expect_w_mm=None, expect_h_mm=None, tol=TOL_MM,
              expect_letters=None):
    """Everything the figure spec promises about a delivered PDF.

    expect_fonts   : every embedded BaseFont must contain one of these strings.
                     DejaVu anywhere means a glyph fell back and the typography
                     no longer matches the rest of the manuscript.
    expect_text    : text must still be extractable (not outlined, not rasterised)
    expect_w_mm    : page width / height to assert
    expect_letters : e.g. ["A", "B", "C"] -- each must appear in the extracted
                     text, proving the panel letters are real glyphs
    """
    import fitz
    doc = fitz.open(path)
    page = doc[0]
    w_mm, h_mm = page.rect.width / PT_PER_MM, page.rect.height / PT_PER_MM
    raw = open(path, "rb").read()

    fonts = sorted({f[3] for f in page.get_fonts(full=True)})
    # count every /Subtype /Image anywhere in the file, including images that
    # would travel inside a nested Form XObject
    imgs = page.get_images(full=True)
    imgs_deep = len(imgs) + len(__import__("re").findall(rb"/Subtype\s*/Image", raw))
    text = page.get_text("text")
    chars = len(text.strip())

    problems = []
    if imgs:
        problems.append("%d embedded bitmap(s) on page 1" % len(imgs))
    for f in fonts:
        if not any(k in f for k in expect_fonts):
            problems.append("non-expected font %r" % f)
    if expect_text and chars == 0:
        problems.append("no extractable text (outlined or rasterised)")
    if expect_w_mm is not None and abs(w_mm - expect_w_mm) > tol:
        problems.append("width %.3f mm != %.3f mm (tol %.2f)"
                        % (w_mm, expect_w_mm, tol))
    if expect_h_mm is not None and abs(h_mm - expect_h_mm) > tol:
        problems.append("height %.3f mm != %.3f mm (tol %.2f)"
                        % (h_mm, expect_h_mm, tol))
    missing = []
    if expect_letters:
        for lab in expect_letters:
            if lab not in text:
                missing.append(lab)
        if missing:
            problems.append("panel letter(s) not found in text layer: %s" % missing)

    out = {
        "path": os.path.abspath(path),
        "page_mm": [round(w_mm, 4), round(h_mm, 4)],
        "pages": doc.page_count,
        "fonts": fonts,
        "n_images": len(imgs),
        "n_subtype_image_markers": imgs_deep,
        "text_chars": chars,
        "text_head": text.strip().replace("\n", " | ")[:160],
        "letters_found": ([lab for lab in (expect_letters or []) if lab in text]
                          if expect_letters else None),
        "problems": problems,
        "ok": not problems,
    }
    doc.close()
    return out


def placed_panels(path):
    """Bounding boxes (mm) of the panel pages placed inside a composite PDF.

    ``show_pdf_page`` paints each panel with a page-level ``/Name Do`` operator
    and records the destination rectangle in the XObject entry, which
    ``page.get_xobjects()`` hands back::

        (23, 'fzFrm0', 0, (0.0, 0.0, 116.26582336425781, 87.91937255859375))
        #  xref  name    bidiag  rect (points, top-left origin)

    BUT ``get_xobjects()`` also lists the *nested* resources of those XObjects
    (each embedded page has its own ``'fullpage'`` and marker objects, with their
    rects in the child's coordinate system).  Counting those as panels inflates
    the panel count and invents rows at fake y positions, so the page's own
    content stream -- ``page.read_contents()``, which holds only page-level
    operators -- is parsed for ``Do`` and used as the allow-list.  Neither
    ``get_bboxlog()`` (it merges a panel's interior into anonymous path groups)
    nor ``get_drawings()`` (it returns the panel's artwork) can tell panels apart;
    the letters are inserted as text and so are absent by construction, which is
    why their collision check has to happen in ``style`` before the PDF exists.

    Returns a list of ``{name, x_mm, y_mm, w_mm, h_mm}`` sorted top-left first.
    """
    import fitz
    import re
    doc = fitz.open(path)
    page = doc[0]
    raw = page.read_contents() or b""
    order, seen = [], set()
    for m in re.finditer(rb"/([A-Za-z0-9_.\-]+)\s+Do\b", raw):
        name = m.group(1).decode("ascii", "replace")
        if name not in seen:
            seen.add(name)
            order.append(name)
    by_name = {}
    for item in page.get_xobjects():
        by_name.setdefault(item[1], item)

    out = []
    for name in order:
        item = by_name.get(name)
        if item is None:
            continue
        r = fitz.Rect(item[3])
        if r.is_empty:
            continue
        out.append({
            "name": name,
            "x_mm": round(r.x0 / PT_PER_MM, 4), "y_mm": round(r.y0 / PT_PER_MM, 4),
            "w_mm": round(r.width / PT_PER_MM, 4),
            "h_mm": round(r.height / PT_PER_MM, 4),
        })
    out.sort(key=lambda d: (round(d["y_mm"], 1), d["x_mm"]))
    doc.close()
    return out


def letter_collisions(path, letter_pt=None, letters=None, pad_pt=0.4):
    """Panel letters that overlap real text in the delivered composite.

    ``style`` already avoids artwork by measuring the panel PNG *before*
    assembly, but that check cannot see a panel's text through the placement, and
    it cannot see the letter either.  This one reads the finished page: a panel
    letter is a span whose whole text is one of ``letters`` and whose size is
    ``letter_pt``; every such span is compared against every other span's bbox.
    Overlap here means the letter sits on top of a tick label or an axis title --
    a defect no screenshot comparison would report reliably.

    Returns a list of ``{letter, x_mm, y_mm, hits: [{text, overlap_mm2}]}``.
    """
    import fitz
    doc = fitz.open(path)
    page = doc[0]
    spans = []
    for blk in page.get_text("dict")["blocks"]:
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                if not sp["text"].strip():
                    continue
                spans.append({"text": sp["text"], "size": sp["size"],
                              "bbox": fitz.Rect(sp["bbox"]),
                              "font": sp["font"]})
    letters = set(letters or [chr(c) for c in range(ord("A"), ord("Z") + 1)])
    out = []
    for i, sp in enumerate(spans):
        core = sp["text"].strip()
        if core not in letters or len(core) != 1:
            continue
        if letter_pt is not None and abs(sp["size"] - letter_pt) > 0.6:
            continue
        hits = []
        for j, other in enumerate(spans):
            if i == j:
                continue
            inter = sp["bbox"] & other["bbox"]
            if inter.is_empty:
                continue
            grown = fitz.Rect(sp["bbox"]) + (-pad_pt, -pad_pt, pad_pt, pad_pt)
            inter_pad = grown & other["bbox"]
            if inter_pad.is_empty:
                continue
            area = (inter_pad.width * inter_pad.height) / (PT_PER_MM ** 2)
            hits.append({"text": other["text"][:24],
                         "font": other["font"],
                         "overlap_mm2": round(area, 4)})
        out.append({
            "letter": core,
            "x_mm": round(sp["bbox"].x0 / PT_PER_MM, 2),
            "y_mm": round(sp["bbox"].y0 / PT_PER_MM, 2),
            "size_pt": round(sp["size"], 2),
            "hits": hits,
        })
    doc.close()
    return out


def row_widths_from_pdf(path, tol_mm=1.0):
    """Row totals re-measured from the placements inside the PDF.

    Panels on the same row share a ``y_mm`` (to within ``tol_mm``, since a row is
    aligned on its top edge and its heights may differ); a row's width is the
    distance from its leftmost panel's left edge to its rightmost panel's right
    edge.  This is the number the acceptance test asserts, and it is measured
    from the printed file rather than from the builder's own bookkeeping.
    """
    placements = placed_panels(path)
    rows = []
    for p in placements:
        for row in rows:
            if abs(row[0]["y_mm"] - p["y_mm"]) <= tol_mm:
                row.append(p)
                break
        else:
            rows.append([p])
    rows.sort(key=lambda row: row[0]["y_mm"])
    return [round(max(p["x_mm"] + p["w_mm"] for p in row)
                  - min(p["x_mm"] for p in row), 4)
            for row in rows]


def extract_layout(path):
    """Geometry of a composite PDF: page, rows, panel placements.

    Everything is measured back out of the delivered file, so an audit never
    depends on what the builder wrote into its JSON sidecar.
    """
    import fitz
    doc = fitz.open(path)
    page = doc[0]
    page_mm = [round(page.rect.width / PT_PER_MM, 4),
               round(page.rect.height / PT_PER_MM, 4)]
    text = page.get_text("text")
    doc.close()
    placements = placed_panels(path)
    return {
        "path": os.path.abspath(path),
        "page_mm": page_mm,
        "placements": placements,
        "row_widths_mm": row_widths_from_pdf(path),
        "text": text,
    }


# --------------------------------------------------------------------------- #
# calibration
# --------------------------------------------------------------------------- #
def fit_line(points):
    """Least-squares {canvas -> out} line through >=2 (canvas, out) pairs."""
    if len(points) < 2:
        raise ValueError("need at least two (canvas, out) points")
    n = len(points)
    sx = sum(p[0] for p in points)
    sy = sum(p[1] for p in points)
    sxx = sum(p[0] * p[0] for p in points)
    sxy = sum(p[0] * p[1] for p in points)
    den = n * sxx - sx * sx
    if abs(den) < 1e-12:
        raise ValueError("degenerate calibration points (same canvas twice)")
    a = (n * sxy - sx * sy) / den
    b = (sy - a * sx) / n
    return a, b


def invert_width(a, b, target_mm):
    """Canvas width that prints at target_mm under out = a*canvas + b."""
    if abs(a) < 1e-9:
        raise ValueError("slope ~0; cannot invert")
    return (target_mm - b) / a


def _draw(panel_fn, canvas_w, canvas_h, outdir, name, **kw):
    """Call a panel routine written in the reference project's convention.

    ``panel_fn(canvas_w=None, canvas_h=None, outdir=None, name=None, **kw)``
    draws the panel and returns its PDF path (or None, in which case the
    conventional ``<outdir>/<name>.pdf`` is assumed).
    """
    before = os.path.join(outdir, name + ".pdf")
    if os.path.exists(before):
        os.remove(before)
    ret = panel_fn(canvas_w=canvas_w, canvas_h=canvas_h, outdir=outdir,
                   name=name, **kw)
    path = ret if isinstance(ret, str) else before
    if not os.path.exists(path):
        raise FileNotFoundError("panel routine produced no PDF at %s" % path)
    return path


def calibrate(panel_fn, target_w_mm, ref_mm, name, outdir,
              scale_points=(1.0, 0.78), refine=1, cache=None, quiet=False,
              **panel_kw):
    """Canvas size that makes ``panel_fn`` print exactly ``target_w_mm`` wide.

    ref_mm       : (w, h) of the millimetre layout the panel is drawn on; the
                   aspect ratio is preserved, i.e. height follows the width
    scale_points : two canvas scales for the initial line fit
    refine       : extra measure-and-correct passes (each one is a full render,
                   so 1 is usually enough; the residual is < 0.05 mm)
    cache        : JSON file; when it already holds ``name`` and the recorded
                   target matches, nothing is rendered at all

    Returns dict(w, h, a, b, out_w, out_h, target_w, err_mm, ok, cache_hit).
    """
    if cache and os.path.exists(cache):
        with open(cache, encoding="utf-8") as fh:
            db = json.load(fh)
        rec = db.get(name)
        if rec and abs(rec.get("target_w_mm", -1) - target_w_mm) < 1e-6 \
                and abs(rec.get("ref_w_mm", -1) - ref_mm[0]) < 1e-6:
            rec = dict(rec, cache_hit=True)
            if not quiet:
                print("[calib] %-28s cached  canvas %.2f x %.2f -> %.2f mm"
                      % (name, rec["w"], rec["h"], rec["out_w"]))
            return rec

    rw, rh = ref_mm
    tmp = name + "_calib"
    pts = []
    for f in scale_points:
        w, h = rw * f, rh * f
        path = _draw(panel_fn, w, h, outdir, tmp, **panel_kw)
        ow, oh = measure_pdf(path)
        pts.append((w, ow, oh))
        _cleanup(outdir, tmp)

    a, b = fit_line([(p[0], p[1]) for p in pts])
    canvas_w = invert_width(a, b, target_w_mm)

    for _ in range(refine):
        canvas_h = rh * canvas_w / rw
        path = _draw(panel_fn, canvas_w, canvas_h, outdir, tmp, **panel_kw)
        ow, oh = measure_pdf(path)
        _cleanup(outdir, tmp)
        err = target_w_mm - ow
        if abs(err) <= 0.02:
            break
        # the slope is the local d(out)/d(canvas); no re-fit needed because the
        # relation is affine over this (small) excursion
        canvas_w += err / (a if abs(a) > 1e-6 else 1.0)

    canvas_h = rh * canvas_w / rw
    path = _draw(panel_fn, canvas_w, canvas_h, outdir, tmp, **panel_kw)
    out_w, out_h = measure_pdf(path)
    _cleanup(outdir, tmp)

    rec = {"name": name, "w": round(canvas_w, 3), "h": round(canvas_h, 3),
           "ref_w_mm": rw, "ref_h_mm": rh,
           "a": round(a, 6), "b": round(b, 4),
           "target_w_mm": target_w_mm,
           "out_w": round(out_w, 4), "out_h": round(out_h, 4),
           "err_mm": round(out_w - target_w_mm, 4),
           "ok": bool(abs(out_w - target_w_mm) <= TOL_MM),
           "cache_hit": False}
    if not quiet:
        print("[calib] %-28s canvas %.2f x %.2f mm -> %.2f x %.2f mm "
              "(target %.1f, err %+.3f)  fit a=%.4f b=%.3f"
              % (name, canvas_w, canvas_h, out_w, out_h, target_w_mm,
                 out_w - target_w_mm, a, b))
    if cache:
        db = {}
        if os.path.exists(cache):
            with open(cache, encoding="utf-8") as fh:
                db = json.load(fh)
        db[name] = rec
        os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
        with open(cache, "w", encoding="utf-8") as fh:
            json.dump(db, fh, indent=2, ensure_ascii=False, sort_keys=True)
    return rec


def verify_exact(panel_fn, expect_w_mm, expect_h_mm, name, outdir, **panel_kw):
    """Check a ``style.save(..., exact=True)`` panel really is its canvas size."""
    path = _draw(panel_fn, expect_w_mm, expect_h_mm, outdir, name, **panel_kw)
    out_w, out_h = measure_pdf(path)
    rec = {"name": name, "expect_w_mm": expect_w_mm, "expect_h_mm": expect_h_mm,
           "out_w": round(out_w, 4), "out_h": round(out_h, 4),
           "err_w_mm": round(out_w - expect_w_mm, 4),
           "err_h_mm": round(out_h - expect_h_mm, 4),
           "ok": bool(abs(out_w - expect_w_mm) <= TOL_MM
                      and abs(out_h - expect_h_mm) <= TOL_MM),
           "path": os.path.abspath(path)}
    print("[exact] %-28s %.2f x %.2f mm (expected %.1f x %.1f, err %+.3f / %+.3f)"
          % (name, out_w, out_h, expect_w_mm, expect_h_mm,
             out_w - expect_w_mm, out_h - expect_h_mm))
    return rec


def _cleanup(outdir, stem):
    for junk in (".pdf", ".png"):
        p = os.path.join(outdir, stem + junk)
        if os.path.exists(p):
            os.remove(p)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        print("usage:  python calib.py audit <pdf> [<pdf> ...]")
        print("        python calib.py audit --dir <dir> [--glob 'Fig*.pdf']")
        return 0
    if argv[0] != "audit":
        print("unknown command %r" % argv[0])
        return 2
    import glob
    paths = []
    rest = argv[1:]
    if rest and rest[0] == "--dir":
        d = rest[1]
        pat = rest[3] if len(rest) > 2 and rest[2] == "--glob" else "*.pdf"
        paths = sorted(glob.glob(os.path.join(d, pat)))
    else:
        paths = rest
    bad = 0
    for p in paths:
        r = audit_pdf(p)
        print("%-46s %7.2f x %6.2f mm  imgs=%d  text=%d  fonts=%s"
              % (os.path.basename(p), r["page_mm"][0], r["page_mm"][1],
                 r["n_images"], r["text_chars"], ",".join(r["fonts"])))
        if r["problems"]:
            bad += 1
            for prob in r["problems"]:
                print("    PROBLEM:", prob)
    print("\n%d/%d clean" % (len(paths) - bad, len(paths)))
    return 0 if bad == 0 else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
