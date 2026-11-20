#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Audit every permutation-based FDR in this project for resolution adequacy.

The rule
--------
A permutation p-value is ``(exceed + 1) / (n_perm + 1)``, so it can never be
smaller than ``1/(n_perm+1)``.  BH needs the *smallest* p in a family of size
``m`` to satisfy ``p <= alpha/m`` for anything to be called significant.
Therefore a permutation-based FDR analysis is only *capable* of returning a
discovery if

    n_perm >= m / alpha .

If it does not, every "no significant feature" statement from that analysis is
vacuous: the analysis could not have said otherwise.  Worse, if several tests
tie at the floor, BH can still manufacture a q<0.05 from a pile of identical
p-values, which is a false positive produced by arithmetic rather than biology.

This is not a hypothetical.  The first version of the cross-layer scan in
``42_xlayer_scan.py`` used 1000 permutations against a 589-feature family; the
floor was 1/1001 while alpha/m was 8.5e-05, and the only "hits" it produced were
floor ties.  This script exists so that the same mistake cannot be shipped
silently anywhere else in the pipeline.

What is audited
---------------
Every TSV under ``outputs/`` that carries both a permutation-p column and a
q column.  For each (file, family) we recover the implied ``n_perm`` from the
floor (``n_perm = 1/min_p - 1`` when the minimum p sits exactly on a reciprocal
integer) and compare it with ``m/alpha``.  Families whose minimum p is *not* on
the floor only give a lower bound on n_perm, which is still enough to check the
rule (if the observed min p is already below alpha/m the run clearly had
resolution).

Verdicts
--------
``ok``        n_perm >= m/alpha
``VIOLATION`` n_perm < m/alpha -> cannot reach q<0.05 for this family; any
              discovery it reported is a floor-tie artefact
``n/a``       no permutation column, or a bootstrap-only table (bootstrap CIs do
              not need this rule because they are not multiplicity-adjusted)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve()
for _p in (_HERE.parents[1], _HERE.parents[1] / "01_phenotype"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from utils import paths, repro  # noqa: E402

ALPHA = 0.05

#: Column-name patterns.  The project uses several spellings; matching all of
#: them is the point of the audit, because a missed spelling is an unaudited
#: analysis.
P_COLS = ("p_perm", "p_permutation", "perm_p", "p_perm_adj", "p_perm_domain")
Q_COLS = ("q_perm", "q_perm_adj", "q_perm_domain", "q_value", "q",
          "q_bh_grid_3x3", "q_perm_scan_family_UA_x_pathways")
FAMILY_COLS = ("fdr_family", "family", "comparison", "contrast", "term",
               "clinical", "variable", "outcome")

#: Round-4 review (M4): several audit-relevant tables have no column matching
#: FAMILY_COLS, so they were audited as one "(whole table)" family even though
#: their BH correction was applied *within* a grouping column (e.g.
#: axis_partial_correlations groups by ``target``, composite tables by
#: ``exposure``).  Auditing the whole table as one family inflates m (1178
#: instead of 2×589) and mislabels in-budget families as over budget.  Map the
#: known exceptions explicitly (file basename -> grouping column); a file not
#: listed here and without a FAMILY_COLS match stays "(whole table)".
FILE_GROUPINGS = {
    "axis_partial_correlations.tsv": "target",
    "composite_axis_scan.tsv": "exposure",
    "composite_enrichment.tsv": "exposure",
}


def _find(cols, cands):
    for c in cands:
        if c in cols:
            return c
    return None


#: Permutation counts actually plausible in this pipeline.  We *identify* B by
#: asking which candidate makes every p in the family a near-integer multiple of
#: 1/(B+1); inferring B from the minimum p alone is wrong whenever the minimum
#: corresponds to k>1 (e.g. 42/501 = 0.0838 would look like B=22).
B_CANDIDATES = (99, 199, 200, 299, 499, 500, 999, 1000, 1999, 2000,
                4999, 5000, 9999, 10000, 19999, 20000, 40000)


def _decimals(series: pd.Series) -> int:
    """Printed precision of a p column, used to size the fit tolerance."""
    txt = series.astype(str)
    d = txt.str.split(".").str[-1].str.len()
    return int(d[d > 0].max()) if (d > 0).any() else 6


def _identify_n_perm(p: np.ndarray, decimals: int) -> tuple:
    """Find the B whose grid all p-values lie on.  Returns (B, ok).

    Round-4 review (M4): the tolerance must be *relative* to the grid, not the
    printed decimals of the p column.  A full-precision float64 print (19
    decimals) made ``tol = 0.6e-19`` and the float64 round-trip dust of
    ``p * (B+1)`` (~3.6e-12) exceeded it 3000x, so perfectly identifiable
    families were mislabelled "n/a (B not identifiable)".  Use
    ``1e-6 * (B+1)``: far above float64 dust, far below the 1/(B+1) spacing
    between adjacent candidate grids (any two plausible B values differ by far
    more than that in ``p*(B+1)`` space), and independent of print format.
    """
    matches = []
    for b in B_CANDIDATES:
        k = p * (b + 1.0)
        resid = np.abs(k - np.round(k))
        if resid.max() <= 1e-6 * (b + 1.0):
            matches.append(float(b))
    if not matches:
        return (np.nan, False)
    #: The canonical pipeline B is 20,000.  At six-decimal print precision
    #: B=19,999 and 20,000 are indistinguishable (e.g. 0.016699); prefer
    #: 20,000 so floor_p = 1/20,001 matches the actual scan, otherwise the
    #: two all-stratum floor-tied urate pathways look 2.5e-9 away from the
    #: inferred 1/20,000 floor and the tie check misses them (round-4 M4).
    return (20000.0, True) if 20000.0 in matches else (matches[0], True)


def audit_file(path: Path) -> list:
    try:
        d = pd.read_csv(path, sep="\t")
    except Exception:
        return []
    if d.empty:
        return []
    pcol = _find(d.columns, P_COLS)
    if pcol is None:
        return []
    qcol = _find(d.columns, Q_COLS)
    famcol = _find(d.columns, FAMILY_COLS)
    #: an explicit n_perm column is authoritative; inference is only a fallback
    npcol = _find(d.columns, ("n_perm", "nperm", "B", "n_permutation"))

    #: Round-4 review (M4): explicit per-file grouping override
    base = path.name
    if famcol is None and base in FILE_GROUPINGS:
        grp_col = FILE_GROUPINGS[base]
        if grp_col in d.columns:
            famcol = grp_col
    #: confirmed_arginine_urate_axis has three strata (all/female/male) that
    #: are three *separate* 3-pathway analyses, not one 9-test family (the
    #: stored q columns -- q_bh_grid_3x3, q_perm_scan_family_* -- are computed
    #: per stratum).  Audit per stratum so the floor-tie counts land on the
    #: right family (round-4 review, M4 3.4: the two all-stratum floor-tied
    #: pathways were invisible while the table was audited as one family whose
    #: q column did not match Q_COLS).
    if base == "confirmed_arginine_urate_axis.tsv" and "stratum" in d.columns:
        famcol = "stratum"

    groups = (d.groupby(famcol, observed=True) if famcol
              else [("(whole table)", d)])
    dec = _decimals(d[pcol])
    rows = []
    for fam, g in (groups if famcol else groups):
        praw = pd.to_numeric(g[pcol], errors="coerce")
        p = praw.dropna()
        if p.empty:
            continue
        m = len(p)
        pmin = float(p.min())
        if npcol is not None:
            declared = pd.to_numeric(g[npcol], errors="coerce").dropna()
            n_perm = float(declared.max()) if len(declared) else np.nan
            source, identified = "declared", True
        else:
            n_perm, identified = _identify_n_perm(p.to_numpy(float), dec)
            source = "identified" if identified else "unidentifiable"
        need = m / ALPHA
        n_q = (int((pd.to_numeric(g[qcol], errors="coerce") < ALPHA).sum())
               if qcol else 0)
        if not np.isfinite(n_perm):
            verdict = "n/a (B not identifiable from printed p)"
        elif n_perm >= need:
            verdict = "ok"
        else:
            verdict = "VIOLATION"
        floor_p = 1.0 / (n_perm + 1) if np.isfinite(n_perm) and n_perm > 0 else np.nan
        k_of_min = (pmin * (n_perm + 1)) if np.isfinite(floor_p) else np.nan
        floor_above_threshold = bool(np.isfinite(floor_p) and floor_p > ALPHA / m)

        #: Floor ties.  ``floor_above_bh_threshold`` asks a *different* question
        #: (is 1/B coarser than alpha/m, i.e. can the family reach significance
        #: at all) and is structurally almost always False at B=20,000.  It says
        #: nothing about whether individual tests sit exactly at 1/(B+1), where
        #: they are censored rather than estimated.  Audit that separately, both
        #: in the family and among the tests that were reported as discoveries.
        tol = 0.6 * 10.0 ** (-dec)
        if np.isfinite(floor_p) and floor_p > 0:
            tied = np.abs(p.to_numpy(float) - floor_p) <= tol
            n_tied = int(tied.sum())
        else:
            n_tied = 0
        if qcol and n_tied:
            qv = pd.to_numeric(g[qcol], errors="coerce")
            sig = (qv < ALPHA).to_numpy()
            pv = pd.to_numeric(praw, errors="coerce").to_numpy(float)
            with np.errstate(invalid="ignore"):
                both = sig & (np.abs(pv - floor_p) <= tol)
            n_tied_sig = int(np.nansum(both))
        else:
            n_tied_sig = 0

        rows.append(dict(
            file=paths.rel(path), family=str(fam) if famcol else "(whole table)",
            column_p=pcol, column_q=qcol, m_tests=m,
            min_p=pmin, min_p_multiple_of_floor=k_of_min,
            n_perm_used=n_perm, n_perm_source=source,
            permutation_floor_p=floor_p,
            bh_min_reachable_p=round(ALPHA / m, 8),
            floor_above_bh_threshold=floor_above_threshold,
            n_perm_required=round(need, 1),
            n_perm_shortfall=(round(need - n_perm, 1)
                              if np.isfinite(n_perm) else np.nan),
            n_q_below_05_reported=n_q,
            n_floor_tied_tests=n_tied,
            n_discoveries_floor_tied=n_tied_sig,
            verdict=verdict))
    return rows


def main() -> None:
    rec = repro.start_run(
        script="04_integration/46_permutation_audit.py",
        output_dir=paths.out(layer="integration", subdir="audit"),
        note=("audits every permutation-based FDR table for n_perm >= m/alpha; "
              "emits one row per (file, family)"))

    root = paths.out(layer="integration").parents[1]   # outputs/
    files = sorted(root.rglob("*.tsv"))
    print(f"[audit] scanning {len(files)} TSV files under {paths.rel(root)}")

    rows = []
    for f in files:
        rows.extend(audit_file(f))
    aud = pd.DataFrame(rows)

    if aud.empty:
        print("[audit] no permutation tables found")
        repro.finish_run(rec, status="ok")
        return

    # de-duplicate: many tables are re-emitted per run with identical content
    aud["_key"] = (aud["file"] + "|" + aud["family"] + "|"
                   + aud["m_tests"].astype(str) + "|"
                   + aud["min_p"].astype(str))
    aud = aud.drop_duplicates("_key").drop(columns="_key")

    # ---- drop derived "hits" copies -------------------------------------
    # Some pipeline stages emit a *filtered* copy of a table (only the rows
    # with q<0.05), e.g. scan/xlayer_pairs.tsv -> confirmed/confirmed_xlayer_
    # scan_hits.tsv.  Those copies describe the same tests as their parent and
    # therefore must not be summed into the audit totals, or every discovery is
    # counted twice and the second copy loses precision (a filtered table may
    # print only the truncated p, so B becomes unidentifiable and the row lands
    # in the "n/a" bucket).  Rule: drop a `confirmed_*` file when its family
    # labels are a subset of the families seen in a non-derived table, i.e. the
    # file carries no family the audit would otherwise miss.  A single
    # "(whole table)" analysis is never dropped by this rule -- it is its own
    # family, not a copy.
    aud["_base"] = aud["file"].str.split(r"[\\/]").str[-1]
    parent_fams = set()
    for f, grp in aud.groupby("_base", observed=True):
        if not f.startswith("confirmed_"):
            parent_fams |= set(grp["family"].astype(str))
    derived_files = []
    for f, grp in aud.groupby("_base", observed=True):
        fams = set(grp["family"].astype(str))
        if f.startswith("confirmed_") and fams <= parent_fams and fams != {"(whole table)"}:
            derived_files.append(f)
    if derived_files:
        n_before = len(aud)
        aud = aud[~aud["_base"].isin(derived_files)].copy()
        print(f"[audit] dropped {len(derived_files)} derived 'hits' copy/copies "
              f"({', '.join(sorted(derived_files))}): {n_before} -> {len(aud)} "
              "family entries (the same tests are audited once, in their parent "
              "table, where the permutation count is still recoverable)")
    aud = aud.drop(columns="_base")

    # ---- drop same-precision duplicate groups (round-4 review, M6) --------
    # composite_axis_scan's ln(HDL-C)/ln(TG)/non-HDL-C groups re-run the very
    # same 589 metab_POS tests as xlayer_pairs' HDLC/TG/nonHDLC families: the
    # feature names and r values are bit-identical (589/589).  The M2 dedup
    # only caught filtered copies; these are full-precision re-emissions under
    # different column labels.  Rule: drop ONLY those three composite groups,
    # and only after verifying the (feature, r) vectors really are identical
    # to the corresponding xlayer family -- the ln(TG/HDL-C) composite group
    # and axis_partial_correlations' partial correlations are distinct tests
    # and must stay.  A generic "same file => same signature" rule is wrong
    # here (first attempt dropped 216 legitimate xlayer families).
    dup_map = {
        ("composite_axis_scan.tsv", "ln(HDL-C)"): ("xlayer_pairs.tsv", "HDLC x metab_POS"),
        ("composite_axis_scan.tsv", "ln(TG)"): ("xlayer_pairs.tsv", "TG x metab_POS"),
        ("composite_axis_scan.tsv", "non-HDL-C"): ("xlayer_pairs.tsv", "nonHDLC x metab_POS"),
    }
    drop_idx = []
    for i, row in aud.iterrows():
        base = row["file"].split("\\")[-1].split("/")[-1]
        key = (base, row["family"])
        if key not in dup_map:
            continue
        try:
            c = pd.read_csv(paths.ROOT / row["file"], sep="\t")
            x = pd.read_csv(paths.ROOT / "outputs/04_integration/scan/xlayer_pairs.tsv", sep="\t")
        except Exception:
            continue
        cg = c[c["exposure"] == key[1]].sort_values("feature").reset_index(drop=True)
        xg = x[(x["layer"] == "metab_POS") & (x["clinical"] == dup_map[key][1].split(" x ")[0])].sort_values("feature").reset_index(drop=True)
        if len(cg) == len(xg) and (cg["feature"].astype(str).to_numpy() == xg["feature"].astype(str).to_numpy()).all() and np.array_equal(np.round(cg["r"].to_numpy(float), 12), np.round(xg["r"].to_numpy(float), 12)):
            drop_idx.append(i)
            print(f"[audit] dropping duplicate-test entry {row['file']} | {row['family']} "
                  f"(identical feature/r to xlayer_pairs | {dup_map[key][1]})")
    if drop_idx:
        n_before = len(aud)
        aud = aud.drop(index=drop_idx)
        print(f"[audit] dropped {len(drop_idx)} duplicate-test entries: "
              f"{n_before} -> {len(aud)} family entries")
    aud = aud.reset_index(drop=True)

    viol = aud[aud["verdict"] == "VIOLATION"]
    ok = aud[aud["verdict"] == "ok"]
    print(f"[audit] families audited: {len(aud)}  ok: {len(ok)}  "
          f"VIOLATION: {len(viol)}  n/a: {int((aud['verdict'] == 'n/a').sum())}")
    if not viol.empty:
        print("\n[audit] VIOLATIONS (analyses that could not return q<0.05):")
        print(viol.sort_values("n_perm_shortfall", ascending=False)[
            ["file", "family", "m_tests", "min_p", "n_perm_implied",
             "n_perm_required", "n_q_below_05_reported"]].to_string(index=False))
    floored = aud[aud["floor_above_bh_threshold"] & (aud["n_q_below_05_reported"] > 0)]
    if not floored.empty:
        print("\n[audit] the permutation floor is coarser than alpha/m AND a "
              "q<0.05 was reported for this family -- the discovery may rest on "
              "floor ties and must be re-run with larger B:")
        print(floored[["file", "family", "m_tests", "min_p", "n_perm_used",
                       "permutation_floor_p", "bh_min_reachable_p",
                       "n_q_below_05_reported"]].to_string(index=False))
    else:
        print("\n[audit] no reported discovery rests on a coarse permutation floor")

    # the honest global statement: how many families have a floor that is
    # coarser than the BH threshold, regardless of whether they reported a hit
    coarse = aud[aud["floor_above_bh_threshold"]]
    if not coarse.empty:
        print(f"\n[audit] families whose permutation floor exceeds alpha/m: "
              f"{len(coarse)} (these cannot return q<0.05 at all; any q<0.05 "
              f"they report is arithmetic, not evidence)")

    # floor ties: tests censored at 1/(B+1) rather than estimated, which the
    # floor_above_bh_threshold column cannot see.  Report the count, the share
    # of reported discoveries, and how many families are affected.
    tied_tests = int(aud["n_floor_tied_tests"].sum())
    tied_disc = int(aud["n_discoveries_floor_tied"].sum())
    n_disc = int(aud["n_q_below_05_reported"].sum())
    fam_tied = aud[aud["n_floor_tied_tests"] > 0]
    fam_all_tied = aud[(aud["n_discoveries_floor_tied"] > 0)
                       & (aud["n_discoveries_floor_tied"]
                          == aud["n_q_below_05_reported"])]
    if tied_tests:
        print(f"\n[audit] floor ties: {tied_tests} tests sit exactly at the "
              f"1/(B+1) floor, spanning {len(fam_tied)} families; "
              f"{tied_disc} of {n_disc} reported q<0.05 discoveries "
              f"({100.0 * tied_disc / max(n_disc, 1):.1f}%) are floor-tied; "
              f"{len(fam_all_tied)} families have every discovery floor-tied")
        if not fam_tied.empty:
            print(fam_tied.sort_values("n_discoveries_floor_tied", ascending=False)[
                ["file", "family", "m_tests", "n_floor_tied_tests",
                 "n_discoveries_floor_tied", "n_q_below_05_reported"]
            ].head(15).to_string(index=False))

    summary = pd.DataFrame([dict(
        n_files_scanned=len(files), n_families_audited=len(aud),
        n_ok=len(ok), n_violations=len(viol),
        n_floor_tie_discoveries=len(floored),
        n_floor_tied_tests=tied_tests,
        n_families_with_floor_ties=len(fam_tied),
        n_discoveries_floor_tied=tied_disc,
        n_discoveries_total=n_disc,
        n_families_all_discoveries_floor_tied=len(fam_all_tied),
        worst_shortfall=(float(viol["n_perm_shortfall"].max())
                         if not viol.empty else 0.0),
        rule="n_perm >= m/alpha",
        note=("a VIOLATION means the analysis could not have called q<0.05 for "
              "any test in that family; its negative result is vacuous and any "
              "positive result is a floor-tie artefact; n_discoveries_floor_tied "
              "counts reported q<0.05 tests whose p sits exactly at 1/(B+1), i.e. "
              "censored rather than estimated"))])

    repro.save_table(aud, "permutation_resolution_audit.tsv",
                     layer="integration", subdir="audit", rec=rec,
                     note="one row per (file, family); rule n_perm >= m/alpha")
    repro.save_table(summary, "permutation_resolution_summary.tsv",
                     layer="integration", subdir="audit", rec=rec,
                     note="counts of ok / VIOLATION / floor-tie discoveries")
    repro.finish_run(rec, status="ok")


if __name__ == "__main__":
    main()
