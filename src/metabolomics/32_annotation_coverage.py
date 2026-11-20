# -*- coding: utf-8 -*-
"""t17 step 2 -- what the annotation actually is, and what it covers.

Two deliverables that the revision must be able to defend line by line:

**Annotation confidence.**  ``level`` is not an independent quality grade: it
is a hard threshold on ``MS2.score``.  The script proves that (cross-tab), then
reports the level composition, the duplicate-compound structure across ion
modes validated against the [M+H]+ / [M-H]- mass relation, and the fact that
the ``MS1.name``/``MS1.ppm`` columns are empty -- i.e. there is no MS1-level
fallback identity anywhere in the delivered data.  A reviewer who suspects
"the annotations are just exact-mass guesses" is answered with the MS2 score
distribution and the mass-consistency check, not with adjectives.

**Coverage.**  "The metabolome does not cover lipids" is a claim that has to be
quantified.  Every feature is assigned a chemical class from its ``MS2.name``
by the explicit rule table in :mod:`meta_common`, and the counts are reported
per class, per ion mode and per confidence level.  Special attention goes to
the classes that could carry a hepatic / bile-acid / amino-acid story, because
the only clinical signal that survived covariate adjustment in this cohort is
the liver-enzyme axis, and to the classes that define dyslipidaemia
quantitatively (TG, cholesteryl esters, free cholesterol).

Outputs (``outputs/03_metabolomics/eda/annotation/``)
--------------------------------------------------------
annotation_level_summary.tsv   level x mode counts, score ranges
level_score_crosstab.tsv       the proof that level == threshold(score)
score_distribution.tsv         quantile summary of MS2.score per level
annotation_column_completeness.tsv  every annotation column: non-empty count
cross_mode_duplicates.tsv      names in both modes + ppm consistency
mass_consistency_tests.tsv     the pass/fail table behind the 24/33 figure
coverage_by_class.tsv          the coverage table (per class, per mode, per level)
coverage_headline.json         the numbers quoted in the memo
hepatic_axis_coverage.tsv      named hepatic/bile-acid/AA metabolites present
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

from utils import io, paths, repro                    # noqa: E402
import meta_common as M                               # noqa: E402

PROTON = 1.007276466          # proton mass, Da
DELTA_MZ = 2 * PROTON                     # [M+H]+ vs [M-H]- = 2 H
#: Per-ion mass accuracy allowed when deciding whether two ions are the same
#: compound.  10 ppm per ion is the usual HRMS booking; it maps to an absolute
#: tolerance on the *neutral* mass, not on the 2.01 Da adduct gap (which is
#: itself only ~2 Da, so a 10-ppm band on it would be 0.00002 Da -- far tighter
#: than the instrument).  Getting this wrong was the first bug found here: it
#: reported 0/30 consistent, which the per-ion ppm below shows to be false.
PPM_TOL_PER_ION = 10.0

#: Classes that would let us speak to hepatic / bile-acid / amino-acid biology.
HEPATIC_CLASSES = ["Bile acid", "Amino acid", "Acylcarnitine",
                   "Sulfate conjugate", "Indole", "Glucuronide conjugate"]


def score_quantiles(ann: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (mode, level), g in ann.dropna(subset=["ms2_score"]).groupby(
            ["mode", "level"], observed=True):
        s = g["ms2_score"].astype(float)
        rows.append({
            "mode": mode, "level": str(level), "n": len(s),
            "min": s.min(), "q05": s.quantile(0.05), "median": s.median(),
            "q95": s.quantile(0.95), "max": s.max(),
        })
    return pd.DataFrame(rows)


def level_threshold_table(ann: pd.DataFrame) -> pd.DataFrame:
    """Per level: the score range, to show the levels *are* score bands."""
    rows = []
    for (mode, level), g in ann.dropna(subset=["level"]).groupby(
            ["mode", "level"], observed=True):
        s = g["ms2_score"].astype(float)
        rows.append({"mode": mode, "level": str(level), "n_features": len(g),
                     "score_min": s.min(), "score_max": s.max(),
                     "n_score_below_060": int((s < 0.60).sum()),
                     "n_score_missing": int(g["ms2_score"].isna().sum())})
    return pd.DataFrame(rows)


def column_completeness(ann: pd.DataFrame) -> pd.DataFrame:
    """How much each annotation column actually carries, per mode."""
    rows = []
    for mode, g in ann.groupby("mode"):
        n = len(g)
        for col in ["ms2_name", "ms2_score", "level", "ms1_name", "ms1_ppm",
                    "rtmed", "mzmed", "type"]:
            s = g[col]
            nonnull = s.notna().sum()
            nonempty = int(sum(1 for v in s if isinstance(v, str) and v.strip()))
            numeric = pd.to_numeric(s, errors="coerce")
            rows.append({
                "mode": mode, "column": col, "n_rows": n,
                "n_non_null": int(nonnull),
                "n_non_empty_string": nonempty,
                "n_numeric_parseable": int(numeric.notna().sum()),
                "frac_usable": float(max(nonnull, nonempty) / n),
                "distinct_values": int(s.astype(str).nunique()),
            })
    return pd.DataFrame(rows)


def cross_mode_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Names measured in both modes, tested against the adduct mass relation.

    A compound seen as ``[M+H]+`` in POS and ``[M-H]-`` in NEG must satisfy
    ``mz(POS) - mz(NEG) = 2 * m(H) = 2.014 553 Da``.  The residual is expressed
    in ppm **of the neutral mass** (``mz(NEG) + m(H)``), which is the scale the
    instrument specification is written on; expressing it in ppm of the 2 Da
    gap instead would divide by a number 100x too small and reject every pair.
    Features that share a name but violate the relation are *not* the same
    compound, and the table says so rather than silently merging or duplicating.
    """
    pos = M.feature_table("POS")
    neg = M.feature_table("NEG")
    pos_bio = pos[~pos["is_is"]].set_index("name")
    neg_bio = neg[~neg["is_is"]].set_index("name")
    shared = sorted(set(pos_bio.index) & set(neg_bio.index))
    rows = []
    for name in shared:
        p = pos_bio.loc[[name]].iloc[0]
        n = neg_bio.loc[[name]].iloc[0]
        obs = float(p["mzmed"]) - float(n["mzmed"])
        neutral = float(n["mzmed"]) + PROTON
        ppm = (obs - DELTA_MZ) / neutral * 1e6
        rows.append({
            "name": name,
            "mz_POS": float(p["mzmed"]), "mz_NEG": float(n["mzmed"]),
            "delta_mz_observed": obs,
            "delta_mz_expected": DELTA_MZ,
            "neutral_mass_est": neutral,
            "ppm_error_neutral": ppm,
            "mass_consistent": bool(abs(ppm) <= PPM_TOL_PER_ION),
            "level_POS": str(p["level"]), "level_NEG": str(n["level"]),
            "score_POS": float(p["ms2_score"]), "score_NEG": float(n["ms2_score"]),
            "rt_POS": float(p["rtmed"]), "rt_NEG": float(n["rtmed"]),
            "rt_diff_min": float(p["rtmed"]) - float(n["rtmed"]),
        })
    t = pd.DataFrame(rows).sort_values("ppm_error_neutral", key=np.abs)
    return t, pos


def main() -> int:
    outdir = paths.out("03_metabolomics", "eda", "annotation")
    rec = repro.start_run(__file__, output_dir=outdir,
                          seeds={"base": repro.BASE_SEED},
                          note="t17 annotation confidence and chemical-class coverage")
    try:
        io.verify_raw_inputs()
        ann = io.metabolite_annotation("both")
        ann["name"] = [M.fix_name(n) for n in ann["ms2_name"]]
        ann["is_is"] = [bool(M.IS_RE.match(i)) for i in ann.index]

        # ------------------------------------------------ level structure
        lev = (ann.assign(level=ann["level"].astype(str))
                  .groupby(["mode", "level"], dropna=False)
                  .size().rename("n_features").reset_index())
        lev["frac_of_mode"] = lev["n_features"] / lev.groupby("mode")[
            "n_features"].transform("sum")
        repro.save_table(lev, "annotation_level_summary.tsv", layer="metabolomics",
                         subdir="eda/annotation", rec=rec,
                         note="level x mode counts")

        # the crosstab that proves level is a score threshold
        ct_rows = []
        for mode in M.MODES:
            sub = ann[(ann["mode"] == mode) & ann["ms2_score"].notna()]
            band = pd.cut(sub["ms2_score"], bins=[0, .30, .60, .80, 1.01],
                          labels=["<0.30", "0.30-0.60", "0.60-0.80", ">=0.80"],
                          right=False)
            ct = pd.crosstab(sub["level"].astype(str), band)
            for lvl, row in ct.iterrows():
                for b, v in row.items():
                    ct_rows.append({"mode": mode, "level": lvl, "score_band": str(b),
                                    "n": int(v)})
        repro.save_table(pd.DataFrame(ct_rows), "level_score_crosstab.tsv",
                         layer="metabolomics", subdir="eda/annotation", rec=rec,
                         note="level vs MS2.score band: the two are the same axis")

        th = level_threshold_table(ann)
        qs = score_quantiles(ann)
        repro.save_table(th, "level_thresholds.tsv", layer="metabolomics",
                         subdir="eda/annotation", rec=rec)
        repro.save_table(qs, "score_distribution.tsv", layer="metabolomics",
                         subdir="eda/annotation", rec=rec)

        cc = column_completeness(ann)
        repro.save_table(cc, "annotation_column_completeness.tsv",
                         layer="metabolomics", subdir="eda/annotation", rec=rec,
                         note="MS1 columns are empty -> no MS1-level fallback identity")

        # ------------------------------------------------ cross-mode identity
        cm, pos = cross_mode_table()
        repro.save_table(cm, "cross_mode_duplicates.tsv", layer="metabolomics",
                         subdir="eda/annotation", rec=rec,
                         note="names present in both modes, mass-consistency tested")
        n_shared = len(cm)
        n_ok = int(cm["mass_consistent"].sum())
        mass_tests = pd.DataFrame([
            {"test": "n_names_in_both_modes", "value": n_shared, "unit": "features"},
            {"test": "n_mass_consistent_le_10ppm", "value": n_ok, "unit": "features"},
            {"test": "frac_mass_consistent", "value": n_ok / max(n_shared, 1),
             "unit": "fraction"},
            {"test": "median_abs_ppm_consistent", "value": float(
                cm.loc[cm["mass_consistent"], "ppm_error_neutral"].abs().median())
                if n_ok else float("nan"),
             "unit": "ppm (neutral mass)"},
            {"test": "median_abs_ppm_all_shared", "value": float(
                cm["ppm_error_neutral"].abs().median()), "unit": "ppm (neutral mass)"},
            # Retention time cannot arbitrate identity across modes: the two
            # acquisitions do not share a gradient/column record in the
            # delivered files, and the observed RT differences below confirm
            # the scales are not comparable.  Mass is therefore the only
            # cross-mode identity evidence -- stated explicitly so a reviewer
            # does not assume RT corroboration was available.
            {"test": "median_abs_rt_diff_min", "value": float(
                cm["rt_diff_min"].abs().median()), "unit": "min"},
            {"test": "frac_shared_pairs_rt_within_2min", "value": float(
                (cm["rt_diff_min"].abs() <= 2.0).mean()), "unit": "fraction"},
            {"test": "expected_delta_mz", "value": DELTA_MZ, "unit": "Da"},
        ])
        repro.save_table(mass_tests, "mass_consistency_tests.tsv",
                         layer="metabolomics", subdir="eda/annotation", rec=rec)

        # ------------------------------------------------ chemical coverage
        cov = pd.concat([M.coverage_table(M.feature_table(m)) for m in M.MODES],
                        ignore_index=True)
        repro.save_table(cov, "coverage_by_class.tsv", layer="metabolomics",
                         subdir="eda/annotation", rec=rec,
                         note="per-class feature counts (rules in meta_common)")

        all_ann = pd.concat([M.feature_table(m) for m in M.MODES], ignore_index=True)
        bio = all_ann[~all_ann["is_is"]]
        lipid = bio[bio["is_lipid"]]
        headline = {
            "n_features_total": len(all_ann),
            "n_features_biological": len(bio),
            "n_internal_standards": int(all_ann["is_is"].sum()),
            "n_unique_names_biological": bio["name"].nunique(),
            "n_level_Bii": int((bio["level"] == "B(ii)").sum()),
            "n_level_Biii": int((bio["level"] == "B(iii)").sum()),
            "n_level_D": int((bio["level"] == "D").sum()),
            "n_score_ge_080": int((bio["ms2_score"] >= 0.80).sum()),
            "frac_features_lipid_class": float(bio["is_lipid"].mean()),
            "n_features_lipid_class": int(bio["is_lipid"].sum()),
            "n_names_lipid_class": int(lipid["name"].nunique()),
            "n_TG": int((bio["chemical_class"] == "Neutral lipid (TG/DG/MG)").sum()),
            "n_cholesteryl_ester": int(bio["name"].str.match(r"^CE\(").sum()),
            "n_free_cholesterol": int(
                bio["name"].isin(["Cholesterol", "Cholesterol sulfate",
                                  "Cholesterol glucuronide",
                                  "7-Ketocholesterol"]).sum()),
            "n_bile_acid": int((bio["chemical_class"] == "Bile acid").sum()),
            "n_short_chain_fatty_acid": int(
                (bio["chemical_class"] == "Short-chain fatty acid").sum()),
            "n_amino_acid": int((bio["chemical_class"] == "Amino acid").sum()),
            "n_acylcarnitine": int((bio["chemical_class"] == "Acylcarnitine").sum()),
            "n_glycerophospholipid": int(bio["chemical_class"].isin(
                ["PC", "LysoPC", "PE", "LysoPE", "PS", "PI", "PG", "PA", "PIP"]).sum()),
            "n_sphingolipid": int(bio["chemical_class"].isin(
                ["Sphingomyelin", "Ceramide", "Sphingoid base"]).sum()),
            "n_unclassified_name_only": int(
                (bio["chemical_class"] == "Other/uncharacterised (name only)").sum()),
            "frac_unclassified": float(
                (bio["chemical_class"] == "Other/uncharacterised (name only)").mean()),
            "n_names_in_both_modes": n_shared,
            "n_mass_consistent_duplicates": n_ok,
            "ms1_name_non_empty": int(sum(
                1 for v in ann["ms1_name"] if isinstance(v, str) and v.strip())),
            "annotation_platform_fields_present": False,
        }
        repro.save_json(headline, "coverage_headline.json", layer="metabolomics",
                        subdir="eda/annotation", rec=rec,
                        note="the coverage numbers quoted in the memo")

        # ------------------------------------------------ hepatic axis
        hep_rows = []
        for cls in HEPATIC_CLASSES:
            sub = bio[bio["chemical_class"] == cls]
            for _, r in sub.iterrows():
                hep_rows.append({
                    "chemical_class": cls, "name": r["name"], "mode": r["mode"],
                    "level": str(r["level"]), "ms2_score": r["ms2_score"],
                    "mzmed": r["mzmed"], "rtmed": r["rtmed"],
                    "in_named_hepatic_panel": r["name"] in M.HEPATIC_AXIS_NAMES,
                })
        hep = pd.DataFrame(hep_rows).sort_values(
            ["chemical_class", "in_named_hepatic_panel", "name"],
            ascending=[True, False, True])
        repro.save_table(hep, "hepatic_axis_coverage.tsv", layer="metabolomics",
                         subdir="eda/annotation", rec=rec,
                         note="candidates that could speak to the liver-enzyme axis")

        # explicit presence/absence of the specific molecules a reviewer asks about
        probes = {
            "bile acid (any)": bio["chemical_class"] == "Bile acid",
            "cholic acid": bio["name"].eq("Cholic acid"),
            "glycocholic acid": bio["name"].eq("Glycocholic acid"),
            "taurocholic acid": bio["name"].eq("Taurocholic acid"),
            "chenodeoxycholic acid": bio["name"].str.contains("Chenodeoxy", case=False),
            "taurine": bio["name"].eq("Taurine"),
            "glycine": bio["name"].eq("Glycine"),
            "glycine conjugate (any N-acyl glycine)":
                bio["name"].str.contains(r"ylglycine|Glycine$", regex=True),
            "BCAA (Leu/Ile/Val)": bio["name"].isin(
                ["L-Leucine", "L-Isoleucine", "L-Valine", "(±)-erythro-Isoleucine"]),
            "aromatic AA (Phe/Tyr/Trp)": bio["name"].isin(
                ["L-Phenylalanine", "L-Tyrosine", "L-Tryptophan", "(±)-Tryptophan"]),
            "choline": bio["name"].eq("Choline"),
            "phosphatidylcholine (any PC)": bio["chemical_class"].eq("PC"),
            "trimethylamine N-oxide": bio["name"].eq("Trimethylamine N-oxide"),
            "betaine": bio["name"].eq("Betaine"),
            "carnitine": bio["name"].eq("L-Carnitine"),
            "bilirubin": bio["name"].str.contains("bilirubin", case=False),
            "indoxyl sulfate": bio["name"].eq("Indoxyl sulfate"),
            "p-cresol sulfate": bio["name"].eq("p-Cresol sulfate"),
            "short-chain fatty acid (free acid)":
                bio["chemical_class"].eq("Short-chain fatty acid"),
            "total cholesterol / cholesteryl ester": bio["name"].str.match(r"^CE\(|^Cholesterol$"),
            "triglyceride": bio["name"].str.match(r"^TG\("),
        }
        probe_df = pd.DataFrame([
            {"analyte": k, "n_features": int(v.sum()),
             "present": bool(v.sum() > 0),
             "example": "; ".join(bio.loc[v, "name"].unique()[:3])}
            for k, v in probes.items()])
        repro.save_table(probe_df, "hepatic_probe_presence.tsv",
                         layer="metabolomics", subdir="eda/annotation", rec=rec,
                         note="presence/absence of the specific analytes a reviewer names")

        print(lev.to_string(index=False))
        print()
        print(th.to_string(index=False))
        print()
        print(mass_tests.to_string(index=False))
        print()
        print(probe_df.to_string(index=False))
        print()
        print(cov[["chemical_class", "is_lipid", "n_features_total", "n_level_Bii"]]
              .to_string(index=False))
        repro.finish_run(rec, status="ok")
        return 0
    except Exception as exc:                       # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    sys.exit(main())
