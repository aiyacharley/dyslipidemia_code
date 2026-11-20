"""6x_confirm_dampness_interaction.py -- t6/6C: formalise the dampness x omics interaction grid.

Mandate (design note m00241 + data steward handover m00270):
  The dampness x lipid x omics interaction grid (44_dampness_interaction artifacts)
  yields exactly 13 species-layer pairs at family-wise q_perm<0.05.  The three-
  sentence chain (t18 memo section 5 / locked_protocol v2.0 section 5) is the
  manuscript wording:
    (1) family-wise hits exist (13 pairs, 4 families, min q 0.0156);
    (2) a random-label null shows the count exceeds chance (13 vs mean 0.225,
        empirical p = 0.0050) -- but the same null tail reaches 12 pairs in 0.5%
        of replicates, so the count is not evidence for any single pair;
    (3) decomposition leaves 1 exploratory candidate
        (Faecalibacterium_prausnitzii x HDLC, zero rate 2.5%, within-carrier
        r = -0.200, p = 0.030) -- not dampness-interaction evidence.
  This script reads the three artifacts, verifies every number, joins the hit
  decomposition verdicts, and writes the formal t6 tables.

Outputs (04_integration/confirmed/):
  confirmed_dampness_interaction_hits.tsv            13 rows + decomposition verdicts
  confirmed_dampness_interaction_layer_summary.tsv   per-layer grid totals/min-q
  confirmed_dampness_interaction_summary.tsv         one-row verdict summary
Red line (6D): read-only; no new modelling; no causal wording; C14.3 calibre.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]   # src
sys.path.insert(0, str(ROOT))

from utils import paths as P                  # noqa: E402
from utils import repro                       # noqa: E402

CONFIRMED = P.out("04_integration", "confirmed")
GRID_TSV = P.out("04_integration", "interaction", "dampness_x_lipid_interaction.tsv")
NULL_TSV = P.out("04_integration", "interaction", "interaction_null_summary.tsv")
DEC_TSV = P.out("04_integration", "interaction", "interaction_hit_decomposition.tsv")
CAND_TSV = P.out("04_integration", "candidates", "t19_candidates_integration.tsv")

EXPECTED_FAMILY_COUNTS = {
    "Group2 x HDLC x species": 5,
    "Shi_score x HDLC x species": 3,
    "Shi_score x TC x species": 4,
    "Shi_score x nonHDLC x species": 1,
}
EXPECTED_MIN_Q = {"species": 0.015599, "pathways": 0.060297,
                  "metab_POS": 0.088346, "metab_NEG": 0.083996}
EXPECTED_NULL = {"n_null_rep": 200, "n_perm": 4000, "observed_pairs": 13,
                 "observed_families": 4, "null_pairs_mean": 0.225,
                 "null_pairs_p95": 1.0, "null_pairs_max": 12,
                 "null_families_mean": 0.125, "null_families_max": 3,
                 "empirical_p_pairs": 0.004975, "excess_over_null_pairs": 12.775}
EXPECTED_DEC_VERDICTS = {
    "detection-pattern artefact (opposite stratum slopes, mostly-absent feature)": 5,
    "detection-pattern artefact (mostly-absent feature, weak within-stratum support)": 4,
    "underdetermined (<8 non-zero samples in a stratum)": 2,
    "candidate (interaction survives among non-zero samples)": 1,
    "underdetermined (well-measured but within-stratum power low)": 1,
}
LAYER_ORDER = ["metab_POS", "metab_NEG", "pathways", "species"]
LAYER_NAME = {"metab_POS": "serum metabolomics (POS)",
              "metab_NEG": "serum metabolomics (NEG)",
              "pathways": "microbial pathways",
              "species": "gut species"}


def _close(a, b, tol=1e-4):
    return bool(np.isclose(float(a), float(b), atol=tol))


def main():
    rec = repro.start_run(
        script="6x_confirm_dampness_interaction.py",
        output_dir=str(CONFIRMED),
        seeds=[],
        note=("t6/6C dampness x omics interaction: formal tables from 44_dampness_interaction "
              "artifacts; three-sentence chain per locked_protocol v2.0 section 5"),
    )
    try:
        for path, note in [(GRID_TSV, "interaction grid, 13870 pairs"),
                           (NULL_TSV, "random-label null summary"),
                           (DEC_TSV, "hit decomposition verdicts"),
                           (CAND_TSV, "t19 S-C candidate row")]:
            rec.add_input(path, note=note)

        grid = pd.read_csv(GRID_TSV, sep="\t")
        if grid.shape != (13870, 20):
            raise AssertionError(f"grid shape {grid.shape} != (13870, 20)")
        hits = grid[grid["q_perm"] < 0.05].copy()
        if len(hits) != 13:
            raise AssertionError(f"hits {len(hits)} != 13")
        if not bool((hits["layer"] == "species").all()):
            raise AssertionError("non-species hits present")
        fam_counts = hits.groupby("fdr_family").size().to_dict()
        if fam_counts != EXPECTED_FAMILY_COUNTS:
            raise AssertionError(f"family counts {fam_counts} != {EXPECTED_FAMILY_COUNTS}")

        # layer-level min q (the null side: no hits outside species)
        min_q = grid.groupby("layer")["q_perm"].min().to_dict()
        for layer, v in EXPECTED_MIN_Q.items():
            if not _close(min_q[layer], v, tol=5e-5):
                raise AssertionError(f"min q {layer}: {min_q[layer]} vs expected {v}")

        # null summary
        ns = pd.read_csv(NULL_TSV, sep="\t").iloc[0]
        for k, v in EXPECTED_NULL.items():
            if not _close(ns[k], v, tol=5e-4 if isinstance(v, float) else 0):
                raise AssertionError(f"null summary {k}: {ns[k]} vs expected {v}")
        if str(ns["verdict"]) != "excess beyond random-label null: investigate further":
            raise AssertionError(f"null verdict changed: {ns['verdict']}")

        # decomposition
        dec = pd.read_csv(DEC_TSV, sep="\t")
        if dec.shape[0] != 13:
            raise AssertionError(f"decomposition rows {dec.shape[0]} != 13")
        vc = dec["verdict"].value_counts().to_dict()
        if vc != EXPECTED_DEC_VERDICTS:
            raise AssertionError(f"verdict counts {vc} != {EXPECTED_DEC_VERDICTS}")
        cand = dec[dec["verdict"].str.startswith("candidate")]
        if len(cand) != 1:
            raise AssertionError(f"candidates {len(cand)} != 1")
        cand = cand.iloc[0]
        if not str(cand["feature"]).startswith("Faecalibacterium_prausnitzii"):
            raise AssertionError(f"candidate feature {cand['feature']}")
        if not _close(cand["zero_rate"], 0.0246, tol=5e-4):
            raise AssertionError(f"candidate zero rate {cand['zero_rate']}")
        if not _close(cand["r_int_nonzero_only"], -0.1996, tol=5e-4):
            raise AssertionError(f"candidate nonzero r {cand['r_int_nonzero_only']}")
        if not _close(cand["p_int_nonzero_only"], 0.0302, tol=5e-4):
            raise AssertionError(f"candidate nonzero p {cand['p_int_nonzero_only']}")

        # join hits with decomposition verdicts
        key_cols = ["layer", "dampness", "lipid", "feature"]
        merged = hits.merge(dec[key_cols + ["dampness_split", "zero_rate",
                                            "n_nonzero_total", "verdict",
                                            "r_int_nonzero_only",
                                            "p_int_nonzero_only"]],
                            on=key_cols, how="left", validate="one_to_one")
        if len(merged) != 13 or bool(merged["verdict"].isna().any()):
            raise AssertionError("hit/decomposition join failed")
        merged = merged.sort_values("q_perm").reset_index(drop=True)

        # layer summary
        fam_by_layer = grid.groupby("layer")["fdr_family"].nunique().to_dict()
        lrows = []
        for layer in LAYER_ORDER:
            sub = grid[grid["layer"] == layer]
            h = hits[hits["layer"] == layer]
            lrows.append({
                "layer": layer,
                "layer_label": LAYER_NAME[layer],
                "n_pairs_grid": len(sub),
                "n_families": int(fam_by_layer[layer]),
                "n_hits_q_perm": len(h),
                "min_q_perm": round(float(sub["q_perm"].min()), 6),
                "verdict": ("no dampness interaction survives family-wise FDR "
                            "(min q > 0.05)" if len(h) == 0 else
                            "13 species pairs; see three-sentence chain"),
            })
        layer_summary = pd.DataFrame(lrows)

        # one-row summary
        sd_row = pd.read_csv(CAND_TSV, sep="\t").iloc[12]
        if not str(sd_row["story"]).startswith("S-C"):
            raise AssertionError(f"t19 row 12 story {sd_row['story']}")
        if not _close(sd_row["min_q"], 1.5599e-02, tol=5e-5):
            raise AssertionError(f"t19 S-C min q {sd_row['min_q']}")
        summary = pd.DataFrame([{
            "n_pairs_grid": len(grid),
            "n_families_grid": int(grid["fdr_family"].nunique()),
            "hits_species": 13,
            "families_with_hits": 4,
            "min_q_species": round(float(min_q["species"]), 6),
            "min_q_other_layers": "; ".join(
                f"{k} {min_q[k]:.4f}" for k in ("pathways", "metab_POS", "metab_NEG")),
            "null_reps": int(ns["n_null_rep"]),
            "null_perm_per_rep": int(ns["n_perm"]),
            "null_pairs_mean": float(ns["null_pairs_mean"]),
            "null_pairs_p95": float(ns["null_pairs_p95"]),
            "null_pairs_max": int(ns["null_pairs_max"]),
            "empirical_p_pairs": float(ns["empirical_p_pairs"]),
            "excess_over_null_pairs": float(ns["excess_over_null_pairs"]),
            "n_verdict_artefact_or_underdetermined": 12,
            "n_verdict_candidate": 1,
            "candidate_feature": str(cand["feature"]),
            "candidate_family": str(cand["fdr_family"])
            if "fdr_family" in cand.index else f"{cand['dampness']} x {cand['lipid']} x species",
            "candidate_zero_rate": float(cand["zero_rate"]),
            "candidate_r_nonzero": float(cand["r_int_nonzero_only"]),
            "candidate_p_nonzero": float(cand["p_int_nonzero_only"]),
            "interaction_mde_min_cell_g": 1.253,
            "t19_row12_min_q": float(sd_row["min_q"]),
            "sentence_1": ("Family-wise interaction hits exist: 13 species-layer pairs in 4 "
                           "families at q_perm<0.05 (min q 0.0156); no pathway or metabolome "
                           "family yields any hit (min q 0.0603/0.0883/0.0840)."),
            "sentence_2": ("A random-label null (200 relabellings x 4000 permutations) shows the "
                           "count exceeds chance (13 vs mean 0.225, empirical p=0.0050), but the "
                           "same null tail reaches 12 pairs in 0.5% of replicates, so the count "
                           "is not evidence for any single pair."),
            "sentence_3": ("Decomposition leaves one exploratory candidate "
                           "(Faecalibacterium_prausnitzii x HDLC; zero rate 2.5%, within-carrier "
                           "r=-0.200, p=0.030), reported as exploratory only and never as "
                           "dampness-interaction evidence."),
            "verdict": "S-C not eligible; dampness demoted to covariate (D calibre, locked section 5)",
        }])

        repro.save_table(merged, "confirmed_dampness_interaction_hits.tsv",
                         layer="integration", subdir="confirmed", rec=rec,
                         note="13 species pairs + decomposition verdicts")
        repro.save_table(layer_summary, "confirmed_dampness_interaction_layer_summary.tsv",
                         layer="integration", subdir="confirmed", rec=rec,
                         note="per-layer grid totals and min q")
        repro.save_table(summary, "confirmed_dampness_interaction_summary.tsv",
                         layer="integration", subdir="confirmed", rec=rec,
                         note="one-row verdict + three-sentence chain")

        print("[6C] hits:", len(merged), "families:", fam_counts)
        print("[6C] candidate:", cand["feature"], "zero_rate", cand["zero_rate"],
              "r_nonzero", cand["r_int_nonzero_only"], "p", cand["p_int_nonzero_only"])
        print("[6C] grid families:", int(grid["fdr_family"].nunique()))
        print(layer_summary.to_string(index=False))
        repro.finish_run(rec, status="ok")
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(rec, exc)
        raise


if __name__ == "__main__":
    main()
