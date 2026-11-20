"""Build the supplementary submission package: copy canonical tables/figures
into manuscript/supplementary/ with a SHA-256 manifest.

Zero content transformation: every file is copied VERBATIM from its canonical
location under outputs/ (or figures/ for figures). The manifest records
source path, SHA-256, byte size, and (for TSV) data rows x columns, so the
"check at assembly" items in manuscript/supplementary_register.md are
resolved by this script's manifest.

Exclusions (per supplementary_register.md):
- outputs/03_metabolomics/eda/confirm/exposure_transform_agreement.tsv
  (0-data-row placeholder, excluded from S9 by register decision)
- outputs/04_integration/interaction/dampness_x_lipid_interaction.tsv
  (13,870 x 20 raw interaction grid, archive-only per register S4)
- outputs/99_repro/figures_selftest/ (pipeline self-test artefacts,
  forbidden as supplementary material by register)

Figures: FigS1 is copied when present; FigS2/FigS3 are the merged composites
produced by src/figures/figS_assemble_merged.py (from panels generated
by figS{2..5}_*.py) and copied when present. Missing figures
are reported but do not fail the run (tables are strict; figures are not).

Usage:
  C:\\Users\\aiyac\\anaconda3\\python.exe src/supplementary/build_supplementary_tables.py [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # .../this release
OUT = ROOT / "outputs"
FIGDIR = ROOT / "figures"
SUP = ROOT / "manuscript" / "supplementary"
TABLES_DIR = SUP / "tables"
FIGURES_DIR = SUP / "figures"

# ---------------------------------------------------------------------------
# item -> list of source paths relative to outputs/ (unless absolute seg
# starts with figures/).  Order follows supplementary_register.md sections.
# ---------------------------------------------------------------------------
TABLES: dict[str, list[str]] = {
    "S1": [
        "00_qc/sample_availability_matrix.tsv",
        "00_qc/analysis_layer_n.tsv",
        "00_qc/sample_accounting.tsv",
        "00_qc/feature_dimensions.tsv",
        "00_qc/study_population.json",
    ],
    "S2": [
        "01_phenotype/confirmed/hepatic_axis_confirmed.tsv",
        "01_phenotype/confirmed/hepatic_dampness_sensitivity.tsv",
        "01_phenotype/confirmed/sex_imbalance_confirmed.tsv",
        "01_phenotype/eda/hepatic_by_sex.tsv",
        "01_phenotype/eda/hepatic_evalue.tsv",
        "01_phenotype/eda/hepatic_sensitivity.tsv",
        "01_phenotype/eda/univariate_wide.tsv",
    ],
    "S3": [
        "01_phenotype/confirmed/baseline_smd_dl_vs_nl.tsv",
        "01_phenotype/confirmed/baseline_smd_dpn_vs_nd.tsv",
        "01_phenotype/confirmed/baseline_smd_fourcell.tsv",
        "02_microbiome/eda/covariate_balance.tsv",
        "01_phenotype/eda/complete_case_counts.tsv",
        "01_phenotype/confirmed/psm_smd_before_after.tsv",
        "01_phenotype/confirmed/psm_matched_effects.tsv",
        "01_phenotype/confirmed/psm_unmatched.tsv",
        "01_phenotype/confirmed/ps_model_summary.tsv",
        "01_phenotype/confirmed/ps_diagnostics.json",
        "01_phenotype/confirmed/iptw_balance.tsv",
        "01_phenotype/confirmed/iptw_effects.tsv",
    ],
    "S4": [
        "01_phenotype/confirmed/dampness_grade_D_evidence.tsv",
        "01_phenotype/eda/shi_binary_association.tsv",
        "01_phenotype/eda/univariate_results.tsv",
        "01_phenotype/eda/shi_doseresponse_linear.tsv",
        "01_phenotype/eda/shi_doseresponse_spline.tsv",
        "01_phenotype/eda/shi_doseresponse_summary.tsv",
        "01_phenotype/eda/shi_cutpoint_sweep.tsv",
        "01_phenotype/eda/shi_cutpoint_invariance.tsv",
        "03_metabolomics/eda/plsda/sex_control_summary.tsv",
        "03_metabolomics/confirmed/plsda_label_control_confirmed.tsv",
        "04_integration/interaction/dampness_interaction_families.tsv",
        "04_integration/interaction/interaction_hit_decomposition.tsv",
        "04_integration/interaction/interaction_null_summary.tsv",
        "04_integration/confirmed/confirmed_dampness_interaction_summary.tsv",
        "01_phenotype/eda/interaction_2x2.tsv",
    ],
    "S5": [
        "02_microbiome/eda/rank_abundance_species.tsv",
        "02_microbiome/eda/rank_abundance_pathways.tsv",
    ],
    "S6": [
        "02_microbiome/eda/da_all_methods.tsv",
        "02_microbiome/fig4/fig4_da_summary_12cells.tsv",
        "02_microbiome/confirmed/da_confirmed_summary.tsv",
        "02_microbiome/eda/method_concordance_matrix.tsv",
        "02_microbiome/confirmed/da_confirmed_aldex.tsv",
        "02_microbiome/confirmed/da_confirmed_ancombc.tsv",
        "02_microbiome/confirmed/da_confirmed_maaslin.tsv",
        "02_microbiome/eda/da_method_flags.tsv",
    ],
    "S7": [
        "99_repro/lead_check/lipid_global_fdr.tsv",
        "03_metabolomics/eda/limma/limma_all.tsv",
        "03_metabolomics/eda/limma/limma_POS_DL_vs_NL_adj.tsv",
        "03_metabolomics/eda/limma/limma_POS_DL_vs_NL_unadj.tsv",
        "03_metabolomics/eda/limma/limma_POS_DPN_vs_ND_adj.tsv",
        "03_metabolomics/eda/limma/limma_POS_DPN_vs_ND_unadj.tsv",
        "03_metabolomics/eda/limma/limma_NEG_DL_vs_NL_adj.tsv",
        "03_metabolomics/eda/limma/limma_NEG_DL_vs_NL_unadj.tsv",
        "03_metabolomics/eda/limma/limma_NEG_DPN_vs_ND_adj.tsv",
        "03_metabolomics/eda/limma/limma_NEG_DPN_vs_ND_unadj.tsv",
        "03_metabolomics/eda/univariate/wilcoxon_vs_limma_agreement.tsv",
    ],
    "S8": [
        "03_metabolomics/eda/annotation/annotation_level_summary.tsv",
        "03_metabolomics/eda/annotation/level_thresholds.tsv",
        "03_metabolomics/eda/annotation/score_distribution.tsv",
        "03_metabolomics/eda/annotation/level_score_crosstab.tsv",
        "03_metabolomics/eda/annotation/annotation_column_completeness.tsv",
        "03_metabolomics/eda/annotation/cross_mode_duplicates.tsv",
        "03_metabolomics/eda/annotation/coverage_by_class.tsv",
        "03_metabolomics/eda/annotation/mass_consistency_tests.tsv",
        "03_metabolomics/confirmed/annotation_honesty_confirmed.tsv",
        "03_metabolomics/confirmed/coverage_honesty_confirmed.tsv",
        "03_metabolomics/confirmed/annotation_tiers_differential_confirmed.tsv",
        "03_metabolomics/eda/continuous/plasmalogen_annotation_audit_POS.tsv",
        "03_metabolomics/eda/continuous/plasmalogen_annotation_audit_NEG.tsv",
        "03_metabolomics/eda/enrichment/kegg_mappability_of_signals.tsv",
        "03_metabolomics/eda/external/kegg_compound_list.tsv",
        "03_metabolomics/eda/external/kegg_compound_pathway.tsv",
        "03_metabolomics/eda/external/kegg_pathway_list.tsv",
        "03_metabolomics/fig2/fig2_annotation_levels.tsv",
        "03_metabolomics/fig2/fig2_score_bands.tsv",
        "03_metabolomics/eda/annotation/coverage_headline.json",
    ],
    "S9": [
        "99_repro/lead_check/plasmalogen_grid_summary.tsv",
        "99_repro/lead_check/plasmalogen_grid_full.tsv",
        "99_repro/lead_check/plasmalogen_robust_grid.tsv",
        "99_repro/lead_check/plasmalogen_composite_grid.tsv",
        "99_repro/lead_check/plasmalogen_composite_summary.tsv",
        "99_repro/lead_check/lipid_normalisation_sensitivity.tsv",
        "03_metabolomics/eda/confirm/confirm_scheme_agreement.tsv",
        "03_metabolomics/eda/continuous/plasmalogen_sensitivity.tsv",
        "03_metabolomics/eda/qc/normalisation_comparison.tsv",
        "03_metabolomics/fig2/fig2_normalisation_comparison.tsv",
    ],
    "S10": [
        "99_repro/lead_check/ether_stability_leave_one_out.tsv",
        "99_repro/lead_check/ether_stability_leave_one_out_summary.tsv",
        "99_repro/lead_check/ether_stability_splithalf.tsv",
        "99_repro/lead_check/ether_stability_splithalf_summary.tsv",
        "99_repro/lead_check/ether_stability_bootstrap_summary.tsv",
        "99_repro/lead_check/ether_stability_bootstrap_draws.tsv",
        "99_repro/lead_check/ether_stability_ratio_intervals.tsv",
        "99_repro/lead_check/ether_definition_sensitivity.tsv",
        "03_metabolomics/confirmed/ether_axis_stability_confirmed.tsv",
        "03_metabolomics/confirmed/ether_stability_leave_one_out_confirmed.tsv",
        "03_metabolomics/confirmed/ether_stability_splithalf_confirmed.tsv",
        "03_metabolomics/confirmed/ether_stability_ratio_intervals_confirmed.tsv",
        "03_metabolomics/confirmed/ether_definition_sensitivity_confirmed.tsv",
        "03_metabolomics/confirmed/ether_within_class_confirmed.tsv",
    ],
    "S11": [
        "04_integration/redundancy/redundancy_incremental_auc.tsv",
        "04_integration/redundancy/redundancy_definitions.tsv",
        "04_integration/redundancy/redundancy_sA_verdict.tsv",
        "04_integration/redundancy/redundancy_verdict.tsv",
        "04_integration/redundancy/redundancy_vs_diversity_adjudication.tsv",
        "04_integration/redundancy/redundancy_group_effect.tsv",
        "02_microbiome/confirmed/redundancy_sA_confirmed.tsv",
        "99_repro/lead_check/redundancy_partial_corr.tsv",
        "99_repro/lead_check/redundancy_probe.tsv",
        "02_microbiome/eda/redundancy_vs_diversity.tsv",
    ],
    "S12": [
        "04_integration/power/power_curve.tsv",
        "04_integration/power/power_mc_validation.tsv",
        "04_integration/power/power_fpr_check.tsv",
        "04_integration/power/power_inputs_features.tsv",
        "02_microbiome/fig4/fig4_power_mc_validation.tsv",
        "03_metabolomics/eda/confirm/mde_by_exposure.tsv",
        "03_metabolomics/eda/confirm/mde_per_feature.tsv",
        "03_metabolomics/eda/continuous/minimum_detectable_effect.tsv",
    ],
    "S13": [
        "02_microbiome/confirmed/lowsum_sensitivity_confirmed.tsv",
        "02_microbiome/confirmed/lowsum_alpha_pairwise_confirmed.tsv",
        "02_microbiome/confirmed/lowsum_summary_confirmed.tsv",
        "02_microbiome/confirmed/lowsum_samples_confirmed.tsv",
        "02_microbiome/eda/qc_lowsum_samples.tsv",
        "02_microbiome/eda/qc_lowsum_sensitivity.tsv",
        "02_microbiome/eda/qc_lowsum_da_both.tsv",
    ],
    "S14": [
        "05_review_response/B1_matched_null_20000.tsv",
        "05_review_response/B1_ratio_interval.tsv",
        "05_review_response/B2_ilr_balance.tsv",
        "05_review_response/B3_composition_vs_amount.tsv",
        "05_review_response/B3_partial_spearman.tsv",
        "05_review_response/B4_coherence_null.tsv",
        "05_review_response/B5_class_internal_null.tsv",
        "05_review_response/B6_pc_sex_association.tsv",
        "05_review_response/B7_pathway_dedup.tsv",
        "05_review_response/B8_ms1_exact_mass.tsv",
        "05_review_response/B9_hepatic_dual_scale.tsv",
        "05_review_response/B9_hepatic_sensitivity.tsv",
        "05_review_response/B10_interaction_mde.tsv",
        "05_review_response/B11_exposure_distribution.tsv",
        "05_review_response/B11_binary_vs_continuous.tsv",
        "05_review_response/B12_dampness_mde.tsv",
        "05_review_response/B13_tg_missingness.tsv",
        "05_review_response/B14_is_retention.tsv",
        "05_review_response/B15_urate_intervals.tsv",
        "05_review_response/B16_qc_cv_restatement.tsv",
        "05_review_response/B17_stratified_enrichment.tsv",
        "05_review_response/B17_grid_search.tsv",
        "05_review_response/B19_analytic_bound.tsv",
        "05_review_response/B19_partial_corr_observed.tsv",
        "05_review_response/B19_simulation_draws.tsv",
        "05_review_response/B19_observed_vs_simulated.tsv",
        "05_review_response/B19_summary.json",
        "05_review_response/B1_summary.json",
        "05_review_response/B2_B3_summary.json",
        "05_review_response/B4_B5_summary.json",
        "05_review_response/B6_B7_summary.json",
        "05_review_response/B8_ms1_summary.json",
        "05_review_response/B9_B10_summary.json",
        "05_review_response/B11_B14_summary.json",
        "05_review_response/B15_B17_summary.json",
        "05_review_response/run_index.tsv",
    ],
    "SM": [
        "04_integration/audit/permutation_resolution_audit.tsv",
        "04_integration/audit/permutation_resolution_summary.tsv",
        "04_integration/composite/composite_axis_scan.tsv",
        "04_integration/selfcheck/selfcheck_fpr.tsv",
        "04_integration/selfcheck/selfcheck_spike_recovery.tsv",
        "04_integration/selfcheck/selfcheck_zero_inflation.tsv",
        "00_qc/input_integrity.tsv",
        "00_qc/crossval_bh_r.tsv",
        "00_qc/crossval_community.tsv",
        "00_qc/crossval_fixture.tsv",
        "00_qc/crossval_pvalues.tsv",
        "00_qc/crossval_scores.tsv",
        "00_qc/crossval_wilcoxon.tsv",
        "00_qc/stats_crossvalidation.tsv",
    ],
}

# item -> (relative to project root, target name)
FIGURES: dict[str, tuple[str, str]] = {
    "FigS1": ("figures/supplementary/FigS1_phenotype_eda.pdf", "FigS1_phenotype_eda.pdf"),
    "FigS2": ("figures/supplementary/FigS2_microbiome_diagnostics.pdf", "FigS2_microbiome_diagnostics.pdf"),
    "FigS3": ("figures/supplementary/FigS3_metabolome_power.pdf", "FigS3_metabolome_power.pdf"),
}


def sha256_of(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tsv_dims(p: Path) -> tuple[str, str]:
    try:
        with p.open("r", encoding="utf-8", errors="replace") as f:
            header = f.readline().rstrip("\n\r")
            rows = sum(1 for _ in f)
        return str(rows), str(len(header.split("\t")))
    except OSError:
        return "", ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_rows: list[list[str]] = []
    missing_tables: list[str] = []
    missing_figures: list[str] = []
    seen_targets: set[str] = set()

    if not args.dry_run:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    for item in sorted(TABLES):
        for rel in TABLES[item]:
            src = OUT / rel
            if not src.exists():
                missing_tables.append(f"{item}\t{rel}")
                continue
            stem, suf = src.stem, src.suffix
            target = f"Table{item}_{stem}{suf}"
            if target in seen_targets:
                raise SystemExit(f"target name collision: {target}")
            seen_targets.add(target)
            if src.suffix == ".tsv":
                rows, cols = tsv_dims(src)
                kind = "table"
            elif src.suffix == ".json":
                rows, cols, kind = "", "", "json"
            else:
                rows, cols, kind = "", "", "doc"
            if args.dry_run:
                print(f"[dry] {item} {rel} -> tables/{target}")
                continue
            digest = sha256_of(src)
            shutil.copy2(src, TABLES_DIR / target)
            manifest_rows.append([kind, item, target, f"outputs/{rel}", digest,
                                  str(src.stat().st_size), rows, cols, stamp])

    for item, (rel, target) in FIGURES.items():
        src = ROOT / rel
        if not src.exists():
            missing_figures.append(f"{item}\t{rel}")
            continue
        if args.dry_run:
            print(f"[dry] {item} {rel} -> figures/{target}")
            continue
        digest = sha256_of(src)
        shutil.copy2(src, FIGURES_DIR / target)
        manifest_rows.append(["figure", item, target, rel, digest,
                              str(src.stat().st_size), "", "", stamp])

    if args.dry_run:
        print(f"[dry] would copy {len(seen_targets)} table/json files "
              f"({len(missing_tables)} missing)")
        print(f"[dry] figures present: {len(FIGURES) - len(missing_figures)}/{len(FIGURES)}")
        for m in missing_tables:
            print(f"[dry] MISSING TABLE {m}")
        for m in missing_figures:
            print(f"[dry] missing figure {m}")
        return 0

    manifest_rows.sort(key=lambda r: (r[1], r[2]))
    man = SUP / "manifest.tsv"
    with man.open("w", encoding="utf-8", newline="") as f:
        f.write("kind\titem\tfile\tsource_path\tsha256\tbytes\trows\tcols\tcopied_utc\n")
        for r in manifest_rows:
            f.write("\t".join(r) + "\n")

    print(f"[build] copied {len(manifest_rows)} files -> {SUP}")
    print(f"[build] manifest -> {man}")
    if missing_tables:
        print(f"[build] MISSING TABLES ({len(missing_tables)}):")
        for m in missing_tables:
            print(f"[build]   {m}")
    if missing_figures:
        print(f"[build] figures not yet available ({len(missing_figures)}):")
        for m in missing_figures:
            print(f"[build]   {m}")
    # Tables are strict: missing tables fail the build. Missing figures are
    # tolerated (they may be generated later by figS2-S5 scripts).
    return 1 if missing_tables else 0


if __name__ == "__main__":
    sys.exit(main())
