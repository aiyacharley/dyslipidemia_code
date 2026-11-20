# Manuscript item → script → output

Compiled from the scripts' docstrings and the figure ledger. For the number-by-number
mapping (value → file → column → run record) use `docs/number_trace.tsv`, which is
authoritative.

| Manuscript item | Script | Primary output |
|---|---|---|
| Figure 1 (cohort, design, dampness-score gap) | `src/figures/fig1_cohort_panels.py` | `figures/Figure1/`, `outputs/01_phenotype/fig1/` |
| Figure 2 (metabolome QC, annotation honesty) | `src/figures/fig2_metabolome_qc.py` | `figures/Figure2/`, `outputs/03_metabolomics/` |
| Figure 3 (ether-lipid axis, panels A–H) | `src/figures/fig3_ether_axis.py` | `figures/Figure3/`, `outputs/03_metabolomics/fig3/`, `outputs/99_repro/lead_check/` |
| Figure 4 (microbiome null, resolution, MDE) | `src/figures/fig4_microbiome_null.py` | `figures/Figure4/`, `outputs/02_microbiome/`, `outputs/04_integration/power/` |
| Figure 5 (negative results with bounds) | `src/figures/fig5_negative_summary.py` | `figures/Figure5/`, `outputs/01_phenotype/eda/` |
| Figure S1 (phenotype-layer EDA) | `src/phenotype/21_eda_figures.py` | `figures/FigureS1/` |
| Figure S2 (microbiome diagnostics) | `src/figures/figS2_rank_abundance.py` + `figS_assemble_merged.py` | `figures/FigureS2/` |
| Figure S3 (metabolome power / Monte-Carlo) | `src/figures/figS3_da_heatmap.py` + `figS_assemble_merged.py` | `figures/FigureS3/` |
| Figure S4 (volcano, global FDR) | `src/figures/figS4_volcano.py` | `figures/FigureS4/` |
| Figure S5 (power curves, MC validation) | `src/figures/figS5_power_mc.py` | `figures/FigureS5/` |
| Table 1 (cohort composition, balance) | `src/phenotype/30_conf_baseline_smd.py` | `outputs/01_phenotype/confirmed/baseline_smd_dl_vs_nl.tsv` |
| Table 2 (hepatic axis) | `src/phenotype/31_conf_hepatic_axis.py` | `outputs/01_phenotype/confirmed/hepatic_*` |
| Dampness results (conditional effects, PLS-DA control) | `src/phenotype/34_conf_dampness_grade_D.py`, `src/integration/44_dampness_interaction.py`, `45_interaction_artifact_check.py` | `outputs/01_phenotype/eda/plsda/`, `outputs/04_integration/` |
| Ether-lipid axis headline numbers | `src/metabolomics/5x_3_ether_axis_confirmed.py`, `src/verification/99_lead_check_ether_axis*.py` | `outputs/03_metabolomics/confirmed/`, `outputs/99_repro/lead_check/` |
| Stability (bootstrap / split-half / leave-one-out) | `src/metabolomics/5x_5_stability_confirmed.py`, `src/verification/99_lead_check_ether_axis_stability.py` | `outputs/03_metabolomics/confirmed/`, `outputs/99_repro/lead_check/` |
| Microbiome null (DA, diversity, redundancy) | `src/microbiome/4x_confirmatory.py`, `4x_da_confirmed.R` | `outputs/02_microbiome/confirmed/` |
| Permutation-resolution audit (B ≥ m/α) | `src/integration/46_permutation_audit.py` | `outputs/04_integration/` |
| Power / minimum detectable effect | `src/integration/41_power_curve.py`, `src/metabolomics/41_mde_and_subtypes.py` | `outputs/04_integration/power/`, `outputs/03_metabolomics/` |
| Supplementary tables S1–S14 | `src/supplementary/build_supplementary_tables.py` + the `5x_*` / `6x_*` confirmed scripts | `outputs/`, assembled package with `manifest.tsv` |
| Numbers added in review response (B1–B19) | `src/review/rb_b*.py` | `outputs/05_review_response/` |
