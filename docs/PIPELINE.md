# Pipeline

Stage order used for the manuscript. Run every command from the repository root.

## 0. Ingestion and QC

```bash
python src/utils/check_inputs.py --init-dirs   # validate raw files, build data/processed/
python src/utils/02_study_population.py        # cohort, lipid criteria, 2x2 design cells
python src/utils/01_validate_stats.py          # Python statistical helpers vs the R twin
```

`check_inputs.py` verifies `data/raw/SHA256SUMS.txt` when that file is present and writes a
run ledger; it never modifies `data/raw/`.

## 1. Phenotype layer — `src/phenotype/`

1. exploratory: `11_eda_distributions.py` → `22_eda_selfcheck.py`
   (distributions, univariate screens, dampness score, unsupervised structure,
   dose–response, signal grading, hepatic sex/lipid, candidate screen, Figure S1,
   self-check)
2. confirmatory: `30_conf_baseline_smd.py` (Table 1) → `36_conf_selfcheck.py`

## 2. Microbiome layer — `src/microbiome/`

`eda_02_composition.py`, `eda_05_redundancy.py`, `eda_06_concordance.py`,
`eda_07_lowsum_alpha_sensitivity.py`, `eda_08_t19_candidates.py`, then the confirmed layer
`4x_confirmatory.py` + `4x_da_confirmed.R` (ANCOM-BC2 / MaAsLin2 / ALDEx2).

## 3. Metabolomics layer — `src/metabolomics/`

QC and annotation honesty (`31`, `32`), unsupervised and PLS-DA (`33`, `34`, `37`),
continuous-exposure analysis (`35`), recipe reconciliation (`36`), ether-lipid
confirmation (`38`), univariate (`39`), KEGG mapping (`40`), MDE and subtypes (`41`),
candidate screens (`42`, `46`), robustness (`43`), rank enrichment (`44`), abundance
confound (`45`), then the confirmed layer `5x_1` … `5x_8`.

## 4. Integration layer — `src/integration/`

Power/MDE (`41`), cross-layer scan (`42`), self-check (`43`), dampness interaction (`44`)
and its artefact check (`45`), permutation-resolution audit (`46`), redundancy independence
(`47`, `48`), candidate screen (`49`), axis independence (`50`), composite axis (`51`),
then the confirmed cross-layer scripts `6x_*`.

## 5. Review recomputations — `src/review/`

The `rb_b*.py` scripts recompute the numbers added in response to the third-party review
(B1–B19). Each writes its own run ledger under `outputs/05_review_response/` and never
overwrites a confirmatory output.

## 6. Independent verification — `src/verification/`

`99_lead_check_*.py` re-derive the headline ether-lipid quantities from the processed
exports with independent code. They read only `outputs/`, so they can be re-run at any time.

## 7. Figures and supplementary package

```bash
python src/figures/fig1_cohort_panels.py
python src/figures/fig2_metabolome_qc.py
python src/figures/fig3_ether_axis.py
python src/figures/fig4_microbiome_null.py
python src/figures/fig5_negative_summary.py
python src/figures/figS2_rank_abundance.py
python src/figures/figS3_da_heatmap.py
python src/figures/figS4_volcano.py
python src/figures/figS5_power_mc.py
python src/figures/figS_assemble_merged.py
python src/supplementary/build_supplementary_tables.py
```

Figure PDFs land in `figures/Figure<N>/` (composites) and `figures/Figure<N>/panels/`
(panels). Every figure script also writes the numbers it plots into `outputs/`, so a figure
can be regenerated from its own ledger.

## Notes

- Scripts are standalone executables, not an importable library. Run them in the order
  above; each file's docstring lists its exact inputs and outputs.
- Every stochastic step records its seed in the run ledger under `outputs/99_repro/`.
- The R layers are optional (`ANCOMBC`, `limma`, `ropls`, `vegan`); each `.R` file states
  its packages at the top.
