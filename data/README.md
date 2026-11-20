# Input data

The pipeline reads six files from `data/raw/`. They are **not** distributed in this
repository; they are obtained from the deposited study data (see the manuscript's Data
availability statement) or from the corresponding authors on reasonable request.

| File in `data/raw/` | What it is | Shape used by the code |
|---|---|---|
| `metadata.txt` | per-participant phenotype table (clinical variables, lipid panel, dampness score, group labels) | 122 rows |
| `metaphlan_taxonomic_profiles.tsv` | MetaPhlAn 4.0 species-level taxonomic profiles | 122 × ~500 species |
| `pathabundance_relab_unstratified.txt` | HUMAnN 3.0 unstratified pathway abundances | 122 × 402 pathways |
| `pathabundance_relab.tsv` | HUMAnN 3.0 stratified pathway abundances | 122 × (pathway, species) |
| `LC_POS_filtered_data_clean.txt` | untargeted LC-MS positive-mode feature table (MS1 + annotation columns) | 122 × 589 features |
| `LC_NEG_filtered_data_clean.txt` | untargeted LC-MS negative-mode feature table | 122 × 240 features |

Column conventions (feature identifiers, sample identifiers, the annotation-tier columns and
the QC columns) are asserted, not assumed, by `src/utils/check_inputs.py` and
`src/utils/io.py`; the accompanying data dictionary documents each field.

`data/processed/` is **generated**: `src/utils/check_inputs.py` builds the unified
sample×feature exports (`features_species.tsv`, `features_pathways_unstratified.tsv`,
`features_metab_POS.tsv`, `features_metab_NEG.tsv`, `sample_sheet.tsv`,
`metadata_analysis_ready.tsv`, `feature_manifest.tsv`, `metab_feature_metadata.tsv`) from the
six raw files.

## Integrity check

If you obtain the same files we used, put a `SHA256SUMS.txt` (sha256 + two spaces + file name,
one per line) in `data/raw/` and the ingestion step will verify it before any analysis runs.
