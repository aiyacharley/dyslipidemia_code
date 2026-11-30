# Code for: plasma ether-lipid composition and the TG/HDL-C axis in dyslipidaemia

Analysis code for the manuscript

> *Plasma ether-lipid composition is specifically associated with the TG/HDL-C axis in
> dyslipidaemia: a multi-omics analysis with built-in analytical validation*

The repository contains the analysis pipeline behind every number, table and figure: raw-file
ingestion, the pre-specified decision-gate system, the multi-omics layers, the power / minimum
detectable effect (MDE) machinery, the permutation-resolution audit, the recomputations
performed in response to peer review, and the figure and supplementary-table builders.

It does **not** contain participant data. See [data/README.md](data/README.md) for the input
files the pipeline expects and for how the deposited data map onto them.

## What the pipeline does

| Layer | Directory | What it produces |
|---|---|---|
| ingestion / QC | `src/utils/` | validated inputs, unified sample×feature exports, checksum and run ledgers |
| phenotype | `src/phenotype/` | cohort/design tables, covariate balance, dampness (syndrome-score) analyses, hepatic axis |
| microbiome | `src/microbiome/` | compositional handling, differential abundance (ANCOM-BC2 / MaAsLin2 / ALDEx2), diversity, functional redundancy |
| metabolomics | `src/metabolomics/` | QC and annotation honesty, CLR/limma/PLS-DA, the ether-lipid axis, rank enrichment, stability |
| integration | `src/integration/` | cross-layer scan, dampness interaction and its artefact checks, permutation-resolution audit, power/MDE, redundancy independence |
| review recomputation | `src/review/` | the B1–B19 recomputations that answer the third-party review, each with its own run ledger |
| independent verification | `src/verification/` | stand-alone re-derivations of the headline ether-lipid numbers |
| figures | `src/figures/` | Figures 1–5 and S1–S5 as 170 mm vector PDFs, plus the figure self-tests |
| supplementary | `src/supplementary/` | the S1–S14 supplementary table package and its SHA-256 manifest |
| R helpers | `src/R/` | differential abundance, beta diversity, low-sum sensitivity, covariate decomposition, stats cross-validation |

## Quick start

```bash
git clone <this repository>
cd dyslipidemia_code_release
python -m pip install -r requirements.txt      # Python >= 3.10
# put the input files into data/raw/ (see data/README.md), then:
python check_setup.py                          # dependencies + inputs present?
python src/utils/check_inputs.py --init-dirs   # create the output tree
```

Then run the stages in the order given in [docs/PIPELINE.md](docs/PIPELINE.md).
Every script is runnable on its own and writes into `outputs/<layer>/...`; the path
convention is centralised in `src/utils/paths.py` (override the repository root with the
`LIPID_ROOT` environment variable if needed).

## Reproducibility notes

- **Results, not data.** The pipeline is deterministic given `data/raw/`: every stochastic
  step sets an explicit seed and writes it into a run ledger under `outputs/99_repro/`.
- **Number traceability.** `docs/number_trace.tsv` maps each number reported in the
  manuscript to the file, column and run record that produced it.
- **Permutation budget.** Analyses that report permutation p-values also report the
  resolution floor (`B >= m/alpha`) and flag families that exceed it, in
  `outputs/.../permutation_resolution_audit.tsv`.
- **No absolute paths.** All locations come from `src/utils/paths.py`.
- **R layers** are optional and documented at the top of each `.R` file
  (`ANCOMBC`, `limma`, `ropls`, `vegan`).

## Data and code availability

- **Code (this repository):** the analysis pipeline, the pre-specified protocol, its
  amendment log, the run ledgers and the claim-to-source map, under the MIT licence.
- **Data:** participant-level clinical records and the raw shotgun-metagenomic and
  plasma LC-MS datasets are **not publicly available in an open repository**. They carry confidential
  participant information and human-derived sequence data, and any provision of the
  latter to a third party is governed by the Regulations of the People's Republic of
  China on the Administration of Human Genetic Resources. They are available from the
  corresponding author on reasonable request for research collaboration, subject to
  approval by the Human Research Ethics Committee of Guangdong Provincial Hospital of
  Chinese Medicine and a written data-use agreement; see the Data Availability Statement
  of the manuscript.
- The processed species, pathway and metabolomics tables that underpin every reported
  value accompany the paper as its Supplementary Materials.

## Repository layout

```
├── src/            analysis code (see table above)
├── data/README.md  the input files the pipeline expects
├── docs/           PIPELINE.md (run order) · OUTPUT_MAP.md (manuscript -> script) · number_trace.tsv
├── check_setup.py  pre-flight check
├── requirements.txt
├── MANIFEST.tsv    every released file, its layer and its purpose
└── EXCLUDED.md     what was deliberately left out, and why
```

## License

MIT — see [LICENSE](LICENSE). You are free to reuse, modify and redistribute the code
provided the copyright notice is retained. Please cite the manuscript, not this
repository, for the science.

## Contact

Correspondence about the code: Jiaming Yuan (yjmbeifen@126.com) and Yanmin Liu
(liuym@gzucm.edu.cn). Please cite the manuscript, not this repository, for the science.
