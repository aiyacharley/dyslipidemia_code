# What is not in this repository, and why

| Left out | Why |
|---|---|
| Participant data (`data/raw/*`) | Not redistributable here; released through the study data deposit described in the manuscript. `data/README.md` lists exactly the six files the code expects and their shapes. |
| Compiled `.pyc` files, `__pycache__/` | Build artefacts. |
| Journal-level literature/annotation scrapers | One-off metadata retrieval for the cover letter and the journal-selection step; unrelated to the analysis, and they contain journal-specific notes. |
| Reference-manager build scripts | They operate on an internal `.bib` file that belongs to the manuscript, not to the analysis. |
| One-off repair scripts for the internal provenance ledger | They edited internal documentation, not results; they contain no analysis logic. |
| Manuscript/submission builders (docx, cover letter, submission checks) | They contain author contact details and journal-specific text; they are not part of the analysis. |
| Internal design memos, protocol documents, review correspondence, manuscript drafts | Project records, not code; see the manuscript and its supplements. |
| Generated figures, tables and outputs (`figures/*/`, `outputs/`) | Reproducible from the code plus the inputs; keeping them out avoids stale artefacts being mistaken for results. |

The `src/verification/` and `src/review/` layers are kept deliberately: they are the code
behind the numbers that answer reviewers, and they are written to be re-runnable without
touching the confirmatory outputs.
