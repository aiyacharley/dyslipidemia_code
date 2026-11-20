"""Path resolution for the released pipeline.

Every script locates its inputs and outputs through this module, so the whole
repository can be cloned anywhere and run from the command line.

Layout expected (all directories except ``data/raw`` are created on demand)::

    <repo root>/
      data/raw/            read-only input files (not distributed here, see data/README.md)
      data/processed/      unified machine-readable exports built from data/raw
      metadata/            code books and variable labels
      src/                 this code (utils/, phenotype/, microbiome/, ...)
      outputs/             every numeric result, QC table and run ledger
      figures/             figure PDFs, one directory per figure
      docs/                pipeline notes, output map, number trace
      manuscript/          manuscript-facing tables (optional)

The root is taken from the ``LIPID_ROOT`` environment variable when set,
otherwise it is the nearest ancestor of this file that contains ``src/utils``.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_PACKAGE = "lipid2026"


def project_root(start: os.PathLike | str | None = None) -> Path:
    """Return the repository root (``LIPID_ROOT`` wins if it is a directory)."""
    env = os.environ.get("LIPID_ROOT")
    if env:
        p = Path(env).expanduser().resolve()
        if p.is_dir():
            return p
        raise FileNotFoundError(f"LIPID_ROOT does not exist: {p}")

    anchor = Path(start).resolve() if start is not None else Path(__file__).resolve()
    for cand in [anchor, *anchor.parents]:
        if (cand / "src" / "utils").is_dir():
            return cand
    return Path.cwd().resolve()


ROOT: Path = project_root()

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_DIR = ROOT / "metadata"
SCRIPTS_DIR = ROOT / "src"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = ROOT / "figures"
DOCS_DIR = ROOT / "docs"
MANUSCRIPT_DIR = ROOT / "manuscript"

OUTPUT_SUBDIRS = {
    "qc": OUTPUT_DIR / "00_qc",
    "phenotype": OUTPUT_DIR / "01_phenotype",
    "microbiome": OUTPUT_DIR / "02_microbiome",
    "metabolomics": OUTPUT_DIR / "03_metabolomics",
    "integration": OUTPUT_DIR / "04_integration",
    "review": OUTPUT_DIR / "05_review_response",
    "repro": OUTPUT_DIR / "99_repro",
}

SCRIPT_SUBDIRS = {
    "phenotype": SCRIPTS_DIR / "phenotype",
    "microbiome": SCRIPTS_DIR / "microbiome",
    "metabolomics": SCRIPTS_DIR / "metabolomics",
    "integration": SCRIPTS_DIR / "integration",
    "figures": SCRIPTS_DIR / "figures",
    "utils": SCRIPTS_DIR / "utils",
    "R": SCRIPTS_DIR / "R",
}

RAW_FILES = {
    "metadata": RAW_DIR / "metadata.txt",
    "metaphlan": RAW_DIR / "metaphlan_taxonomic_profiles.tsv",
    "pathways_unstratified": RAW_DIR / "pathabundance_relab_unstratified.txt",
    "pathways_stratified": RAW_DIR / "pathabundance_relab.tsv",
    "metab_pos": RAW_DIR / "LC_POS_filtered_data_clean.txt",
    "metab_neg": RAW_DIR / "LC_NEG_filtered_data_clean.txt",
}

CHECKSUMMED_INPUTS = tuple(RAW_FILES.values())
SHA256_MANIFEST = RAW_DIR / "SHA256SUMS.txt"

PROCESSED_FILES = {
    "metadata": PROCESSED_DIR / "metadata_analysis_ready.tsv",
    "sample_sheet": PROCESSED_DIR / "sample_sheet.tsv",
    "species": PROCESSED_DIR / "features_species.tsv",
    "pathways": PROCESSED_DIR / "features_pathways_unstratified.tsv",
    "metab_pos": PROCESSED_DIR / "features_metab_POS.tsv",
    "metab_neg": PROCESSED_DIR / "features_metab_NEG.tsv",
    "metab_features": PROCESSED_DIR / "metab_feature_metadata.tsv",
    "feature_manifest": PROCESSED_DIR / "feature_manifest.tsv",
}

ALL_DIRS = (
    RAW_DIR,
    PROCESSED_DIR,
    METADATA_DIR,
    *SCRIPT_SUBDIRS.values(),
    *OUTPUT_SUBDIRS.values(),
    FIGURE_DIR,
    DOCS_DIR,
    MANUSCRIPT_DIR,
)


def ensure_dirs(verbose: bool = False) -> list[Path]:
    created = []
    for d in ALL_DIRS:
        if not d.is_dir():
            d.mkdir(parents=True, exist_ok=True)
            created.append(d)
            if verbose:
                print(f"[paths] created {d}")
    return created


def figure_dir(number: int | str, create: bool = True) -> Path:
    name = f"Figure{number}" if str(number).isdigit() else str(number)
    d = FIGURE_DIR / name
    if create:
        (d / "panels").mkdir(parents=True, exist_ok=True)
    return d


def out(*parts: str, layer: str | None = None, subdir: str | None = None) -> Path:
    if layer is None:
        base = OUTPUT_DIR
    else:
        try:
            base = OUTPUT_SUBDIRS[layer]
        except KeyError:
            raise KeyError(f"unknown output layer {layer!r}; "
                           f"expected one of {sorted(OUTPUT_SUBDIRS)}") from None
    p = base.joinpath(*(str(x) for x in parts))
    if subdir:
        p = base / subdir / p.relative_to(base)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def rel(p: os.PathLike | str) -> str:
    p = Path(p).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


if __name__ == "__main__":  # pragma: no cover
    print(f"project root : {ROOT}")
    print(f"raw dir      : {RAW_DIR}")
    missing = [p.name for p in CHECKSUMMED_INPUTS if not p.is_file()]
    print(f"missing raw  : {missing if missing else 'none'}")
