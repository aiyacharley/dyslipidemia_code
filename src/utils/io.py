"""Single entry point for reading every input of the re-analysis.

ALL downstream scripts must obtain data through this module. No script may
call ``pandas.read_csv`` on a raw file directly: that is how sample-ordering
and sample-set drift creeps in.

Conventions enforced here
-------------------------
* Sample identifier: the metadata ``SampleID`` string (``FCTJ_XXXXXX``). It is
  the index of every returned feature table and of the metadata frame.
* Feature tables are returned **samples x features** (rows = the 122 cohort
  samples in canonical metadata order, columns = features). Use
  ``.T`` when an algorithm wants features x samples.
* The canonical cohort is the 122 samples present in ``metadata.txt``.
  Metabolomics files contain 331 sample columns (the wider parent cohort);
  only the 122 are kept, and the drop is logged.
* Types: identifiers and group labels stay ``category``/``str``; every other
  metadata column is coerced to float. Unparseable non-empty cells raise.
* Missing values: empty strings become ``NaN``. Nothing is imputed here --
  imputation belongs to the analysis step that owns the missing-data policy.
* Abundance matrices are NEVER renormalised or filtered here unless the caller
  explicitly asks for it (``min_prevalence=``, ``renormalise=``). Filtering is
  an analysis decision and must be visible in the calling script.

Reference: docs/data_dictionary.md documents every column.
"""

from __future__ import annotations

import csv
import functools
import hashlib
import re
from pathlib import Path
from typing import Iterable, Literal, Sequence

import numpy as np
import pandas as pd

try:  # package import (normal use: scripts add src/ to sys.path)
    from .paths import CHECKSUMMED_INPUTS, PROCESSED_FILES, RAW_FILES, SHA256_MANIFEST, rel
except ImportError:  # direct execution: python src/utils/io.py
    from paths import CHECKSUMMED_INPUTS, PROCESSED_FILES, RAW_FILES, SHA256_MANIFEST, rel

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
#: The expected number of participants. Any deviation is a hard error.
EXPECTED_N_SAMPLES = 122

#: Sample-ID pattern seen in every source file.
SAMPLE_ID_PATTERN = re.compile(r"^FCTJ_[A-Za-z0-9]+$")

#: Metadata columns that are NOT numeric.
ID_COLUMNS = ("SampleID",)
GROUP_COLUMNS = ("Group", "Group1", "Group2")

#: Levels of the three group variables, in report order.
GROUP_LEVELS = {
    "Group1": ["NL", "DL"],
    "Group2": ["ND", "DPN"],
    "Group": ["NLND", "NLDPN", "DLND", "DLDPN"],
}

#: Expected cell counts; used by utils/check_inputs.py.
EXPECTED_GROUP_COUNTS = {
    "Group1": {"NL": 78, "DL": 44},
    "Group2": {"ND": 61, "DPN": 61},
    "Group": {"NLND": 39, "NLDPN": 39, "DLND": 22, "DLDPN": 22},
}

#: Numeric severity score underlying Group2; ND means score <= cutoff.
SHI_SCORE_CUTOFF = 30

#: Metaphlan rank prefixes -> readable level names.
METAPHLAN_RANKS = {
    "k__": "kingdom",
    "p__": "phylum",
    "c__": "class",
    "o__": "order",
    "f__": "family",
    "g__": "genus",
    "s__": "species",
    "t__": "strain",
}
METAPHLAN_LEVEL_ORDER = [
    "kingdom", "phylum", "class", "order", "family", "genus", "species", "strain",
]
#: Number of ``__``-prefixed segments that identify each rank.
METAPHLAN_LEVEL_DEPTH = {name: i + 1 for i, name in enumerate(METAPHLAN_LEVEL_ORDER)}

#: Metabolomics annotation columns (everything before the QC/sample block).
METAB_ANNOTATION_COLUMNS = [
    "MS2.name", "MS2.score", "level", "MS1.name", "MS1.ppm", "rtmed", "mzmed", "type",
]

#: Prior-round preprocessing constants, recorded for provenance only. The
#: metabolomics layer is re-normalised from scratch in 03_metabolomics.
PRIOR_METAB_PSEUDOCOUNT_RULE = "min_positive_observation / 2"
PRIOR_METAB_MISSING_FILTER = 0.50   # drop features with >50% missing
PRIOR_PREVALENCE_FILTER = 0.10      # keep taxa/pathways present in >10% samples

#: CSV read options reproducing R's ``read.table(quote="", comment.char="")``.
_R_TSV_OPTS = dict(
    sep="\t",
    quotechar=None,
    quoting=csv.QUOTE_NONE,
    comment=None,
    keep_default_na=False,
    na_values=[""],
    low_memory=False,
)


def _strip_quotes(df: pd.DataFrame) -> pd.DataFrame:
    """Strip literal double quotes from index and column labels.

    The pathway tables ship 598 (stratified) + 38 (community) identifiers with
    literal ``"..."`` quoting (e.g. ``"7ALPHADEHYDROX-PWY: cholate
    degradation (bacteria, anaerobic)"``).  Because ``_R_TSV_OPTS`` disables
    quote processing to stay byte-faithful to R's ``read.table``, those quotes
    would otherwise survive as part of the label and break every ``endswith /
    startswith / split`` based classification downstream.  Stripping here is
    the semantic-correct canonical parse (verified: endswith('|unclassified')
    count goes 403 -> 439, closing the 18479-row census exactly).
    """
    df = df.copy()
    renamed = df.index.astype(str).str.strip().str.strip('"')
    df.index = renamed
    df.columns = [str(c).strip().strip('"') for c in df.columns]
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.strip().str.strip('"')
    return df


# --------------------------------------------------------------------------- #
# Integrity
# --------------------------------------------------------------------------- #
def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    """Streaming SHA256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_sha256_manifest(path: Path | None = None) -> dict[str, str]:
    """Parse ``SHA256SUMS.txt`` -> {filename: digest}."""
    path = Path(path or SHA256_MANIFEST)
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, _, name = line.partition("  ")
        if name:
            out[name.strip()] = digest.strip()
    return out


def verify_raw_inputs(strict: bool = True) -> pd.DataFrame:
    """Check every raw input against the SHA256 manifest.

    Returns a frame with one row per file: ``file, bytes, sha256, recorded,
    status``. With ``strict=True`` a mismatch (or a file absent from the
    manifest) raises ``RuntimeError``.
    """
    recorded = read_sha256_manifest()
    rows = []
    for path in CHECKSUMMED_INPUTS:
        if not path.is_file():
            rows.append(dict(file=path.name, bytes=0, sha256="", recorded="",
                             status="MISSING"))
            continue
        digest = sha256_of(path)
        rec = recorded.get(path.name, "")
        if not rec:
            status = "UNVERIFIED"
        elif rec == digest:
            status = "OK"
        else:
            status = "MISMATCH"
        rows.append(dict(file=path.name, bytes=path.stat().st_size,
                         sha256=digest, recorded=rec, status=status))
    report = pd.DataFrame(rows)
    if strict:
        bad = report[report["status"] != "OK"]
        if len(bad):
            detail = "\n".join(
                f"  {r.file}: {r.status}"
                + ("" if r.status == "UNVERIFIED"
                   else f"\n    expected {r.recorded or '(none)'}\n    actual   {r.sha256}")
                for r in bad.itertuples()
            )
            raise RuntimeError(
                "Raw input integrity check failed (regenerate with "
                "src/utils/check_inputs.py --write-manifest):\n" + detail
            )
    return report


# --------------------------------------------------------------------------- #
# Generic readers
# --------------------------------------------------------------------------- #
def _read_tsv(path: Path, usecols: Sequence[str] | None = None) -> pd.DataFrame:
    if not Path(path).is_file():
        raise FileNotFoundError(f"input file missing: {rel(path)}")
    df = pd.read_csv(path, usecols=list(usecols) if usecols else None, **_R_TSV_OPTS)
    return _strip_quotes(df)


def _check_sample_ids(ids: Iterable[str], source: str) -> list[str]:
    ids = list(ids)
    if len(ids) != len(set(ids)):
        dup = pd.Series(ids)[lambda s: s.duplicated()].unique().tolist()
        raise ValueError(f"{source}: duplicated sample IDs {dup[:5]}")
    bad = [i for i in ids if not SAMPLE_ID_PATTERN.match(str(i))]
    if bad:
        raise ValueError(f"{source}: malformed sample IDs {bad[:5]}")
    return ids


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=1)
def raw_metadata() -> pd.DataFrame:
    """``metadata.txt`` exactly as stored (all columns as text, index=SampleID)."""
    df = _read_tsv(RAW_FILES["metadata"]).set_index("SampleID")
    _check_sample_ids(df.index, "metadata.txt")
    return df


@functools.lru_cache(maxsize=4)
def read_metadata(
    numeric: bool = True,
    add_derived: bool = True,
    ordered_categories: bool = True,
) -> pd.DataFrame:
    """Load the participant metadata.

    Parameters
    ----------
    numeric
        Coerce every non-identifier, non-group column with ``pd.to_numeric``.
        Cells that fail to parse raise ``ValueError`` listing the offenders.
    add_derived
        Append the audited derived columns documented in the data dictionary
        (``Shi_score_band``, ``DL_by_lipids``, ``n_lipid_criteria``,
        ``four_cell``).
    ordered_categories
        Give ``Group``/``Group1``/``Group2`` a fixed category order so that
        tables and figures never re-sort alphabetically.

    Returns
    -------
    DataFrame indexed by ``SampleID`` with :data:`EXPECTED_N_SAMPLES` rows.
    The frame is a fresh copy on each call; ``lru_cache`` caches the source.
    """
    df = raw_metadata().copy()

    if numeric:
        for col in df.columns:
            if col in ID_COLUMNS or col in GROUP_COLUMNS:
                continue
            coerced = pd.to_numeric(df[col], errors="coerce")
            bad = df[col].notna() & coerced.isna()
            if bad.any():
                raise ValueError(
                    f"metadata column {col!r} has non-numeric values: "
                    f"{df.loc[bad, col].unique()[:5].tolist()}"
                )
            df[col] = coerced.astype("float64")

    for col in GROUP_COLUMNS:
        if col not in df.columns:
            continue
        missing = set(df[col].unique()) - set(GROUP_LEVELS[col])
        if missing:
            raise ValueError(f"metadata column {col!r} has unexpected labels {missing}")
        df[col] = (pd.Categorical(df[col], categories=GROUP_LEVELS[col], ordered=True)
                   if ordered_categories else df[col].astype("category"))

    df.index.name = "SampleID"

    if add_derived:
        df = add_derived_columns(df)

    if len(df) != EXPECTED_N_SAMPLES:
        raise ValueError(f"metadata has {len(df)} samples, expected {EXPECTED_N_SAMPLES}")
    return df


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Append the audited derived variables (see the data dictionary).

    ``DL_by_lipids`` re-derives Group1 from the published lipid criteria
    (TC >= 5.2 OR TG >= 1.7 OR LDLC >= 3.4 OR HDLC < 1.0) so that every
    downstream script can prove Group1 was not taken on trust. Note that the
    definition admits lipid-lowering medication, which the metadata does not
    record -- a documented, unresolvable gap.
    """
    df = df.copy()
    need = ["TC", "TG", "LDLC", "HDLC"]
    if all(c in df.columns for c in need):
        crit = pd.DataFrame({
            "TC>=5.2": df["TC"] >= 5.2,
            "TG>=1.7": df["TG"] >= 1.7,
            "LDLC>=3.4": df["LDLC"] >= 3.4,
            "HDLC<1.0": df["HDLC"] < 1.0,
        })
        # A criterion can only be judged when its measurement exists.
        crit = crit.where(df[need].notna().values, other=False)
        df["n_lipid_criteria"] = crit.sum(axis=1).astype("int64")
        df["DL_by_lipids"] = pd.Categorical(
            np.where(df["n_lipid_criteria"] > 0, "DL", "NL"),
            categories=["NL", "DL"], ordered=True,
        )
    if "Shi_score" in df.columns:
        df["Shi_score_band"] = pd.Categorical(
            np.where(df["Shi_score"] >= SHI_SCORE_CUTOFF, "DPN", "ND"),
            categories=["ND", "DPN"], ordered=True,
        )
    if {"Group1", "Group2"}.issubset(df.columns):
        df["four_cell"] = pd.Categorical(
            df["Group1"].astype(str) + df["Group2"].astype(str),
            categories=GROUP_LEVELS["Group"], ordered=True,
        )
    return df


def analysis_samples() -> list[str]:
    """Canonical cohort sample order: the 122 metadata IDs, in file order."""
    return list(raw_metadata().index)


def sample_sheet() -> pd.DataFrame:
    """Tidy one-row-per-sample sheet used by every script and by QC output."""
    md = read_metadata()
    cols = [c for c in ("Group", "Group1", "Group2", "four_cell",
                        "Gender", "Age", "BMI", "Shi_score", "Shi_score_band")
            if c in md.columns]
    sheet = md[cols].copy()
    sheet.insert(0, "SampleID", sheet.index)
    sheet.insert(1, "row_order", np.arange(1, len(sheet) + 1))
    return sheet.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Alignment
# --------------------------------------------------------------------------- #
def align_samples(
    df: pd.DataFrame,
    samples: Sequence[str] | None = None,
    source: str = "frame",
    allow_extra: bool = False,
) -> pd.DataFrame:
    """Reindex a samples x features frame to the canonical cohort order.

    Raises if the frame is missing any canonical sample (silent dropping is how
    sample-selection bias enters an analysis). Extra samples are dropped unless
    ``allow_extra=True``.
    """
    samples = list(samples) if samples is not None else analysis_samples()
    missing = [s for s in samples if s not in df.index]
    extra = [s for s in df.index if s not in set(samples)]
    if missing:
        raise ValueError(f"{source}: missing {len(missing)} samples, e.g. {missing[:5]}")
    if extra and not allow_extra:
        raise ValueError(f"{source}: {len(extra)} unexpected samples, e.g. {extra[:5]}")
    return df.loc[samples]


# --------------------------------------------------------------------------- #
# Microbiome: taxonomic profiles
# --------------------------------------------------------------------------- #
def _read_profile_table(path: Path, value_name: str) -> pd.DataFrame:
    """Read a MetaPhlAn/HUMAnN wide table -> (features x samples) float frame."""
    df = _read_tsv(path)
    first = df.columns[0]
    df = df.rename(columns={first: value_name}).set_index(value_name)
    _check_sample_ids(df.columns, path.name)
    return df.apply(pd.to_numeric, errors="raise").astype("float64")


def metaphlan_full() -> pd.DataFrame:
    """All 803 MetaPhlAn rows (features x samples), unmodified abundances.

    Values are percent (0-100) per clade; rows are clade-specific and do NOT
    sum down the rank hierarchy.
    """
    return _read_profile_table(RAW_FILES["metaphlan"], "taxonomy")


def metaphlan_rank(level: Literal["kingdom", "phylum", "class", "order",
                                 "family", "genus", "species"] = "species",
                   samples: Sequence[str] | None = None) -> pd.DataFrame:
    """Return one taxonomic rank as samples x features.

    Column names are the terminal clade names (e.g. ``Akkermansia_muciniphila``);
    the full lineage is available from :func:`metaphlan_lineages`.
    """
    if level not in METAPHLAN_LEVEL_ORDER:
        raise ValueError(f"unknown rank {level!r}")
    tab = metaphlan_full()
    depth = METAPHLAN_LEVEL_DEPTH[level]
    n_segments = tab.index.to_series().str.count(r"\|") + 1
    # A row belongs to *level* when it has exactly `depth` segments and the
    # deepest one carries the matching rank prefix (e.g. s__).
    prefix = [k for k, v in METAPHLAN_RANKS.items() if v == level][0]
    terminal = tab.index.to_series().str.rsplit("|", n=1).str[-1]
    keep = (n_segments.to_numpy() == depth) & terminal.str.startswith(prefix).to_numpy()
    sub = tab.loc[keep]
    if sub.empty:
        raise ValueError(f"no rows at rank {level!r}")
    sub = sub.copy()
    sub.index = [i.rsplit("|", 1)[-1].split("__", 1)[-1] for i in sub.index]
    if sub.index.duplicated().any():
        dup = sub.index[sub.index.duplicated()].unique().tolist()
        raise ValueError(f"rank {level!r} has duplicated terminal names: {dup[:5]}")
    sub.index.name = level
    out = align_samples(sub.T, samples, source=f"metaphlan[{level}]")
    out.attrs["level"] = level
    out.attrs["unit"] = "percent of community (clade-specific)"
    out.attrs["source_file"] = rel(RAW_FILES["metaphlan"])
    return out


def metaphlan_lineages() -> pd.DataFrame:
    """Mapping table: terminal name -> full rank path, rank, n_segments."""
    tab = metaphlan_full()
    paths = tab.index.to_series()
    rows = []
    for path in paths:
        segs = path.split("|")
        rows.append(dict(
            lineage=path,
            terminal=segs[-1].split("__", 1)[-1],
            n_segments=len(segs),
            rank=METAPHLAN_RANKS.get(segs[-1][:3], "unknown"),
            kingdom=segs[0].split("__", 1)[-1],
            phylum=segs[1].split("__", 1)[-1] if len(segs) > 1 else "",
            genus=segs[5].split("__", 1)[-1] if len(segs) > 5 else "",
        ))
    return pd.DataFrame(rows)


def read_species(samples: Sequence[str] | None = None,
                 min_prevalence: float | None = None) -> pd.DataFrame:
    """Species-level relative abundances (percent), samples x species."""
    out = metaphlan_rank("species", samples)
    if min_prevalence is not None:
        out = filter_prevalence(out, min_prevalence)
    return out


def filter_prevalence(df: pd.DataFrame, min_prevalence: float,
                      axis: str = "samples") -> pd.DataFrame:
    """Keep features observed (value > 0) in strictly more than *min_prevalence*.

    Mirrors the prior round's rule (``rowSums(x > 0)/n > 10%``) so the two
    rounds are comparable, but the threshold used here is always the caller's.
    """
    if not 0 <= min_prevalence < 1:
        raise ValueError("min_prevalence is a fraction in [0, 1)")
    prev = (df > 0).mean(axis=0)
    kept = df.loc[:, prev > min_prevalence]
    kept.attrs.update(df.attrs)
    kept.attrs["n_features_before_prevalence"] = int(df.shape[1])
    kept.attrs["min_prevalence"] = float(min_prevalence)
    return kept


# --------------------------------------------------------------------------- #
# Microbiome: pathways
# --------------------------------------------------------------------------- #
def pathways_unstratified(samples: Sequence[str] | None = None,
                          min_prevalence: float | None = None) -> pd.DataFrame:
    """HUMAnN/MetaCyc community-level pathway abundances, samples x pathways.

    Column names keep HUMAnN's ``ID: description`` form.
    """
    tab = _read_profile_table(RAW_FILES["pathways_unstratified"], "Pathway")
    out = align_samples(tab.T, samples, source="pathabundance_relab_unstratified")
    out.attrs["unit"] = "relative abundance (community total sums to 1)"
    out.attrs["source_file"] = rel(RAW_FILES["pathways_unstratified"])
    if min_prevalence is not None:
        out = filter_prevalence(out, min_prevalence)
    return out


def pathways_stratified(samples: Sequence[str] | None = None,
                        drop_unclassified: bool = True) -> pd.DataFrame:
    """Taxon-stratified pathway abundances, samples x ``pathway|g__G.s__S`` rows.

    Only the 18,005 genuinely stratified rows are returned: the 474 community
    rows that HUMAnN repeats inside this file are dropped, so this frame never
    silently mixes the two resolutions. Note the file is NOT renormalised --
    per sample these rows sum to ~0.29-0.66, i.e. the missing remainder is the
    fraction HUMAnN could not assign to a taxon. Treat them as *components* of
    the community value, never as a closed composition.
    """
    tab = _read_profile_table(RAW_FILES["pathways_stratified"], "Pathway")
    is_stratified = tab.index.str.contains("|", regex=False)
    sub = tab.loc[is_stratified]
    if drop_unclassified:
        sub = sub.loc[~sub.index.str.endswith("|unclassified")]
    out = align_samples(sub.T, samples, source="pathabundance_relab_stratified")
    out.attrs["unit"] = "relative abundance (not renormalised; see docstring)"
    out.attrs["source_file"] = rel(RAW_FILES["pathways_stratified"])
    out.attrs["n_rows_dropped_unclassified"] = (
        int(is_stratified.sum() - len(sub)) if drop_unclassified else 0
    )
    return out


def split_stratified_index(index: Iterable[str]) -> pd.DataFrame:
    """Split ``pathway|taxon`` strings into ``pathway, pathway_id, taxon, genus, species``."""
    rows = []
    for key in index:
        pathway, _, taxon = str(key).rpartition("|")
        pid = pathway.split(":")[0].strip()
        genus = species = ""
        if taxon:
            parts = taxon.split(".")
            for p in parts:
                if p.startswith("g__"):
                    genus = p[3:]
                elif p.startswith("s__"):
                    species = p[3:]
        rows.append(dict(key=key, pathway=pathway, pathway_id=pid,
                         taxon=taxon, genus=genus, species=species))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Metabolomics
# --------------------------------------------------------------------------- #
def _read_metab_raw(mode: Literal["POS", "NEG"]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read one ionisation mode -> (annotation frame, QC+sample intensity frame)."""
    key = "metab_pos" if mode == "POS" else "metab_neg"
    df = _read_tsv(RAW_FILES[key])
    missing = [c for c in METAB_ANNOTATION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{RAW_FILES[key].name}: missing annotation columns {missing}")
    ann = df[METAB_ANNOTATION_COLUMNS].copy()
    rest = df.drop(columns=METAB_ANNOTATION_COLUMNS)
    qc_cols = [c for c in rest.columns if re.fullmatch(r"QC\d+", str(c))]
    sample_cols = [c for c in rest.columns if c not in qc_cols]
    _check_sample_ids(sample_cols, RAW_FILES[key].name)
    unknown = [c for c in rest.columns if c not in qc_cols and c not in sample_cols]
    if unknown:
        raise ValueError(f"{RAW_FILES[key].name}: unclassified columns {unknown[:5]}")
    ann.index = pd.Index([f"{n}_{mode}" for n in ann["MS2.name"]], name="feature_id")
    intensities = rest[qc_cols + sample_cols].apply(pd.to_numeric, errors="raise")
    intensities.index = ann.index
    intensities.attrs["mode"] = mode
    intensities.attrs["qc_columns"] = qc_cols
    intensities.attrs["all_sample_columns"] = sample_cols
    return ann, intensities.astype("float64")


def metabolite_annotation(mode: Literal["POS", "NEG", "both"] = "both") -> pd.DataFrame:
    """MS2 annotation table for one or both ionisation modes.

    Index is ``<MS2.name>_<MODE>``; contains ``mode``, ``ms2_name``,
    ``ms2_score``, ``level``, ``ms1_ppm``, ``rtmed``, ``mzmed``, ``type``.
    """
    modes = ["POS", "NEG"] if mode == "both" else [mode]
    frames = []
    for m in modes:
        ann, _ = _read_metab_raw(m)
        a = ann.rename(columns={
            "MS2.name": "ms2_name", "MS2.score": "ms2_score", "level": "level",
            "MS1.name": "ms1_name", "MS1.ppm": "ms1_ppm", "rtmed": "rtmed",
            "mzmed": "mzmed", "type": "type",
        })
        a.insert(0, "mode", m)
        frames.append(a)
    out = pd.concat(frames, axis=0)
    out.index.name = "feature_id"
    return out


def metabolite_intensities(
    mode: Literal["POS", "NEG"] = "POS",
    samples: Sequence[str] | None = None,
    include_qc: bool = False,
) -> pd.DataFrame:
    """Raw MS1 intensities, samples x metabolite features, cohort-subset only.

    The source files carry 331 sample columns from the wider parent cohort;
    only the 122 cohort samples are kept. QC columns are available on request
    via *include_qc* (they are useful for batch/drift diagnostics).
    """
    _, inten = _read_metab_raw(mode)
    qc_cols = inten.attrs["qc_columns"]
    cohort = list(samples) if samples is not None else analysis_samples()
    missing = [s for s in cohort if s not in inten.columns]
    if missing:
        raise ValueError(f"metab {mode}: cohort samples absent from file: {missing[:5]}")
    out = inten.loc[:, cohort].T
    out.index.name = "SampleID"
    out.attrs["mode"] = mode
    out.attrs["unit"] = "raw MS1 intensity (arbitrary units)"
    out.attrs["n_samples_dropped"] = len(inten.columns) - len(qc_cols) - len(cohort)
    if include_qc:
        out.attrs["qc"] = inten[qc_cols].copy()
    return out


def read_metabolites(mode: Literal["POS", "NEG"] = "POS",
                     samples: Sequence[str] | None = None,
                     drop_features: bool = True) -> pd.DataFrame:
    """Metabolite intensities prepared for analysis (log2 + quantile).

    This is a *preprocessing* helper, not a read: it applies the two steps that
    are fixed by the protocol (pseudo-count log2, then quantile normalisation
    across samples) and nothing else. Feature filtering, batch adjustment and
    scaling are left to 03_metabolomics so that they can be varied in
    sensitivity analyses.

    The pseudo-count is ``min(positive value)/2`` per mode, as in the prior
    round; features that are all-zero (``drop_features=True``) are removed
    because the pseudo-count is undefined for them.
    """
    inten = metabolite_intensities(mode, samples)
    x = inten.to_numpy(dtype=float)
    if drop_features:
        keep = (x > 0).any(axis=0)
        inten = inten.loc[:, keep]
        x = x[:, keep]
    positive = x[x > 0]
    pseudo = (positive.min() / 2) if positive.size else 1.0
    logged = np.log2(x + pseudo)
    normed = pd.DataFrame(
        _quantile_normalise(logged), index=inten.index, columns=inten.columns
    )
    normed.index.name = "SampleID"
    normed.attrs.update(inten.attrs)
    normed.attrs["transform"] = f"log2(x + {pseudo:.6g}) then quantile normalisation"
    normed.attrs["pseudocount"] = float(pseudo)
    return normed


def _quantile_normalise(mat: np.ndarray) -> np.ndarray:
    """Column-wise quantile normalisation (samples in rows, features in columns)."""
    if mat.size == 0:
        return mat
    order = np.argsort(mat, axis=0, kind="mergesort")
    ranks = np.empty_like(order)
    cols = np.arange(mat.shape[1])
    ranks[order, cols] = np.arange(mat.shape[0])[:, None]
    means = np.sort(mat, axis=0).mean(axis=1)
    return means[ranks]


def cohort_metab_sample_columns() -> dict[str, list[str]]:
    """Which sample columns each metabolomics file carries (cohort vs parent)."""
    info = {}
    cohort = set(analysis_samples())
    for mode in ("POS", "NEG"):
        _, inten = _read_metab_raw(mode)
        cols = inten.attrs["all_sample_columns"]
        info[mode] = dict(
            n_total=len(cols),
            n_cohort=sum(c in cohort for c in cols),
            n_parent_only=sum(c not in cohort for c in cols),
            n_cohort_missing=len(cohort - set(cols)),
        )
    return info


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def input_inventory() -> pd.DataFrame:
    """One row per raw input: role, shape, checksum status, source path."""
    rows = []
    recorded = read_sha256_manifest()
    for role, path in RAW_FILES.items():
        row = dict(role=role, file=path.name, relpath=rel(path),
                   bytes=path.stat().st_size if path.is_file() else 0,
                   sha256=sha256_of(path) if path.is_file() else "",
                   manifest_status="OK" if recorded.get(path.name) ==
                   (sha256_of(path) if path.is_file() else None) else "CHECK")
        rows.append(row)
    return pd.DataFrame(rows)


def write_processed_exports(verbose: bool = True) -> dict[str, Path]:
    """Materialise the canonical tidy exports under ``data/processed/``.

    Downstream scripts may read these directly (they are byte-identical to what
    the loaders return), but the loaders remain the contract: if an export and
    a loader ever disagree, the loader wins and the export is regenerated.
    """
    written: dict[str, Path] = {}

    def _w(frame: pd.DataFrame, key: str, index: bool = True, **kw) -> None:
        path = PROCESSED_FILES[key]
        frame.to_csv(path, sep="\t", index=index, **kw)
        written[key] = path
        if verbose:
            print(f"[io] wrote {rel(path)}  {frame.shape[0]}x{frame.shape[1]}")

    _w(sample_sheet(), "sample_sheet", index=False)
    _w(read_metadata(), "metadata")
    _w(read_species(), "species")
    _w(pathways_unstratified(), "pathways")
    _w(metabolite_intensities("POS"), "metab_pos")
    _w(metabolite_intensities("NEG"), "metab_neg")
    _w(metabolite_annotation("both"), "metab_features")

    manifest = pd.DataFrame([
        dict(layer="species", n_features=read_species().shape[1], n_samples=EXPECTED_N_SAMPLES),
        dict(layer="pathways_unstratified", n_features=pathways_unstratified().shape[1],
             n_samples=EXPECTED_N_SAMPLES),
        dict(layer="metabolomics_POS", n_features=metabolite_intensities("POS").shape[1],
             n_samples=EXPECTED_N_SAMPLES),
        dict(layer="metabolomics_NEG", n_features=metabolite_intensities("NEG").shape[1],
             n_samples=EXPECTED_N_SAMPLES),
    ])
    _w(manifest, "feature_manifest", index=False)
    return written


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    md = read_metadata()
    print(f"metadata            : {md.shape[0]} samples x {md.shape[1]} columns")
    print(f"Group1              : {md['Group1'].value_counts().to_dict()}")
    print(f"Group2              : {md['Group2'].value_counts().to_dict()}")
    print(f"species             : {read_species().shape}")
    print(f"pathways            : {pathways_unstratified().shape}")
    print(f"metab POS (cohort)  : {metabolite_intensities('POS').shape}")
    print(f"metab NEG (cohort)  : {metabolite_intensities('NEG').shape}")
    print(verify_raw_inputs(strict=False).to_string(index=False))
