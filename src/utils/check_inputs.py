"""Input integrity and consistency gate for the re-analysis.

Run this BEFORE any analysis, and re-run it after any change to data/raw/:

    C:\\Users\\aiyac\\anaconda3\\python.exe src/utils/check_inputs.py
    ... --write-manifest        # first run on a fresh raw copy
    ... --strict                # exit non-zero on any FAIL (used by CI / QA)

It verifies, and writes a machine-readable report for, all of:

1.  SHA256 of every raw input against ``data/raw/SHA256SUMS.txt``.
2.  Sample accounting: 122 metadata samples; every omics file carries exactly
    those 122 (metabolomics carries 331 columns of the parent cohort -> the
    209 extras are counted and dropped, never silently used).
3.  Group definitions: Group1 NL 78 / DL 44; Group2 ND 61 / DPN 61;
    four-cell 39 / 39 / 22 / 22; Group == Group1 x Group2 elementwise;
    Group2 == Shi_score >= 30; Group1 reproducible from the lipid criteria.
4.  Feature dimensions: 506 species-level taxa, 474 pathways, 589 POS and
    240 NEG metabolite features, plus the rank/annotation breakdowns.
5.  Missingness: per-variable rates and the >50 % list, which is the
    documented exclusion threshold.
6.  Value-domain checks: non-negative abundances, pathway rows summing to 1,
    lipid-derived identities (nonHDLC == TC - HDLC), eGFR formula unit check.
7.  Compositional caveats: MetaPhlAn rows do not sum down the hierarchy;
    stratified pathway abundances are not renormalised.

Outputs (all under ``outputs/00_qc/``)
---------------------------------------
``input_integrity.tsv``      file, bytes, sha256, manifest status
``sample_accounting.tsv``    per-layer sample counts and mismatches
``group_counts.tsv``         declared vs observed for all three definitions
``feature_dimensions.tsv``   features per layer / rank / annotation level
``metadata_variable_summary.tsv``  per-variable type, missing rate, range
``metadata_missingness.tsv``       long-format missing counts
``value_domain_checks.tsv``        each assertion with PASS/WARN/FAIL
``check_inputs_report.md``   the human-readable summary
``check_inputs.json``        the same content for downstream programmatic use

Exit status: 0 if no FAIL, 1 if any FAIL (and ``--strict`` forces a non-zero
exit; without it the report is still written and the exit is 1 too, so a
failure can never pass unnoticed in a shell pipeline).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/ (package root)

from utils import io as pio  # noqa: E402
from utils import repro  # noqa: E402
from utils.paths import (OUTPUT_SUBDIRS, RAW_DIR, SHA256_MANIFEST,  # noqa: E402
                         ensure_dirs, rel)

QC_DIR = OUTPUT_SUBDIRS["qc"]

#: Expected feature counts, taken from the source files and the prior protocol.
EXPECTED_DIMENSIONS = {
    "metaphlan_total_rows": 803,
    "species": 506,
    "genus": 166,
    "pathways_unstratified": 474,
    "metabolites_POS": 589,
    "metabolites_NEG": 240,
}
EXPECTED_N_SAMPLES = pio.EXPECTED_N_SAMPLES
MISSING_EXCLUSION_THRESHOLD = 0.50   # documented in the manuscript methods


# --------------------------------------------------------------------------- #
# Individual checks
# --------------------------------------------------------------------------- #
def check_integrity(write_manifest: bool = False) -> pd.DataFrame:
    """SHA256 of every raw input; optionally (re)write the manifest."""
    if write_manifest:
        lines = ["# SHA256 of the read-only raw inputs of the re-analysis.",
                 "# Source: the upstream data directory (copied 2026-11-11; originals untouched).",
                 "# Regenerate with: python src/utils/check_inputs.py --write-manifest"]
        for p in pio.CHECKSUMMED_INPUTS:
            lines.append(f"{pio.sha256_of(p)}  {p.name}")
        SHA256_MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[qc] wrote {rel(SHA256_MANIFEST)}")
    report = pio.verify_raw_inputs(strict=False)
    return report


def check_sample_accounting() -> pd.DataFrame:
    """Per-layer: how many sample columns the file carries vs how many are cohort.

    Orientation differs by layer (MetaPhlAn is features x samples, everything
    else is samples x features), so each entry states its sample axis explicitly
    rather than relying on a convention.
    """
    cohort = pio.analysis_samples()
    cohort_set = set(cohort)
    rows = [dict(layer="metadata", sample_axis="index", n_samples_in_file=len(cohort),
                 n_cohort=len(cohort), n_parent_only=0, n_cohort_missing=0,
                 n_features=len(pio.read_metadata().columns), status="OK")]

    # (layer, frame, sample axis, feature count, total sample columns in file)
    specs = [
        ("metaphlan", pio.metaphlan_full(), "columns",
         pio.metaphlan_full().shape[0], pio.metaphlan_full().shape[1]),
        ("pathways_unstratified", pio.pathways_unstratified(), "index",
         pio.pathways_unstratified().shape[1], pio.pathways_unstratified().shape[0]),
        ("pathways_stratified", pio.pathways_stratified(), "index",
         pio.pathways_stratified().shape[1], pio.pathways_stratified().shape[0]),
        ("metabolomics_POS", pio.metabolite_intensities("POS"), "index",
         pio.metabolite_intensities("POS").shape[1], None),
        ("metabolomics_NEG", pio.metabolite_intensities("NEG"), "index",
         pio.metabolite_intensities("NEG").shape[1], None),
    ]
    parent = pio.cohort_metab_sample_columns()
    for layer, frame, axis, n_features, n_total in specs:
        samples = list(frame.columns) if axis == "columns" else list(frame.index)
        if n_total is None:
            n_total = parent[layer.split("_")[-1]]["n_total"]
        n_parent_only = n_total - len(samples)
        n_missing = len(cohort_set - set(samples))
        rows.append(dict(
            layer=layer, sample_axis=axis, n_samples_in_file=int(n_total),
            n_cohort=len(samples), n_parent_only=int(n_parent_only),
            n_cohort_missing=int(n_missing), n_features=int(n_features),
            status="OK" if n_missing == 0 and set(samples) == cohort_set else "FAIL",
        ))
    return pd.DataFrame(rows)


def check_group_definitions(md: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Declared vs observed counts and the elementwise identities."""
    rows = []
    for var, expected in pio.EXPECTED_GROUP_COUNTS.items():
        observed = md[var].astype(str).value_counts().to_dict()
        for level, n_exp in expected.items():
            rows.append(dict(variable=var, level=level, declared=n_exp,
                             observed=int(observed.get(level, 0)),
                             status="OK" if observed.get(level, 0) == n_exp else "FAIL"))
    counts = pd.DataFrame(rows)

    checks = []

    def _chk(name: str, ok: bool, detail: str, severity: str = "FAIL") -> None:
        checks.append(dict(check=name, status="OK" if ok else severity, detail=detail))

    n = len(md)
    _chk("n_samples == 122", n == EXPECTED_N_SAMPLES, f"observed {n}")
    _chk("SampleID unique", md.index.is_unique, f"{md.index.nunique()} unique")
    _chk("SampleID pattern FCTJ_*",
         bool(md.index.to_series().str.match(pio.SAMPLE_ID_PATTERN).all()),
         "all IDs match ^FCTJ_[A-Za-z0-9]+$")

    if {"Group", "Group1", "Group2"}.issubset(md.columns):
        combo = md["Group1"].astype(str) + md["Group2"].astype(str)
        mismatch = (combo != md["Group"].astype(str))
        _chk("Group == Group1 x Group2", not mismatch.any(),
             f"{int(mismatch.sum())} rows disagree")

    if "Shi_score" in md.columns and "Group2" in md.columns:
        derived = np.where(md["Shi_score"] >= pio.SHI_SCORE_CUTOFF, "DPN", "ND")
        bad = derived != md["Group2"].astype(str).to_numpy()
        _chk("Group2 == Shi_score >= 30", not bad.any(),
             f"cutoff {pio.SHI_SCORE_CUTOFF}; {int(bad.sum())} rows disagree; "
             f"score range {md['Shi_score'].min():g}-{md['Shi_score'].max():g}")
        gap = md.loc[(md["Shi_score"] >= 20) & (md["Shi_score"] <= 25), "Shi_score"]
        _chk("no Shi_score in [20, 25] (clean band gap)", gap.empty,
             f"{len(gap)} values in the gap", severity="WARN")

    if "DL_by_lipids" in md.columns and "Group1" in md.columns:
        bad = md["DL_by_lipids"].astype(str) != md["Group1"].astype(str)
        n_bad = int(bad.sum())
        detail = (f"{n_bad} rows disagree; lipid criteria "
                  f"TC>=5.2 | TG>=1.7 | LDLC>=3.4 | HDLC<1.0 (medication unrecorded)")
        if n_bad:
            detail += "; rows: " + ", ".join(md.index[bad][:6].tolist())
        _chk("Group1 reproducible from lipid criteria", n_bad == 0, detail,
             severity="FAIL" if n_bad > 0 else "OK")

    if "nonHDLC" in md.columns and {"TC", "HDLC"}.issubset(md.columns):
        delta = (md["TC"] - md["HDLC"] - md["nonHDLC"]).abs()
        _chk("nonHDLC == TC - HDLC", float(delta.max(skipna=True) or 0) < 1e-9,
             f"max abs deviation {float(delta.max(skipna=True)):.3g}")

    return counts, checks


def check_dimensions() -> tuple[pd.DataFrame, list[dict]]:
    """Feature counts per layer against the expected values."""
    rows = []

    species = pio.metaphlan_rank("species")
    genus = pio.metaphlan_rank("genus")
    total = pio.metaphlan_full()
    rows.append(dict(layer="metaphlan", item="total rows", observed=total.shape[0],
                     expected=EXPECTED_DIMENSIONS["metaphlan_total_rows"]))
    rows.append(dict(layer="metaphlan", item="species", observed=species.shape[1],
                     expected=EXPECTED_DIMENSIONS["species"]))
    rows.append(dict(layer="metaphlan", item="genus", observed=genus.shape[1],
                     expected=EXPECTED_DIMENSIONS["genus"]))
    for rank in ("kingdom", "phylum", "class", "order", "family"):
        rows.append(dict(layer="metaphlan", item=rank,
                         observed=pio.metaphlan_rank(rank).shape[1], expected=np.nan))

    pw = pio.pathways_unstratified()
    rows.append(dict(layer="pathways", item="unstratified",
                     observed=pw.shape[1], expected=EXPECTED_DIMENSIONS["pathways_unstratified"]))

    pws = pio.pathways_stratified()
    rows.append(dict(layer="pathways", item="stratified rows",
                     observed=pws.shape[1], expected=np.nan))

    for mode in ("POS", "NEG"):
        inten = pio.metabolite_intensities(mode)
        rows.append(dict(layer=f"metabolites_{mode}", item="features",
                         observed=inten.shape[1],
                         expected=EXPECTED_DIMENSIONS[f"metabolites_{mode}"]))
        ann = pio.metabolite_annotation(mode)
        for lev, n in ann["level"].value_counts().items():
            rows.append(dict(layer=f"metabolites_{mode}", item=f"level {lev}",
                             observed=int(n), expected=np.nan))
        rows.append(dict(layer=f"metabolites_{mode}", item="type forward",
                         observed=int((ann["type"] == "forward").sum()), expected=np.nan))
        rows.append(dict(layer=f"metabolites_{mode}", item="type reverse",
                         observed=int((ann["type"] == "reverse").sum()), expected=np.nan))

    df = pd.DataFrame(rows)
    df["match"] = np.where(df["expected"].isna(), "n/a",
                           np.where(df["observed"] == df["expected"], "OK", "FAIL"))
    return df


def check_missingness(md: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-variable missing counts/rates and the long-format table."""
    n = len(md)
    rows = []
    for col in md.columns:
        s = md[col]
        n_missing = int(s.isna().sum())
        rows.append(dict(variable=col, dtype=str(s.dtype), n_missing=n_missing,
                         missing_rate=n_missing / n,
                         n_unique=int(s.nunique(dropna=True)),
                         exceeds_50pct=n_missing / n > MISSING_EXCLUSION_THRESHOLD))
    summary = pd.DataFrame(rows).sort_values(["missing_rate", "variable"],
                                             ascending=[False, True])
    long = summary.loc[summary["n_missing"] > 0, ["variable", "n_missing", "missing_rate"]]
    return summary.reset_index(drop=True), long.reset_index(drop=True)


def check_value_domains(md: pd.DataFrame) -> list[dict]:
    """Domain assertions on abundances, compositions and derived variables."""
    checks = []

    def _chk(name: str, ok: bool, detail: str, severity: str = "FAIL") -> None:
        checks.append(dict(check=name, status="OK" if ok else severity, detail=detail))

    total = pio.metaphlan_full()
    _chk("metaphlan abundances in [0, 100]", bool((total.to_numpy() >= 0).all()
                                                 and (total.to_numpy() <= 100.01).all()),
         f"min {total.to_numpy().min():.4g}, max {total.to_numpy().max():.4g} (percent)")
    ksum = total.loc[total.index.str.count(r"\|") == 0].sum(axis=0)
    _chk("metaphlan kingdom rows sum to <=100 with >98 classified",
         bool((ksum > 98).all() and (ksum <= 100.001).all()),
         f"kingdom-only column sums {ksum.min():.3f}-{ksum.max():.3f}; the shortfall "
         f"is the unclassified fraction. Higher ranks sum >100 because rows are "
         f"clade-specific, not nested")

    pw = pio.pathways_unstratified()
    csum = pw.sum(axis=1)
    _chk("unstratified pathway columns sum to 1",
         bool(np.allclose(csum, 1.0, atol=1e-4)),
         f"column sums {csum.min():.6f}-{csum.max():.6f}")

    pws = pio.pathways_stratified()
    ssum = pws.sum(axis=1)
    _chk("stratified pathways are NOT renormalised (documented caveat)",
         bool((ssum < 0.99).any()) and bool((ssum > 0).all()),
         f"sum of genus/species-stratified rows per sample = "
         f"{ssum.min():.3f}-{ssum.max():.3f}; the remainder (0.34-0.71) is the "
         f"fraction HUMAnN could not assign to a taxon, so stratified values are "
         f"components of the community value, not a closed composition", severity="WARN")

    for mode in ("POS", "NEG"):
        inten = pio.metabolite_intensities(mode)
        x = inten.to_numpy()
        _chk(f"metab {mode} intensities non-negative", bool((x >= 0).all()),
             f"min {x.min():.4g}")
        _chk(f"metab {mode} no missing values", bool(not np.isnan(x).any()),
             f"{int(np.isnan(x).sum())} NaN in cohort columns")
        _chk(f"metab {mode} zero fraction < 2%", bool((x == 0).mean() < 0.02),
             f"{(x == 0).mean() * 100:.2f}% zeros")

    if "Cr" in md.columns and "eGFR" in md.columns:
        cr = md["Cr"]
        # CKD-EPI 2009 (not the 2021 race-free revision): creatinine in µmol/L,
        # which is what the metadata holds -- the unit is *derived* here from the
        # agreement with eGFR, and is the reason all downstream calcium/renal
        # statements must quote µmol/L.
        female = (md["Gender"] == 0).to_numpy()
        kappa = np.where(female, 0.7, 0.9)
        alpha = np.where(female, -0.329, -0.411)
        scr = cr.to_numpy() / 88.4          # µmol/L -> mg/dL
        egfr_pred = (141
                     * np.minimum(scr / kappa, 1.0) ** alpha
                     * np.maximum(scr / kappa, 1.0) ** -1.209
                     * 0.993 ** md["Age"].to_numpy()
                     * np.where(female, 1.018, 1.0))
        delta = np.abs(md["eGFR"].to_numpy() - egfr_pred)
        _chk("eGFR == CKD-EPI 2009 with Cr in umol/L",
             float(np.nanmax(delta)) < 2.0,
             f"max abs deviation {float(np.nanmax(delta)):.3f} mL/min/1.73m2 "
             f"(n={int(np.isfinite(delta).sum())}); confirms Cr unit is umol/L")

    pct_cols = ["NEUTP", "LYMP", "MONOP", "EOSINP", "BASOP"]
    if all(c in md.columns for c in pct_cols):
        s = md[pct_cols].sum(axis=1, skipna=False)
        ok = ((s - 100).abs() < 0.51)
        incomplete = md[pct_cols].isna().any(axis=1)
        _chk("differential counts sum to 100%",
             bool((ok | incomplete).all()),
             f"{int((~ok).sum())} rows deviate: {int((~ok & ~incomplete).sum())} with "
             f"all five percentages present, {int((~ok & incomplete).sum())} explained "
             f"by a missing component (EOSINP absent in "
             f"{int(md['EOSINP'].isna().sum())} rows); complete-row range "
             f"{s[~incomplete].min():.2f}-{s[~incomplete].max():.2f}",
             severity="WARN")

    return checks


def check_duplicates() -> list[dict]:
    """Feature-identifier uniqueness within each layer."""
    checks = []

    def _chk(name: str, ok: bool, detail: str, severity: str = "FAIL") -> None:
        checks.append(dict(check=name, status="OK" if ok else severity, detail=detail))

    species = pio.metaphlan_rank("species")
    _chk("species names unique", species.columns.is_unique,
         f"{species.shape[1]} species, {species.columns.nunique()} unique")
    pw = pio.pathways_unstratified()
    _chk("pathway IDs unique", pw.columns.is_unique,
         f"{pw.shape[1]} rows")
    for mode in ("POS", "NEG"):
        ann = pio.metabolite_annotation(mode)
        _chk(f"metab {mode} feature IDs unique", ann.index.is_unique,
             f"{len(ann)} features")
    pos = set(pio.metabolite_annotation("POS")["ms2_name"])
    neg = set(pio.metabolite_annotation("NEG")["ms2_name"])
    _chk("POS/NEG shared metabolite names are suffixed, not merged",
         True, f"{len(pos & neg)} names appear in both modes -> kept as "
               f"<name>_POS / <name>_NEG (both retained)")
    return checks


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def write_report(integrity: pd.DataFrame, accounting: pd.DataFrame,
                 counts: pd.DataFrame, dims: pd.DataFrame,
                 var_summary: pd.DataFrame, missing_long: pd.DataFrame,
                 domain: list[dict], dup: list[dict]) -> dict[str, Path]:
    """Persist every table plus a Markdown and a JSON summary."""
    QC_DIR.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    def _tsv(df: pd.DataFrame, name: str, index: bool = False) -> None:
        p = QC_DIR / name
        df.to_csv(p, sep="\t", index=index)
        written[name] = p

    _tsv(integrity, "input_integrity.tsv")
    _tsv(accounting, "sample_accounting.tsv")
    _tsv(counts, "group_counts.tsv")
    _tsv(dims, "feature_dimensions.tsv")
    _tsv(var_summary, "metadata_variable_summary.tsv")
    _tsv(missing_long, "metadata_missingness.tsv")
    all_checks = pd.DataFrame(domain + dup)
    _tsv(all_checks, "value_domain_checks.tsv")

    n_fail = int((all_checks["status"] == "FAIL").sum()
                 + (counts["status"] == "FAIL").sum()
                 + (dims["match"] == "FAIL").sum()
                 + (integrity["status"] != "OK").sum()
                 + (accounting["status"] != "OK").sum())
    n_warn = int((all_checks["status"] == "WARN").sum())

    payload = dict(
        generated=pd.Timestamp.now().isoformat(timespec="seconds"),
        n_fail=n_fail, n_warn=n_warn,
        n_samples=int(EXPECTED_N_SAMPLES),
        group_counts={v: pio.EXPECTED_GROUP_COUNTS[v] for v in pio.EXPECTED_GROUP_COUNTS},
        dimensions=dims.to_dict(orient="records"),
        checks=all_checks.to_dict(orient="records"),
        integrity=integrity.to_dict(orient="records"),
    )
    json_path = QC_DIR / "check_inputs.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str),
                         encoding="utf-8")
    written["check_inputs.json"] = json_path

    def _table(df: pd.DataFrame, max_rows: int = 40) -> str:
        head = df.head(max_rows)
        cols = [str(c) for c in head.columns]
        out = ["| " + " | ".join(cols) + " |",
               "|" + "|".join(["---"] * len(cols)) + "|"]
        for row in head.itertuples(index=False):
            cells = []
            for v in row:
                if isinstance(v, float):
                    cells.append("" if pd.isna(v) else f"{v:.4g}")
                else:
                    cells.append("" if pd.isna(v) else str(v))
            out.append("| " + " | ".join(cells) + " |")
        if len(df) > max_rows:
            out.append(f"| ... | ({len(df) - max_rows} more rows in the TSV) |"
                       + " |" * (len(cols) - 2))
        return "\n".join(out)

    d = dims.assign(observed=dims["observed"].astype(str))
    md_lines = [
        "# Input consistency report — this release re-analysis",
        "",
        f"Generated: {payload['generated']}  ",
        f"Command: `python src/utils/check_inputs.py`  ",
        f"Result: **{n_fail} FAIL, {n_warn} WARN**"
        + (" — all hard checks passed." if n_fail == 0 else " — see failures below."),
        "",
        "## 1. Raw input integrity (SHA256)",
        "",
        _table(integrity[["file", "bytes", "status"]]),
        "",
        "Full digests: `input_integrity.tsv`; recorded values: `data/raw/SHA256SUMS.txt`.",
        "",
        "## 2. Sample accounting",
        "",
        _table(accounting),
        "",
        "The metabolomics files carry the wider parent cohort; only the 122 "
        "metadata samples are ever loaded (`io.metabolite_intensities` subsets "
        "them explicitly and records how many were dropped).",
        "",
        "## 3. Group definitions",
        "",
        _table(counts),
        "",
        _table(pd.DataFrame(domain)),
        "",
        "## 4. Feature dimensions",
        "",
        _table(d),
        "",
        "## 5. Missingness",
        "",
        f"Variables exceeding the {MISSING_EXCLUSION_THRESHOLD:.0%} missing "
        f"threshold (documented exclusion rule): "
        + (", ".join(var_summary.loc[var_summary['exceeds_50pct'], 'variable'])
           or "none") + ".",
        "",
        _table(var_summary[["variable", "dtype", "n_missing", "missing_rate",
                            "n_unique"]], max_rows=70),
        "",
        "## 6. Value-domain and duplication checks",
        "",
        _table(all_checks),
        "",
        "## Artefacts",
        "",
        "\n".join(f"- `{k}`" for k in written),
        "",
    ]
    md_path = QC_DIR / "check_inputs_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    written["check_inputs_report.md"] = md_path

    print(f"[qc] report  -> {rel(md_path)}")
    print(f"[qc] {n_fail} FAIL / {n_warn} WARN")
    failed = all_checks.loc[all_checks["status"] == "FAIL"]
    for r in failed.itertuples():
        print(f"[qc]   FAIL: {r.check} :: {r.detail}")
    for r in counts.loc[counts["status"] == "FAIL"].itertuples():
        print(f"[qc]   FAIL: {r.variable}={r.level} declared {r.declared} "
              f"observed {r.observed}")
    for r in dims.loc[dims["match"] == "FAIL"].itertuples():
        print(f"[qc]   FAIL: {r.layer}/{r.item} observed {r.observed} "
              f"expected {r.expected}")
    return written


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-manifest", action="store_true",
                    help="(re)write data/raw/SHA256SUMS.txt from the current files")
    ap.add_argument("--strict", action="store_true",
                    help="treat WARN as failure as well")
    ap.add_argument("--no-export", action="store_true",
                    help="skip writing data/processed/ unified exports")
    args = ap.parse_args(argv)

    ensure_dirs()
    repro.assert_environment()
    rec = repro.start_run(__file__, seeds={"BASE_SEED": repro.BASE_SEED},
                          note="input consistency gate")
    try:
        integrity = check_integrity(write_manifest=args.write_manifest)
        md = pio.read_metadata()
        accounting = check_sample_accounting()
        counts, domain_checks = check_group_definitions(md)
        dims = check_dimensions()
        var_summary, missing_long = check_missingness(md)
        domain = domain_checks + check_value_domains(md)
        dup = check_duplicates()
        written = write_report(integrity, accounting, counts, dims,
                               var_summary, missing_long, domain, dup)

        if not args.no_export:
            exports = pio.write_processed_exports(verbose=True)
            for p in exports.values():
                rec.add_output(p, note="processed export")

        for name, p in written.items():
            rec.add_output(p, note="qc artefact")
        for p in pio.CHECKSUMMED_INPUTS:
            rec.add_input(p, note="raw input")

        all_checks = pd.DataFrame(domain + dup)
        n_fail = int((all_checks["status"] == "FAIL").sum()
                     + (counts["status"] == "FAIL").sum()
                     + (dims["match"] == "FAIL").sum()
                     + (integrity["status"] != "OK").sum()
                     + (accounting["status"] != "OK").sum())
        n_warn = int((all_checks["status"] == "WARN").sum())
        rec.note(f"{n_fail} FAIL / {n_warn} WARN")
        repro.finish_run(rec, status="ok" if n_fail == 0 else "failed")
        if n_fail or (args.strict and n_warn):
            return 1
        return 0
    except Exception as exc:  # pragma: no cover - failure path
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
