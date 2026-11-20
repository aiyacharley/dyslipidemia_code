"""Self-check for the t15 phenotype EDA layer.

Verifies that the delivered tables are internally consistent and that the
numbers quoted in ``docs/eda_phenotype_memo.md`` can be re-derived from the
tables.  This is a *verification* script: it reads only its own layer's outputs
and writes one pass/fail table, so a reviewer can re-run it after any change.

Checks
  1  every expected table exists and is non-empty
  2  the univariate layer is complete (variables x contrasts) and unfiltered
  3  FDR columns reproduce from the p-value columns inside each family
  4  the disqualifier counts match the design (by_construction 5/1/6)
  5  the finding-eligible survivors are exactly AST, ALT, AST/ALT
  6  every negative hypothesis carries an MDE (a negative without an MDE is
     "absence of evidence")
  7  the t19 candidate hand-off advances exactly three hypotheses
  8  the memo's hepatic numbers agree with ``hepatic_pooled.tsv``
  9  Figure S1 exists with eight panels

Exit status is 0 only when every check passes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from utils import paths  # noqa: E402
import utils.repro as repro  # noqa: E402

EDA = paths.OUTPUT_DIR / "01_phenotype" / "eda"
SUP = paths.FIGURE_DIR / "supplementary"
MEMO = paths.DOCS_DIR / "eda_phenotype_memo.md"

EXPECTED_TABLES = [
    "candidate_signal_tiers", "cluster_assignment", "cluster_vs_labels_crosstab",
    "clustering_stability", "collinearity_pairs", "complete_case_counts",
    "correlation_network", "correlation_pvalues", "correlation_spearman",
    "distribution_flags", "distributions", "grade_tally", "hepatic_by_sex",
    "hepatic_evalue", "hepatic_lipid_answer", "hepatic_lipid_doseresponse",
    "hepatic_metabolite_crosscheck", "hepatic_missingness", "hepatic_pooled",
    "hepatic_ratio_decomposition", "hepatic_sensitivity", "hepatic_verdict",
    "interaction_2x2", "missingness", "negative_hypotheses", "network_modules",
    "pca_loadings", "pca_scores", "pca_variance", "run_index", "shi_association",
    "shi_bands", "shi_binary_association", "shi_cutpoint_invariance",
    "shi_cutpoint_sweep", "shi_distribution", "shi_doseresponse_answer",
    "shi_doseresponse_linear", "shi_doseresponse_spline",
    "shi_doseresponse_summary", "shi_measurement_limits",
    "shi_vs_group2_crosstab", "t19_candidates_phenotype", "univariate_results",
    "univariate_wide", "unsupervised_vs_labels", "vif_blocks",
]

results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(dict(check=name, status="pass" if ok else "fail",
                        detail=detail))


def t(name: str) -> pd.DataFrame:
    return pd.read_csv(EDA / f"{name}.tsv", sep="\t")


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(p)
    q = np.full(p.shape, np.nan)
    v = p[ok]
    n = v.size
    if n == 0:
        return q
    order = np.argsort(v)
    ranked = v[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def main() -> int:
    rec = repro.start_run(script=Path(__file__).name, output_dir=str(EDA),
                          seeds={}, note="t15 self-check")

    # 1 ---------------------------------------------------------------- tables
    missing = [n for n in EXPECTED_TABLES if not (EDA / f"{n}.tsv").exists()]
    empty = [n for n in EXPECTED_TABLES
             if (EDA / f"{n}.tsv").exists()
             and pd.read_csv(EDA / f"{n}.tsv", sep="\t").empty]
    check("all expected tables present and non-empty",
          not missing and not empty,
          f"missing={missing} empty={empty}")

    # 2 ----------------------------------------------------------- completeness
    uw = t("univariate_wide")
    ur = t("univariate_results")
    n_vars = len(uw)
    check("univariate layer is complete and unfiltered",
          len(ur) == 3 * n_vars and ur.contrast.nunique() == 3,
          f"wide={n_vars} rows long={len(ur)} contrasts={ur.contrast.nunique()}")

    # 3 ------------------------------------------------------------------- FDR
    bad_fdr = []
    for contrast, g in ur.groupby("contrast"):
        for pcol, qcol in (("p_unadj", "q_unadj"), ("p_adj", "q_adj")):
            if pcol not in g or g[pcol].isna().all():
                continue
            expect = bh(g[pcol].to_numpy())
            got = g[qcol].to_numpy()
            ok = np.allclose(expect, got, atol=1e-9, equal_nan=True)
            if not ok:
                bad_fdr.append(f"{contrast}/{pcol}")
    check("FDR columns reproduce from the p-value columns", not bad_fdr,
          f"mismatched families: {bad_fdr}")

    # 4 --------------------------------------------------------- disqualifiers
    counts = {c: int(g.by_construction.sum()) for c, g in ur.groupby("contrast")}
    expect = {"DL_vs_NL": 5, "DPN_vs_ND": 1, "four_cell": 6}
    check("by_construction counts match the design", counts == expect,
          f"observed={counts} expected={expect}")

    # 5 -------------------------------------------------------------- survivors
    elig = uw[uw.finding_eligible]
    dl = elig[elig.q_DL_NL_adj < 0.05].variable.tolist()
    dpn = elig[elig.q_DPN_ND_adj < 0.05].variable.tolist()
    check("finding-eligible survivors are AST/ALT/AST_ALT on the lipid axis",
          sorted(dl) == ["ALT", "AST", "AST_ALT"],
          f"DL vs NL q<0.05 = {sorted(dl)}; DPN vs ND q<0.05 = {sorted(dpn)} "
          f"(of {len(elig)} eligible)")

    # 6 ------------------------------------------------------------------ MDE
    neg = t("negative_hypotheses")
    have = neg[["mde_g", "mde_r"]].notna().any(axis=1)
    check("every negative hypothesis carries a minimum detectable effect",
          bool(have.all()) and "power_note" in neg.columns,
          f"{int(have.sum())}/{len(neg)} rows with an MDE")

    # 7 --------------------------------------------------------------- handoff
    cand = t("t19_candidates_phenotype")
    adv = cand[cand.proceed == "advance to t19 scoring"].candidate_id.tolist()
    check("t19 hand-off advances exactly the three hepatic contrasts",
          adv == ["P01", "P02", "P03"],
          f"advance={adv} "
          f"caveat={cand[cand.proceed == 'advance_with_caveat'].candidate_id.tolist()}")

    # 8 ------------------------------------------------------------------ memo
    hp = t("hepatic_pooled").set_index("variable")
    memo = MEMO.read_text(encoding="utf-8")
    alt_beta = float(hp.loc["ALT", "beta_adj"])
    ast_beta = float(hp.loc["AST", "beta_adj"])
    ok = (f"{alt_beta:+.3f}" in memo) and (f"{ast_beta:+.3f}" in memo)
    check("memo hepatic numbers equal hepatic_pooled.tsv",
          ok, f"ALT beta_adj={alt_beta:.4f}, AST beta_adj={ast_beta:.4f}")

    # 9 ---------------------------------------------------------------- figure
    pdf = SUP / "FigS1_phenotype_eda.pdf"
    panels = sorted((SUP / "panels").glob("FigS1_[A-H]_*.pdf"))
    check("Figure S1 exists with eight panel PDFs",
          pdf.exists() and len(panels) == 8,
          f"{pdf.name}: {pdf.stat().st_size if pdf.exists() else 0} B; "
          f"panels={[p.name for p in panels]}")

    res = pd.DataFrame(results)
    out = EDA / "selfcheck_t15.tsv"
    res.to_csv(out, sep="\t", index=False)
    rec.add_output(str(out))
    print(res.to_string(index=False))
    n_fail = int((res.status == "fail").sum())
    print(f"\n{len(res) - n_fail}/{len(res)} checks passed")
    repro.finish_run(rec, status="ok" if n_fail == 0 else "failed")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
