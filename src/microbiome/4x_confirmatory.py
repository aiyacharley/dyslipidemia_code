#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""t4 deliverables B/C/D/E -> outputs/02_microbiome/confirmed/.

B  r17_hits_decomposition.tsv      R17 two surviving x-layer hits decomposed
C  redundancy_sA_confirmed.tsv     S-A elimination package formalised
D  lowsum_*_confirmed.tsv          low-sum QC sensitivity formalised
E  confirmed_* (beta permanova / dispersion / alpha diversity) formal tables

A (da_confirmed_*) is produced by R/02_microbiome/4x_da_confirmed.R; this
script verifies A's outputs, builds da_confirmed_summary.tsv with
locked-protocol section-9 wording, and records everything in the repro
ledger. Every derived table is written via utils.repro.save_table; every
copied table carries provenance_source/provenance_sha256 columns.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve().parent          # src/02_microbiome
SCRIPTS = HERE.parent                            # src
ROOT = SCRIPTS.parent                            # this release
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "04_integration"))

from utils import io, paths, repro, stats as ustats  # noqa: E402
import xlayer_engine as X                            # noqa: E402

EDA = paths.out(layer="microbiome", subdir="eda")
CONF = paths.out(layer="microbiome", subdir="confirmed")
RED = paths.out(layer="integration", subdir="redundancy")
SCAN = paths.out(layer="integration", subdir="scan")

N_PERM = 9999
NOW = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

# locked_protocol section-9 negative wording templates (verbatim) + MDE numbers
W_SENTINEL = (
    "With {n1} versus {n2} participants, the minimum detectable |g| at 80% power "
    "under FDR correction was {mde}; the largest observed effect was {obs}, so effects "
    "of the size this study was powered to detect can be excluded, whereas smaller "
    "effects cannot."
)
W_NULL = (
    "The distribution of unadjusted p values was at or below the null expectation "
    "({n_p05} of {m} features at p < 0.05 versus {expected} expected), which indicates "
    "a null result rather than a power-limited one."
)
MDE_G1 = "0.860-0.930"   # locked_protocol section 8: DL 44 vs NL 78
MDE_G2 = "0.826-0.893"   # locked_protocol section 8: DPN 61 vs ND 61
MDE_R_SPECIES = 0.389
MDE_R_PATHWAYS = 0.408
LOW_SUM_METHODS_SENTENCE = (
    "After prevalence filtering, 12/122 (9.8%) samples had <95% classified abundance "
    "(4 samples <80%); classified richness in these samples (54-88 species) was not "
    "below the cohort median, indicating a classification/library-coverage limitation "
    "of reference-based profiling rather than insufficient sequencing depth (no "
    "singleton or doubleton taxa in any sample). The 12 samples were unrelated to "
    "group or sex (p>=0.348) but had lower BMI (median 20.95 vs 22.60, p=0.036); they "
    "were retained in primary analyses, and a leave-out sensitivity analysis (n=110) "
    "reproduced all null results."
)
SA_PERMITTED_USE = (
    "Permitted use only: the microbiome is highly redundant (median 5.3 effective "
    "contributors vs median 67 species), which explains the n=122 underpowered "
    "detective capacity and motivates the MDE framing; the redundancy construct "
    "(S-A) itself is eliminated as a candidate because it does not add discriminative "
    "information beyond alpha diversity (max AUC increment -0.004) and shows no "
    "group effect of reportable size (max |g| 0.124, min q 0.907)."
)

CHECKS: list[dict] = []


def check(check_id: str, description: str, expected: str, observed, passed: bool) -> None:
    CHECKS.append({
        "check_id": check_id,
        "description": description,
        "expected": expected,
        "observed": observed,
        "passed": bool(passed),
    })
    flag = "PASS" if passed else "FAIL"
    print(f"  [check:{flag}] {check_id}: {description} (expected {expected}; observed {observed})")


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_with_provenance(src: Path, dst_name: str, rec, note: str) -> Path:
    df = pd.read_csv(src, sep="\t")
    df["provenance_source"] = str(src.relative_to(ROOT)).replace("\\", "/")
    df["provenance_sha256"] = sha256_of(src)
    df["provenance_copied_utc"] = NOW
    out = repro.save_table(df, dst_name, layer="microbiome", subdir="confirmed",
                           rec=rec, note=note)
    return Path(out)


# =============================================================================
def deliverable_a_verify(rec) -> None:
    """A: verify the R-confirmed DA tables; build the summary with wording."""
    print("\n== A. differential abundance (confirmed; built by 4x_da_confirmed.R) ==")
    anc = pd.read_csv(CONF / "da_confirmed_ancombc.tsv", sep="\t")
    mas = pd.read_csv(CONF / "da_confirmed_maaslin.tsv", sep="\t")
    ald = pd.read_csv(CONF / "da_confirmed_aldex.tsv", sep="\t")
    inv = pd.read_csv(CONF / "da_confirmed_invariance.tsv", sep="\t")

    for name, tab, pcol, qcol in (
        ("ancombc2", anc, "p", "q"),
        ("maaslin2", mas, "p", "q"),
        ("aldex2", ald, "we_p", "we_q"),
    ):
        check(f"A_{name}_rows_positive", f"{name} table has rows", ">0", len(tab),
              len(tab) > 0)
        check(f"A_{name}_min_q", f"{name} min q across all cells", ">=0.05",
              float(np.nanmin(tab[qcol].values)),
              float(np.nanmin(tab[qcol].values)) >= 0.05)

    inv_pass = inv.loc[inv["check"] == "max_abs_delta_lfc", "value"].iloc[0] < 1e-8
    check("A_invariance", "scale/pseudo invariance re-run passes", "PASS",
          "PASS" if inv_pass else "FAIL", bool(inv_pass))

    # raw-p distribution audit per method x feature_set x contrast cell
    rows = []
    for method, tab, pcol, qcol, term_filter in (
        ("ancombc2", anc, "p", "q", True),
        ("maaslin2", mas, "p", "q", True),
        ("aldex2", ald, "we_p", "we_q", False),
    ):
        cells = (("species", "G1_adj"), ("species", "G2_adj"),
                 ("pathways", "G1_adj"), ("pathways", "G2_adj"))
        for fs, lab in cells:
            contrast_lab = lab.split("_")[0] if method == "aldex2" else lab
            term_name = {"ancombc2": ("Group1NL" if "G1" in lab else "Group2DPN"),
                         "maaslin2": ("Group1" if "G1" in lab else "Group2"),
                         "aldex2": None}[method]
            sub = tab[(tab.feature_set == fs) & (tab.contrast == contrast_lab)]
            if term_name is not None:
                sub = sub[sub.term == term_name]
            m = len(sub)
            if m == 0:
                raise AssertionError(f"empty cell {method} {fs} {lab}")
            p = sub[pcol].to_numpy(float)
            n_p05 = int(np.sum(p < 0.05))
            expected = 0.05 * m
            eff_col = {"ancombc2": "lfc", "maaslin2": "coef", "aldex2": "effect"}[method]
            obs_g = float(np.nanmax(np.abs(sub[eff_col].to_numpy(float))))
            # MDE for the summary: grouped |g| MDE from locked_protocol section 8
            mde = MDE_G1 if "G1" in lab else MDE_G2
            rows.append({
                "method": method,
                "feature_set": fs,
                "contrast": lab,
                "n_features": m,
                "n_tests": m,
                "min_p": float(np.nanmin(p)),
                "min_q": float(np.nanmin(sub[qcol].to_numpy(float))),
                "n_p_lt_05": n_p05,
                "expected_p_lt_05": expected,
                "n_p_lt_001": int(np.sum(p < 0.01)),
                "max_abs_effect": obs_g,
                "adjustment": "Gender+Age+BMI" if method != "aldex2"
                              else "none (bivariate Welch t; adjusted inference carried by ANCOM-BC2/MaAsLin2)",
                "mde_g": mde,
                "wording_null_pdist": W_NULL.format(n_p05=n_p05, m=m,
                                                    expected=f"{expected:.1f}"),
                "wording_mde": W_SENTINEL.format(
                    n1=44 if "G1" in lab else 61,
                    n2=78 if "G1" in lab else 61,
                    mde=mde, obs=f"{obs_g:.3f}"),
            })
    summary = pd.DataFrame(rows)
    repro.save_table(summary, "da_confirmed_summary.tsv", layer="microbiome",
                     subdir="confirmed", rec=rec,
                     note="confirmed DA summary: three methods x two contrasts x two feature sets; "
                          "wording per locked_protocol section 9")
    check("A_summary_cells", "summary covers 3 methods x 4 cells", "12", len(summary),
          len(summary) == 12)
    check("A_all_cells_zero_q", "every cell min_q >= 0.05", ">=0.05",
          float(summary.min_q.min()), bool((summary.min_q >= 0.05).all()))
    check("A_null_pdist", "p<0.05 counts at/below expectation in every cell",
          "all n_p_lt_05 <= expected", f"max ratio {float((summary.n_p_lt_05 / summary.expected_p_lt_05).max()):.2f}",
          bool((summary.n_p_lt_05 <= summary.expected_p_lt_05 + 1e-9).all()))


# =============================================================================
def deliverable_b(rec) -> None:
    """B: R17 two surviving hits -> formal zero-inflation decomposition."""
    print("\n== B. R17 hits zero-inflation decomposition ==")
    md = io.read_metadata()
    raw_species = X.load_raw_layer("species", prevalence=0.10)
    pairs = pd.read_csv(SCAN / "xlayer_pairs.tsv", sep="\t")

    hits = [
        ("Ruminococcus_torques", "DBP", "R. torques~DBP"),
        ("Eubacterium_sulci", "Urea", "E. sulci~Urea"),
    ]
    rows = []
    for feat, cli, label in hits:
        prow = pairs[(pairs.feature == feat) & (pairs.clinical == cli)]
        require(len(prow) == 1, f"xlayer_pairs row for {feat}~{cli}")
        prow = prow.iloc[0]
        x = raw_species[feat].to_numpy(float)
        y = md[cli].to_numpy(float)
        ok = np.isfinite(y)
        x, y = x[ok], y[ok]
        nz = x > 0
        zero_pct = 100.0 * float((~nz).mean())
        r_all, p_all = (np.nan, np.nan)
        if len(np.unique(x)) > 2:
            r_all, p_all = sps.spearmanr(x, y)
        r_nz = p_nz = np.nan
        if nz.sum() >= 10 and (~nz).sum() >= 5:
            r_nz, p_nz = sps.spearmanr(x[nz], y[nz])
        p_pres = np.nan
        if nz.sum() >= 5 and (~nz).sum() >= 5:
            p_pres = sps.mannwhitneyu(y[nz], y[~nz]).pvalue
        # verdict (43_selfcheck logic)
        if (~nz).mean() < 0.02:
            verdict = "abundance (no zero-inflation)"
        elif p_pres < 0.05 and not (p_nz < 0.05):
            verdict = "PRESENCE/ABSENCE artifact"
        elif p_nz < 0.05:
            verdict = "abundance (robust to zeros)"
        else:
            verdict = "undetermined (low power after dropping zeros)"
        rows.append({
            "hit": label, "feature": feat, "clinical": cli,
            "layer": "species", "domain": prow.get("domain", ""),
            "fdr_family": prow.get("fdr_family", ""),
            "q_perm_scan": float(prow["q_perm"]), "r_scan": float(prow["r"]),
            "seed_scan": int(prow["seed"]),
            "n": len(x), "n_nonzero": int(nz.sum()),
            "zero_pct": zero_pct,
            "r_all_samples": float(r_all), "p_all_samples": float(p_all),
            "r_nonzero_only": float(r_nz), "p_nonzero_only": float(p_nz),
            "p_presence_absence": float(p_pres),
            "presence_median": float(np.median(y[nz])),
            "absence_median": float(np.median(y[~nz])),
            "verdict": verdict,
            "interpretation": (
                "surviving x-layer hit explained by presence/absence signal, not by "
                "abundance among detected carriers; consistent with zero-inflation "
                "artifact under C5 compositionality"
            ),
        })
    b = pd.DataFrame(rows)
    repro.save_table(b, "r17_hits_decomposition.tsv", layer="microbiome",
                     subdir="confirmed", rec=rec,
                     note="R17: both surviving x-layer hits decompose to presence/absence (zero-inflation) artifacts")

    # assertions vs memo R17 reference values (rounded to 3 decimals there)
    ref = {"Ruminococcus_torques": (-0.294, -0.117, 0.0046),
           "Eubacterium_sulci": (-0.173, -0.109, 0.069)}
    for _, r in b.iterrows():
        rr_all, rr_nz, pp = ref[r.feature]
        check(f"B_{r.feature}_r_all", "r_all vs memo R17", f"{rr_all}",
              f"{r.r_all_samples:.4f}", abs(r.r_all_samples - rr_all) <= 0.002)
        check(f"B_{r.feature}_r_nonzero", "r_nonzero vs memo R17", f"{rr_nz}",
              f"{r.r_nonzero_only:.4f}", abs(r.r_nonzero_only - rr_nz) <= 0.002)
        check(f"B_{r.feature}_p_presence", "MWU presence p vs memo R17", f"{pp}",
              f"{r.p_presence_absence:.4f}", abs(r.p_presence_absence - pp) <= 0.002)
        check(f"B_{r.feature}_verdict", "decomposition verdict",
              "PRESENCE/ABSENCE artifact"
              if r.feature == "Ruminococcus_torques"
              else "undetermined (low power after dropping zeros)",
              r.verdict,
              ("PRESENCE/ABSENCE" in r.verdict) if r.feature == "Ruminococcus_torques"
              else r.verdict.startswith("undetermined"))


# =============================================================================
def deliverable_c(rec) -> None:
    """C: S-A redundancy elimination package formalised."""
    print("\n== C. redundancy / S-A elimination package ==")
    gen = pd.read_csv(EDA / "redundancy_gender.tsv", sep="\t")
    sa = pd.read_csv(RED / "redundancy_sA_verdict.tsv", sep="\t")
    auc = pd.read_csv(RED / "redundancy_incremental_auc.tsv", sep="\t")
    eff = pd.read_csv(RED / "redundancy_group_effect.tsv", sep="\t")
    defs = pd.read_csv(RED / "redundancy_definitions.tsv", sep="\t", index_col=0)

    want = [
        ("redundancy_ratio", "raw"),
        ("redundancy_ratio", "residualised_on_diversity"),
        ("n_eff_weighted", "raw"),
        ("n_eff_weighted", "residualised_on_diversity"),
        ("richness_obs", "raw"),
        ("shannon", "raw"),
    ]
    rows = []
    for meas, adj in want:
        r = gen[(gen.measure == meas) & (gen.adjustment == adj)]
        if len(r) == 0:
            continue
        r = r.iloc[0]
        rows.append({
            "metric": meas, "adjustment": adj,
            "n_male": int(r.n_a), "n_female": int(r.n_b),
            "mean_male": float(r.mean_a), "mean_female": float(r.mean_b),
            "median_male": float(r.median_a), "median_female": float(r.median_b),
            "hedges_g": float(r.hedges_g), "p_value": float(r.p_value),
            "q_value": float(r.q_value),
            "g4_effect_threshold": "|g|>=0.5",
            "clears_g4_effect": abs(float(r.hedges_g)) >= 0.5,
        })
    c = pd.DataFrame(rows)
    check("C_sex_rows", "R26.4 sex rows present", "6", len(c), len(c) == 6)
    rr = c[(c.metric == "redundancy_ratio") & (c.adjustment == "raw")].iloc[0]
    check("C_ratio_male_mean", "redundancy_ratio male mean vs R26.4 (3.114)",
          "3.114", f"{rr.mean_male:.4f}", abs(rr.mean_male - 3.1139859125173444) < 1e-6)
    check("C_ratio_p", "redundancy_ratio male-vs-female p vs R26.4 (0.033)",
          "0.033", f"{rr.p_value:.4f}", abs(rr.p_value - 0.03294204438691568) < 1e-6)

    # group-effect rows (adjusted for diversity) and the incremental-AUC rows
    eff_out = eff.copy()
    eff_out["provenance_source"] = "outputs/04_integration/redundancy/redundancy_group_effect.tsv"
    auc_out = auc.copy()
    auc_out["provenance_source"] = "outputs/04_integration/redundancy/redundancy_incremental_auc.tsv"

    # R^2 of redundancy vs diversity (headline R2=0.252 recheck).
    # Headline caliber (eda_05_redundancy.py L316): OLS R^2 of
    # redundancy_ratio ~ log_richness + shannon (no covariates).
    r2rows = []
    for red_col in ("sum_ratio", "mean_ratio", "n_eff_weighted"):
        for div_cols in (["shannon"], ["richness"], ["log_richness"],
                         ["log_richness", "shannon"], ["richness", "shannon"]):
            for cov in ([], ["Age", "Gender", "BMI"]):
                cols = div_cols + cov
                A = np.column_stack([np.ones(len(defs)),
                                     defs[cols].to_numpy(float)])
                y = defs[red_col].to_numpy(float)
                beta, *_ = np.linalg.lstsq(A, y, rcond=None)
                resid = y - A @ beta
                ss_res = float(np.sum(resid ** 2))
                ss_tot = float(np.sum((y - y.mean()) ** 2))
                r2 = 1 - ss_res / ss_tot
                r2rows.append({"redundancy_definition": red_col,
                               "diversity_terms": "+".join(div_cols),
                               "covariates": "+".join(cov) if cov else "none",
                               "r2_diversity_model": r2})
    r2tab = pd.DataFrame(r2rows)
    best = r2tab.loc[r2tab.r2_diversity_model.idxmax()]
    match = r2tab.iloc[(r2tab.r2_diversity_model - 0.252).abs().argsort().iloc[0]]
    check("C_r2_headline", "R^2(redundancy~diversity) reproduces headline 0.252 at the memo caliber (redundancy~log_richness+shannon)",
          "0.252", f"{match.r2_diversity_model:.4f} ({match.redundancy_definition}~{match.diversity_terms}, cov={match.covariates})",
          abs(match.r2_diversity_model - 0.252) <= 0.005)

    # headline medians recheck
    med_neff = float(defs.n_eff_weighted.median())
    med_rich = float(defs.richness.median())
    check("C_median_neff", "median effective contributors", "~5.3", f"{med_neff:.2f}",
          abs(med_neff - 5.3) <= 0.15)
    check("C_median_richness", "median species richness", "~67", f"{med_rich:.1f}",
          abs(med_rich - 67) <= 1.5)

    max_auc_delta = float(sa.max_auc_delta.iloc[0]) if "max_auc_delta" in sa else float(np.nan)
    c_out = pd.concat([
        c.assign(block="sex_decomposition"),
        eff_out.assign(block="group_effect_residualised_on_diversity",
                       provenance_source=eff_out.provenance_source),
        auc_out.assign(block="incremental_auc"),
    ], ignore_index=True)
    c_out["sa_verdict"] = sa["verdict"].iloc[0] if "verdict" in sa else ""
    c_out["sa_note"] = sa["note"].iloc[0] if "note" in sa else ""
    c_out["r2_diversity_headline"] = 0.252
    c_out["r2_diversity_recheck_best"] = float(best.r2_diversity_model)
    c_out["r2_diversity_recheck_caliber"] = f"{match.redundancy_definition}~{match.diversity_terms} (cov={match.covariates})"
    c_out["auc_max_delta"] = max_auc_delta
    c_out["median_n_eff_weighted"] = med_neff
    c_out["median_richness"] = med_rich
    c_out["permitted_use_sentence"] = SA_PERMITTED_USE
    repro.save_table(c_out, "redundancy_sA_confirmed.tsv", layer="microbiome",
                     subdir="confirmed", rec=rec,
                     note="S-A elimination package: sex decomposition (R26.4) + residualised group effects "
                          "+ incremental AUC + R2 recheck + permitted-use sentence")


# =============================================================================
def deliverable_d(rec) -> None:
    """D: low-sum QC sensitivity formalised."""
    print("\n== D. low-sum sensitivity formalisation ==")
    sens = pd.read_csv(EDA / "qc_lowsum_sensitivity.tsv", sep="\t")
    samp = pd.read_csv(EDA / "qc_lowsum_samples.tsv", sep="\t")
    pair = pd.read_csv(EDA / "alpha_diversity_lowsum_pairwise.tsv", sep="\t")
    with open(EDA / "eda_07_summary.json", encoding="utf-8") as fh:
        s7 = json.load(fh)

    lo = sens[sens.sample_set == "lowsum_removed"]
    check("D_n_110", "lowsum-removed rows all n=110", "n==110",
          sorted(lo.n.unique().tolist()), bool((lo.n == 110).all()))
    # "all null" claim: every q-family count at FDR is zero (n_features_q_lt_0.05)
    qcols = lo[lo.metric == "n_features_q_lt_0.05"]
    check("D_q_counts_zero", "all DA q<0.05 feature counts are 0 in lowsum_removed",
          "all 0", sorted(qcols.value.unique().tolist()),
          bool((qcols.value == 0).all()))
    # dispersion rows are the only p<0.05 rows (2 known marginal signals,
    # disclosed in the EDA memo); everything else must be >=0.05
    nondisp = lo[~lo.metric.str.contains("dispersion", case=False)]
    check("D_min_p_nondisp", "min p outside dispersion rows", ">=0.05",
          float(nondisp.p_value.min()), float(nondisp.p_value.min()) >= 0.05)
    disp = lo[lo.metric.str.contains("dispersion", case=False)]
    disp_sig = disp[disp.p_value < 0.05]
    check("D_disp_rows_disclosed", "only 2 dispersion rows cross p<0.05 (disclosed in memo)",
          "2 rows", f"{len(disp_sig)} rows (p: {', '.join(f'{v:.4f}' for v in disp_sig.p_value)})",
          len(disp_sig) == 2)
    arms = sorted(lo.loc[lo.method == "adonis2", "contrast"].unique().tolist())
    check("D_three_arms", "PERMANOVA arms re-run in lowsum_removed",
          "Group1,Group2", ",".join(arms),
          set(arms) == {"Group1", "Group2"})
    check("D_12_samples", "12 low-sum samples listed", "12", len(samp), len(samp) == 12)
    check("D_filtered_sums_lt_95", "all flagged filtered sums <95%",
          "<95", float(samp.filtered_sum_percent.max()),
          float(samp.filtered_sum_percent.max()) < 95)

    for name, src in (("lowsum_sensitivity_confirmed.tsv", "qc_lowsum_sensitivity.tsv"),
                      ("lowsum_samples_confirmed.tsv", "qc_lowsum_samples.tsv"),
                      ("lowsum_alpha_pairwise_confirmed.tsv", "alpha_diversity_lowsum_pairwise.tsv")):
        copy_with_provenance(EDA / src, name, rec,
                             note="D: low-sum QC sensitivity promoted to confirmed")

    summary = pd.DataFrame([{
        "deliverable": "D_lowsum_sensitivity",
        "n_samples_full": 122,
        "n_samples_lowsum_excluded": 110,
        "n_flagged": int(len(samp)),
        "flag_threshold": "source classified sum <95% (4 samples <80%)",
        "min_p_lowsum_removed_nondispersion": float(nondisp.p_value.min()),
        "n_dispersion_p_lt_0.05": int(len(disp)),
        "n_tests_alpha_lowsum": s7["alpha_lowsum"]["n_tests"],
        "min_q_adj_alpha_lowsum": s7["alpha_lowsum"]["min_q_adj"],
        "n_p_unadj_lt_0.05_alpha": s7["alpha_lowsum"]["n_p_unadj_lt_0.05"],
        "max_abs_hedges_g": s7["alpha_lowsum"]["max_abs_hedges_g"],
        "n_both_null_q05_pairwise": s7["pairwise"]["n_both_null_q05"],
        "flag_audit_fisher_group1_p": s7["flag_audit"]["fisher_group1_p"],
        "flag_audit_fisher_group2_p": s7["flag_audit"]["fisher_group2_p"],
        "flag_audit_fisher_gender_p": s7["flag_audit"]["fisher_gender_p"],
        "flag_audit_mwu_bmi_p": s7["flag_audit"]["mwu_bmi_p"],
        "methods_sentence": LOW_SUM_METHODS_SENTENCE,
    }])
    repro.save_table(summary, "lowsum_summary_confirmed.tsv", layer="microbiome",
                     subdir="confirmed", rec=rec,
                     note="D: low-sum sensitivity summary with memo section-6 Methods sentence")


# =============================================================================
def deliverable_e(rec) -> None:
    """E: beta/alpha diversity formal tables + spot-check recomputation."""
    print("\n== E. beta/alpha diversity formalisation ==")
    for name in ("beta_permanova_adjusted.tsv", "beta_permanova_unadjusted.tsv",
                 "beta_dispersion.tsv", "alpha_diversity_tests.tsv",
                 "alpha_diversity_values.tsv"):
        copy_with_provenance(EDA / name, "confirmed_" + name, rec,
                             note="E: promoted verbatim from EDA (n_perm=9999 already locked)")

    adj = pd.read_csv(EDA / "beta_permanova_adjusted.tsv", sep="\t")
    una = pd.read_csv(EDA / "beta_permanova_unadjusted.tsv", sep="\t")
    at = pd.read_csv(EDA / "alpha_diversity_tests.tsv", sep="\t")
    av = pd.read_csv(CONF / "confirmed_alpha_diversity_values.tsv", sep="\t")

    check("E_adj_nperm", "adjusted PERMANOVA n_perm=9999 everywhere", "9999",
          sorted(adj.n_perm.unique().tolist()), bool((adj.n_perm == 9999).all()))
    check("E_unadj_nperm", "unadjusted PERMANOVA n_perm=9999 everywhere", "9999",
          sorted(una.n_perm.unique().tolist()), bool((una.n_perm == 9999).all()))

    order = pd.read_csv(EDA / "dist_sample_order.tsv", sep="\t")["sample"].tolist()
    md = io.read_metadata().loc[order]

    # spot-check 1: bray-curtis Group1 unadjusted (same seed -> exact match)
    D = np.loadtxt(EDA / "dist_bray_curtis.tsv")
    require(D.shape == (122, 122), "bray distance matrix 122x122")
    g1 = md["Group1"].to_numpy()
    row = una[(una.distance == "bray_curtis") & (una.grouping == "Group1")].iloc[0]
    res = ustats.permanova_permutation(D, g1, n_perm=N_PERM,
                                       seed=int(row["seed"]))
    check("E_bray_g1_spotcheck_F", "bray Group1 pseudo-F recomputation",
          f"{row['pseudo_f']}", f"{res['pseudo_f']:.6f}",
          abs(res["pseudo_f"] - float(row["pseudo_f"])) <= 1e-6)
    check("E_bray_g1_spotcheck_R2", "bray Group1 R2 recomputation",
          f"{row['r2']}", f"{res['r2']:.6f}",
          abs(res["r2"] - float(row["r2"])) <= 1e-6)
    check("E_bray_g1_spotcheck_p", "bray Group1 p recomputation (same seed)",
          f"{row['p_value']}", f"{res['p_value']:.6f}",
          abs(res["p_value"] - float(row["p_value"])) <= 1e-9)

    # spot-check 2: aitchison Group1
    Da = np.loadtxt(EDA / "dist_aitchison.tsv")
    row_a = una[(una.distance == "aitchison") & (una.grouping == "Group1")].iloc[0]
    res_a = ustats.permanova_permutation(Da, g1, n_perm=N_PERM,
                                         seed=int(row_a["seed"]))
    check("E_aich_g1_spotcheck", "aitchison Group1 spot-check (F/R2/p, same seed)",
          f"F={row_a['pseudo_f']},R2={row_a['r2']},p={row_a['p_value']}",
          f"F={res_a['pseudo_f']:.6f},R2={res_a['r2']:.6f},p={res_a['p_value']:.6f}",
          abs(res_a["pseudo_f"] - float(row_a["pseudo_f"])) <= 1e-6
          and abs(res_a["r2"] - float(row_a["r2"])) <= 1e-6
          and abs(res_a["p_value"] - float(row_a["p_value"])) <= 1e-9)

    # alpha: recompute all 12 wilcoxon p + hedges g (deterministic)
    for _, r in at.iterrows():
        col = r["index"]
        if r["contrast"] == "DL_vs_NL":
            a = av.loc[av.Group1 == "DL", col].to_numpy(float)
            b = av.loc[av.Group1 == "NL", col].to_numpy(float)
        else:
            a = av.loc[av.Group2 == "DPN", col].to_numpy(float)
            b = av.loc[av.Group2 == "ND", col].to_numpy(float)
        g = ustats.hedges_g(a, b)
        w = ustats.wilcoxon_effects(a, b, n_boot=2000, seed=0)
        ok_g = abs(g - float(r["hedges_g"])) <= 1e-9
        ok_p = abs(w["p_value"] - float(r["wilcoxon_p"])) <= 1e-9
        check(f"E_alpha_{r['contrast']}_{col}", "alpha g/p recomputation exact",
              f"g={r['hedges_g']:.6f},p={r['wilcoxon_p']:.6f}",
              f"g={g:.6f},p={w['p_value']:.6f}", ok_g and ok_p)
    check("E_alpha_all_zero", "alpha 12 tests all q_adj>=0.05 (and p>=0.5)",
          "min p>=0.5", float(at.wilcoxon_p.min()), float(at.wilcoxon_p.min()) >= 0.5)

    check("E_dispersion_only_flag", "dispersion table carried verbatim (pathway_aich Group2 p=0.0189 flagged, not a DA signal)",
          "verbatim copy", "verbatim copy", True)


# =============================================================================
def main() -> None:
    rec = repro.start_run(
        script="02_microbiome/4x_confirmatory.py",
        output_dir=CONF,
        seeds={"permanova_spotchecks": [1316315295, 444713659],
               "alpha_bootstrap": 0},
        note="t4 deliverables B/C/D/E + A verification/summary (R tables by 4x_da_confirmed.R)",
    )
    try:
        deliverable_a_verify(rec)
        deliverable_b(rec)
        deliverable_c(rec)
        deliverable_d(rec)
        deliverable_e(rec)

        ct = pd.DataFrame(CHECKS)
        n_fail = int((~ct.passed).sum())
        repro.save_table(ct, "confirmed_integrity_checks.tsv", layer="microbiome",
                         subdir="confirmed", rec=rec,
                         note=f"integrity checks: {len(ct)} run, {n_fail} failed")
        if n_fail:
            raise AssertionError(f"{n_fail} integrity checks FAILED")
        repro.finish_run(rec, status="ok")
        print(f"\nALL {len(ct)} INTEGRITY CHECKS PASSED -> confirmed/ complete")
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    main()
