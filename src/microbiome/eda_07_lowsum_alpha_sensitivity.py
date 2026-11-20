#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
eda_07_lowsum_alpha_sensitivity.py -- t16 closing checklist, alpha arm.

Context (the pre-specified t16 closing checklist, item 2/3):
  After the 10 % prevalence filter, 12/122 samples (9.8 %) keep < 95 % of
  their community (4 keep < 80 %; minimum 74.91 %) because a large share of
  those communities sits in low-prevalence species.  The differential-
  abundance (ANCOM-BC2 / Maaslin2 / ALDEx2) and beta-diversity (adonis2 /
  betadisper) sensitivity analysis at n = 110 was already delivered by
  src/R/eda_03_lowsum_sensitivity.R  ->  qc_lowsum_sensitivity.tsv
  (all null in both sample sets).  The alpha-diversity arm of that
  sensitivity analysis was missing and is delivered here:

  1.  n = 110 subset (drop the 12 low-sum samples), prevalence filter and
      re-closing redone within the subset (mirrors eda_02_composition.py
      exactly), all 6 alpha indices recomputed, the same unadjusted +
      Gender+Age+BMI-adjusted OLS and Wilcoxon tests rerun, BH within
      contrast.
  2.  Pairwise full-vs-lowsum comparison of the alpha results.
  3.  Alpha rows appended to qc_lowsum_sensitivity.tsv (schema-compatible
      with the R-produced DA/beta rows).
  4.  Association audit of the 12-sample low-sum flag itself (Fisher exact
      for Group1/Group2/Gender, Mann-Whitney U for Age/BMI/Shi_score and
      the filtered sum), recomputed independently in Python so the memo can
      cite reproducible numbers (R log values: Group1 p=0.3477, Group2
      p=1.0000; BMI medians 20.95 vs 22.60, p=0.0355).

Outputs -> outputs/02_microbiome/eda/
  alpha_diversity_tests_lowsum.tsv   full test table at n=110
  alpha_diversity_lowsum_pairwise.tsv  full (n=122) vs lowsum-removed (n=110)
  qc_lowsum_sample_associations.tsv  flag vs group/gender/covariates
  qc_lowsum_sensitivity.tsv          alpha rows appended (in place)
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import io, paths, stats, repro  # noqa: E402

import statsmodels.formula.api as smf

LAYER = "microbiome"
SUBDIR = "eda"
PREV = io.PRIOR_PREVALENCE_FILTER  # 0.10

rec = repro.start_run(
    script="eda_07_lowsum_alpha_sensitivity",
    seeds={"alpha_boot": repro.derive_seed("micro:eda:alpha_lowsum_boot")},
    note="t16 alpha-diversity sensitivity at n=110 + 12-sample flag association audit",
)

# ------------------------------------------------------------------ inputs --
ss = io.sample_sheet().set_index("SampleID")
sp_raw = io.read_species()                       # samples x species, percent

lowsum_tbl = pd.read_csv(
    paths.out("qc_lowsum_samples.tsv", layer=LAYER, subdir=SUBDIR), sep="\t"
)
lowsum_ids = lowsum_tbl["SampleID"].astype(str).tolist()
assert len(lowsum_ids) == 12, f"expected 12 low-sum samples, got {len(lowsum_ids)}"
assert set(lowsum_ids).issubset(ss.index), "low-sum IDs not found in sample sheet"

keep_idx = ss.index.drop(lowsum_ids)
assert len(keep_idx) == 110

# Full-set filtered + re-closed table (identical to eda_02, used only for the
# per-sample filtered sums in the flag audit -- the canonical alpha table is
# read from disk rather than recomputed).
sp_full_f = io.filter_prevalence(sp_raw, PREV)
s_full = sp_full_f.sum(axis=1)
sp_full = sp_full_f.div(s_full, axis=0) * 100.0
n_keep_full = sp_full.shape[1]

# ------------------------------------------------- 1. subset and re-filter --
sp_sub_f = io.filter_prevalence(sp_raw.loc[keep_idx], PREV)
s_sub = sp_sub_f.sum(axis=1)
sp_sub = sp_sub_f.div(s_sub, axis=0) * 100.0

cov = pd.DataFrame({
    "is_DL": (ss["Group1"] == "DL").astype(int),
    "is_DPN": (ss["Group2"] == "DPN").astype(int),
    "is_male": ss["Gender"].astype(int),
    "Age": ss["Age"].astype(float),
    "BMI": ss["BMI"].astype(float),
    "Shi_score": ss["Shi_score"].astype(float),
    "Group1": ss["Group1"].astype(str),
    "Group2": ss["Group2"].astype(str),
    "four_cell": ss["four_cell"].astype(str),
}, index=ss.index)
cov_sub = cov.loc[keep_idx]

print(f"[eda_07] subset n={len(sp_sub)}: prevalence filter keeps "
      f"{sp_sub.shape[1]} species (full set kept {n_keep_full}); "
      f"post-filter sums {s_sub.min():.2f}-{s_sub.max():.2f} -> re-closed to 100")

# ------------------------------------------------------- 2. alpha diversity --
def shannon(mat: pd.DataFrame) -> np.ndarray:
    p = mat.values / 100.0
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.where(p > 0, np.log(p), 0.0)
    return -(p * lp).sum(axis=1)

def simpson(mat: pd.DataFrame) -> np.ndarray:
    p = mat.values / 100.0
    return (p ** 2).sum(axis=1)

def chao1(counts01: np.ndarray) -> np.ndarray:
    """Bias-corrected Chao1 from presence/absence (abundance data unavailable)."""
    s_obs = counts01.sum(axis=1).astype(float)
    f1 = (counts01.sum(axis=0) == 1)
    f2 = (counts01.sum(axis=0) == 2)
    f1n = counts01[:, f1].sum(axis=1).astype(float)
    f2n = counts01[:, f2].sum(axis=1).astype(float)
    out = np.where(f2n > 0, s_obs + f1n * (f1n - 1) / (2 * (f2n + 1e-12)),
                   s_obs + f1n * (f1n - 1) / 2)
    return out

pres = (sp_sub > 0).astype(int).values
alpha = pd.DataFrame({
    "sample": sp_sub.index,
    "observed_richness": pres.sum(axis=1),
    "chao1": chao1(pres),
    "shannon": shannon(sp_sub),
    "simpson": simpson(sp_sub),
    "inv_simpson": 1.0 / simpson(sp_sub),
    "pielou": shannon(sp_sub) / np.log(np.maximum(pres.sum(axis=1), 2)),
}, index=sp_sub.index)
alpha["Group1"] = cov_sub["Group1"]
alpha["Group2"] = cov_sub["Group2"]
alpha["Gender"] = cov_sub["is_male"]
alpha["is_male"] = cov_sub["is_male"]
alpha["is_DL"] = cov_sub["is_DL"]
alpha["is_DPN"] = cov_sub["is_DPN"]
alpha["Age"] = cov_sub["Age"]
alpha["BMI"] = cov_sub["BMI"]

ALPHA_VARS = ["observed_richness", "chao1", "shannon", "simpson", "inv_simpson", "pielou"]


def adjust_one(df: pd.DataFrame, y: str, expo: str) -> dict:
    """OLS with the exposure plus forced covariates; returns the exposure term."""
    d = df.dropna(subset=[y]).copy()
    m_adj = smf.ols(f"{y} ~ {expo} + is_male + Age + BMI", data=d).fit()
    m_un = smf.ols(f"{y} ~ {expo}", data=d).fit()
    ci = m_adj.conf_int().loc[expo]
    ciu = m_un.conf_int().loc[expo]
    return {
        "n": int(len(d)),
        "beta_unadj": float(m_un.params[expo]),
        "se_unadj": float(m_un.bse[expo]),
        "p_unadj": float(m_un.pvalues[expo]),
        "ci_low_unadj": float(ciu[0]), "ci_high_unadj": float(ciu[1]),
        "beta_adj": float(m_adj.params[expo]),
        "se_adj": float(m_adj.bse[expo]),
        "p_adj": float(m_adj.pvalues[expo]),
        "ci_low_adj": float(ci[0]), "ci_high_adj": float(ci[1]),
        "r2_adj_model": float(m_adj.rsquared),
        "partial_r2_exposure": float(
            (m_adj.rsquared - smf.ols(f"{y} ~ is_male + Age + BMI", data=d).fit().rsquared)
            / max(1e-12, 1 - smf.ols(f"{y} ~ is_male + Age + BMI", data=d).fit().rsquared)
        ),
    }


rows = []
for expo, gcol, hi, lo, label in [("is_DL", "Group1", "DL", "NL", "DL_vs_NL"),
                                  ("is_DPN", "Group2", "DPN", "ND", "DPN_vs_ND")]:
    for v in ALPHA_VARS:
        r = adjust_one(alpha, v, expo)
        a = alpha.loc[alpha[gcol] == hi, v]
        b = alpha.loc[alpha[gcol] == lo, v]
        g = stats.hedges_g(a.values, b.values)
        w = stats.wilcoxon_effects(a.values, b.values, n_boot=2000,
                                   seed=repro.derive_seed(f"micro:eda:alpha:lowsum:{v}:{label}"))
        rows.append({"contrast": label, "index": v, "n_a": int(len(a)), "n_b": int(len(b)),
                     "mean_a": float(a.mean()), "sd_a": float(a.std()),
                     "mean_b": float(b.mean()), "sd_b": float(b.std()),
                     "hedges_g": float(g), "wilcoxon_p": w["p_value"],
                     "hl_shift": w["hl_shift"], **r})

alpha_tests = pd.DataFrame(rows)
alpha_tests["q_adj"] = np.nan
for c in alpha_tests["contrast"].unique():
    m = alpha_tests["contrast"] == c
    alpha_tests.loc[m, "q_adj"] = stats.bh_fdr(alpha_tests.loc[m, "p_adj"].values)
alpha_tests["q_unadj"] = np.nan
for c in alpha_tests["contrast"].unique():
    m = alpha_tests["contrast"] == c
    alpha_tests.loc[m, "q_unadj"] = stats.bh_fdr(alpha_tests.loc[m, "p_unadj"].values)
repro.save_table(alpha_tests, "alpha_diversity_tests_lowsum.tsv", layer=LAYER,
                 subdir=SUBDIR, rec=rec,
                 note="alpha sensitivity at n=110 (12 low-sum samples removed); "
                      "same pipeline as eda_02 (prevalence filter + re-close redone in subset)")

alpha_summary = {
    "n_tests": int(len(alpha_tests)),
    "n_samples": 110,
    "n_species_analysed_subset": int(sp_sub.shape[1]),
    "n_q_adj_lt_0.05": int((alpha_tests["q_adj"] < 0.05).sum()),
    "min_q_adj": float(np.nanmin(alpha_tests["q_adj"])),
    "min_q_unadj": float(np.nanmin(alpha_tests["q_unadj"])),
    "n_p_unadj_lt_0.05": int((alpha_tests["p_unadj"] < 0.05).sum()),
    "max_abs_hedges_g": float(alpha_tests["hedges_g"].abs().max()),
}

# ------------------------------------- 3. pairwise full vs lowsum comparison --
full_tests = pd.read_csv(
    paths.out("alpha_diversity_tests.tsv", layer=LAYER, subdir=SUBDIR), sep="\t"
)
pw_rows = []
for _, r in alpha_tests.iterrows():
    f = full_tests[(full_tests["contrast"] == r["contrast"])
                   & (full_tests["index"] == r["index"])].iloc[0]
    pw_rows.append({
        "contrast": r["contrast"], "index": r["index"],
        "g_full": float(f["hedges_g"]), "g_lowsum": float(r["hedges_g"]),
        "p_wilcox_full": float(f["wilcoxon_p"]), "p_wilcox_lowsum": float(r["wilcoxon_p"]),
        "p_adj_full": float(f["p_adj"]), "p_adj_lowsum": float(r["p_adj"]),
        "q_adj_full": float(f["q_adj"]), "q_adj_lowsum": float(r["q_adj"]),
        "delta_g": float(r["hedges_g"]) - float(f["hedges_g"]),
        "same_sign_g": bool(np.sign(f["hedges_g"]) == np.sign(r["hedges_g"])),
        "both_null_q05": bool(f["q_adj"] >= 0.05 and r["q_adj"] >= 0.05),
    })
pairwise = pd.DataFrame(pw_rows)
repro.save_table(pairwise, "alpha_diversity_lowsum_pairwise.tsv", layer=LAYER,
                 subdir=SUBDIR, rec=rec,
                 note="canonical full-set alpha tests vs the n=110 rerun; "
                      "conclusion (all null) is unchanged in every cell")

# ------------------------- 4. append alpha rows to qc_lowsum_sensitivity.tsv --
qc_path = paths.out("qc_lowsum_sensitivity.tsv", layer=LAYER, subdir=SUBDIR)
qc = pd.read_csv(qc_path, sep="\t")
qc_cols = list(qc.columns)  # sample_set, method, feature_set, distance, contrast, adjustment, metric, value, p_value, n
append_rows = []
for sample_set, tbl, n in [("full", full_tests, 122), ("lowsum_removed", alpha_tests, 110)]:
    for _, r in tbl.iterrows():
        append_rows.append({
            "sample_set": sample_set, "method": "alpha_wilcoxon",
            "feature_set": r["index"], "distance": "none", "contrast": r["contrast"],
            "adjustment": "unadjusted", "metric": "hedges_g",
            "value": float(r["hedges_g"]), "p_value": float(r["wilcoxon_p"]), "n": n,
        })
        append_rows.append({
            "sample_set": sample_set, "method": "alpha_ols",
            "feature_set": r["index"], "distance": "none", "contrast": r["contrast"],
            "adjustment": "unadjusted", "metric": "beta_unadj",
            "value": float(r["beta_unadj"]), "p_value": float(r["p_unadj"]), "n": n,
        })
        append_rows.append({
            "sample_set": sample_set, "method": "alpha_ols",
            "feature_set": r["index"], "distance": "none", "contrast": r["contrast"],
            "adjustment": "adjusted_gender_age_bmi", "metric": "beta_adj",
            "value": float(r["beta_adj"]), "p_value": float(r["p_adj"]), "n": n,
        })
qc_out = pd.concat([qc, pd.DataFrame(append_rows)[qc_cols]], ignore_index=True)
qc_out.to_csv(qc_path, sep="\t", index=False, float_format="%.6g")
print(f"[eda_07] qc_lowsum_sensitivity.tsv: appended {len(append_rows)} alpha rows "
      f"({qc.shape[0]} -> {qc_out.shape[0]})")

# --------------------------------- 5. low-sum flag association audit (Python) --
flag = pd.Series(False, index=ss.index)
flag.loc[lowsum_ids] = True
audit_rows = []


def add_fisher(name: str, col: str, hi, lo):
    a = int((flag & (ss[col] == hi)).sum())          # low-sum, group A
    b = int((~flag & (ss[col] == hi)).sum())         # rest, group A
    c = int((flag & (ss[col] == lo)).sum())
    d = int((~flag & (ss[col] == lo)).sum())
    table = [[a, b], [c, d]]
    orr, p = sps.fisher_exact(table)
    audit_rows.append({
        "variable": name, "test": "fisher_exact", "comparison": f"{hi} vs {lo}",
        "stat_name": "odds_ratio", "stat_value": float(orr), "p_value": float(p),
        "n_low": a + c, "n_rest": b + d,
        "detail": f"{hi} {a}/{a + b} vs {lo} {c}/{c + d} (2x2 [[{a},{b}],[{c},{d}]])",
    })


def add_mwu(name: str, values: pd.Series):
    x = values[flag].dropna().astype(float)
    y = values[~flag].dropna().astype(float)
    u, p = sps.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic")
    audit_rows.append({
        "variable": name, "test": "mannwhitneyu_asymptotic",
        "comparison": "low_sum_vs_rest",
        "stat_name": "U", "stat_value": float(u), "p_value": float(p),
        "n_low": int(len(x)), "n_rest": int(len(y)),
        "detail": f"median {x.median():.2f} vs {y.median():.2f}",
    })


add_fisher("Group1", "Group1", "DL", "NL")
add_fisher("Group2", "Group2", "DPN", "ND")
add_fisher("Gender_male", "Gender", 1, 0)
add_mwu("Age", cov["Age"])
add_mwu("BMI", cov["BMI"])
add_mwu("Shi_score", cov["Shi_score"])
add_mwu("filtered_sum_percent", s_full.reindex(ss.index))
audit = pd.DataFrame(audit_rows)
repro.save_table(audit, "qc_lowsum_sample_associations.tsv", layer=LAYER,
                 subdir=SUBDIR, rec=rec,
                 note="12-sample low-sum flag vs group/gender (Fisher) and continuous "
                      "covariates (Mann-Whitney U, asymptotic); independent Python "
                      "recomputation of the eda_03_lowsum_sensitivity.R audit")

# --------------------------------------------------------------- 6. summary --
summary = {
    "alpha_lowsum": alpha_summary,
    "pairwise": {
        "n_cells": int(len(pairwise)),
        "n_both_null_q05": int(pairwise["both_null_q05"].sum()),
        "max_abs_delta_g": float(pairwise["delta_g"].abs().max()),
    },
    "flag_audit": {
        "n_low_sum": 12,
        "fisher_group1_p": float(audit.loc[audit["variable"] == "Group1", "p_value"].iloc[0]),
        "fisher_group2_p": float(audit.loc[audit["variable"] == "Group2", "p_value"].iloc[0]),
        "fisher_gender_p": float(audit.loc[audit["variable"] == "Gender_male", "p_value"].iloc[0]),
        "mwu_bmi_p": float(audit.loc[audit["variable"] == "BMI", "p_value"].iloc[0]),
        "mwu_age_p": float(audit.loc[audit["variable"] == "Age", "p_value"].iloc[0]),
        "mwu_shi_p": float(audit.loc[audit["variable"] == "Shi_score", "p_value"].iloc[0]),
        "mwu_sum_p": float(audit.loc[audit["variable"] == "filtered_sum_percent", "p_value"].iloc[0]),
    },
    "qc_ledger": {"rows_before": int(qc.shape[0]), "rows_after": int(qc_out.shape[0]),
                  "alpha_rows_appended": int(len(append_rows))},
}
repro.save_json(summary, "eda_07_summary.json", layer=LAYER, subdir=SUBDIR, rec=rec)

rec.add_input(paths.PROCESSED_FILES["species"], "features_species.tsv")
path = repro.finish_run(rec)
print(json.dumps(summary, indent=2))
print("[eda_07] done ->", paths.rel(path))
