#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
eda_02_composition.py -- t16 item (1): compositionality diagnostics and
alpha/beta diversity, with the covariate decomposition the lead requires.

What this script establishes (not "differential species" conclusions):

1.  Is the species table a composition?  Per-sample sums, detected-species
    counts, Good's coverage, zero-inflation structure, rank-abundance curve.
    Reported so that every downstream log-ratio step is justified on evidence.
2.  Alpha diversity (Shannon, Simpson, inverse Simpson, Pielou evenness,
    observed richness, Chao1) by Group1 (lipid, definition-contaminated per C6)
    and by Group2 (dampness, orthogonal per C7), each
        (a) unadjusted, and
        (b) adjusted for Gender + Age + BMI (forced in, never selected per C1).
3.  Beta diversity: Bray-Curtis and Aitchison distances, PCoA ordination,
    PERMANOVA and betadisper.  Distances are exported so that the R script
    eda_02_beta.R can run vegan::adonis2 (marginal, adjusted) and
    vegan::betadisper on exactly the same numbers.

Outputs -> outputs/02_microbiome/eda/
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import io, paths, stats, repro  # noqa: E402

import statsmodels.api as sm
import statsmodels.formula.api as smf

LAYER = "microbiome"
SUBDIR = "eda"
PREV = io.PRIOR_PREVALENCE_FILTER  # 0.10

rec = repro.start_run(
    script="eda_02_composition",
    seeds={"perm": repro.derive_seed("micro:eda:permanova"),
           "boot": repro.derive_seed("micro:eda:alpha_boot")},
    note="t16 compositionality diagnostics + alpha/beta diversity, unadjusted and adjusted",
)

# ------------------------------------------------------------------ inputs --
ss = io.sample_sheet().set_index("SampleID")
sp_raw = io.read_species()                       # samples x species, percent
sp = io.filter_prevalence(sp_raw, PREV)
pw = io.filter_prevalence(io.pathways_unstratified(), PREV)
rec.add_input(paths.PROCESSED_FILES["species"], "features_species.tsv")
rec.add_input(paths.PROCESSED_FILES["pathways"], "features_pathways_unstratified.tsv")


def reclose(df: pd.DataFrame, label: str, target: float = 100.0) -> pd.DataFrame:
    """Re-normalise a prevalence-filtered table back to a closed composition.

    MetaPhlAn's own table is closed to within rounding (per-sample total
    98.79-100.00 %).  Dropping rare taxa re-opens it, and in this cohort the
    loss is not always small: the median sample loses 0.33 % of its community
    but 12/122 samples lose 5-25 % (minimum retained total 74.91 %), because in
    those samples a large share of the community sits in species below 10 %
    prevalence.  Alpha diversity and every log-ratio / distance computation
    assume a composition, so the filtered table is re-closed here and the
    pre-closing totals are recorded so the correction is auditable rather than
    silent.

    ``target`` keeps the original scale: percent (100) for the species table,
    fraction (1) for the non-stratified pathway table.
    """
    s = df.sum(axis=1)
    out = df.div(s, axis=0) * target
    scale_unit = target / 100.0
    print(f"[reclose] {label}: pre-closing total {s.min():.2f}-{s.max():.2f} "
          f"(median {s.median():.2f}); "
          f"n<{95 * scale_unit:g} = {(s < 95 * scale_unit).sum()} -> re-closed to {target:g}")
    return out, s


sp, sp_pre = reclose(sp, "species", target=100.0)
# The pathway table is delivered already closed (per-sample sum exactly 1.000);
# re-closing is a no-op there but is applied for uniformity and checked.
pw, pw_pre = reclose(pw, "pathways", target=1.0)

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

summary: dict = {"inputs": {"n_samples": int(len(ss)),
                            "n_species_raw": int(sp_raw.shape[1]),
                            "n_species_filtered": int(sp.shape[1]),
                            "prevalence_filter": PREV,
                            "n_pathways_filtered": int(pw.shape[1])}}

# ------------------------------------------- 1. compositionality diagnostics --
tot_raw = sp_raw.sum(axis=1)
det_raw = (sp_raw > 0).sum(axis=1)
tot = sp.sum(axis=1)
detected = (sp > 0).sum(axis=1)
zero_cells = (sp == 0).sum(axis=1)

comp = pd.DataFrame({
    "sample": sp.index,
    "sum_percent": tot.values,
    "detected_species": detected.values,
    "zero_species": zero_cells.values,
    "pct_cells_zero": (zero_cells / sp.shape[1] * 100).values,
    "min_nonzero_percent": sp.replace(0, np.nan).min(axis=1).values,
}).set_index("sample")

# Good's coverage: 1 - (number of species observed exactly once)/N.
# MetaPhlAn reports relative abundance, not counts, so "observed once" is not
# identifiable.  We therefore report an abundance-based analogue: the share of
# the community carried by the rarest 10 % of detected species, and the share
# carried by singleton-prevalence (prevalence == 1 sample) species, which is
# the quantity that actually inflates richness estimators here.
prev_counts = (sp > 0).sum(axis=0)                 # per species, #samples detected
singletons = sp.columns[prev_counts == 1]
doubletons = sp.columns[prev_counts == 2]
comp["n_singleton_species_present"] = (sp[singletons] > 0).sum(axis=1).values
comp["n_doubleton_species_present"] = (sp[doubletons] > 0).sum(axis=1).values
rare_share = []
for i in range(sp.shape[0]):
    v = np.sort(sp.iloc[i].values)[::-1]
    k = max(1, int(np.ceil(0.10 * (v > 0).sum())))
    rare_share.append(v[v > 0][-k:].sum() / v.sum() * 100 if v.sum() > 0 else np.nan)
comp["rarest10pct_share_percent"] = rare_share

summary["compositionality"] = {
    "note": "three tiers are reported: 'source' = the MetaPhlAn table as "
            "delivered (506 species); 'filtered_open' = after the 10 % "
            "prevalence filter, which re-opens the composition; 'closed' = the "
            "analysis table actually used downstream, re-normalised to 100 %. "
            "The gap between 'filtered_open' and 'closed' is the amount the "
            "prevalence filter removed and is the reason re-closing is needed.",
    "prevalence_filter": PREV,
    "n_species_analysed": int(sp.shape[1]),
    "sum_percent_mean": float(tot.mean()), "sum_percent_sd": float(tot.std()),
    "sum_percent_min": float(tot.min()), "sum_percent_max": float(tot.max()),
    "detected_mean": float(detected.mean()), "detected_sd": float(detected.std()),
    "detected_min": int(detected.min()), "detected_max": int(detected.max()),
    "zero_fraction_all_cells": float((sp == 0).values.mean()),
    "n_species_prevalence_gt10": int(sp.shape[1]),
    "n_species_prevalence_gt50": int((prev_counts > 0.5 * len(ss)).sum()),
    "n_singleton_species": int(len(singletons)),
    "n_doubleton_species": int(len(doubletons)),
    "abundance_scale": "percent of community (MetaPhlAn rel_ab), no absolute depth",
}
# Tier 2: after the prevalence filter, before re-closing.
summary["compositionality"]["filtered_open"] = {
    "sum_percent_mean": float(sp_pre.mean()), "sum_percent_sd": float(sp_pre.std()),
    "sum_percent_min": float(sp_pre.min()), "sum_percent_max": float(sp_pre.max()),
    "n_samples_below_95": int((sp_pre < 95).sum()),
    "n_samples_below_80": int((sp_pre < 80).sum()),
    "lost_percent_median": float((tot_raw - sp_pre).median()),
    "lost_percent_max": float((tot_raw - sp_pre).max()),
    "lowest_samples": [str(x) for x in sp_pre.sort_values().index[:5]],
}
# Tier 1: the source table.
summary["compositionality"]["source"] = {
    "n_species": int(sp_raw.shape[1]),
    "sum_percent_mean": float(tot_raw.mean()), "sum_percent_sd": float(tot_raw.std()),
    "sum_percent_min": float(tot_raw.min()), "sum_percent_max": float(tot_raw.max()),
    "n_samples_below_95": int((tot_raw < 95).sum()),
    "detected_mean": float(det_raw.mean()), "detected_sd": float(det_raw.std()),
    "detected_min": int(det_raw.min()), "detected_max": int(det_raw.max()),
    "zero_fraction_all_cells": float((sp_raw == 0).values.mean()),
    "n_species_prevalence_gt50": int(((sp_raw > 0).mean(axis=0) > 0.5).sum()),
    "min_nonzero_percent": float(sp_raw.replace(0, np.nan).min().min()),
    "median_nonzero_percent": float(sp_raw.replace(0, np.nan).stack().median()),
}
# Per-sample audit table of what the prevalence filter cost each sample.
prev_audit = pd.DataFrame({
    "sample": sp_raw.index,
    "source_sum_percent": tot_raw.values,
    "filtered_sum_percent": sp_pre.values,
    "lost_percent": (tot_raw - sp_pre).values,
    "detected_source": det_raw.values,
    "detected_analysed": detected.values,
}).set_index("sample")
prev_audit["below_95_after_filter"] = prev_audit["filtered_sum_percent"] < 95
repro.save_table(prev_audit.reset_index(), "prevalence_filter_audit.tsv",
                 layer=LAYER, subdir=SUBDIR, rec=rec,
                 note="per-sample abundance removed by the 10% prevalence filter")
repro.save_table(comp.reset_index(), "composition_diagnostics.tsv", layer=LAYER,
                 subdir=SUBDIR, rec=rec, note="per-sample composition diagnostics")

# rank-abundance curve (mean over samples, with quartiles)
order = sp.mean(axis=0).sort_values(ascending=False).index
ra = pd.DataFrame({"rank": np.arange(1, len(order) + 1),
                   "species": list(order),
                   "mean_percent": sp[order].mean(axis=0).values,
                   "q25_percent": sp[order].quantile(0.25).values,
                   "q75_percent": sp[order].quantile(0.75).values,
                   "prevalence": (sp[order] > 0).mean(axis=0).values})
repro.save_table(ra, "rank_abundance_species.tsv", layer=LAYER, subdir=SUBDIR, rec=rec)
pw_order = pw.mean(axis=0).sort_values(ascending=False).index
ra_pw = pd.DataFrame({"rank": np.arange(1, len(pw_order) + 1),
                      "pathway": list(pw_order),
                      "mean_rel_ab": pw[pw_order].mean(axis=0).values,
                      "prevalence": (pw[pw_order] > 0).mean(axis=0).values})
repro.save_table(ra_pw, "rank_abundance_pathways.tsv", layer=LAYER, subdir=SUBDIR, rec=rec)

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

pres = (sp > 0).astype(int).values
alpha = pd.DataFrame({
    "sample": sp.index,
    "observed_richness": pres.sum(axis=1),
    "chao1": chao1(pres),
    "shannon": shannon(sp),
    "simpson": simpson(sp),
    "inv_simpson": 1.0 / simpson(sp),
    "pielou": shannon(sp) / np.log(np.maximum(pres.sum(axis=1), 2)),
}, index=sp.index)
alpha["Group1"] = cov["Group1"]
alpha["Group2"] = cov["Group2"]
alpha["four_cell"] = cov["four_cell"]
alpha["Gender"] = cov["is_male"]
alpha["is_male"] = cov["is_male"]
alpha["is_DL"] = cov["is_DL"]
alpha["is_DPN"] = cov["is_DPN"]
alpha["Age"] = cov["Age"]
alpha["BMI"] = cov["BMI"]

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
                                   seed=repro.derive_seed(f"micro:eda:alpha:{v}:{label}"))
        rows.append({"contrast": label, "index": v, "n_a": int(len(a)), "n_b": int(len(b)),
                     "mean_a": float(a.mean()), "sd_a": float(a.std()),
                     "mean_b": float(b.mean()), "sd_b": float(b.std()),
                     "hedges_g": float(g), "wilcoxon_p": w["p_value"],
                     "hl_shift": w["hl_shift"], **r})
alpha_tests = pd.DataFrame(rows)
# BH within contrast x family (alpha diversity is one family of 6 tests each)
alpha_tests["q_adj"] = np.nan
for c in alpha_tests["contrast"].unique():
    m = alpha_tests["contrast"] == c
    alpha_tests.loc[m, "q_adj"] = stats.bh_fdr(alpha_tests.loc[m, "p_adj"].values)
alpha_tests["q_unadj"] = np.nan
for c in alpha_tests["contrast"].unique():
    m = alpha_tests["contrast"] == c
    alpha_tests.loc[m, "q_unadj"] = stats.bh_fdr(alpha_tests.loc[m, "p_unadj"].values)
repro.save_table(alpha_tests, "alpha_diversity_tests.tsv", layer=LAYER, subdir=SUBDIR, rec=rec,
                 note="unadjusted and Gender+Age+BMI adjusted, Hedges g + Wilcoxon")
repro.save_table(alpha.reset_index(drop=True), "alpha_diversity_values.tsv", layer=LAYER,
                 subdir=SUBDIR, rec=rec)
summary["alpha"] = {
    "n_tests": int(len(alpha_tests)),
    "n_q_adj_lt_0.05": int((alpha_tests["q_adj"] < 0.05).sum()),
    "min_q_adj": float(np.nanmin(alpha_tests["q_adj"])),
    "n_p_unadj_lt_0.05": int((alpha_tests["p_unadj"] < 0.05).sum()),
    "expected_false_positives_at_0.05": float(0.05 * len(alpha_tests)),
}

# Sex-stratified alpha (C3: report sex-stratified effect sizes, not only adjustment)
rows = []
for sx, sname in [(0, "female"), (1, "male")]:
    d = alpha[alpha["Gender"] == sx]
    for v in ALPHA_VARS:
        a = d.loc[d["Group1"] == "DL", v]
        b = d.loc[d["Group1"] == "NL", v]
        rows.append({"stratum": sname, "contrast": "DL_vs_NL", "index": v,
                     "n_DL": int(len(a)), "n_NL": int(len(b)),
                     "mean_DL": float(a.mean()), "mean_NL": float(b.mean()),
                     "hedges_g": float(stats.hedges_g(a.values, b.values)),
                     "wilcoxon_p": float(stats.wilcoxon_effects(
                         a.values, b.values, n_boot=1000,
                         seed=repro.derive_seed(f"micro:eda:alpha:sex:{sname}:{v}"))["p_value"])})
sex_alpha = pd.DataFrame(rows)
sex_alpha["q"] = np.nan
for s in sex_alpha["stratum"].unique():
    m = sex_alpha["stratum"] == s
    sex_alpha.loc[m, "q"] = stats.bh_fdr(sex_alpha.loc[m, "wilcoxon_p"].values)
repro.save_table(sex_alpha, "alpha_diversity_sex_stratified.tsv", layer=LAYER, subdir=SUBDIR, rec=rec)

# --------------------------------------------------------- 3. beta diversity --
dist_bc = stats.bray_curtis(sp)
dist_ai = stats.aitchison_distance(sp)
np.savetxt(paths.out("dist_bray_curtis.tsv", layer=LAYER, subdir=SUBDIR), dist_bc,
           delimiter="\t", fmt="%.10g")
np.savetxt(paths.out("dist_aitchison.tsv", layer=LAYER, subdir=SUBDIR), dist_ai,
           delimiter="\t", fmt="%.10g")
pd.Series(sp.index, name="sample").to_csv(
    paths.out("dist_sample_order.tsv", layer=LAYER, subdir=SUBDIR), sep="\t", index=False)

beta_rows = []
for dname, D in [("bray_curtis", dist_bc), ("aitchison", dist_ai)]:
    for gcol, glabel in [("Group1", "DL_vs_NL"), ("Group2", "DPN_vs_ND"),
                         ("four_cell", "four_cell")]:
        r = stats.permanova_permutation(
            D, cov[gcol].values, n_perm=9999,
            seed=repro.derive_seed(f"micro:eda:permanova:{dname}:{gcol}"))
        beta_rows.append({"distance": dname, "grouping": gcol, "contrast": glabel,
                          **r, "adjusted": False})
beta = pd.DataFrame(beta_rows)
repro.save_table(beta, "beta_permanova_unadjusted.tsv", layer=LAYER, subdir=SUBDIR, rec=rec,
                 note="9999 permutations; adjusted models are in eda_02_beta.R (vegan adonis2)")

pcoa = {}
for dname, D in [("bray_curtis", dist_bc), ("aitchison", dist_ai)]:
    p = stats.pcoa(D, n_components=5)
    pcoa[dname] = p
    co = pd.DataFrame(p["coords"], index=sp.index,
                      columns=[f"PCoA{i + 1}" for i in range(p["coords"].shape[1])])
    co = co.join(cov[["Group1", "Group2", "four_cell", "is_male", "Age", "BMI"]])
    repro.save_table(co.reset_index().rename(columns={"index": "sample"}),
                     f"pcoa_coords_{dname}.tsv", layer=LAYER, subdir=SUBDIR, rec=rec,
                     note="explained: " + ",".join(f"{x:.4f}" for x in p["explained"]))
summary["pcoa_explained"] = {k: [float(x) for x in v["explained"]] for k, v in pcoa.items()}

# pathway-level beta (unstratified, closed composition -> Aitchison is legitimate)
dist_pw = stats.aitchison_distance(pw)
np.savetxt(paths.out("dist_aitchison_pathways.tsv", layer=LAYER, subdir=SUBDIR), dist_pw,
           delimiter="\t", fmt="%.10g")
pw_rows = []
for gcol, glabel in [("Group1", "DL_vs_NL"), ("Group2", "DPN_vs_ND")]:
    r = stats.permanova_permutation(dist_pw, cov[gcol].values, n_perm=9999,
                                    seed=repro.derive_seed(f"micro:eda:permanova:pw:{gcol}"))
    pw_rows.append({"distance": "aitchison_pathways", "grouping": gcol, "contrast": glabel,
                    **r, "adjusted": False})
repro.save_table(pd.DataFrame(pw_rows), "beta_permanova_pathways.tsv", layer=LAYER,
                 subdir=SUBDIR, rec=rec)

# ------------------------------------------------------- 4. covariate balance --
bal = []
for gcol, first, second in [("Group1", "DL", "NL"), ("Group2", "DPN", "ND")]:
    a = cov[cov[gcol] == first]
    b = cov[cov[gcol] == second]
    for v in ["is_male", "Age", "BMI", "Shi_score"]:
        bal.append({"grouping": gcol, "variable": v,
                    "smd": float(stats.smd(a[v].values, b[v].values)),
                    "mean_first": float(a[v].mean()), "mean_second": float(b[v].mean()),
                    "first_label": first, "second_label": second})
repro.save_table(pd.DataFrame(bal), "covariate_balance.tsv", layer=LAYER, subdir=SUBDIR, rec=rec)

# ------------------------------------------------------------- 5. summaries --
summary["alpha_table"] = alpha_tests.round(4).to_dict(orient="records")
summary["beta_table"] = beta.round(4).to_dict(orient="records")
repro.save_json(summary, "eda_02_summary.json", layer=LAYER, subdir=SUBDIR, rec=rec)

rec.note(f"species {sp.shape}, pathways {pw.shape}, alpha tests {len(alpha_tests)}")
path = repro.finish_run(rec)
print(json.dumps({k: v for k, v in summary.items() if k in
                  ("compositionality", "alpha", "pcoa_explained")}, indent=2))
print("[eda_02] done ->", paths.rel(path))
