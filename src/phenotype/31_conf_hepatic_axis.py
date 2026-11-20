#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""t3-A / 31_conf_hepatic_axis.py -- hepatic-axis confirmatory table (deliverable A)
plus dampness-adjustment sensitivity models (board item (2)).

Deliverable A: outputs/01_phenotype/confirmed/hepatic_axis_confirmed.tsv
  P01 AST / P02 ALT / P03 AST-ALT, ln scale, adjusted Age + BMI + DL (Group1),
  sex-stratified columns (female/male), effect size, 95% CI, p, q (BH family=3),
  E-values (1.68 / 2.35 anchors).  Wording locked to C13/C10: "subclinical
  gradient within the normal reference range"; GGT/GLB/ALB_GLB excluded
  (sex-driven, C13).

Board item (2): hepatic_dampness_sensitivity.tsv -- for each of the three
outcomes, the DL contrast refit with and without a dampness term:
  pooled lineage  : ln(y) ~ DL + Age + BMI [+ Group2bin | + Shi_score]
  C3 lineage      : ln(y) ~ DL + Age + Gender + BMI [+ Group2bin | + Shi_score]
All models deterministic OLS on ln scale; q = BH within each model (family=3).

Reproduction guards (vs frozen eda artifacts):
  * beta/se/CI vs hepatic_pooled.tsv (rounded 5 dp -> tol 6e-6)
  * p vs hepatic_pooled.tsv p_adj (full precision -> rel tol 1e-8)
  * sex strata + interaction vs hepatic_by_sex.tsv (tol 6e-6 beta, 1e-6 p)
  * E-values vs hepatic_evalue.tsv (3 dp -> tol 5e-4)
  * Blom caliber carried from univariate_results.tsv (R10-verified, copied
    with provenance, not recomputed here).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "utils"))

from utils import io, paths, repro  # noqa: E402
from utils import stats as S  # noqa: E402
import eda_vars as E  # noqa: E402

EDA = paths.out("01_phenotype", "eda")
OUT = paths.out("01_phenotype", "confirmed")
OUT.mkdir(parents=True, exist_ok=True)

SEED = repro.BASE_SEED

HEP = [("AST", "P01", "AST"),
       ("ALT", "P02", "ALT"),
       ("AST_ALT", "P03", "AST/ALT ratio")]

MODELS = [
    ("pooled_age_bmi", ["DL", "Age", "BMI"]),
    ("pooled_age_bmi_plus_group2", ["DL", "Age", "BMI", "Group2bin"]),
    ("pooled_age_bmi_plus_shi", ["DL", "Age", "BMI", "Shi_score"]),
    ("c3_gender", ["DL", "Age", "Gender", "BMI"]),
    ("c3_gender_plus_group2", ["DL", "Age", "Gender", "BMI", "Group2bin"]),
    ("c3_gender_plus_shi", ["DL", "Age", "Gender", "BMI", "Shi_score"]),
]


def _ols_ln(y: pd.Series, terms: pd.DataFrame):
    """OLS on ln(y) ~ 1 + terms; returns beta/se/ci/p for the FIRST term (DL)."""
    yy = np.log(y.values.astype(float))
    X = np.column_stack([np.ones(len(yy))] + [terms[t].values.astype(float) for t in terms.columns])
    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    resid = yy - X @ beta
    dof = len(yy) - X.shape[1]
    sigma2 = float(resid @ resid) / dof
    XtX_inv = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(XtX_inv) * sigma2)
    tstat = beta / se
    p = 2.0 * sps.t.sf(np.abs(tstat), dof)
    tcrit = sps.t.ppf(0.975, dof)
    return {
        "n": int(len(yy)),
        "beta": float(beta[1]),
        "se": float(se[1]),
        "ci_low": float(beta[1] - tcrit * se[1]),
        "ci_high": float(beta[1] + tcrit * se[1]),
        "p": float(p[1]),
        "dof": int(dof),
    }


def _evalue(beta: float, lo: float, hi: float):
    ev = S.e_value_for_estimate(beta, lo, hi, measure="beta")
    return float(ev["e_value"]), float(ev["e_value_ci"])


def main() -> None:
    rec = repro.start_run(
        script=__file__,
        output_dir=OUT,
        seeds={"base": SEED},
        note="t3 deliverable A: hepatic_axis_confirmed.tsv (P01/P02/P03, ln scale, Age+BMI+DL, "
             "sex strata, q family=3, E-values) + hepatic_dampness_sensitivity.tsv (with/without "
             "dampness adjustment, 6 models x 3 outcomes). Frozen-reproduction guarded.",
    )
    try:
        rec.add_input(str(paths.RAW_FILES["metadata"]), "raw clinical metadata")
        for name in ("hepatic_pooled.tsv", "hepatic_by_sex.tsv", "hepatic_evalue.tsv",
                     "univariate_results.tsv"):
            rec.add_input(str(EDA / name), f"frozen eda artifact (reproduction guard / provenance)")

        md = io.read_metadata()
        md = md.copy()
        md["DL"] = (md["Group1"] == "DL").astype(float)
        md["male"] = (md["Gender"] == 1).astype(float)
        md["Group2bin"] = (md["Group2"] == "DPN").astype(float)

        frozen_pooled = pd.read_csv(EDA / "hepatic_pooled.tsv", sep="\t").set_index("variable")
        frozen_sex = pd.read_csv(EDA / "hepatic_by_sex.tsv", sep="\t")
        frozen_ev = pd.read_csv(EDA / "hepatic_evalue.tsv", sep="\t")
        frozen_ev = frozen_ev[frozen_ev["sex"] == "pooled"].set_index("variable")
        univ = pd.read_csv(EDA / "univariate_results.tsv", sep="\t")
        univ = univ[(univ["contrast"] == "DL_vs_NL")].set_index("variable")

        guards = []

        rows = []
        sens_rows = []
        for var, cid, lab in HEP:
            sub = md[md[var].notna() & md["Age"].notna() & md["BMI"].notna()
                     & md["Gender"].notna() & md["Group1"].notna()].copy()
            sub["ly"] = np.log(sub[var].astype(float))

            # ---- primary ln caliber: Age + BMI + DL (pooled) ----
            m = _ols_ln(sub[var], sub[["DL", "Age", "BMI"]])
            ev_p, ev_ci = _evalue(m["beta"], m["ci_low"], m["ci_high"])

            # ---- C3 caliber: Age + Gender + BMI ----
            m_c3 = _ols_ln(sub[var], sub[["DL", "Age", "Gender", "BMI"]])

            # ---- sex strata (same Age+BMI model within stratum) ----
            f_sub = sub[sub["male"] == 0]
            m_f = _ols_ln(f_sub[var], f_sub[["DL", "Age", "BMI"]])
            m_sub = sub[sub["male"] == 1]
            m_m = _ols_ln(m_sub[var], m_sub[["DL", "Age", "BMI"]])

            # ---- sex interaction: ly ~ 1 + DL + male + DL:male + Age + BMI ----
            X = np.column_stack([
                np.ones(len(sub)), sub["DL"], sub["male"], sub["DL"] * sub["male"],
                sub["Age"], sub["BMI"],
            ])
            yy = sub["ly"].values.astype(float)
            beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
            resid = yy - X @ beta
            dof = len(yy) - X.shape[1]
            sigma2 = float(resid @ resid) / dof
            se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * sigma2)
            tstat = beta / se
            pvec = 2.0 * sps.t.sf(np.abs(tstat), dof)
            tcrit = sps.t.ppf(0.975, dof)
            inter = dict(beta=float(beta[3]), se=float(se[3]),
                         ci_low=float(beta[3] - tcrit * se[3]),
                         ci_high=float(beta[3] + tcrit * se[3]),
                         p=float(pvec[3]))

            # ---- frozen guards ----
            fp = frozen_pooled.loc[var]
            guards.append((f"beta_pooled::{var}", abs(m["beta"] - float(fp["beta_adj"])) <= 6e-6,
                           f"mine={m['beta']:.8f} frozen={fp['beta_adj']}"))
            guards.append((f"p_pooled::{var}",
                           abs(m["p"] - float(fp["p_adj"])) / float(fp["p_adj"]) <= 1e-8,
                           f"mine={m['p']:.6e} frozen={fp['p_adj']}"))
            fe = frozen_ev.loc[var]
            guards.append((f"evalue::{var}", abs(ev_p - float(fe["e_value_point"])) <= 5e-4,
                           f"mine={ev_p:.6f} frozen={fe['e_value_point']}"))
            guards.append((f"evalue_ci::{var}", abs(ev_ci - float(fe["e_value_ci"])) <= 5e-4,
                           f"mine={ev_ci:.6f} frozen={fe['e_value_ci']}"))
            fs_f = frozen_sex[(frozen_sex["variable"] == var) & (frozen_sex["sex"] == "female")].iloc[0]
            fs_m = frozen_sex[(frozen_sex["variable"] == var) & (frozen_sex["sex"] == "male")].iloc[0]
            fs_i = frozen_sex[(frozen_sex["variable"] == var) & (frozen_sex["sex"] == "interaction_test")].iloc[0]
            guards.append((f"beta_female::{var}", abs(m_f["beta"] - float(fs_f["beta"])) <= 6e-6,
                           f"mine={m_f['beta']:.8f} frozen={fs_f['beta']}"))
            guards.append((f"p_female::{var}", abs(m_f["p"] - float(fs_f["p"])) <= 1e-6,
                           f"mine={m_f['p']:.8f} frozen={fs_f['p']}"))
            guards.append((f"beta_male::{var}", abs(m_m["beta"] - float(fs_m["beta"])) <= 6e-6,
                           f"mine={m_m['beta']:.8f} frozen={fs_m['beta']}"))
            guards.append((f"p_male::{var}", abs(m_m["p"] - float(fs_m["p"])) <= 1e-6,
                           f"mine={m_m['p']:.8f} frozen={fs_m['p']}"))
            guards.append((f"p_inter::{var}", abs(inter["p"] - float(fs_i["inter_p"])) <= 1e-6,
                           f"mine={inter['p']:.8f} frozen={fs_i['inter_p']}"))

            # ---- Blom caliber provenance (frozen, R10-verified) ----
            ub = univ.loc[var]
            rows.append({
                "candidate_id": cid,
                "variable": var,
                "label": lab,
                "unit": E_UNIT.get(var, ""),
                "n": m["n"],
                "n_DL": int((sub["DL"] == 1).sum()),
                "n_NL": int((sub["DL"] == 0).sum()),
                "median_DL": float(sub.loc[sub["DL"] == 1, var].median()),
                "median_NL": float(sub.loc[sub["DL"] == 0, var].median()),
                # primary ln caliber, adjusted Age+BMI+DL
                "beta_ln": round(m["beta"], 6),
                "se_ln": round(m["se"], 6),
                "ci_low_ln": round(m["ci_low"], 6),
                "ci_high_ln": round(m["ci_high"], 6),
                "p_ln": m["p"],
                "q_fam3_ln": np.nan,  # filled after the loop
                "pct_change_ln": round(100.0 * (np.exp(m["beta"]) - 1.0), 4),
                "e_value_point": round(ev_p, 3),
                "e_value_ci": round(ev_ci, 3),
                "within_ref_range": bool(fp["within_ref_range"]),
                # C3 caliber (Gender forced into the model)
                "beta_ln_gender_adj": round(m_c3["beta"], 6),
                "se_ln_gender_adj": round(m_c3["se"], 6),
                "ci_low_ln_gender_adj": round(m_c3["ci_low"], 6),
                "ci_high_ln_gender_adj": round(m_c3["ci_high"], 6),
                "p_ln_gender_adj": m_c3["p"],
                # sex strata (described, NOT claimed as effect modification -- interaction n.s.)
                "female_n": m_f["n"], "female_n_DL": int((f_sub["DL"] == 1).sum()),
                "female_beta_ln": round(m_f["beta"], 6),
                "female_ci_low_ln": round(m_f["ci_low"], 6),
                "female_ci_high_ln": round(m_f["ci_high"], 6),
                "female_p_ln": m_f["p"],
                "male_n": m_m["n"], "male_n_DL": int((m_sub["DL"] == 1).sum()),
                "male_beta_ln": round(m_m["beta"], 6),
                "male_ci_low_ln": round(m_m["ci_low"], 6),
                "male_ci_high_ln": round(m_m["ci_high"], 6),
                "male_p_ln": m_m["p"],
                "sex_inter_beta_ln": round(inter["beta"], 6),
                "sex_inter_ci_low_ln": round(inter["ci_low"], 6),
                "sex_inter_ci_high_ln": round(inter["ci_high"], 6),
                "sex_inter_p_ln": inter["p"],
                # Blom caliber provenance (frozen univariate_results.tsv, family of 58)
                "blom_beta_adj_frozen": float(ub["beta_adj"]),
                "blom_se_adj_frozen": float(ub["se_adj"]),
                "blom_ci_low_adj_frozen": float(ub["ci_low_adj"]),
                "blom_ci_high_adj_frozen": float(ub["ci_high_adj"]),
                "blom_p_adj_frozen": float(ub["p_adj"]),
                "blom_q_adj_fam58_frozen": float(ub["q_adj"]),
                "blom_hedges_g_frozen": float(ub["hedges_g"]),
                # Hedges g on the ln scale actually used by the regression above
                # (round-3 review M1): the frozen Blom column is the raw-scale
                # counterpart, so both calibers live here with distinct names.
                "hedges_g_ln": round(S.hedges_g(np.log(sub.loc[sub["DL"] == 1, var].dropna()),
                                                np.log(sub.loc[sub["DL"] == 0, var].dropna())), 6),
                "blom_cliffs_delta_frozen": float(ub["cliffs_delta"]),
                "note": NOTE[var],
            })
            assert int(fp["n_adj"]) == m["n"], f"n mismatch for {var}: {m['n']} vs {fp['n_adj']}"

            # ---- dampness sensitivity models (board item 2) ----
            for model_name, terms in MODELS:
                cols = [t for t in terms if t != "DL"]
                mm = _ols_ln(sub[var], sub[["DL"] + cols])
                sens_rows.append({
                    "outcome": var,
                    "candidate_id": cid,
                    "model": model_name,
                    "terms": "+".join(terms),
                    "n": mm["n"],
                    "beta_DL": mm["beta"],
                    "se": mm["se"],
                    "ci_low": mm["ci_low"],
                    "ci_high": mm["ci_high"],
                    "p": mm["p"],
                    "q_bh3_within_model": np.nan,  # filled after the loop
                    "pct_change": round(100.0 * (np.exp(mm["beta"]) - 1.0), 4),
                    "note": SENS_NOTE[model_name],
                })

        # ---- q with family=3 within each table ----
        ax = pd.DataFrame(rows)
        ax["q_fam3_ln"] = S.bh_fdr(ax["p_ln"].values)
        ax["q_fam3_ln"] = ax["q_fam3_ln"].astype(float)
        # guard: q family=3 vs frozen family=4 derivation
        fam3_expected = S.bh_fdr([float(frozen_pooled.loc["AST", "p_adj"]),
                                  float(frozen_pooled.loc["ALT", "p_adj"]),
                                  float(frozen_pooled.loc["AST_ALT", "p_adj"])])
        for v, qv, qe in zip(("AST", "ALT", "AST_ALT"), ax["q_fam3_ln"], fam3_expected):
            guards.append((f"q_fam3::{v}", abs(qv - qe) <= 1e-12, f"mine={qv:.8e} expected-from-frozen={qe:.8e}"))

        sx = pd.DataFrame(sens_rows)
        for model_name in sx["model"].unique():
            mask = sx["model"] == model_name
            sx.loc[mask, "q_bh3_within_model"] = S.bh_fdr(sx.loc[mask, "p"].values)
        # delta beta vs the corresponding main model (no dampness term)
        for lineage, main_model in (("pooled", "pooled_age_bmi"), ("c3", "c3_gender")):
            main = sx[sx["model"] == main_model].set_index("outcome")["beta_DL"]
            mask = sx["model"].str.startswith(lineage) & ~sx["model"].isin([main_model])
            sx.loc[mask, "delta_beta_vs_main"] = sx.loc[mask].apply(
                lambda r: r["beta_DL"] - main[r["outcome"]], axis=1)

        ax = E.round_numeric_except_pq(ax, ndigits=6)
        sx = E.round_numeric_except_pq(sx, ndigits=6)

        repro.save_table(ax, "hepatic_axis_confirmed.tsv", layer="phenotype",
                         subdir="confirmed", rec=rec, index=False,
                         note="P01/P02/P03 confirmed: ln scale, adjusted Age+BMI+DL (pooled), "
                              "sex strata described (interaction n.s. -> NOT claimed as effect "
                              "modification), q = BH family=3 over the three ln-caliber p values, "
                              "E-values from the ln caliber. Blom caliber columns carried frozen "
                              "from eda/univariate_results.tsv (R10-verified, BH family=58). "
                              "C10/C13 wording: subclinical gradient within the normal reference "
                              "range; GGT/GLB/ALB_GLB excluded (sex-driven).")
        repro.save_table(sx, "hepatic_dampness_sensitivity.tsv", layer="phenotype",
                         subdir="confirmed", rec=rec, index=False,
                         note="DL contrast refit with and without dampness adjustment: pooled "
                              "(Age+BMI) and C3 (Age+Gender+BMI) lineages, each with +Group2 "
                              "binary and +Shi_score continuous variants; q = BH within model "
                              "(family=3); delta_beta_vs_main = change vs the no-dampness model "
                              "of the same lineage.")

        n_fail = sum(1 for _, ok, _ in guards if not ok)
        print("== frozen reproduction guards ==")
        for name, ok, detail in guards:
            print(f"  {'PASS' if ok else 'FAIL'}  {name:24s} {detail}")
        print(f"guards: {len(guards)} total, {n_fail} failed")
        if n_fail:
            raise RuntimeError(f"{n_fail} frozen-reproduction guards failed -- see log")
        print(f"hepatic_axis_confirmed rows={len(ax)}; dampness_sensitivity rows={len(sx)}")
        print("q_fam3_ln:", dict(zip(ax["variable"], ax["q_fam3_ln"].round(8))))
        repro.finish_run(rec, status="ok")
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


E_UNIT = {"AST": "U/L", "ALT": "U/L", "AST_ALT": "ratio"}

NOTE = {
    "AST": ("C10(d): every observation is inside the reference interval (upper limit 40 U/L), so the "
            "grade is capped at B and the wording is fixed to 'subclinical gradient within the normal "
            "range'. C13: one of the only three hepatic markers allowed into a finding list. n=122: "
            "AST is a complete case (no missing values); no missingness caveat applies. Sex strata "
            "described; the sex interaction is not significant, so no effect-modification claim (C10(e))."),
    "ALT": ("C10(d): every observation is inside the reference interval (upper limit 40 U/L), so the "
            "grade is capped at B and the wording is fixed to 'subclinical gradient within the normal "
            "range'. C13: one of the only three hepatic markers allowed into a finding list. n=116: "
            "ALT is missing in 6 subjects, ALL of them in DL (MNAR, see hepatic_missingness.tsv); the "
            "best-case imputation sensitivity still gives beta=+0.277, p=0.0078 (hepatic_sensitivity.tsv). "
            "Sex strata described; the sex interaction is not significant, so no effect-modification claim (C10(e))."),
    "AST_ALT": ("C10(d): the ratio has no standalone reference interval; the wording is fixed to "
                "'subclinical gradient within the normal range' and the grade is capped at B. C13: one "
                "of the only three hepatic markers allowed into a finding list. n=118: AST_ALT is "
                "missing in 4 subjects; the source reports AST_ALT directly and its missingness is "
                "independent of ALT's 6 missing values (all 6 ALT-missing subjects have a reported "
                "AST_ALT, and the 4 AST_ALT-missing subjects all have ALT). Sex strata described; the "
                "sex interaction is not significant, so no effect-modification claim (C10(e))."),
}

SENS_NOTE = {
    "pooled_age_bmi": "main ln caliber (no dampness term)",
    "pooled_age_bmi_plus_group2": "with dampness as binary (Group2) covariate",
    "pooled_age_bmi_plus_shi": "with dampness as continuous Shi_score covariate",
    "c3_gender": "C3 caliber (Gender forced; no dampness term)",
    "c3_gender_plus_group2": "C3 caliber + dampness binary",
    "c3_gender_plus_shi": "C3 caliber + dampness continuous",
}


if __name__ == "__main__":
    main()
