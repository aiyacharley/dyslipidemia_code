#!/usr/bin/env python
"""t17 step 9 -- lipid-subtype description (descriptive only) and MDE export.

Two small deliverables that the memo and the manuscript both need, kept in one
script because they share the same design table.

(a) Lipid subtype strata.  Constraint C11 measured that `Group1=DL` is an OR over
four criteria and is dominated by isolated hypercholesterolaemia: of the 44 DL
subjects, 29 (65.9%) have high TC/LDL-C with normal TG and normal HDL-C, only 10
have any high TG and only 7 any low HDL-C.  A reader who sees "no metabolite
difference between DL and NL" will assume the cohort is a metabolic-syndrome
cohort and conclude metabolites are unrelated to lipids.  The strata below show
why that inference is wrong -- but with 29/10/7 subjects per group NOTHING here
may be tested.  No p-value is computed, no test is run, and the output is
labelled `descriptive_only_no_inference` in every row.  The point is to describe
the phenotype composition, not to compare it.

(b) Minimum detectable effect.  Every negative claim in this layer must be
readable as "no effect of at least this size at 80% power", so the numbers are
exported once, in one table, in the format the integration layer expects:
    layer / exposure / transform / mde_rho_80 / mde_beta_80 / method / note
`mde_beta_80` is the minimum detectable slope in the model's own units;
`mde_rho_80` is the equivalent partial correlation, computed from the t-to-r
identity so the number can be compared with the Spearman rho the results
actually quote.

Outputs: outputs/03_metabolomics/eda/confirm/
         (mde_by_exposure.tsv, lipid_subtype_description.tsv)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import io, paths, repro  # noqa: E402
import meta_common as M  # noqa: E402

Z_SUM = sps.norm.ppf(0.975) + sps.norm.ppf(0.80)


def mde_from_t(t: float, dof: int) -> float:
    """Convert a t statistic to the equivalent partial correlation."""
    return float(t / np.sqrt(t * t + dof))


def lipid_subtype(md: pd.DataFrame) -> pd.DataFrame:
    """Describe the four lipid-criterion patterns.  No tests, by design."""
    d = md.copy()
    crit_tc = d.TC >= 5.2
    crit_ldl = d.LDLC >= 3.4
    crit_tg = d.TG >= 1.7
    crit_hdl = d.HDLC < 1.0
    high_ldl_axis = crit_tc | crit_ldl
    # C11's definition: isolated hypercholesterolaemia = TC or LDL-C high, with
    # TG and HDL-C both normal.  Counted over DL subjects only.
    d["subtype"] = np.select(
        [d.Group1 == "NL",
         high_ldl_axis & ~crit_tg & ~crit_hdl,
         crit_tg & ~crit_hdl,
         crit_hdl & ~crit_tg,
         crit_tg & crit_hdl],
        ["NL (no criterion)", "isolated_hypercholesterolaemia",
         "high_TG_HDL_normal", "low_HDL_TG_normal", "high_TG_and_low_HDL"],
        default="other_combination")
    rows = []
    for subtype, sub in d.groupby("subtype", observed=True):
        rows.append(dict(
            subtype=subtype,
            n=int(len(sub)),
            pct_of_cohort=round(100 * len(sub) / len(d), 1),
            # share of the DL group -- undefined for the NL stratum itself
            pct_of_DL=np.nan if subtype.startswith("NL") else
            round(100 * len(sub) / int((d.Group1 == "DL").sum()), 1),
            n_female=int((sub.Gender == 0).sum()),
            n_male=int((sub.Gender == 1).sum()),
            median_age=float(sub.Age.median()),
            median_BMI=float(sub.BMI.median()),
            median_TC=float(sub.TC.median()),
            median_TG=float(sub.TG.median()),
            median_LDLC=float(sub.LDLC.median()),
            median_HDLC=float(sub.HDLC.median()),
            n_criteria_high_TC=int((sub.TC >= 5.2).sum()),
            n_criteria_high_TG=int((sub.TG >= 1.7).sum()),
            n_criteria_high_LDLC=int((sub.LDLC >= 3.4).sum()),
            n_criteria_low_HDLC=int((sub.HDLC < 1.0).sum()),
            analysis_status="descriptive_only_no_inference",
            note="n is far too small for any test; this table documents the "
                 "phenotypic heterogeneity of the DL group (C11) so that a "
                 "null metabolite result is not misread as 'metabolites are "
                 "unrelated to lipids'"))
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def mde_table(res: pd.DataFrame, ft: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Per-feature MDE, plus the plasmalogen subset summary."""
    rows = []
    for exposure, sub in res.groupby("exposure"):
        for label, mask in (("all_features", np.ones(len(sub), bool)),
                            ("plasmalogen_subset",
                             ft["is_plasmalogen"].reindex(sub.feature_id)
                             .fillna(False).to_numpy(bool)),
                            ("lipid_classes_only",
                             ft["is_lipid"].reindex(sub.feature_id)
                             .fillna(False).to_numpy(bool))):
            s = sub[mask]
            if s.empty:
                continue
            # mde_80 is not stored in the confirm table, so recompute it from the
            # feature's own standard error: MDE = (z_0.975 + z_0.80) * SE(beta)
            s = s.assign(mde_80=Z_SUM * s["se"])
            # MDE in the model's own units, from the feature's residual SD and
            # the exposure's spread; the per-feature SE already carries both.
            mde_beta = float(np.nanmedian(s.mde_80))
            # equivalent partial-r: r = t / sqrt(t^2 + dof), with t at the MDE
            dof = int(np.nanmedian(s.n)) - 5
            mde_rho = mde_from_t(mde_beta / float(np.nanmedian(s.se)), dof) \
                if np.isfinite(mde_beta) else np.nan
            rows.append(dict(
                layer=f"metabolome_{mode}", exposure=exposure,
                transform="clr", feature_set=label, n_features=int(len(s)),
                mde_beta_80=mde_beta, mde_rho_80=mde_rho,
                method=("median over features of (z_0.975 + z_0.80) * SE(beta); "
                        "SE from each feature's own residual SD"),
                note=("minimum effect detectable at 80% power, two-sided alpha "
                      "0.05, in CLR units per log-unit (ln_HDLC, ln_TG) or per "
                      "mmol/L (TC, LDLC). mde_rho_80 is the equivalent partial "
                      "correlation and is therefore a function of n alone "
                      "(t=2.80, dof=117 -> r=0.251): it says the smallest "
                      "detectable partial r is about 0.25, not that every "
                      "feature has the same sensitivity")))
            rows.append(dict(
                layer=f"metabolome_{mode}", exposure=exposure,
                transform="clr", feature_set=label + "_p25", n_features=int(len(s)),
                mde_beta_80=float(np.nanpercentile(s.mde_80, 25)),
                mde_rho_80=np.nan,
                method="25th percentile of per-feature MDE (the most sensitive "
                       "quartile of features)",
                note="reported so a reviewer can see the range, not just the median"))
    return pd.DataFrame(rows)


def composite_mde(mode: str, ft: pd.DataFrame, md: pd.DataFrame) -> pd.DataFrame:
    """MDE rows for the composite exposure ln(TG/HDL-C).

    The composite is not a column in confirm_all_models.tsv, so its per-feature
    SE cannot be read from there -- it is refitted here.  MDE must be quoted for
    the exposure the paper actually uses, otherwise the primary row would be the
    only candidate in the t19 table without a detectable-effect bound beside it.
    """
    mat = M.matrix(mode, transform="clr")
    mat = mat[list(ft.index)]
    raw = md["TG"].astype(float) / md["HDLC"].astype(float)
    x_all = np.log(raw)
    covs = ["Age", "Gender", "BMI"]
    ok = (x_all.notna() & md[covs].notna().all(axis=1)).to_numpy()
    x = x_all.to_numpy(float)[ok]
    cov = md.loc[ok, covs].to_numpy(float)
    y = mat.to_numpy(float)[ok]
    n = len(x)
    X = np.column_stack([np.ones(n), x, cov])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = n - X.shape[1]
    sigma2 = (resid ** 2).sum(axis=0) / dof
    se = np.sqrt(sigma2 * np.linalg.inv(X.T @ X)[1, 1])
    mde = Z_SUM * se
    is_pl = ft["is_plasmalogen"].astype(bool).to_numpy()
    is_lipid = ft["is_lipid"].astype(bool).to_numpy()
    rows = []
    for label, mask in (("all_features", np.ones(len(ft), bool)),
                        ("plasmalogen_subset", is_pl),
                        ("lipid_classes_only", is_lipid)):
        s = mde[mask]
        if not len(s):
            continue
        rows.append(dict(
            layer=f"metabolome_{mode}", exposure="ln_TG_HDL_ratio",
            transform="clr", feature_set=label, n_features=int(len(s)),
            mde_beta_80=float(np.nanmedian(s)),
            mde_rho_80=mde_from_t(float(np.nanmedian(s)) / float(np.nanmedian(se[mask])), dof),
            method=("median over features of (z_0.975 + z_0.80) * SE(beta); "
                    "SE from a refit of clr(feature) ~ ln(TG/HDL-C) + Age + "
                    "Gender + BMI"),
            note=(f"composite exposure (R20 primary); n={n} because the ratio "
                  f"needs both TG and HDL-C observed, so it is smaller than the "
                  f"n of the single-fraction rows")))
        rows.append(dict(
            layer=f"metabolome_{mode}", exposure="ln_TG_HDL_ratio",
            transform="clr", feature_set=label + "_p25", n_features=int(len(s)),
            mde_beta_80=float(np.nanpercentile(s, 25)), mde_rho_80=np.nan,
            method="25th percentile of per-feature MDE (the most sensitive "
                   "quartile of features)",
            note="reported so a reviewer can see the range, not just the median"))
    return pd.DataFrame(rows)


def main() -> int:
    rec = repro.start_run(
        __file__, output_dir=paths.out(layer="metabolomics", subdir="eda/confirm"),
        seeds={"main": repro.derive_seed("t17_mde")},
        note="Descriptive lipid subtypes (C11) and the MDE export table")

    md = M.design()
    sub = lipid_subtype(md)
    repro.save_table(sub, "lipid_subtype_description.tsv", layer="metabolomics",
                     subdir="eda/confirm", rec=rec,
                     note="Descriptive only -- no test, no inference (C11)")
    print("=== lipid subtype composition (descriptive only) ===")
    print(sub[["subtype", "n", "pct_of_cohort", "pct_of_DL", "n_female",
               "n_male", "median_TC", "median_TG", "median_LDLC",
               "median_HDLC"]].to_string(index=False))

    all_models = paths.out(layer="metabolomics",
                           subdir="eda/confirm") / "confirm_all_models.tsv"
    res = pd.read_csv(all_models, sep="\t")
    res = res[res.scheme == "ln_clr"]
    mde_tabs = []
    for mode in M.MODES:
        ft = M.feature_table(mode)
        ft = ft[~ft["is_is"]]
        mde_tabs.append(mde_table(res[res["mode"] == mode], ft, mode))
        mde_tabs.append(composite_mde(mode, ft, md))
    mde = pd.concat(mde_tabs, ignore_index=True)
    # per-feature detail as well, so the manuscript can cite any single feature
    res = res.assign(mde_80=Z_SUM * res["se"])
    per_feat = res[["mode", "exposure", "feature_id", "beta", "se", "p_value",
                    "q_per_exposure", "n", "mde_80"]].copy()
    per_feat["layer"] = "metabolome_" + per_feat["mode"]
    per_feat["transform"] = "clr"
    repro.save_table(mde, "mde_by_exposure.tsv", layer="metabolomics",
                     subdir="eda/confirm", rec=rec,
                     note="Minimum detectable effect at 80% power, by exposure "
                          "and feature subset")
    repro.save_table(per_feat.drop(columns=["mode"]),
                     "mde_per_feature.tsv", layer="metabolomics",
                     subdir="eda/confirm", rec=rec,
                     note="Per-feature MDE, for citing a single feature")
    print("\n=== MDE (80% power), median over features ===")
    print(mde[mde.feature_set.isin(["all_features", "plasmalogen_subset"])]
          [["layer", "exposure", "feature_set", "n_features", "mde_beta_80",
            "mde_rho_80"]].to_string(index=False))
    repro.finish_run(rec, status="ok")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc)
        raise
