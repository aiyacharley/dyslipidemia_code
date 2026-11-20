# -*- coding: utf-8 -*-
"""t17 step 5 -- measured continuous lipid values as the exposure.

Why this replaced the DL/NL dichotomy
-------------------------------------
The dichotomous contrast is not only definition-contaminated (constraint C6); it
is *sex-contaminated*.  DL is 52% male and NL 14% male, and the NEG layer has
48/240 features that differ between the sexes at q<0.05.  The unadjusted
``DL vs NL`` table therefore reproduces a sex contrast: 25 NEG features at
q<0.05 unadjusted, 0 after Age+Gender+BMI, 0 within either sex, and PLS-DA Q2
falls from 0.181 (p_Q2 = 0.001) to -0.042 (p_Q2 = 0.12) once the same three
covariates are residualised out.

The question the reviewer actually asked -- "is the metabolome associated with
the lipid phenotype?" -- is better posed with the **measured** continuous lipid
values as the exposure: they are the quantitative phenotype, they carry
within-group variance, and sex enters the model directly instead of being
balanced by luck.

    clr(feature) ~ ln(exposure) + Age + Gender + BMI

Design decisions, stated because they change the counts
-------------------------------------------------------
* BH is applied **within (mode, exposure)** -- the metabolite family, per C9.
  Pooling the two ionisation modes inflates the denominator by 829/589 and is
  reported only as a sensitivity variant in ``36_recipe_reconciliation.py``.
* ``ln`` for HDLC and TG (right-skewed); TC and LDL-C stay on the measured scale
  so the coefficient reads per mmol/L.
* Total ion intensity is **not** a covariate in the primary model (it is a
  compositional-scaling axis, and CLR already removes the scale), but it IS
  reported as a sensitivity variant because POS TIS is correlated with the lipid
  exposures -- see the memo's reconciliation table.
* Every feature carries ``level`` and ``ms2_score`` through to the output, and
  the primary result is re-run on B(ii)+B(iii) only.

Minimum detectable effect
-------------------------
For every feature the script also reports the smallest exposure coefficient this
design could detect at 80% power and two-sided alpha = 0.05, computed from that
feature's own residual standard error.  This is what a negative result has to be
quoted against ("not detected, MDE = x") instead of "no association".

Outputs (``outputs/03_metabolomics/eda/continuous/``)
--------------------------------------------------------
continuous_lipid_all.tsv             feature x exposure x variant models
continuous_lipid_summary.tsv         per variant: n tested, n q<0.05, min q
sex_stratified_continuous.tsv        the same models fitted within each sex
plasmalogen_annotation_audit_<M>.tsv every q<0.05 feature with level/score/ppm/rt
plasmalogen_class_summary.tsv        per chemical class: hits, plasmalogens, levels
plasmalogen_sensitivity.tsv          variant grid vs primary: counts + overlap
lipid_exposure_overlap.tsv           concordance between exposures
minimum_detectable_effect.tsv        per feature MDE at 80% power
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

from utils import io, paths, repro, stats as pstats   # noqa: E402
import meta_common as M                               # noqa: E402

EXPOSURES = {
    "ln_HDLC": ("HDLC", True),
    "ln_TG": ("TG", True),
    "TC": ("TC", False),
    "LDLC": ("LDLC", False),
}
COVS = ["Age", "Gender", "BMI"]
PRIMARY = dict(transform="clr", feature_subset="all", tis_adjusted=False,
               scope="all subjects")


def fit_feature(y: np.ndarray, x: np.ndarray, cov: np.ndarray) -> dict:
    """OLS of one feature on the exposure plus covariates.

    Returns beta, se, p, n, residual sd and the 80%-power MDE for this design.
    """
    X = np.column_stack([np.ones(len(y)), x, cov])
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    n = int(ok.sum())
    nan = dict(beta=np.nan, se=np.nan, p_value=np.nan, n=n,
               resid_sd=np.nan, mde_80=np.nan)
    if n < 12:
        return nan
    Xo, yo = X[ok], y[ok]
    beta, *_ = np.linalg.lstsq(Xo, yo, rcond=None)
    resid = yo - Xo @ beta
    dof = n - Xo.shape[1]
    if dof <= 0:
        return nan
    s2 = float(resid @ resid / dof)
    try:
        cov_b = s2 * np.linalg.inv(Xo.T @ Xo)
    except np.linalg.LinAlgError:
        return nan
    se = float(np.sqrt(cov_b[1, 1]))
    if not se > 0:
        return nan
    p = float(2 * sps.t.sf(abs(beta[1] / se), dof))
    mde = (sps.norm.ppf(0.975) + sps.norm.ppf(0.80)) * se
    return dict(beta=float(beta[1]), se=se, p_value=p, n=n,
                resid_sd=float(np.sqrt(s2)), mde_80=float(mde))


def run_models(mat: pd.DataFrame, md: pd.DataFrame, tis: np.ndarray | None,
               scope: str) -> pd.DataFrame:
    rows = []
    cov_base = md[COVS].astype(float).to_numpy()
    cov = np.column_stack([cov_base, tis]) if tis is not None else cov_base
    for exp_name, (col, use_log) in EXPOSURES.items():
        e = md[col].astype(float)
        x = (np.log(e) if use_log else e).to_numpy(float)
        for feat in mat.columns:
            r = fit_feature(mat[feat].to_numpy(float), x, cov)
            rows.append({"scope": scope, "exposure": exp_name,
                         "feature_id": feat, **r,
                         "n_exposure_missing": int(e.isna().sum())})
    out = pd.DataFrame(rows)
    out["q_bh"] = np.nan
    for _, idx in out.groupby("exposure").groups.items():
        p = out.loc[idx, "p_value"]
        ok = p.notna()
        out.loc[p.index[ok], "q_bh"] = pstats.bh_fdr(p[ok].to_numpy())
    return out


def summarise(res: pd.DataFrame, mode: str, transform: str, subset: str,
              tis_adj: bool) -> list[dict]:
    rows = []
    for (scope, exp_name), g in res.groupby(["scope", "exposure"]):
        gg = g.dropna(subset=["q_bh"])
        rows.append({
            "mode": mode, "transform": transform, "feature_subset": subset,
            "tis_adjusted": tis_adj, "scope": scope, "exposure": exp_name,
            "n_exposure_nonmissing": int(g["n"].max()),
            "n_features_tested": len(gg),
            "n_q05": int((gg["q_bh"] < 0.05).sum()),
            "n_q10": int((gg["q_bh"] < 0.10).sum()),
            "n_p05": int((gg["p_value"] < 0.05).sum()),
            "min_q": float(gg["q_bh"].min()) if len(gg) else np.nan,
            "n_beta_positive_q05": int(((gg["q_bh"] < 0.05)
                                        & (gg["beta"] > 0)).sum()),
            "n_beta_negative_q05": int(((gg["q_bh"] < 0.05)
                                        & (gg["beta"] < 0)).sum()),
        })
    return rows


def main() -> int:
    outdir = paths.out("03_metabolomics", "eda", "continuous")
    rec = repro.start_run(__file__, output_dir=outdir,
                          seeds={"base": repro.BASE_SEED},
                          note="t17 continuous lipid exposure models, "
                               "annotation audit, minimum detectable effect")
    try:
        io.verify_raw_inputs()
        md_all = io.read_metadata()

        all_res, summaries, audits, mde_tables = [], [], [], []
        class_rows: list[dict] = []

        for mode in M.MODES:
            ann = M.feature_table(mode)          # already indexed by feature_id
            raw = io.metabolite_intensities(mode)
            tis = np.log10(raw.to_numpy(float).sum(axis=1))
            mats = {tr: M.matrix(mode, tr) for tr in ("clr", "quantile")}
            md = md_all.loc[mats["clr"].index]

            subsets = {
                "all": list(mats["clr"].columns),
                "Bii+Biii": [f for f in mats["clr"].columns
                             if str(ann.loc[f, "level"]) in ("B(ii)", "B(iii)")],
                "lipid_only": [f for f in mats["clr"].columns
                               if bool(ann.loc[f, "is_lipid"])],
            }

            # ---- variant grid: transform x subset x TIS adjustment
            for tr, tr_mats in mats.items():
                for sub_name, cols in subsets.items():
                    for tis_adj in (False, True):
                        if tr == "quantile" and tis_adj:
                            continue           # quantile normalisation exists to
                            #                        remove the scale axis already
                        res = run_models(tr_mats[cols], md,
                                         tis if tis_adj else None, "all subjects")
                        res["mode"] = mode
                        res["transform"] = tr
                        res["feature_subset"] = sub_name
                        res["tis_adjusted"] = tis_adj
                        all_res.append(res)
                        summaries += summarise(res, mode, tr, sub_name, tis_adj)

                        if (tr, sub_name, tis_adj) == ("clr", "all", False):
                            primary = res
                            mde_tables.append(res[["feature_id", "exposure",
                                                   "n", "resid_sd", "mde_80",
                                                   "beta", "p_value", "q_bh"]]
                                              .assign(mode=mode))
                            # ---- sex-stratified, primary recipe only
                            for sx, lab in ((0, "female"), (1, "male")):
                                idx = md["Gender"].to_numpy() == sx
                                if idx.sum() < 25:
                                    continue
                                r2 = run_models(tr_mats[cols].loc[idx],
                                                md.loc[idx], None, lab)
                                r2["mode"] = mode
                                r2["transform"] = tr
                                r2["feature_subset"] = sub_name
                                r2["tis_adjusted"] = tis_adj
                                all_res.append(r2)
                                summaries += summarise(r2, mode, tr, sub_name,
                                                       tis_adj)

            # ---- annotation audit of the primary q<0.05 features
            sig = primary[primary["q_bh"] < 0.05]
            for f in sorted(sig["feature_id"].unique()):
                a = ann.loc[f]
                hits = sig.loc[sig["feature_id"] == f,
                               ["exposure", "beta", "q_bh"]]
                pos = sorted(set(hits.loc[hits["beta"] > 0, "exposure"]))
                neg = sorted(set(hits.loc[hits["beta"] < 0, "exposure"]))
                audits.append({
                    "mode": mode, "feature_id": f, "name": a["name"],
                    "chemical_class": a["chemical_class"],
                    "is_lipid": bool(a["is_lipid"]),
                    "is_plasmalogen": bool(a["is_plasmalogen"]),
                    "is_alkyl_ether": bool(a["is_alkyl_ether"]),
                    "is_diacyl_phospholipid": bool(a["is_diacyl_phospholipid"]),
                    "level": str(a["level"]), "ms2_score": a["ms2_score"],
                    "score_band": str(a["score_band"]),
                    "ms1_name": a["ms1_name"], "ms1_ppm": a["ms1_ppm"],
                    "rtmed": a["rtmed"], "mzmed": a["mzmed"],
                    "annotation_type": a["type"],
                    "exposures_sig": ";".join(hits["exposure"]),
                    "beta_by_exposure": ";".join(
                        f"{r.exposure}={r.beta:+.3f}" for r in hits.itertuples()),
                    "min_q": float(hits["q_bh"].min()),
                    "higher_with": ";".join(pos), "lower_with": ";".join(neg),
                })

            # ---- per-class summary of what actually moved
            if not sig.empty:
                sig_ann = ann.loc[sorted(sig["feature_id"].unique())]
                for cls, g in sig_ann.groupby("chemical_class", observed=True):
                    class_rows.append({
                        "mode": mode, "chemical_class": cls,
                        "n_hits": len(g),
                        "n_plasmalogen": int(g["is_plasmalogen"].sum()),
                        "n_alkyl_ether": int(g["is_alkyl_ether"].sum()),
                        "n_diacyl": int(g["is_diacyl_phospholipid"].sum()),
                        "n_level_Bii": int((g["level"] == "B(ii)").sum()),
                        "n_level_Biii": int((g["level"] == "B(iii)").sum()),
                        "median_ms2_score": float(g["ms2_score"].median()),
                        "names": "; ".join(sorted(g["name"])[:6]),
                    })

        if audits:
            adf = pd.DataFrame(audits)
            repro.save_table(adf, "plasmalogen_annotation_audit.tsv",
                             layer="metabolomics", subdir="eda/continuous",
                             rec=rec,
                             note="every primary q<0.05 feature with its "
                                  "annotation confidence and ether-lipid flags")
            for mode in M.MODES:
                sub = adf[adf["mode"] == mode]
                if not sub.empty:
                    repro.save_table(
                        sub, f"plasmalogen_annotation_audit_{mode}.tsv",
                        layer="metabolomics", subdir="eda/continuous", rec=rec,
                        note=f"{mode}: annotation confidence of q<0.05 features")
        if class_rows:
            repro.save_table(pd.DataFrame(class_rows),
                             "plasmalogen_class_summary.tsv",
                             layer="metabolomics", subdir="eda/continuous",
                             rec=rec,
                             note="per-class hit counts incl. plasmalogen / "
                                  "diacyl / alkyl-ether split")

        res_df = pd.concat(all_res, ignore_index=True)
        summ_df = pd.DataFrame(summaries)
        repro.save_table(res_df, "continuous_lipid_all.tsv",
                         layer="metabolomics", subdir="eda/continuous", rec=rec,
                         note="feature x exposure x variant models")
        repro.save_table(summ_df, "continuous_lipid_summary.tsv",
                         layer="metabolomics", subdir="eda/continuous", rec=rec)
        repro.save_table(summ_df[summ_df["scope"].isin(["female", "male"])],
                         "sex_stratified_continuous.tsv", layer="metabolomics",
                         subdir="eda/continuous", rec=rec)
        repro.save_table(pd.concat(mde_tables, ignore_index=True),
                         "minimum_detectable_effect.tsv", layer="metabolomics",
                         subdir="eda/continuous", rec=rec,
                         note="per-feature MDE at 80% power, two-sided alpha "
                              "0.05, for the primary model")

        # ---- variant grid against the primary result
        sens = []
        prim = res_df[(res_df["transform"] == "clr")
                      & (res_df["feature_subset"] == "all")
                      & (~res_df["tis_adjusted"])
                      & (res_df["scope"] == "all subjects")]
        for (mode, tr, sub, ta), g in res_df[
                res_df["scope"] == "all subjects"].groupby(
                ["mode", "transform", "feature_subset", "tis_adjusted"]):
            if (tr, sub, ta) == ("clr", "all", False):
                continue
            for exp_name in EXPOSURES:
                b = prim[(prim["mode"] == mode) & (prim["exposure"] == exp_name)]
                s = g[g["exposure"] == exp_name]
                sb = set(b.loc[b["q_bh"] < 0.05, "feature_id"])
                ss = set(s.loc[s["q_bh"] < 0.05, "feature_id"])
                sens.append({
                    "mode": mode, "transform": tr, "feature_subset": sub,
                    "tis_adjusted": ta, "exposure": exp_name,
                    "n_features": len(s),
                    "n_q05_variant": len(ss), "n_q05_primary": len(sb),
                    "n_overlap": len(sb & ss),
                    "jaccard": len(sb & ss) / len(sb | ss) if (sb | ss) else np.nan,
                    "min_q_variant": float(s["q_bh"].min()) if len(s) else np.nan,
                })
        repro.save_table(pd.DataFrame(sens), "plasmalogen_sensitivity.tsv",
                         layer="metabolomics", subdir="eda/continuous", rec=rec,
                         note="does the lipid-associated set survive restricted "
                              "annotation, another transform and TIS adjustment")

        # ---- concordance between exposures.  HDLC and TG are anti-correlated
        # biologics, so concordant evidence means OPPOSITE beta signs there.
        ov = []
        for mode in M.MODES:
            sets = {}
            for exp_name in EXPOSURES:
                s = prim[(prim["mode"] == mode)
                         & (prim["exposure"] == exp_name)
                         & (prim["q_bh"] < 0.05)]
                sets[exp_name] = dict(zip(s["feature_id"], np.sign(s["beta"])))
            for i, a in enumerate(EXPOSURES):
                for b in list(EXPOSURES)[i + 1:]:
                    common = set(sets[a]) & set(sets[b])
                    anti = {a, b} == {"ln_HDLC", "ln_TG"}
                    same = sum(1 for f in common
                               if (sets[a][f] == sets[b][f]) != anti)
                    ov.append({
                        "mode": mode, "exposure_a": a, "exposure_b": b,
                        "n_a": len(sets[a]), "n_b": len(sets[b]),
                        "n_overlap": len(common), "n_concordant": same,
                        "frac_concordant": (same / len(common))
                        if common else np.nan,
                        "concordance_definition": (
                            "opposite_beta_sign_expected" if anti
                            else "same_beta_sign_expected"),
                    })
        repro.save_table(pd.DataFrame(ov), "lipid_exposure_overlap.tsv",
                         layer="metabolomics", subdir="eda/continuous", rec=rec)

        show = summ_df[summ_df["scope"] == "all subjects"]
        print(show[["mode", "transform", "feature_subset", "tis_adjusted",
                    "exposure", "n_features_tested", "n_q05", "min_q"]]
              .to_string(index=False))
        print()
        print(pd.DataFrame(ov).to_string(index=False))
        repro.finish_run(rec, status="ok")
        return 0
    except Exception as exc:                       # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    sys.exit(main())
