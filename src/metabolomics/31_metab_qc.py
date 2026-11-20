# -*- coding: utf-8 -*-
"""t17 step 1 -- metabolome quality, drift and normalisation choice.

Why this script exists
----------------------
The revision has to answer a reviewer who said the metabolomics was "not shown
to be fit for the question".  Three separate questions are therefore answered
with numbers rather than adjectives:

1. **Is the delivered matrix clean?**  Missingness, zero structure, detected
   features per sample, duplicate profiles.
2. **Did the instrument drift, and along what axis?**  The QC pool series is the
   only within-batch repeated measurement, so drift is measured on it; the run
   order itself is not recorded and has to be *proxied* (sample-id number and
   position in the raw 331-column acquisition table), and every proxy is
   validated against the others before being trusted.
3. **Which transform should the rest of the layer use?**  Median, quantile,
   log2 and CLR are compared on three criteria that matter for inference:
   technical variance (QC within-feature variance / between-subject variance),
   residual correlation with total intensity, and whether PC1 is an
   intensity/sex axis rather than biology.

Reading path (constraint C4): every matrix comes from
``utils.io.metabolite_intensities`` and the QC matrix from its ``.attrs["qc"]``.
The raw tables carry 331 sample columns; 209 are outside this cohort.

Outputs (``outputs/03_metabolomics/eda/qc/``)
-----------------------------------------------
qc_summary.tsv               one row per mode: dimensions, missingness, CV, TIS
qc_feature_metrics_{mode}.tsv  per-feature QC SD/CV, drift rho, zero rate
sample_metrics_{mode}.tsv    per-sample TIS, detected features, median, Q3
order_proxy.tsv              the three run-order proxies and their agreement
order_proxy_tests.tsv        PC1 vs order proxy for every transform
normalisation_comparison.tsv the decision table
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

from utils import io, paths, repro                    # noqa: E402
from utils import stats as pstats                     # noqa: E402
import meta_common as M                               # noqa: E402

TRANSFORMS = ("log2", "median", "quantile", "clr")
MIN_PREVALENCE = 0.90      # feature must be detected in >=90% of subjects
N_PERM_ORDER = 2000


def qc_feature_metrics(mode: str) -> pd.DataFrame:
    """Per-feature QC reproducibility and drift across the QC series."""
    inten = io.metabolite_intensities(mode)
    qc = io.metabolite_intensities(mode, include_qc=True).attrs["qc"]
    # io hands back the QC block as features x QC-injections; align it to the
    # subject matrix by feature id rather than by position, and fail loudly if
    # the two ever disagree (that would silently mis-attribute drift).
    qc = qc.loc[list(inten.columns)].T
    x = inten.to_numpy(dtype=float)
    q = qc.to_numpy(dtype=float)
    assert q.shape == (35, x.shape[1])
    pseudo = x[x > 0].min() / 2
    lq = np.log2(q + pseudo)
    lx = np.log2(x + pseudo)
    qc_idx = np.arange(q.shape[0], dtype=float)   # injection index along QC
    rows = []
    for j, feat in enumerate(inten.columns):
        sd = float(np.std(lq[:, j], ddof=1))
        rho = sps.spearmanr(qc_idx, lq[:, j])
        rows.append({
            "feature_id": feat,
            "qc_mean_log2": float(np.mean(lq[:, j])),
            "qc_sd_log2": sd,
            # CV on the log2 scale is a ratio-scale-free dispersion; the
            # back-transformed value below is the one quoted in the text.
            "qc_cv_pct": 100.0 * (2.0 ** sd - 1.0),
            "qc_drift_rho": float(rho.statistic),
            "qc_drift_p": float(rho.pvalue),
            "zero_rate_subjects": float((x[:, j] <= 0).mean()),
            "zero_rate_qc": float((q[:, j] <= 0).mean()),
            "between_sd_log2": float(np.std(lx[:, j], ddof=1)),
        })
    out = pd.DataFrame(rows)
    out["qc_techvar_ratio"] = (out["qc_sd_log2"] ** 2) / (out["between_sd_log2"] ** 2)
    return out.set_index("feature_id")


def sample_metrics(mode: str) -> pd.DataFrame:
    """Per-sample intensity metrics for subjects *and* the QC injections.

    No sample-level quality cut is applied here: applying one would be a data
    decision that belongs in the differential layer.  This table only exposes
    the numbers so the reader can see no sample is an outlier worth removing.
    """
    I = io.metabolite_intensities(mode, include_qc=True)
    qc_df = I.attrs["qc"].loc[list(I.columns)].T      # injections x features
    x = I.to_numpy(dtype=float)
    q = qc_df.to_numpy(dtype=float)

    def block(arr: np.ndarray, ids: pd.Index) -> pd.DataFrame:
        return pd.DataFrame({
            "SampleID": list(ids),
            "tis": arr.sum(axis=1),
            "log10_tis": np.log10(arr.sum(axis=1)),
            "median_intensity": np.median(arr, axis=1),
            "q75_intensity": np.percentile(arr, 75, axis=1),
            "n_detected": (arr > 0).sum(axis=1),
            "n_zero": (arr <= 0).sum(axis=1),
        })

    return pd.concat([block(x, I.index).assign(is_qc=False),
                      block(q, qc_df.index).assign(is_qc=True)],
                     ignore_index=True)


def pc1(data: np.ndarray) -> np.ndarray:
    z = (data - data.mean(0)) / data.std(0, ddof=1)
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    return u[:, 0] * s[0], float(s[0] ** 2 / np.sum(s ** 2))


def normalisation_table(mode: str, sample_df: pd.DataFrame) -> pd.DataFrame:
    """The comparison that justifies the transform used by the whole layer.

    Every transform is applied to the **joint** subject + QC matrix and then
    split, because that is how each one is actually used: quantile
    normalisation in particular is defined by a shared reference distribution,
    so normalising the QC block on its own would understate (or overstate) its
    reproducibility for reasons that have nothing to do with the method.  None
    of the four transforms looks at group labels, so using the QC columns here
    is not leakage.
    """
    inten = io.metabolite_intensities(mode)
    qc = io.metabolite_intensities(mode, include_qc=True).attrs["qc"].loc[
        list(inten.columns)].T          # -> QC-injections x features
    xraw = inten.to_numpy(dtype=float)
    qraw = qc.to_numpy(dtype=float)
    pseudo = xraw[xraw > 0].min() / 2
    joint = np.vstack([xraw, qraw])
    n_sub = xraw.shape[0]
    lg = np.log2(joint + pseudo)

    def joint_version(t: str) -> np.ndarray:
        if t == "clr":
            return pstats.clr(pd.DataFrame(joint)).to_numpy()
        if t == "median":
            return lg - np.median(lg, axis=1, keepdims=True) + np.median(lg)
        if t == "quantile":
            return io._quantile_normalise(lg)
        return lg

    md = io.read_metadata().loc[inten.index]
    sex = md["Gender"].to_numpy(float)
    g1 = md["Group1"].astype(str).to_numpy()
    order = np.array([M.sample_id_number(s) for s in inten.index])
    logtis = np.log10(xraw.sum(1))
    is_is = io.metabolite_annotation(mode)["ms2_name"].str.match(r"^IS\d$").to_numpy()

    rows = []
    for t in TRANSFORMS:
        J = joint_version(t)
        A, Q = J[:n_sub], J[n_sub:]
        A, Q = A[:, ~is_is], Q[:, ~is_is]      # keep IS in the transform, test without
        tv = np.nanmedian(np.nanvar(Q, axis=0, ddof=1) / np.var(A, axis=0, ddof=1))
        rho = np.array([sps.spearmanr(A[:, j], logtis).statistic
                        for j in range(A.shape[1])])
        p1, share = pc1(A)
        rows.append({
            "mode": mode,
            "transform": t,
            "n_features": A.shape[1],
            "techvar_ratio_median": float(tv),
            "n_feat_rho_tis_gt_03": int((np.abs(rho) > 0.3).sum()),
            "max_abs_rho_tis": float(np.nanmax(np.abs(rho))),
            "pc1_var_pct": 100 * share,
            "pc1_sex_p": float(sps.mannwhitneyu(p1[sex == 1], p1[sex == 0]).pvalue),
            "pc1_group1_p": float(sps.mannwhitneyu(
                p1[g1 == "DL"], p1[g1 == "NL"]).pvalue),
            "pc1_order_rho": float(sps.spearmanr(p1, order).statistic),
            "pc1_order_p": float(sps.spearmanr(p1, order).pvalue),
        })
    return pd.DataFrame(rows)


def main() -> int:
    outdir = paths.out("03_metabolomics", "eda", "qc")
    rec = repro.start_run(__file__, output_dir=outdir,
                          seeds={"n_perm_order": N_PERM_ORDER},
                          note="t17 QC / drift / normalisation comparison")
    try:
        io.verify_raw_inputs()
        summary, feat_all, samp_all, norm = [], [], [], []

        # run-order proxies, validated against each other
        proxies = M.order_proxy_table()
        namelist = ["id_number", "raw_position", "metadata_row"]
        agree = []
        for i, a in enumerate(namelist):
            for b in namelist[i + 1:]:
                r = sps.spearmanr(proxies[a], proxies[b])
                agree.append({"proxy_a": a, "proxy_b": b,
                              "spearman_rho": float(r.statistic),
                              "p_value": float(r.pvalue)})
        proxies_out = proxies.copy()
        proxies_out.insert(0, "n", len(proxies_out))
        repro.save_table(
            proxies_out.reset_index().rename(columns={"index": "SampleID"}),
            "order_proxy.tsv", layer="metabolomics", subdir="eda/qc", rec=rec,
            note="per-sample run-order proxies (no acquisition timestamp exists)")
        repro.save_table(pd.DataFrame(agree), "order_proxy_agreement.tsv",
                         layer="metabolomics", subdir="eda/qc", rec=rec,
                         note="mutual agreement of the three order proxies")

        for mode in M.MODES:
            fm = qc_feature_metrics(mode)
            sm = sample_metrics(mode)
            feat_all.append(fm.reset_index().assign(mode=mode))
            samp_all.append(sm.assign(mode=mode))

            inten = io.metabolite_intensities(mode)
            x = inten.to_numpy(float)
            cohort = sm[~sm["is_qc"]]
            qcrows = sm[sm["is_qc"]]
            tis = cohort["tis"]
            g1_vec = io.read_metadata().loc[inten.index, "Group1"].astype(str).to_numpy()
            summary.append({
                "mode": mode,
                "n_features": inten.shape[1],
                "n_features_detected_ge90pct": int(
                    ((inten > 0).mean(axis=0) >= MIN_PREVALENCE).sum()),
                "n_subjects_in_analysis": inten.shape[0],
                "n_subjects_dropped_from_raw_file": inten.attrs["n_samples_dropped"],
                "n_qc_injections": len(qcrows),
                "frac_missing_values": float(inten.isna().mean().mean()),
                "frac_zero_subject": float((x <= 0).mean()),
                "n_features_with_any_zero": int(((x <= 0).any(axis=0)).sum()),
                "n_features_zero_gt50pct": int((((x <= 0).mean(axis=0)) > 0.5).sum()),
                "zero_rate_NL": float((x[g1_vec == "NL"] <= 0).mean()),
                "zero_rate_DL": float((x[g1_vec == "DL"] <= 0).mean()),
                "n_features_detected_per_sample_min": int(cohort["n_detected"].min()),
                "n_features_detected_per_sample_max": int(cohort["n_detected"].max()),
                "qc_cv_pct_median": float(fm["qc_cv_pct"].median()),
                "qc_cv_pct_p75": float(fm["qc_cv_pct"].quantile(0.75)),
                "qc_cv_pct_p95": float(fm["qc_cv_pct"].quantile(0.95)),
                "n_feat_qc_cv_le_30pct": int((fm["qc_cv_pct"] <= 30).sum()),
                "n_feat_qc_cv_le_30pct_pct": float(
                    100 * (fm["qc_cv_pct"] <= 30).mean()),
                # the raw max is dominated by features sitting at the detection
                # limit (near-zero QC mean), so it is reported but never quoted
                # as a typical value
                "qc_cv_pct_max": float(fm["qc_cv_pct"].max()),
                "n_feat_drift_absrho_gt04": int((fm["qc_drift_rho"].abs() > 0.4).sum()),
                "qc_drift_rho_median": float(fm["qc_drift_rho"].median()),
                "qc_tis_drift_rho": float(sps.spearmanr(
                    np.arange(len(qcrows)), qcrows["tis"]).statistic),
                "qc_tis_drift_p": float(sps.spearmanr(
                    np.arange(len(qcrows)), qcrows["tis"]).pvalue),
                "tis_cv_pct": float(100 * tis.std(ddof=1) / tis.mean()),
                "tis_median": float(tis.median()),
                "qc_tis_median": float(qcrows["tis"].median()),
                "qc_to_sample_tis_ratio": float(qcrows["tis"].median() / tis.median()),
                "n_duplicate_feature_profiles": int(
                    pd.DataFrame(x).T.duplicated().sum()),
            })
            repro.save_table(fm.reset_index(), f"qc_feature_metrics_{mode}.tsv",
                             layer="metabolomics", subdir="eda/qc", rec=rec,
                             note=f"{mode}: per-feature QC SD/CV/drift")
            repro.save_table(sm, f"sample_metrics_{mode}.tsv", layer="metabolomics",
                             subdir="eda/qc", rec=rec,
                             note=f"{mode}: per-sample intensity metrics")
            norm.append(normalisation_table(mode, sm))

        summary_df = pd.DataFrame(summary)
        repro.save_table(summary_df, "qc_summary.tsv", layer="metabolomics",
                         subdir="eda/qc", rec=rec, note="one row per ion mode")
        repro.save_table(pd.concat(feat_all, ignore_index=True),
                         "qc_feature_metrics_all.tsv", layer="metabolomics",
                         subdir="eda/qc", rec=rec, note="both modes stacked")
        repro.save_table(pd.concat(samp_all, ignore_index=True),
                         "sample_metrics_all.tsv", layer="metabolomics",
                         subdir="eda/qc", rec=rec, note="both modes stacked")
        norm_df = pd.concat(norm, ignore_index=True)
        repro.save_table(norm_df, "normalisation_comparison.tsv",
                         layer="metabolomics", subdir="eda/qc", rec=rec,
                         note="median/PQN/log2/CLR decision table")
        repro.save_json(
            {"summary": summary_df.to_dict(orient="records"),
             "order_agreement": agree,
             "normalisation": norm_df.round(6).to_dict(orient="records")},
            "qc_report.json", layer="metabolomics", subdir="eda/qc", rec=rec)

        print(summary_df.to_string(index=False))
        print()
        print(norm_df.to_string(index=False))
        repro.finish_run(rec, status="ok")
        return 0
    except Exception as exc:                       # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    sys.exit(main())
