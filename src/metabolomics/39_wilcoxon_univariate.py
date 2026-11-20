#!/usr/bin/env python
"""t17 step 5 -- univariate two-group tables, Wilcoxon + BH, by annotation level.

Why this exists next to the limma tables: limma gives a moderated t test and is
the reviewer-friendly default, but it assumes approximate normality of the CLR
values.  A rank test makes no such assumption and is the natural cross-check.
Where the two disagree, the feature is not robust.  Both are reported for every
contrast, unadjusted and adjusted, and every table keeps `level` and
`ms2_score` so the downstream layer can stratify by annotation confidence
without re-reading anything.

The adjustment uses the only covariates that exist (Age, Gender, BMI -- C1);
Gender is the one that matters (C12).  Adjustment is done by residualising the
CLR values on the covariates and then running the rank test on the residuals --
this is a rank test of a covariate-adjusted contrast, not a regression, and is
labelled as such.  The regression version lives in 35/38.

The four contrasts, with their contamination status stated up front:

    DL_vs_NL     definition-contaminated (Group1 is rebuilt from TC/TG/LDLC/HDLC
                 in 122/122 samples, C6) -- reportable as design validation only
    DPN_vs_ND    clean (Group2 is orthogonal to the lipid criteria, C7)
    Female       DL_vs_NL within women, the stratum where the adjusted clinical
                 signal lives
    Male         DL_vs_NL within men (n=34, badly underpowered -- reported with
                 its minimum detectable effect, not as a negative finding)

Every row carries the minimum detectable effect at 80% power computed from that
feature's own residual SD, so a null result can be read as "no effect of at
least this size" rather than "no effect".

Outputs: outputs/03_metabolomics/eda/univariate/
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, repro, stats  # noqa: E402
import meta_common as M  # noqa: E402

COVS = ["Age", "Gender", "BMI"]
Z = (sps.norm.ppf(0.975) + sps.norm.ppf(0.80))  # 80% power, two-sided 0.05

CONTRASTS = [
    dict(name="DL_vs_NL", group="Group1", level_a="NL", level_b="DL",
         contaminated=True,
         note="Group1 is reconstructed from the four lipid criteria (C6); "
              "by-construction contrast, design validation only"),
    dict(name="DPN_vs_ND", group="Group2", level_a="ND", level_b="DPN",
         contaminated=False,
         note="Group2 is orthogonal to the lipid criteria (C7); clean contrast"),
]


def residualise(mat: pd.DataFrame, md: pd.DataFrame) -> pd.DataFrame:
    ok = md[COVS].notna().all(axis=1)
    X = np.column_stack([np.ones(int(ok.sum())),
                         md.loc[ok, COVS].to_numpy(float)])
    Y = mat.loc[ok].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    out = mat.copy()
    out.loc[ok] = Y - X @ beta
    return out


def wilcox_table(mat: pd.DataFrame, md: pd.DataFrame, contrast: dict,
                 stratum: str, adjusted: bool) -> pd.DataFrame:
    """Rank test per feature, plus HL shift, Hedges g and MDE."""
    y = md[contrast["group"]]
    mask = y.notna()
    if stratum == "female":
        mask &= md.Gender == 0
    elif stratum == "male":
        mask &= md.Gender == 1
    a_mask = mask & (y == contrast["level_a"])
    b_mask = mask & (y == contrast["level_b"])
    M_ = residualise(mat, md) if adjusted else mat
    rows = []
    for feat in mat.columns:
        a = M_.loc[a_mask, feat].dropna().to_numpy(float)
        b = M_.loc[b_mask, feat].dropna().to_numpy(float)
        if len(a) < 3 or len(b) < 3:
            continue
        if np.allclose(a, b[0]) and np.allclose(b, b[0]):
            # constant feature inside both arms: the rank test is undefined and
            # any p-value would be an artefact of scipy's tie handling
            u_p = np.nan
        else:
            try:
                _, u_p = sps.mannwhitneyu(b, a, alternative="two-sided")
            except ValueError:
                u_p = np.nan
        # Hodges-Lehmann shift: median of all pairwise differences, exact
        diffs = np.subtract.outer(b, a).ravel()
        hl = float(np.median(diffs))
        sd = float(np.sqrt((( len(a) - 1) * np.var(a, ddof=1) +
                            (len(b) - 1) * np.var(b, ddof=1)) /
                           (len(a) + len(b) - 2)))
        g = (float(np.mean(b)) - float(np.mean(a))) / sd if sd > 0 else np.nan
        # MDE from the two-arm SE of a mean difference
        se = sd * np.sqrt(1.0 / len(a) + 1.0 / len(b)) if sd > 0 else np.nan
        rows.append(dict(
            feature_id=feat, n_a=len(a), n_b=len(b),
            median_a=float(np.median(a)), median_b=float(np.median(b)),
            hl_shift=hl, hedges_g=g, p_value=u_p,
            mde_80=Z * se if np.isfinite(se) else np.nan,
            stratum=stratum, adjusted=adjusted,
            contrast=contrast["name"],
            definition_contaminated=contrast["contaminated"],
            contrast_note=contrast["note"]))
    out = pd.DataFrame(rows)
    out["q_BH"] = stats.bh_fdr(out["p_value"])
    return out


def main() -> int:
    rec = repro.start_run(
        __file__, output_dir=paths.out(layer="metabolomics", subdir="eda/univariate"),
        seeds={"main": repro.derive_seed("t17_univariate")},
        note="Wilcoxon + BH univariate tables, unadjusted and covariate-adjusted")

    md = M.design()
    all_tabs = []
    for mode in M.MODES:
        ft = M.feature_table(mode)
        ft = ft[~ft["is_is"]]
        mat = M.matrix(mode, transform="clr")[ft.index]
        for contrast in CONTRASTS:
            for stratum in ("all", "female", "male"):
                # the sex strata only make sense for the lipid contrast; running
                # DPN_vs_ND inside one sex would be an unnecessary 3x inflation
                # of the number of reported tables
                if stratum != "all" and contrast["name"] != "DL_vs_NL":
                    continue
                for adjusted in (False, True):
                    t = wilcox_table(mat, md, contrast, stratum, adjusted)
                    t.insert(0, "mode", mode)
                    all_tabs.append(t)

    res = pd.concat(all_tabs, ignore_index=True)
    # annotation columns: join per mode so POS/NEG duplicates do not cross over
    ann = []
    for mode in M.MODES:
        ft = M.feature_table(mode)
        a = ft[["level", "ms2_score", "chemical_class", "is_plasmalogen"]].copy()
        a["mode"] = mode
        a["feature_id"] = a.index
        ann.append(a.reset_index(drop=True))
    res = res.merge(pd.concat(ann, ignore_index=True), on=["mode", "feature_id"],
                    how="left")
    if res.level.isna().any():
        raise RuntimeError("annotation join lost rows")

    repro.save_table(res, "wilcoxon_all.tsv", layer="metabolomics",
                     subdir="eda/univariate", rec=rec,
                     note="Every feature x contrast x stratum x adjustment, with "
                          "level/ms2_score retained for downstream stratification")

    # ---- summary: hits by annotation level, the table the reviewer asked for
    summ = (res.assign(sig=res.q_BH < 0.05)
            .groupby(["mode", "contrast", "stratum", "adjusted", "level"],
                     dropna=False)
            .agg(n_tested=("feature_id", "size"), n_q05=("sig", "sum"),
                 min_q=("q_BH", "min"), min_p=("p_value", "min"))
            .reset_index())
    repro.save_table(summ, "wilcoxon_summary_by_level.tsv", layer="metabolomics",
                     subdir="eda/univariate", rec=rec,
                     note="Hit counts stratified by annotation confidence")

    # ---- robustness vs limma: agreement on the same contrast
    lim_path = paths.out(layer="metabolomics", subdir="eda/limma") / "limma_all.tsv"
    agree_rows = []
    if lim_path.exists():
        lim = pd.read_csv(lim_path, sep="\t")
        for (mode, contrast, adjusted), sub in res.groupby(
                ["mode", "contrast", "adjusted"]):
            lsub = lim[(lim["mode"] == mode) & (lim["contrast"] == contrast)
                       & (lim.adjusted == adjusted)]
            if lsub.empty:
                continue
            lsub = lsub.set_index("feature_id")
            # the R script writes limma's P.Value column as `p_value`
            lim_p_col = "p_value" if "p_value" in lsub.columns else "P.Value"
            w = sub[sub.stratum == "all"].set_index("feature_id")
            common = w.index.intersection(lsub.index)
            if len(common) == 0:
                continue
            wq = w.loc[common, "q_BH"] < 0.05
            lq = lsub.loc[common, "adj_p_BH"] < 0.05
            # sign concordance: logFC in limma vs hl_shift here
            sign_ok = int((np.sign(w.loc[common, "hl_shift"]) ==
                           np.sign(lsub.loc[common, "logFC"])).sum())
            agree_rows.append(dict(
                mode=mode, contrast=contrast, adjusted=adjusted,
                n_tested=len(common), n_q05_wilcoxon=int(wq.sum()),
                n_q05_limma=int(lq.sum()),
                n_both=int((wq & lq).sum()),
                n_wilcoxon_only=int((wq & ~lq).sum()),
                n_limma_only=int((lq & ~wq).sum()),
                sign_concordance=sign_ok / len(common),
                spearman_p=float(sps.spearmanr(w.loc[common, "p_value"],
                                               lsub.loc[common, lim_p_col],
                                               nan_policy="omit").statistic)))
        if agree_rows:
            repro.save_table(pd.DataFrame(agree_rows),
                             "wilcoxon_vs_limma_agreement.tsv", layer="metabolomics",
                             subdir="eda/univariate", rec=rec,
                             note="Do the rank test and the moderated t test "
                                  "agree on the same features?")

    print("\n=== hits by level (q<0.05) ===")
    print(summ[summ.n_q05 > 0].to_string(index=False))
    print("\n=== per contrast, all features ===")
    top = (res[res.stratum == "all"]
           .groupby(["mode", "contrast", "adjusted"])
           .agg(n=("feature_id", "size"), n_q05=("q_BH", lambda s: (s < 0.05).sum()),
                min_q=("q_BH", "min")).reset_index())
    print(top.to_string(index=False))
    if agree_rows:
        print("\n=== wilcoxon vs limma ===")
        print(pd.DataFrame(agree_rows).to_string(index=False))
    repro.finish_run(rec, status="ok")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc)
        raise
