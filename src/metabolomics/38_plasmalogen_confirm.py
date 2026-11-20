#!/usr/bin/env python
"""t17 step 7 -- independent recomputation of the plasmalogen enrichment claim.

The lead's R12 report (docs/04_lead_verification_log.md) states that the
continuous-lipid -> metabolite association is dominated by plasmalogens, with
Fisher OR ~100 for the TG and HDL-C axes and none at all for the TC and LDL-C
axes.  This script recomputes every number in that claim from the raw files with
this layer's own code, and deliberately does NOT import the lead's outputs.  If
the numbers disagree, both are kept and the disagreement is reported.

What is computed
----------------
1. Model, for each POS/NEG feature and each of four measured continuous lipid
   exposures:
        clr(feature) ~ exposure + Age + Gender + BMI
   with two BH families:
        per_exposure  -- 586 tests (POS) / 237 (NEG), the conservative family
                         used in 35_continuous_lipid.py
        pooled        -- 4 exposures x n_features in one family (2356 in POS),
                         the harshest reading, matching the lead's R12
2. Fisher exact enrichment of plasmalogens in each significant set, against the
   full feature background of that mode.
3. Direction and effect size for every plasmalogen, so the "HDL-C up / TG down,
   same molecules" claim can be checked feature by feature rather than asserted.
4. Sex-stratified Spearman for the top features, plus a formal exposure x sex
   interaction test across all features (BH within mode) -- if the interaction
   is null, stratification is a supplement, not the main analysis.
5. Normalisation sensitivity: ln+CLR (primary) vs log2+quantile+CLR (the
   pipeline the previous round used), reporting overlap and beta correlation.
   The previous reviewer complaint was that the metabolomics processing was
   opaque; two schemes side by side with an explicit intersection is the
   answer.

Why plasmalogens matter here: they are vinyl-ether phospholipids carried
largely on HDL, and they are the one lipid class this HILIC/MS2 panel resolves
well enough to count.  That makes them the only place where the lipid phenotype
could plausibly show up at metabolite level -- and the coverage table says the
neutral-lipid core (TG, cholesteryl ester, free cholesterol) is absent, so this
is also the only test available.

Outputs: outputs/03_metabolomics/eda/confirm/
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import io, paths, repro, stats  # noqa: E402
import meta_common as M  # noqa: E402

COVS = ["Age", "Gender", "BMI"]
# (column in design, log-transform?, label for output)
EXPOSURES = [
    ("HDLC", True, "ln_HDLC"),
    ("TG", True, "ln_TG"),
    ("TC", False, "TC"),
    ("LDLC", False, "LDLC"),
]
SUB = "confirm"


def fit_one(y: np.ndarray, x: np.ndarray, cov: np.ndarray):
    """OLS of y on [x, 1, cov]; returns beta, se, p, n used."""
    n = len(y)
    X = np.column_stack([np.ones(n), x, cov])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = n - X.shape[1]
    if dof <= 1:
        return np.nan, np.nan, np.nan, n
    sigma2 = float(resid @ resid) / dof
    try:
        cov_b = sigma2 * np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return np.nan, np.nan, np.nan, n
    se = float(np.sqrt(cov_b[1, 1]))
    if not np.isfinite(se) or se <= 0:
        return beta[1], np.nan, np.nan, n
    tstat = beta[1] / se
    p = float(2 * sps.t.sf(abs(tstat), dof))
    return float(beta[1]), se, p, n


def run_models(mat: pd.DataFrame, md: pd.DataFrame, mode: str,
               scheme: str) -> pd.DataFrame:
    """Fit every feature against every exposure; return the long table."""
    rows = []
    for col, use_log, label in EXPOSURES:
        raw = md[col].astype(float)
        x_full = np.log(raw) if use_log else raw
        ok = x_full.notna() & md[COVS].notna().all(axis=1)
        x = x_full[ok].to_numpy(float)
        cov = md.loc[ok, COVS].to_numpy(float)
        for feat in mat.columns:
            y = mat.loc[ok, feat].to_numpy(float)
            b, se, p, n = fit_one(y, x, cov)
            rows.append(dict(mode=mode, scheme=scheme, exposure=label,
                             feature_id=feat, beta=b, se=se, p_value=p, n=n))
    out = pd.DataFrame(rows)
    # two BH families, both reported
    out["q_per_exposure"] = np.nan
    out["q_pooled"] = np.nan
    for label in out.exposure.unique():
        m = out.exposure == label
        out.loc[m, "q_per_exposure"] = stats.bh_fdr(out.loc[m, "p_value"])
    out["q_pooled"] = stats.bh_fdr(out["p_value"])
    return out


def enrichment(res: pd.DataFrame, ft: pd.DataFrame, mode: str,
               scheme: str, qcol: str, alpha: float = 0.05) -> pd.DataFrame:
    """Fisher exact test: are plasmalogens over-represented among hits?

    The 2x2 table is built on *features*, not on (feature, exposure) rows: the
    background is the mode's feature count and the plasmalogen count is the
    mode's plasmalogen count.  Building it on rows would multiply both margins
    by the number of exposures, which leaves OR and the Fisher p unchanged but
    reports a background of 4x the real one.
    """
    rows = []
    n_bg = int(ft.shape[0])
    bg_pl = int(ft["is_plasmalogen"].sum())
    for label in res.exposure.unique():
        m = (res.exposure == label).to_numpy()
        q = res[qcol].to_numpy(float)
        sig = m & (q < alpha) & np.isfinite(q)
        n_sig = int(sig.sum())
        is_pl_sig = res.loc[sig, "feature_id"].map(
            ft["is_plasmalogen"].to_dict()).fillna(False).to_numpy(bool)
        sig_pl = int(is_pl_sig.sum())
        # 2x2: sig/not-sig  x  plasmalogen/other
        table = [[sig_pl, n_sig - sig_pl],
                 [bg_pl - sig_pl, n_bg - bg_pl - (n_sig - sig_pl)]]
        if n_sig == 0 or bg_pl == 0:
            or_ = np.nan
            p = 1.0
        else:
            or_, p = sps.fisher_exact(table, alternative="two-sided")
        rows.append(dict(
            mode=mode, scheme=scheme, bh_family=qcol, exposure=label,
            n_background=n_bg, n_background_plasmalogen=bg_pl,
            plasmalogen_background_pct=100.0 * bg_pl / n_bg,
            n_significant=n_sig,
            n_significant_plasmalogen=sig_pl,
            significant_plasmalogen_pct=(100.0 * sig_pl / n_sig) if n_sig else np.nan,
            odds_ratio=or_, fisher_p=p,
            n_tests_in_family=int((res.exposure == label).sum())))
    return pd.DataFrame(rows)


def stratified_spearman(res: pd.DataFrame, mat: pd.DataFrame,
                        md: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Spearman of the top features with their own exposure, by sex stratum."""
    rows = []
    for label in res.exposure.unique():
        sub = res[(res.exposure == label) & (res.q_per_exposure < 0.05)]
        sub = sub.reindex(sub.q_per_exposure.abs().sort_values().index)
        for feat in sub.feature_id.head(top_n):
            col, use_log, _ = next(e for e in EXPOSURES if e[2] == label)
            x_all = md[col].astype(float)
            if use_log:
                x_all = np.log(x_all)
            y_all = mat[feat]
            for stratum, mask in (("all", pd.Series(True, index=md.index)),
                                  ("female", md.Gender == 0),
                                  ("male", md.Gender == 1)):
                ok = mask & x_all.notna() & y_all.notna()
                if ok.sum() < 8:
                    rows.append(dict(exposure=label, feature_id=feat,
                                     stratum=stratum, n=int(ok.sum()),
                                     rho=np.nan, p_value=np.nan))
                    continue
                rho, p = sps.spearmanr(x_all[ok], y_all[ok])
                rows.append(dict(exposure=label, feature_id=feat,
                                 stratum=stratum, n=int(ok.sum()),
                                 rho=float(rho), p_value=float(p)))
    return pd.DataFrame(rows)


def interaction_test(mat: pd.DataFrame, md: pd.DataFrame,
                     mode: str) -> pd.DataFrame:
    """Test whether the exposure slope differs by sex: y ~ x*male + Age + BMI.

    C12 says sex is the first confounder.  If the interaction is null everywhere
    then the stratified analysis belongs in the supplement as a consistency
    check, and the pooled model with Gender as a covariate is the primary one.
    """
    rows = []
    male = (md.Gender == 1).astype(float)
    for col, use_log, label in EXPOSURES:
        raw = md[col].astype(float)
        x_full = np.log(raw) if use_log else raw
        ok = x_full.notna() & md[COVS].notna().all(axis=1)
        x = x_full[ok].to_numpy(float)
        m_ = male[ok].to_numpy(float)
        age = md.loc[ok, "Age"].to_numpy(float)
        bmi = md.loc[ok, "BMI"].to_numpy(float)
        inter = x * m_
        for feat in mat.columns:
            y = mat.loc[ok, feat].to_numpy(float)
            n = len(y)
            X = np.column_stack([np.ones(n), x, m_, inter, age, bmi])
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            resid = y - X @ beta
            dof = n - X.shape[1]
            sigma2 = float(resid @ resid) / dof
            try:
                cov_b = sigma2 * np.linalg.inv(X.T @ X)
            except np.linalg.LinAlgError:
                continue
            se = float(np.sqrt(cov_b[3, 3]))
            tstat = beta[3] / se
            rows.append(dict(mode=mode, exposure=label, feature_id=feat,
                             beta_interaction=float(beta[3]),
                             p_interaction=float(2 * sps.t.sf(abs(tstat), dof)),
                             n=n))
    out = pd.DataFrame(rows)
    out["q_interaction"] = np.nan
    for label in out.exposure.unique():
        m = out.exposure == label
        out.loc[m, "q_interaction"] = stats.bh_fdr(out.loc[m, "p_interaction"])
    return out


def main() -> int:
    rec = repro.start_run(
        __file__, output_dir=paths.out(layer="metabolomics", subdir=f"eda/{SUB}"),
        seeds={"main": repro.derive_seed("t17_confirm")},
        note="Independent recomputation of the plasmalogen enrichment claim (R12)")

    md = M.design()
    all_res = []
    all_enr = []
    all_strat = []
    all_inter = []
    scheme_cmp = []

    for mode in M.MODES:
        ft = M.feature_table(mode)
        ft = ft[~ft["is_is"]]
        mat_primary = M.matrix(mode, transform="clr")
        mat_alt = stats.clr(M.matrix(mode, transform="quantile"))
        common = mat_primary.columns.intersection(mat_alt.columns)
        mat_primary = mat_primary[common]
        mat_alt = mat_alt[common]
        ft = ft.loc[common]
        print(f"[{mode}] {len(common)} features, "
              f"{int(ft.is_plasmalogen.sum())} plasmalogens")

        res_p = run_models(mat_primary, md, mode, "ln_clr")
        res_a = run_models(mat_alt, md, mode, "log2_quantile_clr")
        all_res.append(res_p)
        all_res.append(res_a)

        for scheme, res in (("ln_clr", res_p), ("log2_quantile_clr", res_a)):
            for qcol in ("q_per_exposure", "q_pooled"):
                all_enr.append(enrichment(res, ft, mode, scheme, qcol))

        all_strat.append(stratified_spearman(res_p, mat_primary, md))
        all_inter.append(interaction_test(mat_primary, md, mode))

        # scheme agreement, per exposure
        for label in res_p.exposure.unique():
            a = res_p[(res_p.exposure == label)].set_index("feature_id")
            b = res_a[(res_a.exposure == label)].set_index("feature_id").reindex(a.index)
            sig_a = set(a.index[a.q_per_exposure < 0.05])
            sig_b = set(b.index[b.q_per_exposure < 0.05])
            scheme_cmp.append(dict(
                mode=mode, exposure=label,
                n_sig_ln_clr=len(sig_a), n_sig_log2_quantile_clr=len(sig_b),
                n_overlap=len(sig_a & sig_b),
                jaccard=(len(sig_a & sig_b) / len(sig_a | sig_b)) if (sig_a | sig_b) else np.nan,
                beta_corr=float(a.beta.corr(b.beta)),
                beta_corr_sig_union=float(
                    a.loc[list(sig_a | sig_b), "beta"].corr(
                        b.loc[list(sig_a | sig_b), "beta"]))
                if (sig_a | sig_b) else np.nan,
                n_plasmalogen_sig_ln_clr=int(
                    ft.reindex(list(sig_a)).is_plasmalogen.fillna(False).sum()),
                n_plasmalogen_sig_log2_quantile_clr=int(
                    ft.reindex(list(sig_b)).is_plasmalogen.fillna(False).sum())))

    res_df = pd.concat(all_res, ignore_index=True)
    # annotate per mode -- POS and NEG share 30 feature names, so a single
    # global join on feature_id would attach POS annotation to NEG rows
    ann_parts = []
    for mode in M.MODES:
        ft = M.feature_table(mode)
        ft = ft[~ft["is_is"]]
        a = ft[["is_plasmalogen", "chemical_class", "level", "ms2_score",
                "rtmed"]].copy()
        a["mode"] = mode
        a["feature_id"] = a.index
        ann_parts.append(a.reset_index(drop=True))
    ann = pd.concat(ann_parts, ignore_index=True)
    res_df = res_df.merge(ann, on=["mode", "feature_id"], how="left")
    bad = res_df.is_plasmalogen.isna().sum()
    if bad:
        raise RuntimeError(f"{bad} result rows failed annotation join")

    enr = pd.concat(all_enr, ignore_index=True)
    strat = pd.concat(all_strat, ignore_index=True)
    inter = pd.concat(all_inter, ignore_index=True)

    # ---- the plasmalogen list, with its annotation evidence, one row each
    pl = res_df[(res_df.is_plasmalogen) & (res_df.scheme == "ln_clr")]
    pl_tab = (pl.pivot_table(index=["feature_id", "chemical_class", "level",
                                    "ms2_score", "rtmed"],
                             columns="exposure",
                             values=["beta", "q_per_exposure"])
              .reset_index())
    pl_tab.columns = ["_".join([c for c in col if c]).strip("_")
                      for col in pl_tab.columns.to_flat_index()]
    qcols = [f"q_per_exposure_{e}" for e in ("ln_HDLC", "ln_TG", "TC", "LDLC")]
    pl_tab["n_axes_q05"] = (pl_tab[qcols] < 0.05).sum(axis=1)
    pl_tab = pl_tab.sort_values(["n_axes_q05", "q_per_exposure_ln_HDLC"],
                                ascending=[False, True])

    repro.save_table(res_df, "confirm_all_models.tsv", layer="metabolomics",
                     subdir="eda/confirm", rec=rec,
                     note="OLS clr(feature) ~ exposure + Age + Gender + BMI, "
                          "both normalisation schemes, two BH families")
    repro.save_table(enr, "confirm_plasmalogen_enrichment.tsv", layer="metabolomics",
                     subdir="eda/confirm", rec=rec,
                     note="Fisher exact enrichment of plasmalogens among hits")
    repro.save_table(pl_tab, "confirm_plasmalogen_list.tsv", layer="metabolomics",
                     subdir="eda/confirm", rec=rec,
                     note="Every plasmalogen with levels/MS2 score/RT and its "
                          "four-axis effect estimates")
    repro.save_table(strat, "confirm_stratified_spearman.tsv", layer="metabolomics",
                     subdir="eda/confirm", rec=rec,
                     note="Top features by sex stratum")
    repro.save_table(inter, "confirm_sex_interaction.tsv", layer="metabolomics",
                     subdir="eda/confirm", rec=rec,
                     note="Exposure x sex interaction, BH within mode")
    repro.save_table(pd.DataFrame(scheme_cmp), "confirm_scheme_agreement.tsv",
                     layer="metabolomics", subdir="eda/confirm", rec=rec,
                     note="ln+CLR vs log2+quantile+CLR: hit counts, overlap, "
                          "beta correlation")

    # ---- headline json, the numbers the memo and Figure 3 will quote
    head = {}
    for mode in M.MODES:
        ft = M.feature_table(mode)
        ft = ft[~ft["is_is"]]
        head[mode] = dict(
            n_features=int(ft.shape[0]),
            n_plasmalogen=int(ft.is_plasmalogen.sum()),
            plasmalogen_pct=round(100 * float(ft.is_plasmalogen.mean()), 2),
            n_interaction_q05=int((inter[(inter["mode"] == mode)]
                                   .q_interaction < 0.05).sum()),
            n_interaction_tests=int((inter["mode"] == mode).sum()),
        )
        for label in res_df.exposure.unique():
            sub = res_df[(res_df["mode"] == mode) & (res_df.exposure == label)
                         & (res_df.scheme == "ln_clr")]
            for qcol in ("q_per_exposure", "q_pooled"):
                sig = sub[sub[qcol] < 0.05]
                head[mode].setdefault(qcol, {})[label] = dict(
                    n=int(len(sig)),
                    n_plasmalogen=int(sig.is_plasmalogen.fillna(False).sum()))
    repro.save_json(head, "confirm_headline.json", layer="metabolomics",
                    subdir="eda/confirm", rec=rec,
                    note="Headline counts for the memo and Figure 3")
    print(json.dumps(head, indent=2, default=float))

    print("\n=== enrichment (ln_clr, q_per_exposure) ===")
    print(enr[(enr.scheme == "ln_clr") & (enr.bh_family == "q_per_exposure")]
          [["mode", "exposure", "n_significant", "n_significant_plasmalogen",
            "significant_plasmalogen_pct", "odds_ratio", "fisher_p"]]
          .to_string(index=False))
    print("\n=== enrichment (ln_clr, q_pooled) ===")
    print(enr[(enr.scheme == "ln_clr") & (enr.bh_family == "q_pooled")]
          [["mode", "exposure", "n_significant", "n_significant_plasmalogen",
            "significant_plasmalogen_pct", "odds_ratio", "fisher_p"]]
          .to_string(index=False))
    print("\n=== scheme agreement ===")
    print(pd.DataFrame(scheme_cmp).to_string(index=False))
    print("\n=== plasmalogens, top 15 by number of axes ===")
    cols = ["feature_id", "level", "ms2_score", "n_axes_q05"] + qcols
    print(pl_tab[cols].head(15).to_string(index=False))
    repro.finish_run(rec, status="ok")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc)
        raise
