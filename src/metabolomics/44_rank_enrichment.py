"""Rank-based plasmalogen enrichment across four lipid exposures (t17, R19).

Why this script exists
---------------------
Script 43 counts how many plasmalogens fall inside a q<0.05 set, which depends
on an arbitrary alpha and collapses when the significant set is tiny (two
features cannot produce a meaningful Fisher OR).  This script replaces that
headline with a threshold-free measure: the percentile rank of each feature's
|beta| across features, then a one-sided Mann-Whitney comparison of plasmalogen
versus non-plasmalogen ranks.  It has three properties the Fisher table lacks:

  * no dependence on alpha or on the size of the significant set;
  * a directly interpretable effect size (ratio of median |beta|);
  * a hard negative side -- a "no enrichment" exposure yields p ~ 1, which is
    evidence of absence rather than an uninformative "not significant".

The four exposures are the two single lipid fractions (HDL-C, TG), their
composite (ln TG/HDL-C), and the atherogenic cholesterol burden (non-HDL-C).
The composite matters because HDL-C and TG are two projections of one axis:
entered jointly, neither keeps its plasmalogen association (see
`joint_model_tests.tsv`), so quoting them as two independent findings would be
double counting.  non-HDL-C is included as a specificity control -- it is a
cholesterol-burden measure and should NOT track the plasmalogen pool.

Both exposure scales are run for every exposure: the lead's first pass
concluded a TG conclusion flipped when the exposure transform changed, and the
lesson recorded from that is to enumerate the scale dimension rather than
assume it (see `exposure_transform_agreement.tsv`).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as sps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from utils import paths, repro, stats as pstats  # noqa: E402
import meta_common as M  # noqa: E402

COVS = ["Age", "Gender", "BMI"]
ALPHA = 0.05
SUBDIR = "eda/confirm"

# (label, numerator column, denominator column or None, log?)
# A composite exposure must be built from BOTH fractions, so a subject missing
# either one drops out; that is why the composite has a smaller n than the
# single fractions and the n is reported in every row.
EXPOSURES = [
    ("ln_HDL-C", "HDLC", None, True),
    ("ln_TG", "TG", None, True),
    ("ln_TG_HDL_ratio", "TG", "HDLC", True),
    ("non-HDL-C", "nonHDLC", None, False),
]
SCALES = ["ln", "linear"]


def build_exposure(md: pd.DataFrame, num: str, den: str | None,
                   scale: str) -> tuple[pd.Series, str]:
    """Return (exposure series, transform label actually applied)."""
    if num == "nonHDLC":
        # C8: non-HDLC is defined as TC - HDL-C in this dataset.  Derived here
        # rather than trusted as a stored column, so that the identity stays
        # visible and cannot silently drift from how TC/HDL-C were measured.
        # Note this makes non-HDLC collinear with TC and HDL-C by construction,
        # which is why it is used only as a specificity control and never
        # entered in a model together with them.
        x = md["TC"].astype(float) - md["HDLC"].astype(float)
    else:
        x = md[num].astype(float)
    if den is not None:
        x = x / md[den].astype(float)
        base = f"{num}/{den}"
    else:
        base = "TC-HDLC" if num == "nonHDLC" else num
    if scale == "ln":
        # Report which exposures cannot be logged rather than silently
        # dropping them; non-HDL-C is a difference and can be <= 0.
        if not (x.dropna() > 0).all():
            return pd.Series(np.nan, index=md.index), f"ln({base}) not_pos"
        return np.log(x), f"ln({base})"
    return x, base


def fit_abs_beta(mat: pd.DataFrame, x: np.ndarray, cov: np.ndarray,
                 mask: np.ndarray) -> pd.DataFrame:
    """OLS of each feature on the exposure + covariates, returning |beta|.

    `mask` marks subjects complete on exposure and covariates.  Features are
    standardised inside the loop implicitly by the CLR geometry of `mat`; beta
    is therefore in CLR units per exposure unit and comparable across features
    within an exposure (which is all the percentile rank needs).
    """
    y = mat.to_numpy(float)[mask]
    xm = x[mask]
    cm = cov[mask]
    n = len(xm)
    X = np.column_stack([np.ones(n), xm, cm])
    dof = n - X.shape[1]
    # one lstsq for all features at once
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    sigma2 = (resid ** 2).sum(axis=0) / dof
    XtX_inv = np.linalg.inv(X.T @ X)
    se = np.sqrt(sigma2 * XtX_inv[1, 1])
    tstat = beta[1] / se
    p = 2 * sps.t.sf(np.abs(tstat), dof)
    return pd.DataFrame(dict(beta=beta[1], se=se, p_value=p),
                        index=mat.columns)


def joint_model_tests(mat: pd.DataFrame, md: pd.DataFrame,
                      is_pl: pd.Series) -> pd.DataFrame:
    """Does either lipid fraction keep its association when both are present?

    Nested F test: full model with ln(TG) + ln(HDL-C) against the reduced model
    with that exposure alone, both adjusted for age, sex and BMI.  If the two
    exposures were independent axes, each would keep its signal; if they are
    projections of one axis, the joint fit loses both -- which is what the data
    show, and which is the reason the manuscript uses their ratio instead of
    reporting two axes.
    """
    ok = md[["TG", "HDLC"] + COVS].notna().all(axis=1)
    ok &= (md["TG"] > 0) & (md["HDLC"] > 0)
    sub = md[ok]
    y = mat.to_numpy(float)[ok.to_numpy()]
    lt = np.log(sub["TG"].to_numpy(float))
    lh = np.log(sub["HDLC"].to_numpy(float))
    cov = sub[COVS].to_numpy(float)
    n = len(sub)
    one = np.ones(n)

    def rss(X):
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ b
        return (r ** 2).sum(axis=0), X.shape[1]

    designs = {
        "TG_only": np.column_stack([one, lt, cov]),
        "HDLC_only": np.column_stack([one, lh, cov]),
        "TG_and_HDLC": np.column_stack([one, lt, lh, cov]),
    }
    # One row per (model, term, feature).  Storing the whole feature vector in
    # a single DataFrame cell makes every later groupby hand back arrays, which
    # is exactly what broke bh_fdr on the first run.
    out = []
    for name, X in designs.items():
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid_all = y - X @ b
        dof = n - X.shape[1]
        sigma2 = (resid_all ** 2).sum(axis=0) / dof
        XtX_inv = np.linalg.inv(X.T @ X)
        cols = [1] if name != "TG_and_HDLC" else [1, 2]
        for c in cols:
            term = "ln_TG" if c == 1 else "ln_HDLC"
            se_c = np.sqrt(sigma2 * XtX_inv[c, c])
            p = 2 * sps.t.sf(np.abs(b[c] / se_c), dof)
            out.append(pd.DataFrame(dict(
                model=name, term=term, feature=mat.columns,
                beta=b[c], se=se_c, p_value=p)))
    df = pd.concat(out, ignore_index=True)
    df["q"] = np.nan
    for _key, idx in df.groupby(["model", "term"]).groups.items():
        df.loc[idx, "q"] = pstats.bh_fdr(df.loc[idx, "p_value"].to_numpy())
    rows = []
    for (model, term), g in df.groupby(["model", "term"]):
        m = is_pl.reindex(g.feature).fillna(False).to_numpy()
        q = g.q.to_numpy()
        rows.append(dict(
            model=model, term=term, n=int(ok.sum()), n_features=len(g),
            n_sig_q05=int((q < ALPHA).sum()),
            n_sig_plasmalogen=int(((q < ALPHA) & m).sum()),
            min_q=float(np.nanmin(q)),
            median_abs_beta_plasmalogen=float(np.nanmedian(np.abs(g.beta[m]))),
            median_abs_beta_nonplasmalogen=float(
                np.nanmedian(np.abs(g.beta[~m]))),
        ))
    tab = pd.DataFrame(rows)
    # partial correlation between the two exposures, adjusted for covariates
    def resid(v):
        Xc = np.column_stack([one, cov])
        b, *_ = np.linalg.lstsq(Xc, v, rcond=None)
        return v - Xc @ b
    rt, rh = resid(lt), resid(lh)
    rho, p_rho = sps.pearsonr(rt, rh)
    tab.attrs["partial_corr"] = dict(rho=float(rho), p=float(p_rho),
                                     n=int(ok.sum()))
    return tab


def main() -> int:
    rec = repro.start_run(
        __file__, output_dir=paths.out(layer="metabolomics", subdir=SUBDIR),
        seeds={"main": repro.derive_seed("t17_rank_enrichment")},
        note="threshold-free rank enrichment of plasmalogens across four lipid "
             "exposures, plus the joint-model test that motivates the "
             "composite exposure")

    md = M.design()
    mat = M.matrix("POS", transform="clr")
    ft = M.feature_table("POS")
    ft = ft[~ft.is_is]
    assert list(mat.columns) == list(ft.index), "feature order mismatch"
    is_pl = ft["is_plasmalogen"].astype(bool)
    n_pl = int(is_pl.sum())
    n_non = int((~is_pl).sum())
    print(f"POS: {mat.shape[1]} bio features, {n_pl} plasmalogens, "
          f"{n_non} non-plasmalogens")

    # ------------------------------------------------------- rank enrichment
    rows = []
    detail = []
    for name, num, den, _use_log in EXPOSURES:
        for scale in SCALES:
            x, tf_label = build_exposure(md, num, den, scale)
            if x.isna().all():
                rows.append(dict(exposure=name, transform=scale,
                                 exposure_label=tf_label, n=0,
                                 median_absbeta_plasmalogen=np.nan,
                                 median_absbeta_nonplasmalogen=np.nan,
                                 ratio_of_medians=np.nan,
                                 mean_percentile_plasmalogen=np.nan,
                                 mwu_p=np.nan, direction="not_testable",
                                 n_sig_q05=0, n_sig_plasmalogen=0))
                continue
            ok = x.notna() & md[COVS].notna().all(axis=1)
            res = fit_abs_beta(mat, x.to_numpy(float),
                               md[COVS].to_numpy(float), ok.to_numpy())
            q = pstats.bh_fdr(res.p_value.to_numpy())
            res["q"] = q
            # threshold-free: percentile rank of |beta| across features
            res["pct"] = res.beta.abs().rank(pct=True)
            pl = is_pl.reindex(res.index).fillna(False).to_numpy()
            a = res.beta.abs()[pl].to_numpy()
            b = res.beta.abs()[~pl].to_numpy()
            # one-sided: are plasmalogens shifted UP the |beta| distribution?
            u = sps.mannwhitneyu(a, b, alternative="greater")
            rows.append(dict(
                exposure=name, transform=scale, exposure_label=tf_label,
                n=int(ok.sum()),
                median_absbeta_plasmalogen=float(np.median(a)),
                median_absbeta_nonplasmalogen=float(np.median(b)),
                ratio_of_medians=float(np.median(a) / np.median(b)),
                mean_percentile_plasmalogen=float(res.pct[pl].mean()),
                mean_percentile_nonplasmalogen=float(res.pct[~pl].mean()),
                mwu_p=float(u.pvalue),
                direction=("enriched" if u.pvalue < ALPHA else "not_enriched"),
                n_sig_q05=int((q < ALPHA).sum()),
                n_sig_plasmalogen=int(((q < ALPHA) & pl).sum()),
                min_q=float(np.nanmin(q)),
            ))
            res = res.assign(exposure=name, transform=scale)
            detail.append(res.reset_index().rename(columns={"index": "feature"}))
            print(f"  {name:18s} {scale:6s} n={int(ok.sum()):3d} "
                  f"median|b| PL={np.median(a):.3f} nonPL={np.median(b):.3f} "
                  f"pct={res.pct[pl].mean():.3f} p={u.pvalue:.2e} "
                  f"sig={int((q < ALPHA).sum())}")

    tab = pd.DataFrame(rows)
    tab["n_plasmalogen"] = n_pl
    tab["n_nonplasmalogen"] = n_non
    repro.save_table(tab, "rank_enrichment_by_exposure.tsv", layer="metabolomics",
                     subdir=SUBDIR, rec=rec,
                     note="Table S-x (rank section): threshold-free plasmalogen "
                          "enrichment; |beta| percentile rank across 586 POS "
                          "features, one-sided Mann-Whitney, both exposure "
                          "scales")
    pd.concat(detail).to_csv(
        paths.out(layer="metabolomics", subdir=SUBDIR)
        / "rank_enrichment_per_feature.tsv", sep="\t", index=False)
    rec.add_output(paths.out(layer="metabolomics", subdir=SUBDIR)
                   / "rank_enrichment_per_feature.tsv",
                   "per-feature beta/pct for every exposure x scale")

    # --------------------------------------------- scale agreement per exposure
    agr = []
    for name, *_ in EXPOSURES:
        a = tab[(tab.exposure == name) & (tab.transform == "ln")]
        b = tab[(tab.exposure == name) & (tab.transform == "linear")]
        if not len(a) or not len(b) or not a.mwu_p.notna().iloc[0]:
            continue
        agr.append(dict(
            exposure=name,
            pct_ln=float(a.mean_percentile_plasmalogen.iloc[0]),
            pct_linear=float(b.mean_percentile_plasmalogen.iloc[0]),
            p_ln=float(a.mwu_p.iloc[0]), p_linear=float(b.mwu_p.iloc[0]),
            both_enriched=bool(a.direction.iloc[0] == "enriched"
                               and b.direction.iloc[0] == "enriched"),
            ratio_ln=float(a.ratio_of_medians.iloc[0]),
            ratio_linear=float(b.ratio_of_medians.iloc[0])))
    agr_df = pd.DataFrame(agr)
    repro.save_table(agr_df, "exposure_transform_agreement.tsv",
                     layer="metabolomics", subdir=SUBDIR, rec=rec,
                     note="does the enrichment conclusion survive changing the "
                          "exposure scale? (the dimension that reversed the "
                          "earlier TG conclusion)")

    # ------------------------------------------------------- joint model tests
    joint = joint_model_tests(mat, md, is_pl)
    pc = joint.attrs["partial_corr"]
    repro.save_table(joint, "joint_model_tests.tsv", layer="metabolomics",
                     subdir=SUBDIR, rec=rec,
                     note="nested models with ln(TG) and ln(HDL-C) entered "
                          "separately and jointly; BH within model x term")
    (paths.out(layer="metabolomics", subdir=SUBDIR)
     / "joint_model_partial_corr.json").write_text(
        __import__("json").dumps(pc, indent=2), encoding="utf-8")
    rec.add_output(paths.out(layer="metabolomics", subdir=SUBDIR)
                   / "joint_model_partial_corr.json",
                   "partial correlation of ln(TG) and ln(HDL-C) given "
                   "age/sex/BMI")

    print("\n=== rank enrichment ===")
    print(tab[["exposure", "transform", "n", "median_absbeta_plasmalogen",
               "median_absbeta_nonplasmalogen", "ratio_of_medians",
               "mean_percentile_plasmalogen", "mwu_p", "n_sig_q05",
               "n_sig_plasmalogen"]].to_string(index=False))
    print("\n=== joint models (dof limited: n = %d) ===" % pc["n"])
    print(joint.to_string(index=False))
    print(f"\npartial correlation of ln(TG) and ln(HDL-C) given covariates: "
          f"rho = {pc['rho']:.3f}, p = {pc['p']:.2e}, n = {pc['n']}")
    repro.finish_run(rec, status="ok")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc)
        raise
