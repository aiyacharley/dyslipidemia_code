# -*- coding: utf-8 -*-
"""t15 step 6 -- hepatic axis: is the gradient monotone in the actual lipid value?

Why this script exists
----------------------
``12_eda_univariate`` tests the hepatic enzymes with the *binary* Group1 label.
That answers "is the mean different" but not the question the manuscript
actually needs: does the enzyme move *with* the lipid level across its whole
continuum, or is the difference an artefact of where the cut-point sits?

Two properties of the cohort make this the deciding analysis rather than a
formality:

1. Group1 is OR-logic (C11): 41% of DL has a single, mildly abnormal criterion.
   A binary contrast therefore averages a genuinely high TC/LDLC subset with
   subjects barely over the threshold, which can produce a "significant"
   difference that is not a dose response at all.
2. Every AST/ALT/GGT value in this cohort is inside the reference interval
   (C10).  A monotone relation across a *normal* range is a much weaker claim
   than a difference between normal and abnormal, and it is the only claim the
   data can support.

Design
------
exposures  TC, TG, LDLC, HDLC, nonHDLC -- the measured values, standardised so
           coefficients are per 1 SD and therefore comparable across analytes
           with different units.
outcomes   AST, ALT, AST/ALT, GGT -- ln scale (right-skewed, positive).
model      ln(enzyme) ~ exposure + Age + Gender + BMI, OLS with a t CI.
           Gender is *forced*, never tested for inclusion, which is exactly what
           C13 asks for: the sex imbalance is handled, not reported.
monotonicity
           (a) the linear slope itself, with its CI;
           (b) a quadratic term LRT -- a significant quadratic means the
               relation bends, so a single slope misdescribes it;
           (c) Spearman rho on the raw scales, which makes no linearity
               assumption at all.
           A claim of "dose response" requires (a) significant AND (b) not
           significant; otherwise the honest description is "non-monotone".

Cross-check (requested by the Lead)
-----------------------------------
The Lead's preliminary read was that AST associates with 11 POS metabolites and
ALT with none.  If true, that weakens the hepatic axis as a secondary story, so
it is verified here independently: every POS and NEG feature is regressed on
ln(AST) and ln(ALT) with Age+Gender+BMI forced, BH within layer, and the count
of q<0.05 reported.  The same model is run for the four lipid exposures so the
comparison is like-for-like (a metabolite that merely tracks lipids is not
evidence for the hepatic axis).

Outputs
-------
hepatic_lipid_doseresponse.tsv   exposure x outcome, slope + CI + monotonicity
hepatic_lipid_answer.tsv         per-outcome verdict on monotonicity
hepatic_metabolite_crosscheck.tsv  layer x exposure: n features, n q<0.05, min q
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

from utils import io, paths, repro                 # noqa: E402
from utils import stats as pstats                  # noqa: E402
import eda_vars as E                               # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

#: Measured lipid values.  nonHDLC is included although it is TC-HDLC, because
#: it is the analyte the *clinical* threshold literature is written against; it
#: is never entered in a model together with TC and HDLC.
EXPOSURES = ["TC", "TG", "LDLC", "HDLC", "nonHDLC"]
#: Hepatic outcomes.  AST/ALT/GGT are enzymes (ln scale); the ratio is analysed
#: on its own scale because a ratio of two log-normals is not log-normal.
OUTCOMES = ["AST", "ALT", "AST_ALT", "GGT"]
LOG_OUTCOMES = {"AST", "ALT", "GGT"}
COVARIATES = ["Age", "Gender", "BMI"]
#: Adult reference upper limits, Chinese clinical laboratory convention.  Used
#: only to assert that every observation is inside the interval (C10), never to
#: diagnose -- no imaging, no follow-up, no clinical diagnosis in this dataset.
REF_UPPER = {"AST": 40.0, "ALT": 40.0, "GGT": 50.0}

CROSSCHECK_EXPOSURES = ["AST", "ALT", "TC", "TG", "LDLC", "HDLC"]
SEED = repro.BASE_SEED


def fit(df: pd.DataFrame, exposure: str, outcome: str) -> dict:
    """Slope of the outcome on a 1-SD exposure, with Age+Gender+BMI forced."""
    d = df[[exposure, outcome, *COVARIATES]].dropna()
    n = len(d)
    if n < 30:
        return dict(n=n, slope=np.nan, p=np.nan)
    y = d[outcome].to_numpy(dtype=float)
    if outcome in LOG_OUTCOMES:
        if not np.all(y > 0):
            return dict(n=n, slope=np.nan, p=np.nan)
        y = np.log(y)
    x = d[exposure].to_numpy(dtype=float)
    sd = float(x.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        return dict(n=n, slope=np.nan, p=np.nan)
    xs = (x - x.mean()) / sd
    base = np.column_stack([np.ones(n), xs, d[COVARIATES].to_numpy(dtype=float)])

    def _ols(X):
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        dof = n - X.shape[1]
        s2 = float(resid @ resid) / max(dof, 1)
        se = np.sqrt(np.clip(np.diag(s2 * np.linalg.inv(X.T @ X)), 0, None))
        return beta, se, dof

    beta, se, dof = _ols(base)
    t = beta[1] / se[1] if se[1] > 0 else np.nan
    p = float(2 * sps.t.sf(abs(t), dof)) if np.isfinite(t) else np.nan
    tc = sps.t.ppf(0.975, dof)

    # (b) quadratic term: does a straight line misdescribe the relation?
    X2 = np.column_stack([base, xs ** 2])
    b2, _, dof2 = _ols(X2)
    resid0 = y - base @ beta
    resid1 = y - X2 @ b2
    rss0, rss1 = float(resid0 @ resid0), float(resid1 @ resid1)
    F = ((rss0 - rss1) / 1.0) / (rss1 / max(dof2, 1)) if rss1 > 0 else np.nan
    p_quad = float(sps.f.sf(F, 1, dof2)) if np.isfinite(F) else np.nan

    # (c) rank correlation, no linearity assumption
    rho, p_rho = sps.spearmanr(x, y)

    return dict(
        n=n, slope=float(beta[1]), se=float(se[1]),
        ci_low=float(beta[1] - tc * se[1]), ci_high=float(beta[1] + tc * se[1]),
        p=p, pct_per_sd=float((np.exp(beta[1]) - 1) * 100) if outcome in LOG_OUTCOMES else np.nan,
        p_quadratic=p_quad, spearman_rho=float(rho), spearman_p=float(p_rho),
        exposure_sd=sd, exposure_min=float(x.min()), exposure_max=float(x.max()),
    )


def crosscheck_metabolites(md: pd.DataFrame) -> pd.DataFrame:
    """Per layer x exposure: how many features move, adjusted, BH within layer."""
    rows = []
    for mode in ("POS", "NEG"):
        met = io.read_metabolites(mode)
        met = io.align_samples(met, md.index, source=f"metabolites_{mode}")
        for expo in CROSSCHECK_EXPOSURES:
            d = md[[expo, *COVARIATES]].dropna()
            samples = d.index
            y_exp = d[expo].to_numpy(dtype=float)
            if expo in ("AST", "ALT"):
                if not np.all(y_exp > 0):
                    continue
                y_exp = np.log(y_exp)
            X = np.column_stack([np.ones(len(d)), y_exp,
                                 d[COVARIATES].to_numpy(dtype=float)])
            M = met.loc[samples].to_numpy(dtype=float)
            # One lstsq for all features at once: the design matrix is shared, so
            # looping over 589 features would repeat the same OLS 589 times.
            coef, *_ = np.linalg.lstsq(X, M, rcond=None)
            resid = M - X @ coef
            dof = len(d) - X.shape[1]
            s2 = (resid ** 2).sum(axis=0) / max(dof, 1)
            # (X'X)^-1 is shared, so only the diagonal element for the exposure
            # is needed -- recomputing a full inverse per feature is wasteful.
            inv = np.linalg.inv(X.T @ X)
            se = np.sqrt(np.clip(s2 * inv[1, 1], 1e-300, None))
            t = coef[1] / se
            p = 2 * sps.t.sf(np.abs(t), dof)
            q = pstats.bh_fdr(p)
            rows.append(dict(layer=mode, exposure=expo, n=int(len(d)),
                             n_features=int(M.shape[1]),
                             n_p05=int((p < 0.05).sum()),
                             n_q05=int((q < 0.05).sum()),
                             min_p=float(np.nanmin(p)), min_q=float(np.nanmin(q)),
                             median_abs_effect=float(np.nanmedian(np.abs(coef[1])))))
    return pd.DataFrame(rows)


def main() -> int:
    out = paths.out("01_phenotype", "eda")
    rec = repro.start_run(__file__, output_dir=out, seeds={"base": SEED},
                          note="t15: hepatic axis vs continuous lipids + metabolite cross-check")
    try:
        md = io.read_metadata()

        # ---------------- 1. enzyme ~ lipid dose response ------------------ #
        rows = []
        for outcome in OUTCOMES:
            for expo in EXPOSURES:
                r = fit(md, expo, outcome)
                rows.append(dict(outcome=outcome, exposure=expo,
                                 unit=E.UNIT[expo], n=r.pop("n"),
                                 within_ref_range=(
                                     bool(md[outcome].max() <= REF_UPPER[outcome])
                                     if outcome in REF_UPPER else False),
                                 **r))
        dr = pd.DataFrame(rows)
        # BH within outcome: four exposures answering one question about one
        # enzyme are one family; pooling across enzymes would let the strongest
        # enzyme's four tests set the bar for the others.
        dr["q_within_outcome"] = np.nan
        for oc, idx in dr.groupby("outcome").groups.items():
            dr.loc[idx, "q_within_outcome"] = pstats.bh_fdr(
                dr.loc[idx, "p"].to_numpy(dtype=float))
        dr["monotone"] = ((dr.p < 0.05) & (dr.p_quadratic >= 0.05))
        dr = E.round_numeric_except_pq(dr, ndigits=5)
        repro.save_table(dr, "hepatic_lipid_doseresponse.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="ln(enzyme) ~ 1-SD lipid + Age+Gender+BMI; monotone = linear p<0.05 and quadratic p>=0.05")

        # ---------------- 2. verdict per outcome --------------------------- #
        ans = []
        for outcome in OUTCOMES:
            sub = dr[dr.outcome == outcome]
            nom = sub[sub.p < 0.05]
            mono = sub[sub.monotone]
            if len(mono) == 0:
                verdict = ("no monotone dose response with any lipid fraction")
            elif len(mono) == 1:
                verdict = (f"monotone with one fraction only "
                           f"({mono.exposure.iloc[0]}); not consistent across the panel")
            else:
                verdict = (f"monotone with {len(mono)} fractions "
                           f"({', '.join(mono.exposure)}); consistent direction")
            ans.append(dict(
                outcome=outcome, n_with_lipid=len(sub),
                n_linear_p05=len(nom), n_quadratic_p05=int((sub.p_quadratic < 0.05).sum()),
                n_monotone=len(mono),
                monotone_with=",".join(mono.exposure),
                strongest_exposure=sub.loc[sub.p.idxmin(), "exposure"] if sub.p.notna().any() else "",
                strongest_slope=float(sub.loc[sub.p.idxmin(), "slope"]) if sub.p.notna().any() else np.nan,
                strongest_q=float(sub.loc[sub.p.idxmin(), "q_within_outcome"]) if sub.p.notna().any() else np.nan,
                verdict=verdict))
        av = pd.DataFrame(ans)
        av = E.round_numeric_except_pq(av, ndigits=5)
        repro.save_table(av, "hepatic_lipid_answer.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="does the enzyme track the measured lipid value monotonically")

        # ---------------- 3. metabolite cross-check ------------------------ #
        cc = crosscheck_metabolites(md)
        cc = E.round_numeric_except_pq(cc, ndigits=6)
        repro.save_table(cc, "hepatic_metabolite_crosscheck.tsv",
                         layer="phenotype", subdir="eda", rec=rec, index=False,
                         note="features ~ ln(AST)/ln(ALT) or lipid + Age+Gender+BMI, BH within layer")

        repro.finish_run(rec, status="ok")
        print("[19] hepatic vs continuous lipids:")
        print(dr[["outcome", "exposure", "n", "slope", "ci_low", "ci_high", "p",
                  "q_within_outcome", "p_quadratic", "monotone"]].to_string(index=False))
        print("\n[19] verdict:")
        print(av[["outcome", "n_linear_p05", "n_monotone", "monotone_with",
                  "strongest_exposure", "verdict"]].to_string(index=False))
        print("\n[19] metabolite cross-check (q<0.05 per layer):")
        print(cc[["layer", "exposure", "n", "n_p05", "n_q05", "min_q"]].to_string(index=False))
        return 0
    except Exception as exc:                      # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
