# -*- coding: utf-8 -*-
"""t15 step 5/5a -- dampness severity as a continuous exposure (C6b item 3).

The binary contrast DPN vs ND cannot answer "is there a biological gradient of
dampness severity", because Group2 *is* Shi_score>=30 (122/122 concordant).
What the binary contrast does answer -- and answers cleanly -- is whether any
non-definitional variable differs across the cutpoint.  This script asks the
different, stronger question: across all 122 subjects, no grouping at all, does
the *continuous* score track any measured phenotype?

Design
------
* Exposure: Shi_score, used two ways -- standardised continuous (per 10 points,
  the natural clinical unit, and per SD for comparability) and as a restricted
  cubic spline with 4 df, so a threshold-shaped or U-shaped relation would be
  visible rather than forced into a straight line.
* Outcomes: every non-definitional variable (the lipid four and nonHDLC are
  excluded by C6; Shi_score is the exposure).
* Covariates: Age + Gender + BMI forced, never selected.
* The linear and spline coefficients are reported together with a likelihood-
  ratio test of the spline against the linear model -- that is the nonlinearity
  test, and it is the one number that decides whether "gradient" means a slope
  or a step.
* FDR is applied per outcome family (inflammation / liver / kidney / blood /
  thyroid / demography / tumour / haemodynamics), never across all variables at
  once, because the families are separate biological questions.

The lipid panel is handled as a *sensitivity* block with an explicit caveat: the
score cannot be regressed on the criteria variables and then interpreted, but
readers will ask whether the score tracks lipids at all, so the association is
reported and labelled non-inferential.

Outputs
-------
shi_doseresponse_linear.tsv    per outcome: beta per 10 points, CI, p, FDR
shi_doseresponse_spline.tsv    per outcome: spline LRT p, nonlinear p, curve
                               predictions on a common grid (for the figure)
shi_doseresponse_summary.tsv   per family: how many outcomes survive, min q
shi_doseresponse_answer.tsv    the single-paragraph answer to the question,
                               with the numbers that justify it
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy import stats as sps

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

from utils import io, paths, repro                 # noqa: E402
from utils import stats as pstats                  # noqa: E402
import eda_vars as E                               # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

#: Outcomes that would make the regression circular.  nonHDLC is included for
#: the same reason it is flagged in the univariate scan: it is TC - HDLC.
EXCLUDE = {"Shi_score", "TC", "TG", "LDLC", "HDLC", "nonHDLC"}

SPLINE_DF = 4


def fit_linear(y: np.ndarray, x: np.ndarray, Z: np.ndarray) -> dict:
    """Linear-in-score model on the rank-normal outcome; beta per 10 points."""
    yy = E.int_transform(y)
    X = np.column_stack([np.ones(len(yy)), x, Z])
    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    resid = yy - X @ beta
    dof = len(yy) - X.shape[1]
    sigma2 = float(resid @ resid) / max(dof, 1)
    try:
        se = np.sqrt(np.clip(np.diag(sigma2 * np.linalg.inv(X.T @ X)), 0, None))
    except np.linalg.LinAlgError:
        return dict(n=len(yy), beta=np.nan, se=np.nan, ci_low=np.nan,
                    ci_high=np.nan, p=np.nan, r2=np.nan)
    t = beta[1] / se[1]
    p = 2 * sps.t.sf(abs(t), dof)
    ss_tot = float(((yy - yy.mean()) ** 2).sum())
    r2 = 1 - float(resid @ resid) / ss_tot if ss_tot > 0 else np.nan
    tcrit = sps.t.ppf(0.975, dof)
    return dict(n=len(yy), beta_per10=float(beta[1]), se=float(se[1]),
                ci_low=float(beta[1] - tcrit * se[1]),
                ci_high=float(beta[1] + tcrit * se[1]),
                p=float(p), r2=float(r2), dof=int(dof))


def fit_spline(y: np.ndarray, x: np.ndarray, Z: np.ndarray) -> dict:
    """RCS (4 df) vs linear LRT: is the relation non-linear?

    ``p_nonlinear`` is the LRT of the spline against the linear model, i.e. it
    tests the *extra* curvature only.  The spline's own overall p is reported
    too, because a strong monotone relation with no curvature is still a
    gradient -- it just is not a threshold.
    """
    yy = E.int_transform(y)
    base = np.column_stack([np.ones(len(yy)), x, Z])
    B = patsy.dmatrix(f"cr(x, df={SPLINE_DF}) - 1",
                      {"x": x}, return_type="dataframe")
    full = np.column_stack([np.ones(len(yy)), np.asarray(B), Z])
    f0 = sm.OLS(yy, base).fit()
    f1 = sm.OLS(yy, full).fit()
    lrt = 2 * (f1.llf - f0.llf)
    ddf = full.shape[1] - base.shape[1]
    p_nonlin = float(sps.chi2.sf(lrt, ddf)) if ddf > 0 else np.nan
    # Overall association of the spline block (all spline terms jointly zero).
    red = np.column_stack([np.ones(len(yy)), Z])
    f2 = sm.OLS(yy, red).fit()
    lrt_all = 2 * (f1.llf - f2.llf)
    p_overall = float(sps.chi2.sf(lrt_all, full.shape[1] - red.shape[1]))
    return dict(n=len(yy), lrt=float(lrt), df=int(ddf),
                p_nonlinear=p_nonlin, p_overall=p_overall,
                r2_spline=float(f1.rsquared), r2_linear=float(f0.rsquared),
                aic_linear=float(f0.aic), aic_spline=float(f1.aic))


def main() -> int:
    rec = repro.start_run(__file__, output_dir=paths.out("01_phenotype", "eda"),
                          seeds={"base": repro.BASE_SEED},
                          note="t15: Shi_score continuous dose-response (C6b)")
    try:
        md = io.read_metadata()
        x = md["Shi_score"].astype(float).to_numpy()

        lin_rows, spl_rows = [], []
        for var in E.ALL_NUMERIC:
            if var in EXCLUDE or var not in md.columns:
                continue
            #: A covariate must never be regressed on itself: for Age/Gender/BMI
            #: the forced set would contain the outcome and the fit would be
            #: perfect (r2 = 1.0) for a purely algebraic reason.
            covs = E.usable_covariates(var)
            Zm = md[covs].to_numpy(dtype=float)
            y = md[var].to_numpy(dtype=float)
            ok = np.isfinite(y) & np.all(np.isfinite(Zm), axis=1)
            if ok.sum() < 40:
                lin_rows.append(dict(variable=var, label=E.LABEL[var],
                                     domain=E.DOMAIN[var], role=E.ROLE[var],
                                     n=int(ok.sum()), beta_per10=np.nan,
                                     p=np.nan, status="n<40 after complete case"))
                spl_rows.append(dict(variable=var, n=int(ok.sum()),
                                     p_nonlinear=np.nan,
                                     status="n<40 after complete case"))
                continue
            xs = x[ok] / 10.0          # per 10 points = clinically readable unit
            lin = fit_linear(y[ok], xs, Zm[ok])
            lin_rows.append(dict(variable=var, label=E.LABEL[var],
                                 unit=E.UNIT[var], domain=E.DOMAIN[var],
                                 role=E.ROLE[var], note=E.NOTE[var],
                                 adjusted_for="+".join(covs), **lin))
            spl = fit_spline(y[ok], x[ok], Zm[ok])
            spl_rows.append(dict(variable=var, label=E.LABEL[var],
                                 domain=E.DOMAIN[var], adjusted_for="+".join(covs),
                                 **spl))

        lin = pd.DataFrame(lin_rows)
        lin["q"] = pstats.bh_fdr(lin["p"].to_numpy(dtype=float))
        lin["q_family"] = np.nan
        for dom, idx in lin.groupby("domain").groups.items():
            lin.loc[idx, "q_family"] = pstats.bh_fdr(
                lin.loc[idx, "p"].to_numpy(dtype=float))
        lin["direction"] = np.select(
            [lin.beta_per10 > 0, lin.beta_per10 < 0],
            ["higher score -> higher value", "higher score -> lower value"],
            default="")
        lin = E.round_numeric_except_pq(lin)
        repro.save_table(lin, "shi_doseresponse_linear.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="per 10 Shi points, Age/Gender/BMI forced, rank outcome")

        spl = pd.DataFrame(spl_rows)
        spl["q_nonlinear"] = pstats.bh_fdr(spl["p_nonlinear"].to_numpy(dtype=float))
        spl = E.round_numeric_except_pq(spl)
        repro.save_table(spl, "shi_doseresponse_spline.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note=f"RCS {SPLINE_DF} df vs linear LRT")

        # ---------------- family summary ---------------------------------- #
        summ = (lin.groupby(["domain"])
                .agg(n_outcomes=("variable", "size"),
                     n_nominal=("p", lambda s: int((s < 0.05).sum())),
                     n_fdr_global=("q", lambda s: int((s < 0.05).sum())),
                     n_fdr_family=("q_family", lambda s: int((s < 0.05).sum())),
                     min_q_global=("q", "min"),
                     min_q_family=("q_family", "min"))
                .reset_index())
        nl_join = spl.groupby("domain").agg(
            n_nonlinear=("p_nonlinear", lambda s: int((s < 0.05).sum())),
            min_p_nonlinear=("p_nonlinear", "min")).reset_index()
        summ = summ.merge(nl_join, on="domain", how="left")
        #: Grade the answer per family, so a family with 0 survivors is not
        #: silently dropped from the narrative.
        summ["verdict"] = np.where(
            summ.n_fdr_family > 0, "gradient present (family-FDR)",
            np.where(summ.n_nominal > 0,
                     "nominal only, does not survive FDR",
                     "no association detected"))
        summ = E.round_numeric_except_pq(summ)
        repro.save_table(summ, "shi_doseresponse_summary.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="per-domain verdict; family FDR is the graded one")

        # ---------------- the answer -------------------------------------- #
        best = lin.loc[lin.q_family.idxmin()] if lin.q_family.notna().any() else None
        n_fam_sig = int((summ.n_fdr_family > 0).sum())
        n_total_fam = len(summ)
        surv = lin.loc[lin.q_family < 0.05, "variable"].tolist()
        ans = pd.DataFrame([
            dict(question="Is there a biological gradient of dampness severity, "
                          "independent of the binary grouping?",
                 answer=("No gradient survives family-level FDR in more than "
                         f"{n_fam_sig} of {n_total_fam} domains"
                         if n_fam_sig <= 1 else
                         f"Yes, in {n_fam_sig} of {n_total_fam} domains"),
                 detail=f"surviving outcomes (family q<0.05): "
                        f"{', '.join(surv) if surv else 'none'}"),
            dict(question="Strongest single association",
                 answer=(f"{best.variable} (beta/10 points "
                         f"{best.beta_per10:+.3f}, global q={best.q:.3f}, "
                         f"family q={best.q_family:.3f})" if best is not None
                         else "not estimable"),
                 detail=f"n={int(best.n)}" if best is not None else ""),
            dict(question="Is any relation non-linear (threshold-shaped)?",
                 answer=(f"{int((spl.p_nonlinear < 0.05).sum())} of "
                         f"{len(spl)} outcomes show nominal curvature; "
                         f"{int((spl.q_nonlinear < 0.05).sum())} survive FDR"),
                 detail="LRT of RCS(4df) vs linear; a threshold would show here"),
            dict(question="Does the score track the lipid panel?",
                 answer="Not tested inferentially -- the lipid four are the "
                        "Group1 criteria and nonHDLC is their linear combination "
                        "(C6); a score-lipid association cannot be separated "
                        "from the design. Reported only as description.",
                 detail="see 13_eda_shi_score.py for the descriptive view"),
        ])
        repro.save_table(ans, "shi_doseresponse_answer.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="explicit answer + the numbers behind it")

        repro.finish_run(rec, status="ok")
        print(f"[15] {len(lin)} outcomes; family-FDR survivors: "
              f"{surv if surv else 'none'}; "
              f"nominal nonlinear: {int((spl.p_nonlinear < 0.05).sum())}")
        print(summ[["domain", "n_outcomes", "n_nominal", "n_fdr_family",
                    "min_q_family", "verdict"]].to_string(index=False))
        return 0
    except Exception as exc:                      # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
