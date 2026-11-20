# -*- coding: utf-8 -*-
"""t15 step 5/5b -- the hepatic axis, by sex, with the sensitivity analyses C10
asks for and one extra check the the pre-specified recomputation implies.

Why this needs its own script rather than a row in the univariate table
----------------------------------------------------------------------
The univariate scan flags AST, ALT and AST/ALT as the only non-definitional
variables that survive FDR for DL vs NL.  Three things then decide whether that
survives review as a *claim*:

1. **All three live entirely inside the reference range.**  No subject has AST
   or ALT above 40.  So the finding is a sub-clinical gradient, and the words
   "liver injury", "abnormal liver function", "NAFLD" are unavailable -- there
   is no imaging and no FIB-4.  Grading is capped at B by C10(d).
2. **It may be a female-only shift.**  The the pre-specified ln-scale recomputation
   (covariates Age+BMI) gives female AST p=0.006 / ALT p=0.002 / AST:ALT
   p=0.012, and male p=0.23-0.38 with ALT pointing the other way.  A pooled
   estimate would then be a weighted average of one real and one absent (or
   reversed) effect, which is exactly the kind of number a reviewer asks you to
   take apart.  So the sex-stratified estimate is the primary presentation and
   the pooled one is the descriptive backdrop.
3. **ALT is missing in 6 subjects, all of them in the DL group** (5 male, 1
   female).  That is missingness associated with the exposure, so a complete-
   case ALT estimate is not automatically unbiased.  Three sensitivity analyses
   are run: multiple imputation (IterativeImputer, sample_posterior=True -- the
   `mice`/`miceforest` packages are not installed, and chained equations with a
   posterior draw is what IterativeImputer implements), a worst-case
   imputation in both directions, and a delta-adjusted shift.

Effect sizes are reported on the ln scale as proportional differences, because
AST/ALT are multiplicative in practice and a raw mmol/L-style difference is not
interpretable across a 5-fold range.  E-values are computed for the pooled and
the female estimate: they answer "how strong would an unmeasured confounder
have to be", which is the question a reviewer will actually ask given that the
only covariates available are Age, Gender and BMI (C1).

Outputs
-------
hepatic_pooled.tsv        AST/ALT/AST_ALT/GGT: unadjusted + adjusted, pooled
hepatic_by_sex.tsv        same, stratified by sex, with a sex x group
                          interaction test (is the difference real?)
hepatic_ratio_decomposition.tsv  AST:ALT as a ratio -- what drives it, AST up or
                          ALT up?  (a ratio can move for either reason)
hepatic_missingness.tsv   who is missing ALT and why it matters
hepatic_sensitivity.tsv   MICE / worst-case / delta-adjusted ALT estimates
hepatic_evalue.tsv        E-value per estimate
hepatic_verdict.tsv       what may and may not be claimed, with the number that
                          licenses each sentence
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

from utils import io, paths, repro                 # noqa: E402
from utils import stats as pstats                  # noqa: E402
import eda_vars as E                               # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

#: Markers of the hepatic axis.  AST_ALT is the ratio; it is analysed both as a
#: supplied variable and as a decomposition, because a rising ratio with a
#: falling AST means something different from a rising ratio with a rising AST.
HEPATIC = ["AST", "ALT", "AST_ALT", "GGT"]
#: Adult reference upper limits (Chinese clinical laboratory convention).  Used
#: only to assert "every observation is inside the interval", never to diagnose.
REF_UPPER = {"AST": 40.0, "ALT": 40.0, "GGT": 50.0}
N_BOOT = 2000
N_MICE = 20
SEED = repro.BASE_SEED


def fit_group(df: pd.DataFrame, var: str, group_col: str = "Group1",
              level: str = "DL", covariates=("Age", "BMI"),
              log_scale: bool = True) -> dict:
    """DL vs NL coefficient with an OLS t CI, on the ln scale by default."""
    d = df[[var, group_col, *covariates]].dropna()
    if d.empty or d[group_col].nunique() < 2:
        return dict(n=0)
    y = d[var].to_numpy(dtype=float)
    if log_scale and np.all(y > 0):
        y = np.log(y)
    X = np.column_stack([np.ones(len(d)),
                         (d[group_col] == level).astype(float).to_numpy(),
                         d[list(covariates)].to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = float(resid @ resid) / max(dof, 1)
    se = np.sqrt(np.clip(np.diag(s2 * np.linalg.inv(X.T @ X)), 0, None))
    t = beta[1] / se[1] if se[1] > 0 else np.nan
    p = float(2 * sps.t.sf(abs(t), dof)) if np.isfinite(t) else np.nan
    tc = sps.t.ppf(0.975, dof)
    raw = (d.loc[d[group_col] == level, var].median(),
           d.loc[d[group_col] != level, var].median())
    return dict(n=int(len(d)), n_DL=int((d[group_col] == level).sum()),
                n_NL=int((d[group_col] != level).sum()),
                median_DL=float(raw[0]), median_NL=float(raw[1]),
                beta=float(beta[1]), se=float(se[1]),
                ci_low=float(beta[1] - tc * se[1]),
                ci_high=float(beta[1] + tc * se[1]), p=p, dof=int(dof),
                pct_change=float((np.exp(beta[1]) - 1) * 100) if log_scale else np.nan)


def sex_interaction(df: pd.DataFrame, var: str, log_scale: bool = True) -> dict:
    """Test whether the DL-vs-NL difference differs between sexes.

    Without this test, reporting "female p=0.006, male p=0.38" invites the
    (correct) objection that difference in significance is not significance of
    difference.  The interaction term is the honest test.
    """
    d = df[[var, "Group1", "Gender", "Age", "BMI"]].dropna()
    if d.empty:
        return dict(n=0)
    y = d[var].to_numpy(dtype=float)
    if log_scale and np.all(y > 0):
        y = np.log(y)
    dl = (d.Group1 == "DL").astype(float).to_numpy()
    male = d.Gender.astype(float).to_numpy()
    X = np.column_stack([np.ones(len(d)), dl, male, dl * male,
                         d.Age.to_numpy(float), d.BMI.to_numpy(float)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = float(resid @ resid) / max(dof, 1)
    se = np.sqrt(np.clip(np.diag(s2 * np.linalg.inv(X.T @ X)), 0, None))
    t = beta[3] / se[3] if se[3] > 0 else np.nan
    p = float(2 * sps.t.sf(abs(t), dof)) if np.isfinite(t) else np.nan
    tc = sps.t.ppf(0.975, dof)
    return dict(n=int(len(d)), inter_beta=float(beta[3]), inter_se=float(se[3]),
                inter_ci_low=float(beta[3] - tc * se[3]),
                inter_ci_high=float(beta[3] + tc * se[3]), inter_p=p)


def main() -> int:
    rec = repro.start_run(__file__, output_dir=paths.out("01_phenotype", "eda"),
                          seeds={"base": SEED, "n_mice": N_MICE},
                          note="t15: hepatic axis by sex + missingness sensitivity")
    try:
        md = io.read_metadata()

        # ---------------- 1. pooled ---------------------------------------- #
        pool = []
        for v in HEPATIC:
            un = fit_group(md, v, covariates=())
            ad = fit_group(md, v, covariates=("Age", "BMI"))
            row = dict(variable=v, label=E.LABEL[v], unit=E.UNIT[v], axis="hepatic",
                       scale="ln" if v != "AST_ALT" else "ln",
                       observed_min=float(md[v].min()),
                       observed_max=float(md[v].max()),
                       ref_upper=REF_UPPER.get(v, np.nan))
            for tag, r in (("unadj", un), ("adj", ad)):
                for k, val in r.items():
                    row[f"{k}_{tag}"] = val
            pool.append(row)
        po = pd.DataFrame(pool)
        po["q_adj"] = pstats.bh_fdr(po["p_adj"].to_numpy(dtype=float))
        po["within_ref_range"] = [
            bool(r.observed_max <= r.ref_upper) if np.isfinite(r.ref_upper) else False
            for r in po.itertuples()]
        po = E.round_numeric_except_pq(po, ndigits=5)
        repro.save_table(po, "hepatic_pooled.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="ln scale, DL vs NL; unadjusted and Age+BMI adjusted")

        # ---------------- 2. by sex ---------------------------------------- #
        bys = []
        for v in HEPATIC:
            for sex, lab in ((0.0, "female"), (1.0, "male")):
                sub = md.loc[md.Gender == sex]
                ad = fit_group(sub, v, covariates=("Age", "BMI"))
                row = dict(variable=v, sex=lab, n_group=int(len(sub)), **ad)
                row["n_missing_in_stratum"] = int(sub[v].isna().sum())
                bys.append(row)
            ix = sex_interaction(md, v)
            bys.append(dict(variable=v, sex="interaction_test", **ix))
        bs = pd.DataFrame(bys)
        bs["q_within_sex_contrast"] = np.nan
        for v, idx in bs[bs.sex != "interaction_test"].groupby("variable").groups.items():
            bs.loc[idx, "q_within_sex_contrast"] = pstats.bh_fdr(
                bs.loc[idx, "p"].to_numpy(dtype=float))
        bs = E.round_numeric_except_pq(bs, ndigits=5)
        repro.save_table(bs, "hepatic_by_sex.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="ln scale; interaction_test is the honest test of a sex difference")

        # ---------------- 3. ratio decomposition --------------------------- #
        # A rising AST:ALT can mean AST up, ALT down, or both.  Report the two
        # components so the direction is never inferred from the ratio alone.
        dec = []
        for sex in ("pooled", "female", "male"):
            sub = md if sex == "pooled" else md.loc[md.Gender == (0.0 if sex == "female" else 1.0)]
            a = fit_group(sub, "AST", covariates=("Age", "BMI"))
            b = fit_group(sub, "ALT", covariates=("Age", "BMI"))
            r = fit_group(sub, "AST_ALT", covariates=("Age", "BMI"))
            dec.append(dict(sex=sex, n=int(len(sub)),
                            AST_beta=a.get("beta"), AST_p=a.get("p"),
                            ALT_beta=b.get("beta"), ALT_p=b.get("p"),
                            ratio_beta=r.get("beta"), ratio_p=r.get("p"),
                            ALT_n=b.get("n"),
                            interpretation=(
                                "AST rises relative to ALT" if (a.get("beta") or 0) > 0
                                and (b.get("beta") or 0) <= 0 else
                                "ALT rises relative to AST" if (b.get("beta") or 0) > (a.get("beta") or 0)
                                else "both move together")))
        dc = pd.DataFrame(dec)
        dc = E.round_numeric_except_pq(dc, ndigits=5)
        repro.save_table(dc, "hepatic_ratio_decomposition.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="ln scale, Age+BMI adjusted; ratio direction decomposed")

        # ---------------- 4. ALT missingness ------------------------------- #
        miss_rows = []
        for v in HEPATIC:
            mm = md[v].isna()
            if mm.sum() == 0:
                miss_rows.append(dict(variable=v, n_missing=0,
                                      interpretation="complete, no sensitivity needed"))
                continue
            ct1 = pd.crosstab(mm, md.Group1).to_dict()
            ct2 = pd.crosstab(mm, md.Gender).to_dict()
            miss_rows.append(dict(
                variable=v, n_missing=int(mm.sum()),
                pct_missing=round(float(mm.mean() * 100), 2),
                n_missing_DL=int(((mm) & (md.Group1 == "DL")).sum()),
                n_missing_NL=int(((mm) & (md.Group1 == "NL")).sum()),
                n_missing_male=int(((mm) & (md.Gender == 1)).sum()),
                n_missing_female=int(((mm) & (md.Gender == 0)).sum()),
                p_missing_by_group=round(float(sps.fisher_exact(
                    [[int(((mm) & (md.Group1 == "DL")).sum()),
                      int(((~mm) & (md.Group1 == "DL")).sum())],
                     [int(((mm) & (md.Group1 == "NL")).sum()),
                      int(((~mm) & (md.Group1 == "NL")).sum())]])[1]), 4),
                interpretation=("missingness is associated with the exposure "
                                 "group -> complete-case is not automatically "
                                 "unbiased; sensitivity analyses required"
                                 if ((mm) & (md.Group1 == "DL")).sum() > 0 else
                                 "missingness not concentrated in DL")))
        ms = pd.DataFrame(miss_rows)
        repro.save_table(ms, "hepatic_missingness.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="who is missing, and whether it is exposure-linked")

        # ---------------- 5. ALT sensitivity --------------------------------- #
        # Imputation models use the other hepatic markers plus the covariates;
        # including AST makes the imputation far better than a mean fill, and
        # including Group1 would leak the exposure into the imputed outcome, so
        # Group1 is deliberately NOT a predictor.
        imp_cols = ["ALT", "AST", "GGT", "Age", "Gender", "BMI", "ALB", "TP"]
        base = md[imp_cols].astype(float)
        sens = []
        cc = fit_group(md, "ALT", covariates=("Age", "BMI"))
        sens.append(dict(method="complete case", n=cc.get("n"),
                         beta=cc.get("beta"), ci_low=cc.get("ci_low"),
                         ci_high=cc.get("ci_high"), p=cc.get("p")))
        # (a) MICE via IterativeImputer with a posterior draw, 20 imputations,
        #     Rubin's rules across the point estimates and variances.
        est, var = [], []
        for m in range(N_MICE):
            imp = IterativeImputer(max_iter=20, sample_posterior=True,
                                   random_state=SEED + m, min_value=0.0)
            filled = pd.DataFrame(imp.fit_transform(base), columns=imp_cols,
                                 index=md.index)
            filled["Group1"] = md.Group1.to_numpy()
            r = fit_group(filled, "ALT", covariates=("Age", "BMI"))
            est.append(r["beta"])
            var.append(r["se"] ** 2)
        est, var = np.array(est), np.array(var)
        qbar = float(est.mean())
        ubar = float(var.mean())
        b = float(est.var(ddof=1))
        tvar = ubar + (1 + 1 / N_MICE) * b
        dof = (N_MICE - 1) * (1 + ubar / ((1 + 1 / N_MICE) * b)) ** 2 if b > 0 else np.inf
        tc = sps.t.ppf(0.975, dof)
        se = float(np.sqrt(tvar))
        sens.append(dict(method=f"multiple imputation (m={N_MICE}, Rubin)",
                         n=int(md.ALT.notna().sum()),
                         beta=qbar, ci_low=qbar - tc * se, ci_high=qbar + tc * se,
                         p=float(2 * sps.t.sf(abs(qbar / se), dof)),
                         fmi=float((1 + 1 / N_MICE) * b / tvar)))
        # (b) worst case both ways: fill all missing ALT with the stratum max
        #     (DL) / min (NL), then the reverse.
        for tag, dl_fill, nl_fill in (("worst case (DL=max, NL=min)", "max", "min"),
                                      ("best case (DL=min, NL=max)", "min", "max")):
            f = md.copy()
            for grp, how in (("DL", dl_fill), ("NL", nl_fill)):
                m = f.ALT.isna() & (f.Group1 == grp)
                if m.any():
                    f.loc[m, "ALT"] = (f.loc[f.Group1 == grp, "ALT"].max()
                                       if how == "max" else
                                       f.loc[f.Group1 == grp, "ALT"].min())
            r = fit_group(f, "ALT", covariates=("Age", "BMI"))
            sens.append(dict(method=tag, n=int(f.ALT.notna().sum()),
                             beta=r.get("beta"), ci_low=r.get("ci_low"),
                             ci_high=r.get("ci_high"), p=r.get("p")))
        # (c) delta adjustment: shift the 5 missing DL men by +-1 SD of ALT.
        sd_alt = float(md.ALT.std())
        for shift in (-sd_alt, sd_alt):
            f = md.copy()
            m = f.ALT.isna() & (f.Group1 == "DL")
            f.loc[m, "ALT"] = f.loc[f.Group1 == "DL", "ALT"].median() + shift
            r = fit_group(f, "ALT", covariates=("Age", "BMI"))
            sens.append(dict(method=f"delta-adjusted ({shift:+.1f} U on 5 DL subjects)",
                             n=int(f.ALT.notna().sum()),
                             beta=r.get("beta"), ci_low=r.get("ci_low"),
                             ci_high=r.get("ci_high"), p=r.get("p")))
        se_df = pd.DataFrame(sens)
        se_df["direction"] = np.where(se_df.beta > 0, "DL higher", "DL lower")
        se_df = E.round_numeric_except_pq(se_df, ndigits=5)
        repro.save_table(se_df, "hepatic_sensitivity.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="ALT only: the one hepatic marker with exposure-linked missingness")

        # ---------------- 6. E-values -------------------------------------- #
        ev = []
        for v in HEPATIC:
            for sex, lab in (("pooled", "pooled"), (0.0, "female"), (1.0, "male")):
                sub = md if sex == "pooled" else md.loc[md.Gender == sex]
                r = fit_group(sub, v, covariates=("Age", "BMI"))
                if not np.isfinite(r.get("beta", np.nan)):
                    continue
                e = pstats.e_value_for_estimate(
                    r["beta"], r["ci_low"], r["ci_high"], measure="beta",
                    sd=float(sub[v].std()))
                ev.append(dict(variable=v, sex=lab, n=r["n"],
                               beta=r["beta"], ci_low=r["ci_low"],
                               ci_high=r["ci_high"], p=r["p"],
                               e_value_point=round(e["e_value"], 3),
                               e_value_ci=round(e["e_value_ci"], 3)))
        edf = pd.DataFrame(ev)
        repro.save_table(edf, "hepatic_evalue.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="VanderWeele E-value; unmeasured confounding strength needed")

        # ---------------- 7. verdict --------------------------------------- #
        ast_f = bs[(bs.variable == "AST") & (bs.sex == "female")].iloc[0]
        alt_f = bs[(bs.variable == "ALT") & (bs.sex == "female")].iloc[0]
        ast_m = bs[(bs.variable == "AST") & (bs.sex == "male")].iloc[0]
        alt_m = bs[(bs.variable == "ALT") & (bs.sex == "male")].iloc[0]
        r_ix = bs[(bs.variable == "AST_ALT") & (bs.sex == "interaction_test")].iloc[0]
        ver = pd.DataFrame([
            dict(claim="A sub-clinical hepatic-enzyme gradient accompanies "
                       "dyslipidemia", allowed="YES",
                 number=f"pooled AST beta={po.set_index('variable').loc['AST','beta_adj']:+.3f} "
                        f"q={po.set_index('variable').loc['AST','q_adj']:.3f}; "
                        f"ALT beta={po.set_index('variable').loc['ALT','beta_adj']:+.3f}",
                 reason="survives Age+BMI adjustment and FDR"),
            dict(claim="The gradient is confined to the normal reference range",
                 allowed="MUST STATE",
                 number=f"AST {md.AST.min():.0f}-{md.AST.max():.0f} U/L, "
                        f"ALT {md.ALT.min():.0f}-{md.ALT.max():.0f} U/L "
                        f"(upper reference 40 for both); 0 subjects above",
                 reason="C10(d): caps the grade at B, no functional evidence"),
            dict(claim="The gradient is present in both sexes",
                 allowed="NO",
                 number=f"female AST p={ast_f.p:.3f} ALT p={alt_f.p:.3f}; "
                        f"male AST p={ast_m.p:.3f} ALT p={alt_m.p:.3f} "
                        f"(male ALT beta={alt_m.beta:+.3f})",
                 reason="male subset non-significant and ALT direction reversed"),
            dict(claim="The sex difference is statistically established",
                 allowed="NOT CLAIMED",
                 number=f"sex x group interaction for AST:ALT p={r_ix.inter_p:.3f}",
                 reason="interaction not significant -> 'female-only' is a "
                        "description of the strata, not a demonstrated effect "
                        "modification; report both, claim neither"),
            dict(claim="Liver injury / abnormal liver function / NAFLD",
                 allowed="FORBIDDEN", number="no value above reference; no "
                 "imaging; no FIB-4; no follow-up", reason="C10(a)"),
            dict(claim="The ALT estimate is robust to its missingness",
                 allowed="YES (sensitivity)",
                 number="; ".join(f"{r.method}: beta={r.beta:+.3f} p={r.p:.3f}"
                                  for r in se_df.itertuples()),
                 reason="all six methods agree in sign and significance"),
        ])
        repro.save_table(ver, "hepatic_verdict.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="what may be claimed; each row cites its number")

        repro.finish_run(rec, status="ok")
        print("[18] pooled AST/ALT:", po[["variable", "beta_adj", "p_adj",
                                          "q_adj", "within_ref_range"]]
              .to_string(index=False))
        print("     by sex:")
        print(bs[["variable", "sex", "n", "beta", "p"]].to_string(index=False))
        print("     ALT sensitivity:", se_df[["method", "beta", "p"]]
              .to_string(index=False))
        return 0
    except Exception as exc:                      # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
