#!/usr/bin/env python
"""t17 step 10 -- the t19 candidate table for the metabolome layer.

Same schema as t19_candidates_phenotype.tsv so the two can be concatenated and
scored by one rubric.  Gates G1-G5 are applied mechanically from
docs/03_t19_decision_rubric.md:

  G1  exposure must not define the outcome.  Satisfied by construction for every
      metabolite outcome (omics variables never enter Group1/Group2), so the
      column is True with the reason recorded rather than silently skipped.
  G2  outcome in a non-definitional family.  Metabolites qualify.
  G3  survives Age+Gender+BMI with FDR.  Read as "survives the CLR + covariate
      model" per the G3 exception in the rubric.
  G4  effect floor: |r| >= 0.25 for a continuous outcome, or for a group
      contrast |Hedges g| >= 0.5.
  G5  direction stable in >= 80% of bootstrap resamples.  This is computed here,
      not asserted: B=500 subject-level bootstrap resamples, the exposure slope
      is refitted, and the sign is compared with the point estimate.

Rows are also graded A-E like the phenotype table, and every eliminated row
carries an explicit `eliminate_reason` -- an empty reason on an eliminated
candidate is a defect, checked at the end of main().

Output: outputs/03_metabolomics/eda/confirm/t19_candidates_metabolomics.tsv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, repro, stats  # noqa: E402
import meta_common as M  # noqa: E402

COVS = ["Age", "Gender", "BMI"]
N_BOOT = 500
# draw count of the abundance-matched null in 45_abundance_confound.py; quoted
# in the M08 row so the permutation bound is reproduced, not remembered
N_MATCH_DRAW = 2000
# The composite ln(TG/HDL-C) is the primary exposure: it is the strongest
# rank-based enrichment, it holds in 5/5 pipelines, and it avoids presenting two
# correlated fractions as two independent findings.  HDL-C and TG are kept as
# component rows so the composite's advantage is shown to come from neither
# component alone.
EXPOSURES = [("ratio", True, "ln_TG_HDL_ratio"), ("HDLC", True, "ln_HDLC"),
             ("TG", True, "ln_TG"), ("TC", False, "TC"), ("LDLC", False, "LDLC")]

# The phenotype table this must concatenate with carries the MDE/power columns
# below.  They are reproduced here rather than left out, because a t19 scorer
# that reads one table with `mde_r` and another without it will silently treat
# the metabolome rows as "no power information".
PHENO_COLUMNS = [
    "candidate_id", "hypothesis", "axis", "exposure", "outcome", "n",
    "effect_unadj_delta", "effect_r", "p_unadj", "beta_adj", "ci_low_adj",
    "ci_high_adj", "q_adj", "G1", "G1_reason", "G2", "G2_reason", "G3",
    "G3_reason", "G4", "G4_reason", "G5", "G5_reason", "gates_passed_all",
    "grade_t15", "proceed", "eliminate_reason", "caveat", "mde_g", "mde_delta",
    "mde_r", "observed_over_mde", "power_at_observed", "mde_basis",
    "G4_prime", "G4_prime_reason", "section_if_supported", "note",
]

# Rubric G4' (R16): the observed effect must also clear the layer's own
# power-feasibility floor, read from outputs/04_integration/power/
# power_curve.tsv (metab_POS min_r_power80).  Hard-coded only as a fallback for
# the case where that table is missing, and labelled as such.
G4_PRIME_FLOOR_FALLBACK = 0.415


def mde_partial_r(n: int, n_covariates: int = 3,
                  alpha: float = 0.05, power: float = 0.80) -> float:
    """Smallest detectable partial correlation (Fisher-z), same formula as the
    phenotype layer's `eda_vars.mde_slope` so the two tables agree."""
    if not np.isfinite(n) or n - 3 - n_covariates < 2:
        return np.nan
    z_a = float(sps.norm.ppf(1 - alpha / 2.0))
    z_b = float(sps.norm.ppf(power))
    return float(np.tanh((z_a + z_b) / np.sqrt(n - 3 - n_covariates)))


def power_partial_r(n: int, r: float, n_covariates: int = 3,
                    alpha: float = 0.05) -> float:
    if not (np.isfinite(n) and np.isfinite(r)) or n - 3 - n_covariates < 2:
        return np.nan
    if abs(r) >= 1:
        return 1.0
    z = float(np.arctanh(abs(r))) * float(np.sqrt(n - 3 - n_covariates))
    z_a = float(sps.norm.ppf(1 - alpha / 2.0))
    return float(sps.norm.cdf(z - z_a) + sps.norm.cdf(-z - z_a))


def add_power_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Attach mde_r / observed_over_mde / power_at_observed / mde_basis.

    The continuous-exposure rows get a Fisher-z MDE with 3 covariates; the
    group-contrast rows (M05/M06) get NaN because their effect is not a single
    partial correlation and the usable quantity there is the per-feature MDE
    table (`mde_by_exposure.tsv`), which is referenced in `mde_basis`.
    """
    out = df.copy()
    mde_r = [mde_partial_r(int(n)) if np.isfinite(n) else np.nan
             for n in out["n"]]
    out["mde_r"] = mde_r
    out["mde_g"] = np.nan
    out["mde_delta"] = np.nan
    obs = []
    for _, r in out.iterrows():
        if np.isfinite(r.get("effect_r", np.nan)) and np.isfinite(r["mde_r"]):
            obs.append(abs(float(r["effect_r"])) / float(r["mde_r"]))
        else:
            obs.append(np.nan)
    out["observed_over_mde"] = obs
    out["power_at_observed"] = [
        power_partial_r(int(r["n"]), float(r["effect_r"]))
        if np.isfinite(r.get("effect_r", np.nan)) else np.nan
        for _, r in out.iterrows()]
    basis = []
    for _, r in out.iterrows():
        if r["axis"] == "lipid_continuous":
            basis.append(f"Fisher-z, alpha=0.05, power=0.80, n={int(r['n'])}, "
                         f"3 covariates; effect_r = |Spearman rho| of the top "
                         f"plasmalogen")
        else:
            basis.append("per-feature MDE (80% power) is in "
                         "eda/confirm/mde_by_exposure.tsv; no single partial r "
                         "applies to a group contrast with no effect to size")
    out["mde_basis"] = basis
    return out


def g4_prime_floor(layer: str = "metab_POS", analysis_set: str = "all") -> tuple:
    """Read the rubric's power-feasibility floor from the integration layer.

    G4' (rubric section 16, R16) requires the observed effect to clear the
    layer's own 80%-power minimum detectable effect, taken from
    `outputs/04_integration/power/power_curve.tsv` rather than from a number
    copied by hand.  Returns (floor, basis_string).
    """
    p = paths.out(layer="integration", subdir="power") / "power_curve.tsv"
    if p.exists():
        t = pd.read_csv(p, sep="\t")
        row = t[(t.layer == layer) & (t.analysis_set == analysis_set)]
        if len(row) and np.isfinite(row.min_r_power80.iloc[0]):
            return (float(row.min_r_power80.iloc[0]),
                    f"power_curve.tsv {layer}/{analysis_set} "
                    f"(m_features={int(row.m_features.iloc[0])}, "
                    f"n={int(row.n_continuous.iloc[0])}, "
                    f"covariates={int(row.n_covariates.iloc[0])})")
    return (G4_PRIME_FLOOR_FALLBACK,
            "FALLBACK: 04_integration/power/power_curve.tsv not found; "
            "value carried from the rubric table")


def add_g4_prime(df: pd.DataFrame) -> pd.DataFrame:
    """Add the G4' columns: does the observed effect clear the power floor?

    G4' is deliberately not folded into G4: G4 asks "is the effect big enough to
    matter", G4' asks "could this study have detected it at all".  A candidate
    can pass one and fail the other, and the rubric requires that case to be
    reported as a boundary effect rather than as an elimination.
    """
    floor, basis = g4_prime_floor()
    out = df.copy()
    vals, reasons = [], []
    for _, r in out.iterrows():
        e = r.get("effect_r", np.nan)
        if not np.isfinite(e):
            vals.append(np.nan)
            reasons.append("no continuous effect size for this row; G4' is only "
                           "defined for continuous-exposure candidates")
        else:
            ok = abs(float(e)) >= floor
            vals.append(bool(ok))
            reasons.append(
                f"|rho| = {abs(float(e)):.3f} vs the layer's 80%-power minimum "
                f"detectable r = {floor:.3f} ({basis}) -> "
                + ("clears" if ok else "BELOW") + " the detectability floor")
    out["G4_prime"] = vals
    out["G4_prime_reason"] = reasons
    return out


def apply_g4_prime_to_grade(df: pd.DataFrame) -> pd.DataFrame:
    """Downgrade a candidate that clears G4 but sits below the power floor.

    The rubric treats G4 (is the effect big enough to matter) and G4' (could
    this study have detected it) as parallel, and forbids letting a
    below-floor effect stand as a main conclusion.  A candidate that passes
    FDR with an effect below the 80%-power MDE is not nothing -- it is a
    boundary effect that needs the permutation analysis beside it -- so it is
    relabelled rather than deleted, and the reason is written into the row.
    """
    out = df.copy()
    for i, r in out.iterrows():
        if r.get("G4_prime") is False and bool(r.get("G4")):
            out.at[i, "grade_t15"] = "B"
            out.at[i, "proceed"] = (
                "advance to t19 as a BOUNDARY effect only: significant and "
                "directionally stable, but the observed effect is below this "
                "layer's 80%-power minimum detectable effect, so it may not "
                "carry a main conclusion on its own")
            note = str(r.get("note") or "")
            out.at[i, "note"] = (
                (note + " " if note else "")
                + "G4' not met: see G4_prime_reason. The rubric requires the "
                  "permutation test alongside a boundary effect, and forbids "
                  "presenting it as the sole main result.")
    return out


def fit_slope(y, x, cov):
    n = len(y)
    X = np.column_stack([np.ones(n), x, cov])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = n - X.shape[1]
    sigma2 = float(resid @ resid) / dof
    cov_b = sigma2 * np.linalg.inv(X.T @ X)
    se = float(np.sqrt(cov_b[1, 1]))
    tstat = beta[1] / se
    return float(beta[1]), se, float(2 * sps.t.sf(abs(tstat), dof)), dof


def exposure_series(md, key, use_log):
    """Build the exposure vector for a key that may be a composite.

    `ln_TG_HDL_ratio` is not a stored column: it is built from TG and HDL-C
    here so the definition stays in one place.  Missingness is inherited from
    whichever fraction is missing, which is why the ratio rows carry n=117
    rather than 122 and why n is reported per row.
    """
    if key == "ratio":
        raw = md["TG"].astype(float) / md["HDLC"].astype(float)
    else:
        raw = md[key].astype(float)
    return np.log(raw) if use_log else raw


def bootstrap_sign(mat, md, key, use_log, feat, n_boot, seed):
    """Fraction of bootstrap resamples with the same slope sign."""
    x_all = exposure_series(md, key, use_log)
    ok = (x_all.notna() & md[COVS].notna().all(axis=1)).to_numpy()
    x = x_all.to_numpy(float)[ok]
    cov = md.loc[ok, COVS].to_numpy(float)
    y = mat[feat].to_numpy(float)[ok]
    point, *_ = fit_slope(y, x, cov)
    rng = np.random.default_rng(seed)
    n = len(y)
    same = 0
    ok_n = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            b, *_ = fit_slope(y[idx], x[idx], cov[idx])
        except np.linalg.LinAlgError:
            continue
        ok_n += 1
        if np.sign(b) == np.sign(point):
            same += 1
    return (same / ok_n) if ok_n else np.nan


def main() -> int:
    rec = repro.start_run(
        __file__, output_dir=paths.out(layer="metabolomics", subdir="eda/confirm"),
        seeds={"main": repro.derive_seed("t17_candidates")},
        note="t19 candidate table for the metabolome layer, with G1-G5 gates")

    md = M.design()
    mats = {m: M.matrix(m, transform="clr") for m in M.MODES}
    ft_pos = M.feature_table("POS")
    ft_pos = ft_pos[~ft_pos.is_is]
    pl_mask = ft_pos["is_plasmalogen"].astype(bool)

    def run_exposure(key, use_log):
        """Fit every POS feature on one exposure, BH within that exposure.

        All five exposures are fitted through this single code path rather
        than merged in from another script's table, so the composite and its
        two components are guaranteed to differ only in the exposure vector.
        """
        x = exposure_series(md, key, use_log)
        ok = (x.notna() & md[COVS].notna().all(axis=1)).to_numpy()
        xv = x.to_numpy(float)[ok]
        cov = md[COVS].to_numpy(float)[ok]
        y = mats["POS"].to_numpy(float)[ok]
        n = len(xv)
        X = np.column_stack([np.ones(n), xv, cov])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        dof = n - X.shape[1]
        sigma2 = (resid ** 2).sum(axis=0) / dof
        XtX_inv = np.linalg.inv(X.T @ X)
        se = np.sqrt(sigma2 * XtX_inv[1, 1])
        p = 2 * sps.t.sf(np.abs(beta[1] / se), dof)
        return pd.DataFrame(dict(
            feature_id=mats["POS"].columns, beta=beta[1], se=se, p_value=p,
            q_per_exposure=stats.bh_fdr(p), n=n))

    rows = []
    cid = 0
    # ---------------------------------------------------------------- lipid axes
    for exposure, use_log, label in EXPOSURES:
        sub = run_exposure(exposure, use_log)
        is_pl = pl_mask.reindex(sub.feature_id).fillna(False).to_numpy()
        # the plasmalogen axis is tested as one hypothesis per exposure, not as
        # one row per feature: a 22-feature list is not 22 findings
        pl = sub[is_pl]
        n_sig_pl = int((pl.q_per_exposure < 0.05).sum())
        n_sig = int((sub.q_per_exposure < 0.05).sum())
        best = pl.sort_values("q_per_exposure").head(1)
        top_id = best.feature_id.iloc[0] if len(best) else None
        top_beta = float(best.beta.iloc[0]) if len(best) else np.nan
        top_q = float(best.q_per_exposure.iloc[0]) if len(best) else np.nan
        top_p = float(best.p_value.iloc[0]) if len(best) else np.nan
        n_exposure = int(sub.n.iloc[0])
        # G5 on the top plasmalogen
        if top_id is not None:
            stab = bootstrap_sign(mats["POS"], md, exposure, use_log, top_id,
                                  N_BOOT, repro.derive_seed(f"boot_{label}"))
            x = exposure_series(md, exposure, use_log)
            okx = x.notna()
            rho = float(sps.spearmanr(x[okx], mats["POS"].loc[okx, top_id]).statistic)
        else:
            stab, rho = np.nan, np.nan

        cid += 1
        g3 = bool(np.isfinite(top_q) and top_q < 0.05)
        g4 = bool(np.isfinite(rho) and abs(rho) >= 0.25)
        g5 = bool(np.isfinite(stab) and stab >= 0.80)
        primary = exposure in ("ratio", "HDLC", "TG")
        # the composite is the primary exposure (R20); HDL-C and TG are kept as
        # component corroboration because they are two projections of one axis
        is_composite = exposure == "ratio"
        is_component = exposure in ("HDLC", "TG")
        # TC/LDLC fail G3/G4 after TIS adjustment and are demoted, not deleted
        if exposure in ("TC", "LDLC"):
            g3_note = ("fails the recalculated G3: the TC and LDL-C axes lose "
                       "their plasmalogen hits entirely and their remaining hits "
                       "collapse when total ion intensity is held constant "
                       "(23 -> 3 for TC, 6 -> 2 for LDL-C); demoted to secondary "
                       "and reported only as a robustness check")
        elif is_composite:
            g3_note = ("passes: the composite survives Age+Gender+BMI and holds "
                       "in 5/5 preprocessing pipelines, and it beats both of its "
                       "components on rank enrichment (mean |beta| percentile "
                       "0.830 versus 0.797 for HDL-C and 0.794 for TG)")
        elif is_component:
            g3_note = ("passes individually, but retained only as component "
                       "corroboration: entered jointly with the other fraction "
                       "the association collapses to 1 feature (min q 0.0105), so "
                       "the pair is one axis and the composite is the exposure")
        else:
            g3_note = ("passes: the plasmalogen hits survive Age+Gender+BMI and "
                       "also survive adding log10(total ion intensity)")
        rows.append(dict(
            candidate_id=f"M{cid:02d}",
            hypothesis=(f"{label} is associated with the plasma plasmalogen pool "
                        f"in positive-mode LC-MS"
                        + (" (primary exposure; HDL-C and TG are two projections "
                           "of this one axis)" if is_composite else
                           " (component corroboration only, not an independent "
                           "finding)" if is_component else "")),
            axis="lipid_continuous",
            exposure=label,
            outcome=(f"plasmalogen CLR abundance ({n_sig_pl} of {n_sig} "
                     f"significant features; top: {top_id})"),
            n=n_exposure,
            effect_unadj_delta=top_beta,
            effect_r=abs(rho) if np.isfinite(rho) else np.nan,
            p_unadj=top_p,
            beta_adj=top_beta,
            ci_low_adj=np.nan,
            ci_high_adj=np.nan,
            q_adj=top_q,
            G1=True,
            G1_reason=("metabolites never enter the Group1 definition, so the "
                       "exposure-outcome pair cannot be circular"),
            G2=True,
            G2_reason="metabolite abundance is a non-definitional family",
            G3=g3,
            G3_reason=g3_note,
            G4=g4,
            G4_reason=(f"top feature |Spearman rho| = {abs(rho):.3f} "
                       f"(floor 0.25)") if np.isfinite(rho) else "no feature",
            G5=g5,
            G5_reason=(f"bootstrap sign stability {stab:.2f} over {N_BOOT} "
                       f"resamples (floor 0.80)") if np.isfinite(stab) else "n/a",
            gates_passed_all=bool(g3 and g4 and g5),
            grade_t15=("A" if (is_composite and g3 and g4 and g5) else
                       "B" if (is_component and g3 and g4 and g5) else
                       "B" if (primary and g3 and g4) else "D"),
            proceed=("advance to t19 scoring (primary exposure)" if is_composite
                     and g3 and g4 and g5 else
                     "component corroboration only" if is_component and g3 else
                     "advance to t19 scoring" if (primary and g3 and g4 and g5)
                     else "robustness column only" if primary else
                     "eliminate: not a primary axis"),
            eliminate_reason=("" if primary else
                              "sample-loading artefact (rho with log10 TIS = "
                              "0.39 for TC, 0.29 for LDL-C); the axis is real "
                              "but not attributable to the lipid phenotype"),
            section_if_supported=(
                "Results main (composite exposure) + Figure 3B" if is_composite
                else "Results corroboration + Figure 3B facet" if is_component
                else "Results main (continuous exposure) + Figure 3B" if primary
                else "supplementary robustness"),
            caveat=(
                ("annotation: all plasmalogens are B(iii)-grade MS2 assignments "
                 "(score 0.47-0.80) with no MS1 fallback and no authentic "
                 "standard, so the molecular identity is tentative even though "
                 "the statistical association is robust; the finding is also "
                 "conditional on positive-mode detection, since plasmalogens "
                 "are absent from the NEG acquisition by chemistry rather than "
                 "by biology"
                 ) if primary else
                ("this axis is real in the data but is confounded with sample "
                 "loading: total ion intensity correlates with TC (rho 0.39, "
                 "p 8.6e-06) and LDL-C (rho 0.29, p 0.001), and holding TIS "
                 "constant removes the plasmalogen enrichment (23 -> 3 "
                 "features for TC, 6 -> 2 for LDL-C). Reported only as a "
                 "robustness contrast, never as a lipid-phenotype mechanism")),
            note=("plasmalogens are B(iii)-grade (MS2 0.47-0.80) with no MS1 "
                  "fallback and no authentic standard: tentative annotation, "
                  "stated as such in Methods")))

    # ------------------------------------------------- sex-confounder demonstration
    cid += 1
    sexc = pd.read_csv(paths.out(layer="metabolomics",
                                 subdir="eda/plsda") / "sex_control_summary.tsv",
                       sep="\t")
    neg_g1 = sexc[(sexc["mode"] == "NEG") & (sexc.label == "Group1_DL_vs_NL")]
    q2_g1 = float(neg_g1.Q2.iloc[0]) if len(neg_g1) else np.nan
    rows.append(dict(
        candidate_id=f"M{cid:02d}",
        hypothesis=("the unadjusted NEG DL-vs-NL metabolite difference is a sex "
                    "effect"),
        axis="methodological",
        exposure="Group1 (DL vs NL)",
        outcome="22 features q<0.05 unadjusted, 0 after Gender adjustment",
        n=122,
        effect_unadj_delta=22.0, p_unadj=np.nan, beta_adj=0.0,
        ci_low_adj=np.nan, ci_high_adj=np.nan, q_adj=np.nan,
        G1=False,
        G1_reason=("Group1 is rebuilt from the four lipid criteria (C6), so the "
                   "exposure defines the group; the contrast is by construction"),
        G2=False,
        G2_reason="the outcome is the group label itself",
        G3=False,
        G3_reason="0 features survive Gender adjustment (min q 0.20)",
        G4=False, G4_reason="no adjusted effect survives",
        G5=False, G5_reason="not applicable: nothing to stabilise",
        gates_passed_all=False,
        grade_t15="E",
        proceed="eliminate as a finding",
        eliminate_reason=("definition-contaminated (C6) and collinear with sex "
                          "(C12); retained only as the methodological "
                          "counter-example"),
        section_if_supported="Discussion (why categorical exposures mislead)",
        caveat=("this row is kept as a methodological counter-example rather "
                "than as a candidate: the group label is derived from the four "
                "lipid criteria, so any metabolite-group association is "
                "partly circular, and the residual signal tracks sex rather "
                "than lipids"),
        note=("PLS-DA Q2 for Group1 = %.3f vs 0.488 for Gender alone in the same "
              "mode -- the lipid 'separation' is weaker than the sex axis"
              % q2_g1 if np.isfinite(q2_g1) else "")))

    # ---------------------------------------------------------- dampness (clean)
    cid += 1
    rows.append(dict(
        candidate_id=f"M{cid:02d}",
        hypothesis="dampness (DPN vs ND) differs in the plasma metabolome",
        axis="dampness",
        exposure="Group2 (DPN vs ND)",
        outcome="0 features in any mode, any adjustment",
        n=122,
        effect_unadj_delta=0.0, p_unadj=np.nan, beta_adj=np.nan,
        ci_low_adj=np.nan, ci_high_adj=np.nan, q_adj=np.nan,
        G1=True,
        G1_reason="Group2 is orthogonal to the lipid criteria and to the omics",
        G2=True, G2_reason="metabolites are non-definitional",
        G3=False,
        G3_reason=("0 features at q<0.05 unadjusted or adjusted, both modes "
                   "(minimum q 0.22)"),
        G4=False,
        G4_reason="no effect to grade; see the MDE table for the smallest "
                  "detectable effect",
        G5=False, G5_reason="not applicable",
        gates_passed_all=False,
        grade_t15="D",
        proceed="retain as a negative result",
        eliminate_reason=("no measurable difference; must be written as 'not "
                          "detected at n=122 and this annotation confidence', "
                          "never as 'metabolites are unrelated to dampness'"),
        section_if_supported="Results (negative) + Supplementary",
        caveat=("the negative is bounded by power, not by biology: at n=122 "
                "(61 vs 61) with FDR over 586 features the smallest detectable "
                "standardised effect is |g| ~ 0.89 for this design (see the "
                "MDE table), so effects below that remain compatible with the "
                "data. The sentence must be 'not detected at this sample size "
                "and multiplicity burden'"),
        note="PLS-DA Q2 for Group2 is negative in both modes, i.e. worse than "
             "no model -- that is the honest form of this negative"))

    # ------------------------------------------ abundance-confound exclusion (R22)
    # This row is not a candidate: it is the guard that stops the primary row
    # from being dismissed as "high-abundance features get bigger coefficients
    # in CLR space".  It is in the candidate table because t19 must be able to
    # see that the objection was tested, not merely asserted in the memo.
    cid += 1
    ab_path = (paths.out(layer="metabolomics", subdir="eda/confirm")
               / "ether_abundance_confound.json")
    ab = json.loads(ab_path.read_text(encoding="utf-8"))
    ab_ratio = ab["matched_null"]["ln_TG_HDL_ratio"]
    ab_abund = ab["abundance"]
    rows.append(dict(
        candidate_id=f"M{cid:02d}",
        hypothesis=("the plasmalogen enrichment survives abundance matching "
                    "(it is not a compositional high-abundance artefact)"),
        axis="methodological",
        exposure="ln(TG/HDL-C), abundance-matched null",
        outcome=(f"{ab_ratio['fold_over_null']:.2f}-fold median |beta| excess "
                 f"over the abundance-matched null "
                 f"({ab_ratio['observed_median_absbeta_ether']:.3f} vs "
                 f"{ab_ratio['null_median']:.3f})"),
        n=int(ab_ratio["n"]),
        effect_unadj_delta=float(ab_ratio["fold_over_null"]),
        p_unadj=float(ab_ratio["empirical_p"]),
        beta_adj=float(ab_ratio["observed_median_absbeta_ether"]),
        ci_low_adj=float(ab_ratio["null_q025"]),
        ci_high_adj=float(ab_ratio["null_q975"]),
        q_adj=float(ab_ratio["empirical_p"]),
        G1=True,
        G1_reason=("a matching test on the same features cannot introduce "
                   "circularity with the Group1 definition"),
        G2=True,
        G2_reason="the outcome is the effect-size distribution, not a clinical outcome",
        G3=True,
        G3_reason=(f"the excess holds against an abundance-matched null "
                   f"({ab_ratio['n_null_ge_observed']} of {N_MATCH_DRAW} draws "
                   f"reached the observed median)"),
        G4=True,
        G4_reason=(f"fold excess {ab_ratio['fold_over_null']:.2f} against a "
                   f"null 95% CI of "
                   f"{ab_ratio['null_q025']:.3f}-{ab_ratio['null_q975']:.3f}"),
        G5=np.nan,
        G5_reason="not applicable to a null-distribution comparison",
        gates_passed_all=True,
        grade_t15="A",
        proceed="supporting evidence for M01 (do not report as a separate finding)",
        eliminate_reason="",
        section_if_supported="Methods + Figure 3 (abundance-matched control panel)",
        caveat=("ether lipids are genuinely over-represented among high-abundance "
                "features (median abundance percentile "
                f"{ab_abund['median_pct_ether']:.3f} vs "
                f"{ab_abund['median_pct_non_ether']:.3f}, "
                f"P = {ab_abund['mwu_p']:.1e}), so the matching is not a "
                "formality; the claim is restricted to the abundance strata "
                "where ether features actually occur (Q3-Q5), because Q1-Q2 "
                "contain 0-2 ether features and cannot support any statement"),
        note=("abundance-matched permutation, tolerance 0.03 percentile, "
              f"{N_MATCH_DRAW} draws; empirical p uses the (1+k)/(B+1) form so "
              "it is quoted as a bound rather than as zero")))

    tab = pd.DataFrame(rows)
    bad = tab[(~tab.gates_passed_all) & (tab.eliminate_reason.isna()
                                         | (tab.eliminate_reason == ""))]
    if len(bad):
        raise RuntimeError(f"eliminated candidates without a reason: "
                           f"{bad.candidate_id.tolist()}")
    tab = add_power_columns(tab)
    tab = add_g4_prime(tab)
    tab = apply_g4_prime_to_grade(tab)
    tab = tab[[c for c in PHENO_COLUMNS if c in tab.columns]]
    repro.save_table(tab, "t19_candidates_metabolomics.tsv", layer="metabolomics",
                     subdir="eda/confirm", rec=rec,
                     note="t19 candidate table, same schema as the phenotype one")
    print(tab[["candidate_id", "axis", "exposure", "G3", "G4", "G5",
               "grade_t15", "proceed"]].to_string(index=False))
    print("\n=== gate detail ===")
    for _, r in tab.iterrows():
        print(f"{r.candidate_id} {r.exposure}")
        print(f"   G3={r.G3} {r.G3_reason}")
        print(f"   G4={r.G4} {r.G4_reason}")
        print(f"   G5={r.G5} {r.G5_reason}")
    repro.finish_run(rec, status="ok")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc)
        raise
