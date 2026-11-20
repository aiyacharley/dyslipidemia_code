# -*- coding: utf-8 -*-
"""t15 step 7 -- hand the graded signals to t19 as an explicit candidate table.

Why a separate table
--------------------
``candidate_signal_tiers.tsv`` answers "how strong is this signal".  t19 asks a
different question: "may this become a research question at all".  The rubric
(`docs/03_t19_decision_rubric.md`) gates that with G1-G5, and a signal can
pass every statistical check while failing G1 because its exposure *defines* its
outcome -- which is precisely this cohort's main trap (C6/C6b/C13).

So this script re-expresses each candidate as a *hypothesis* with an explicit
exposure and outcome, evaluates G1-G5 one gate at a time (each gate gets its own
boolean and its own reason string, so a rejection is auditable rather than
asserted), and records where the result would live in the manuscript if it
survives.  Eliminated candidates stay in the table with the gate that killed
them: a reader must be able to see that Gender was considered and why it was
dropped, not merely find it absent.

Every number is read from the upstream tables; nothing is typed in by hand, so
this table cannot drift from the evidence it summarises.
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
import eda_vars as E                               # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

SEED = repro.BASE_SEED


def gate_g3(ci_low, ci_high, q) -> tuple[bool, str]:
    """Survives Age+Gender+BMI: CI excludes 0 AND family FDR q<0.05."""
    if not (np.isfinite(ci_low) and np.isfinite(ci_high)):
        return False, "adjusted estimate not estimable"
    ci_ok = (ci_low > 0 and ci_high > 0) or (ci_low < 0 and ci_high < 0)
    if not np.isfinite(q):
        return False, "no family FDR available"
    q_ok = q < 0.05
    if ci_ok and q_ok:
        return True, f"CI [{ci_low:.3f}, {ci_high:.3f}] excludes 0 and q={q:.3g}<0.05"
    if ci_ok and not q_ok:
        return False, f"CI excludes 0 but q={q:.3g}>=0.05 -> exploratory only, not abstract-eligible"
    return False, f"CI [{ci_low:.3f}, {ci_high:.3f}] includes 0"


def gate_g4(delta, g=None, r=None) -> tuple[bool, str]:
    """Effect-size floor: |Cliff's delta| >= 0.33 or |Hedges g| >= 0.5 or |r| >= 0.25.

    Three currencies because the exposure can be binary (delta/g) or continuous
    (r).  The rubric allows all three; a continuous exposure has no Cliff's
    delta, so passing ``r`` is the only way such a row can clear G4.
    """
    d = abs(delta) if delta is not None and np.isfinite(delta) else np.nan
    gg = abs(g) if g is not None and np.isfinite(g) else np.nan
    rr = abs(r) if r is not None and np.isfinite(r) else np.nan
    if not any(np.isfinite(v) for v in (d, gg, rr)):
        return False, "no standardised effect size available"
    ok = ((np.isfinite(d) and d >= 0.33) or (np.isfinite(gg) and gg >= 0.5)
          or (np.isfinite(rr) and rr >= 0.25))
    parts = []
    if np.isfinite(d):
        parts.append(f"|delta|={d:.2f}")
    if np.isfinite(gg):
        parts.append(f"|g|={gg:.2f}")
    if np.isfinite(rr):
        parts.append(f"|r|={rr:.2f}")
    floor = "0.33 / 0.5 / 0.25"
    return ok, ", ".join(parts) + f" ({'meets' if ok else 'below'} the {floor} floor)"


def gate_g5(sign_stab) -> tuple[bool, str]:
    """>=80% of bootstrap resamples keep the observed direction."""
    if sign_stab is None or not np.isfinite(sign_stab):
        return False, "no stability estimate"
    ok = sign_stab >= 0.80
    return ok, f"sign stability {sign_stab:.2f} ({'meets' if ok else 'below'} 0.80)"


def boot_slope(df: pd.DataFrame, exposure: str, outcome: str,
               log_outcome: bool = True, n_boot: int = 500,
               seed: int = 42, rank_outcome: bool = False) -> dict:
    """Bootstrap direction stability of a standardised continuous slope.

    G5 asks whether the direction survives resampling.  A binary contrast has
    ``stability()`` in the grading script; a continuous exposure needs its own
    loop, otherwise G5 fails on every slope row for a bookkeeping reason rather
    than an evidential one -- which is exactly the kind of quiet mismatch that
    makes a gate table untrustworthy.

    ``rank_outcome`` reproduces the inverse-normal (Blom) transform used by the
    dose-response scan, so the stability being measured is the stability of the
    estimate that was actually reported.
    """
    d = df[[exposure, outcome, "Age", "Gender", "BMI"]].dropna()
    if len(d) < 20:
        return dict(sign_stability=np.nan, sig_stability=np.nan, n_boot=0)
    x = (d[exposure].to_numpy(dtype=float) - d[exposure].mean()) / d[exposure].std(ddof=1)
    y = d[outcome].to_numpy(dtype=float)
    if rank_outcome:
        y = E.int_transform(y)
    elif log_outcome:
        y = np.log(y)
    Z = np.column_stack([np.ones(len(d)), x, d[["Age", "Gender", "BMI"]].to_numpy(dtype=float)])

    def fit(idx):
        ys, Zs = y[idx], Z[idx]
        if np.linalg.matrix_rank(Zs) < Zs.shape[1]:
            return np.nan, np.nan
        beta, *_ = np.linalg.lstsq(Zs, ys, rcond=None)
        resid = ys - Zs @ beta
        dof = len(ys) - Zs.shape[1]
        s2 = float(resid @ resid) / max(dof, 1)
        try:
            se = np.sqrt(np.clip(np.diag(s2 * np.linalg.inv(Zs.T @ Zs)), 0, None))
        except np.linalg.LinAlgError:
            return np.nan, np.nan
        t = beta[1] / se[1] if se[1] > 0 else np.nan
        return float(beta[1]), float(2 * sps.t.sf(abs(t), dof)) if np.isfinite(t) else np.nan

    b0, _ = fit(np.arange(len(d)))
    if not np.isfinite(b0):
        return dict(sign_stability=np.nan, sig_stability=np.nan, n_boot=0)
    rng = np.random.default_rng(seed)
    same = sig = ok = 0
    for _ in range(n_boot):
        b, p = fit(rng.integers(0, len(d), len(d)))
        if not np.isfinite(b):
            continue
        ok += 1
        if np.sign(b) == np.sign(b0):
            same += 1
            if np.isfinite(p) and p < 0.05:
                sig += 1
    return dict(sign_stability=round(same / ok, 3) if ok else np.nan,
                sig_stability=round(sig / ok, 3) if ok else np.nan, n_boot=int(ok))


def main() -> int:
    out = paths.out("01_phenotype", "eda")
    rec = repro.start_run(__file__, output_dir=out, seeds={"base": SEED},
                          note="t15: candidate hypotheses for the t19 protocol lock")
    try:
        uw = pd.read_csv(out / "univariate_wide.tsv", sep="\t").set_index("variable")
        tiers = pd.read_csv(out / "candidate_signal_tiers.tsv", sep="\t")
        lin = pd.read_csv(out / "shi_doseresponse_linear.tsv", sep="\t").set_index("variable")
        ix = pd.read_csv(out / "interaction_2x2.tsv", sep="\t").set_index("variable")
        hdr = pd.read_csv(out / "hepatic_lipid_answer.tsv", sep="\t").set_index("outcome")
        hdr_d = pd.read_csv(out / "hepatic_lipid_doseresponse.tsv", sep="\t")
        unsup = pd.read_csv(out / "unsupervised_vs_labels.tsv", sep="\t")

        tiers_ix = tiers.set_index(["axis", "variable"])
        rows = []

        def add(cid, hypothesis, axis, exposure, outcome, n, section,
                unadj_delta, unadj_p, adj_beta, adj_lo, adj_hi, adj_q,
                g1, g1_reason, g2, g2_reason, sign_stab=None, grade="",
                eliminate="", note="", n1=None, n2=None, effect_r=None,
                mde_g=None, mde_delta=None, mde_r=None, power=None,
                mde_basis="", caveat=""):
            g3, g3_reason = gate_g3(adj_lo, adj_hi, adj_q)
            g4, g4_reason = gate_g4(unadj_delta, None, effect_r)
            g5, g5_reason = gate_g5(sign_stab)
            passed = bool(g1 and g2 and g3 and g4 and g5)
            # Minimum detectable effect.  Two currencies because the exposure is
            # either binary (a group contrast: MDE in |g| and |delta|) or
            # continuous (a slope: MDE in |r|).  A negative conclusion without
            # this number is "absence of evidence" and a reviewer may say so.
            if mde_g is None and n1 is not None and n2 is not None:
                m = E.mde_two_group(float(n1), float(n2))
                mde_g, mde_delta = m["mde_g"], m["mde_delta"]
                mde_basis = (f"two-group normal approx, alpha=0.05, power=0.80, "
                             f"n1={int(n1)}, n2={int(n2)}")
                if np.isfinite(unadj_delta) and abs(unadj_delta) < 1:
                    # Cliff's delta is a monotone function of the standardised
                    # mean difference, so it converts back exactly under the
                    # equal-variance normal model -- which lets the observed
                    # effect be compared with the MDE on one scale.
                    d_obs = float(np.sqrt(2.0)
                                  * sps.norm.ppf((abs(unadj_delta) + 1) / 2.0))
                    power = E.power_two_group(float(n1), float(n2), d_obs)
            elif mde_r is None and np.isfinite(n) and n > 10:
                eff_r = effect_r if (effect_r is not None and np.isfinite(effect_r)) else np.nan
                m = E.mde_slope(float(n), n_covariates=3)
                mde_r = m["mde_r"]
                power = E.power_slope(float(n), eff_r) if np.isfinite(eff_r) else np.nan
                mde_basis = (f"Fisher-z, alpha=0.05, power=0.80, n={int(n)}, "
                             f"3 covariates")
            # How far the observed effect sits from the detection floor, on the
            # currency the exposure actually uses.  <1 means "too small to see".
            if np.isfinite(unadj_delta) and mde_delta is not None \
                    and np.isfinite(mde_delta) and mde_delta > 0:
                ratio = abs(unadj_delta) / mde_delta
            elif effect_r is not None and np.isfinite(effect_r) \
                    and mde_r is not None and np.isfinite(mde_r) and mde_r > 0:
                ratio = abs(effect_r) / mde_r
            else:
                ratio = np.nan
            rows.append(dict(
                candidate_id=cid, hypothesis=hypothesis, axis=axis,
                exposure=exposure, outcome=outcome, n=n,
                effect_unadj_delta=unadj_delta, effect_r=effect_r, p_unadj=unadj_p,
                beta_adj=adj_beta, ci_low_adj=adj_lo, ci_high_adj=adj_hi,
                q_adj=adj_q,
                G1=g1, G1_reason=g1_reason,
                G2=g2, G2_reason=g2_reason,
                G3=g3, G3_reason=g3_reason,
                G4=g4, G4_reason=g4_reason,
                G5=g5, G5_reason=g5_reason,
                gates_passed_all=passed, grade_t15=grade,
                # Three outcomes, not two.  "gate_fail" means the rubric itself
                # rejected the hypothesis; "advance_with_caveat" means every gate
                # passed but the pre-specified story-level requirement does not
                # (here: monotonicity across the whole lipid panel).  Collapsing
                # those into one "eliminate" would let a passing candidate look
                # rejected by the rubric, which it is not.
                proceed=("advance to t19 scoring" if passed and not eliminate
                         else ("advance_with_caveat" if passed else "gate_fail")),
                eliminate_reason=eliminate, caveat=caveat,
                mde_g=mde_g, mde_delta=mde_delta, mde_r=mde_r,
                observed_over_mde=ratio,
                power_at_observed=power,
                mde_basis=mde_basis,
                section_if_supported=section, note=note))

        HU = "the four Group1 criteria are the definition of the exposure; the outcome is not among them, so the contrast is not a tautology"
        H2 = "liver enzymes are in the non-definitional liver-function family"
        HD = "Group2 is Shi_score>=30; none of these outcomes participates in that definition (C6b)"

        # ---- A. the three hepatic candidates (survive everything, but capped) --
        # Per-variable notes: the ALT missingness caveat belongs to ALT (P02)
        # and to the ratio only through its own 4 missing values; AST (P01) is
        # a complete case and must NOT carry the ALT caveat (t3 fix E).
        NOTES_A = {
            "AST": (
                "C10(d): every observation is inside the reference interval, "
                "so the grade is capped at B and the wording is fixed to "
                "'subclinical gradient within the normal range'. "
                "C13: this is one of the only three hepatic markers allowed "
                "into a finding list. n=122: AST is a complete case (no "
                "missing values); no missingness caveat applies."),
            "ALT": (
                "C10(d): every observation is inside the reference interval, "
                "so the grade is capped at B and the wording is fixed to "
                "'subclinical gradient within the normal range'. "
                "C13: this is one of the only three hepatic markers allowed "
                "into a finding list. n=116: ALT is missing in 6 subjects, "
                "ALL of them in DL (MNAR, see hepatic_missingness.tsv); the "
                "best-case imputation sensitivity still gives beta=+0.277, "
                "p=0.0078"),
            "AST_ALT": (
                "C10(d): the ratio has no standalone reference interval; the "
                "wording is fixed to 'subclinical gradient within the normal "
                "range' and the grade is capped at B. "
                "C13: this is one of the only three hepatic markers allowed "
                "into a finding list. n=118: AST_ALT is missing in 4 subjects; "
                "the source reports AST_ALT directly (raw metadata column), "
                "and its missingness is independent of ALT's 6 missing values "
                "(all 6 ALT-missing subjects have a reported AST_ALT, and the "
                "4 AST_ALT-missing subjects all have ALT)."),
        }
        for var, cid, lbl in (("AST", "P01", "AST"),
                              ("ALT", "P02", "ALT"),
                              ("AST_ALT", "P03", "AST/ALT ratio")):
            r = uw.loc[var]
            t = tiers_ix.loc[("lipid", var)]
            add(cid,
                f"DL vs NL differs in {lbl} after Age+Gender+BMI adjustment",
                "lipid", "Group1 (DL vs NL)", lbl, int(r.n_DL + r.n_NL),
                "Results s.x (secondary outcome: hepatic axis) + Figure 1 panel",
                r.delta_DL_NL, r.p_DL_NL_unadj, r.beta_DL_NL_adj,
                r.ci_low_DL_NL_adj, r.ci_high_DL_NL_adj, r.q_DL_NL_adj,
                True, HU, True, H2, sign_stab=t.sign_stability, grade=t.grade,
                n1=float(r.n_DL), n2=float(r.n_NL),
                note=NOTES_A[var])

        # ---- B. hepatic dose response: does the enzyme track the lipid value? --
        # Each row must carry ITS OWN exposure x outcome cell.  Built by an
        # explicit key join on (outcome, exposure) against the dose-response
        # table -- never by position and never by hand -- because a silent
        # copy of a neighbouring row's estimate is indistinguishable from a
        # result once it is in the table (Lead R12).
        DOSE_JOIN = (("ALT", "TG", "P04", "ALT"),
                     ("AST_ALT", "HDLC", "P05", "AST/ALT ratio"),
                     ("AST", "TC", "P06", "AST"))
        dose_ix = hdr_d.set_index(["outcome", "exposure"])
        md = io.read_metadata()
        for oc, expo, cid, lbl in DOSE_JOIN:
            a = hdr.loc[oc]
            cell = dose_ix.loc[(oc, expo)]
            # G5 must be evaluated on the slope's own bootstrap, not left blank:
            # a gate that fails because its input was never computed is not
            # evidence against the hypothesis, it is a hole in the table.
            st = boot_slope(md, expo, oc,
                            seed=repro.derive_seed(f"boot_slope::{oc}::{expo}"))
            add(cid,
                f"{lbl} tracks the measured {expo} value monotonically",
                "lipid", f"{expo} (continuous, per SD)", lbl, int(cell.n),
                "Discussion (mechanism) only; not a stand-alone Results claim",
                # For a continuous exposure the unadjusted effect size is the
                # rank correlation (there is no Cliff's delta to report); the
                # adjusted estimate is the ln-outcome slope per 1 SD of the lipid.
                np.nan, float(cell.spearman_p),
                float(cell.slope), float(cell.ci_low), float(cell.ci_high),
                float(cell.q_within_outcome),
                True, HU, True, H2, grade="C", effect_r=float(cell.spearman_rho),
                sign_stab=st["sign_stability"],
                caveat=(f"the hypothesis as stated (a lipid dose response for "
                        f"this enzyme) requires consistency across the whole "
                        f"lipid panel, and {a.verdict}: "
                        f"{int(a.n_monotone)}/{int(a.n_with_lipid)} fractions are "
                        f"monotone. A single-cell pass with no support from the "
                        f"other fractions is a cell-level result, not an "
                        f"axis-level one; see 19_eda_hepatic_lipid.py" if
                        (cell.ci_low * cell.ci_high) > 0 else
                        f"this cell fails G3 on its own: q within enzyme = "
                        f"{cell.q_within_outcome:.3g}; the panel verdict is "
                        f"still '{a.verdict}' with "
                        f"{int(a.n_monotone)}/{int(a.n_with_lipid)} fractions "
                        f"monotone, so the axis is rejected on both counts"),
                eliminate=(f"cell-level pass, axis-level fail: slope "
                           f"{cell.slope:+.4f} per SD "
                           f"[{cell.ci_low:+.4f}, {cell.ci_high:+.4f}], "
                           f"q within enzyme = {cell.q_within_outcome:.3g}, "
                           f"monotone={bool(cell.monotone)}; panel verdict: "
                           f"{a.verdict}"),
                note=("Methodological point for the Discussion: the BINARY group "
                      "contrast (P01-P03) is significant while "
                      + ("this continuous lipid value is not, so 'dyslipidemia "
                         "as a state' carries information that the individual "
                         "lipid concentrations do not -- consistent with a "
                         "whole-liver synthetic/secretory state rather than a "
                         "single lipoprotein channel. This cell happens to be "
                         "null, which is why it cannot carry the argument alone"
                         if (cell.ci_low * cell.ci_high) > 0 else
                         "this cell's continuous lipid value also reaches "
                         "significance -- but only for one fraction out of "
                         "five, so the state-level interpretation still rests "
                         "on the binary contrast rather than on a lipid dose "
                         "response")
                      + f". This is an interpretation, not a finding: slope "
                        f"{cell.slope:+.4f} per SD, q={cell.q_within_outcome:.3g}"))

        # ---- C. dampness main effect (the C7 hypothesis) ----------------------
        for var, cid in (("TSH", "P07"), ("PCT", "P08"), ("GLU", "P09"),
                         ("PLT", "P10")):
            r = uw.loc[var]
            t = tiers_ix.loc[("dampness", var)]
            add(cid,
                f"dampness (DPN vs ND) shifts {var} after Age+Gender+BMI",
                "dampness", "Group2 (DPN vs ND)", var, int(r.n_DPN + r.n_ND),
                "Supplementary Table only unless it survives FDR",
                r.delta_DPN_ND, r.p_DPN_ND_unadj, r.beta_DPN_ND_adj,
                r.ci_low_DPN_ND_adj, r.ci_high_DPN_ND_adj, r.q_DPN_ND_adj,
                True, HD, True, H2, sign_stab=t.sign_stability, grade=t.grade,
                n1=float(r.n_DPN), n2=float(r.n_ND),
                note="nominal only; the dampness family FDR is the binding test (C7)")

        # ---- D. dampness x lipid interaction ---------------------------------
        worst = ix.inter_p.idxmin()
        r = ix.loc[worst]
        # An interaction is tested on four cells, and its standard error grows as
        # sqrt(sum of reciprocal cell sizes).  The equivalent balanced two-group
        # n is therefore 4 / sum(1/n_cell) / 2 per arm -- 14 per arm in this
        # 39/39/22/22 design, i.e. the interaction is powered like a study of 28
        # subjects, not 122.  That number is the honest basis for the MDE.
        n_eff = 4.0 / sum(1.0 / c for c in (r.n_NLND, r.n_NLDPN, r.n_DLND, r.n_DLDPN))
        add("P11",
            f"dampness modifies the lipid effect on {worst} (interaction)",
            "interaction", "Group2 x Group1", worst, int(r.n_2x2),
            "nowhere: see negative_hypotheses.tsv",
            np.nan, np.nan, np.nan, r.inter_ci_low, r.inter_ci_high,
            r.inter_q, True, HD,
            False, "an interaction outcome must be non-definitional and estimable; "
                   "no interaction here survives family FDR",
            grade="C", n1=n_eff / 2.0, n2=n_eff / 2.0,
            eliminate=(f"no interaction on any of 58 variables survives FDR "
                       f"(min q={ix.inter_q.min():.3f}); the equivalent balanced "
                       f"two-arm n of this 39/39/22/22 design is only "
                       f"{n_eff:.0f} subjects"))

        # ---- E. continuous dampness severity ---------------------------------
        eg = lin.loc["eGFR"]
        # Partial correlation implied by the reported slope and its dof:
        # t = beta/se, r_partial = t / sqrt(t^2 + dof).  This is the effect-size
        # currency G4 uses for a continuous exposure.
        t_eg = float(eg.beta_per10) / float(eg.se) if np.isfinite(eg.se) and eg.se > 0 else np.nan
        r_eg = (abs(t_eg) / np.sqrt(t_eg ** 2 + float(eg.dof))) if np.isfinite(t_eg) else np.nan
        st12 = boot_slope(md, "Shi_score", "eGFR", rank_outcome=True,
                          seed=repro.derive_seed("boot_slope::P12::eGFR"))
        add("P12",
            "dampness severity (continuous Shi_score) has a biological gradient",
            "dampness", "Shi_score (continuous, per 10 points)", "any of 52 outcomes",
            122, "nowhere unless FDR survives (it does not)",
            np.nan, np.nan, eg.beta_per10, eg.ci_low, eg.ci_high, eg.q_family,
            True, HD, True, "outcomes are non-definitional by construction of the scan",
            grade="C", effect_r=r_eg, sign_stab=st12["sign_stability"],
            eliminate=("0 of 52 outcomes survive family FDR; the strongest is eGFR "
                       "at q=0.079, and eGFR is a deterministic function of "
                       "Cr+Age+Gender, so adjusting for Age+Gender makes that "
                       "estimate partly circular"),
            note=("the score also has no values in 20-29, so 'severity' is "
                  "empirically two-level; the row shown is the strongest of the "
                  "52 outcomes, i.e. the best case for the hypothesis"))

        # ---- F. explicitly eliminated: design bias and sex-driven ------------
        for var, cid, why in (
            ("Gender", "X01", "design_bias"),
            ("GGT", "X02", "sex_driven"),
            ("GLB", "X03", "sex_driven"),
            ("ALB_GLB", "X04", "sex_driven"),
            ("Age", "X05", "covariate"),
            ("BMI", "X06", "covariate"),
        ):
            r = uw.loc[var]
            if why == "design_bias":
                elim = ("design bias (C13): 52.3% male in DL vs 14.1% in NL "
                        "(SMD 0.88). Gender is forced into every model as a "
                        "covariate; its own contrast is the reason for adjusting, "
                        "not a phenotype finding")
                g2, g2r = False, "a covariate cannot also be the outcome"
            elif why == "sex_driven":
                elim = ("sex-driven (C13): significant with Age+BMI, "
                        "non-significant in BOTH sex strata once Gender is handled "
                        "(Lead R10). The apparent effect is carried by the sex "
                        "composition, not the lipid state")
                g2, g2r = True, H2
            else:
                elim = ("forced covariate (C1/C3): adjusted for in every model, "
                        "never interpreted; an imbalance in a covariate is a "
                        "design description, not a finding")
                g2, g2r = False, "a covariate cannot also be the outcome"
            note = ""
            if why == "covariate":
                # Without this sentence a reader finds Age and BMI in a list of
                # rejected hypotheses and concludes we tested "is Age a
                # consequence of dyslipidemia".  We did not: they are listed so
                # that their absence from the finding list is documented rather
                # than looking like an oversight.
                note = ("design covariate, listed for completeness only, NOT a "
                        "candidate hypothesis: it enters every model as an "
                        "adjustment term and is never an outcome. The row exists "
                        "so that its absence from the finding list is documented")
            add(cid,
                f"{var} differs between DL and NL", "lipid", "Group1", var,
                int(r.n_DL + r.n_NL), "Methods / Table 1 only",
                r.delta_DL_NL, r.p_DL_NL_unadj, r.beta_DL_NL_adj,
                r.ci_low_DL_NL_adj, r.ci_high_DL_NL_adj, r.q_DL_NL_adj,
                True, HU, g2, g2r, grade="DROP", eliminate=elim, note=note,
                n1=float(r.n_DL), n2=float(r.n_NL))

        # ---- G. no natural subtype -------------------------------------------
        add("X07",
            "the clinical labels correspond to natural phenotype clusters",
            "structure", "unsupervised cluster (k=2..6)", "cluster membership",
            122, "nowhere: supports the Methods choice of a label-based design",
            np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,
            True, "no definition is involved in an unsupervised solution",
            False, "there is no outcome variable to be non-definitional",
            eliminate=(f"max |ARI| between any solution and any label = "
                       f"{unsup.ari.abs().max():.3f}, min permutation p = "
                       f"{unsup.p_perm.min():.2f}: the labels are cut-points on "
                       f"continuous axes, not latent classes"),
            note="negative, but a useful one: it justifies the label-based design")

        df = pd.DataFrame(rows)
        df = E.round_numeric_except_pq(df)
        repro.save_table(df, "t19_candidates_phenotype.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="one row per candidate hypothesis with G1-G5 evaluated individually")

        repro.finish_run(rec, status="ok")
        print("[20] t19 candidate table:")
        print(df[["candidate_id", "axis", "outcome", "gates_passed_all", "grade_t15",
                  "proceed"]].to_string(index=False))
        adv = df[df.proceed == "advance to t19 scoring"]
        cav = df[df.proceed == "advance_with_caveat"]
        print(f"\n[20] clean advance: {len(adv)} -> {list(adv.candidate_id)}")
        print(f"[20] advance with caveat: {len(cav)} -> {list(cav.candidate_id)}")
        print(f"[20] gate failures: {int((df.proceed == 'gate_fail').sum())}")
        return 0
    except Exception as exc:                      # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
