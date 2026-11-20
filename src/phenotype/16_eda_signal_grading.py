# -*- coding: utf-8 -*-
"""t15 step 5/5c -- candidate-signal grading and the negative-result ledger.

Two deliverables the memo cannot be written without:

``candidate_signal_tiers.tsv``
    Every variable that reached nominal significance in ANY of the three
    contrasts, carried through a fixed grading rule so the grade is auditable
    rather than a matter of taste.  The inputs to the rule are exactly the ones
    the task asks for -- effect size, FDR, and bootstrap stability -- plus the
    "survives adjustment" criterion from C3 and the by-construction flag from
    C6/C6b, because a tautology must never be graded as a discovery.

``negative_hypotheses.tsv``
    The hypotheses the data do NOT support, each with the estimate, the CI, the
    FDR and an explicit statement of what could still rescue it.  A negative
    result that does not say "at this n, with this heterogeneity" invites the
    reviewer's "absence of evidence" objection, so that qualifier is a column,
    not a footnote.

Grading rule (documented in the memo and enforced here)
-------------------------------------------------------
A  effect size |Cliff's delta| >= 0.33 (or Hedges g >= 0.5), family FDR q < 0.05,
   survives Age+Gender+BMI adjustment (q_adj < 0.05), bootstrap significance
   stability >= 0.80, NOT by construction, and NOT confined to a normal
   reference range.
B  family FDR and adjustment both hold, but one condition is relaxed: the effect
   is smaller (|delta| >= 0.20), or bootstrap stability is 0.60-0.80, or every
   observation lies inside the reference interval (C10(d) caps at B).  Also B
   when family FDR holds but adjustment kills it -- C3 forbids promotion.
C  nominal only (p < 0.05) without FDR support, OR by construction (C6/C6b:
   definitional differences are design facts, never findings).
DROP  small effect and no FDR support.

The order of the checks matters: by-construction is tested first, so a tautology
can never be promoted by a large effect size.  That is the point of C6.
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

N_BOOT_STAB = 500
SEED = repro.BASE_SEED

#: Reference intervals, used only to answer "is every observation inside the
#: normal interval" -- never to diagnose.  Absent from the dict = not applicable.
REF_UPPER = {"AST": 40.0, "ALT": 40.0, "GGT": 50.0, "TP": 85.0, "ALB": 55.0,
             "GLB": 40.0, "Urea": 8.2, "Cr": 111.0, "UA": 428.0, "TSH": 4.2,
             "FT3": 6.8, "FT4": 22.0, "WBC": 9.5, "PLT": 350.0, "Hb": 175.0,
             "TG": 1.7, "TC": 5.2, "LDLC": 3.4, "GLU": 6.1, "BMI": 24.0}
REF_LOWER = {"TP": 65.0, "ALB": 40.0, "GLB": 20.0, "Urea": 2.5, "TSH": 0.27,
             "HDLC": 1.0, "Hb": 130.0, "PLT": 125.0}


def fast_adj(df: pd.DataFrame, var: str, group_col: str, level: str,
             covariates=("Age", "Gender", "BMI")) -> dict:
    """OLS group coefficient on the rank outcome, no permutation.

    Used inside the bootstrap loop, where 500 x k refits of a 2000-permutation
    Freedman-Lane test would cost hours and buy nothing: the stability question
    is about the sign and significance of the point estimate, not about the
    exact permutation p.
    """
    covs = [c for c in covariates if c != var and c in df.columns]
    d = df[[var, group_col, *covs]].dropna()
    if len(d) < 30 or d[group_col].nunique() < 2:
        return dict(beta=np.nan, p=np.nan, n=len(d))
    y = E.int_transform(d[var].to_numpy(dtype=float))
    X = np.column_stack([np.ones(len(d)),
                         (d[group_col] == level).astype(float).to_numpy(),
                         d[covs].to_numpy(dtype=float)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = float(resid @ resid) / max(dof, 1)
    try:
        se = np.sqrt(np.clip(np.diag(s2 * np.linalg.inv(X.T @ X)), 0, None))
    except np.linalg.LinAlgError:
        return dict(beta=np.nan, p=np.nan, n=len(d))
    t = beta[1] / se[1] if se[1] > 0 else np.nan
    return dict(beta=float(beta[1]),
                p=float(2 * sps.t.sf(abs(t), dof)) if np.isfinite(t) else np.nan,
                n=int(len(d)))


def stability(df: pd.DataFrame, var: str, group_col: str, level: str,
              n_boot: int = N_BOOT_STAB, seed: int = SEED) -> dict:
    """Bootstrap sign-and-significance stability of the adjusted contrast.

    Two numbers: the fraction of resamples keeping the observed sign
    (``sign_stability``) and the fraction that is also p<0.05
    (``sig_stability``).  A signal with sign stability 0.98 but significance
    stability 0.45 is real in direction and underpowered in size -- a
    distinction a single p-value hides.
    """
    rng = np.random.default_rng(seed)
    obs = fast_adj(df, var, group_col, level)
    if not np.isfinite(obs["beta"]):
        return dict(sign_stability=np.nan, sig_stability=np.nan, n_boot=0)
    sign0 = np.sign(obs["beta"])
    same = sig = ok = 0
    for _ in range(n_boot):
        idx = rng.integers(0, len(df), len(df))
        r = fast_adj(df.iloc[idx], var, group_col, level)
        if not np.isfinite(r["beta"]):
            continue
        ok += 1
        if np.sign(r["beta"]) == sign0:
            same += 1
            if np.isfinite(r["p"]) and r["p"] < 0.05:
                sig += 1
    return dict(sign_stability=round(same / ok, 3) if ok else np.nan,
                sig_stability=round(sig / ok, 3) if ok else np.nan,
                n_boot=int(ok))


def in_reference_range(md: pd.DataFrame, var: str) -> bool:
    """True only when every observation lies inside the reference interval."""
    if var not in md.columns or var not in REF_UPPER:
        return False
    x = md[var].dropna()
    if x.empty:
        return False
    hi = float(x.max()) <= REF_UPPER[var]
    lo = float(x.min()) >= REF_LOWER.get(var, -np.inf)
    return bool(hi and lo)


def grade(row: dict) -> tuple[str, str]:
    """Apply the pre-registered rule.  Returns (grade, reason)."""
    delta = abs(row.get("cliffs_delta") or 0.0)
    g = abs(row.get("hedges_g") or 0.0)
    q_fam = row.get("q_family")
    q_adj = row.get("q_adj")
    sig_stab = row.get("sig_stability")
    if row["by_construction"]:
        return "C", ("by construction: this variable defines the group, so the "
                     "difference is a design fact, not a finding (C6/C6b)")
    # C13: two further disqualifiers, checked before any effect size so a large
    # number cannot promote them.  They differ in mechanism from a tautology --
    # the contrast is real, but it is a property of the sampling frame rather
    # than of the phenotype -- which is why they are separate columns and
    # separate reasons rather than being folded into by_construction.
    if row.get("design_bias"):
        return "DROP", ("design bias (C13): the group was assembled with this "
                        "variable imbalanced (52.3% male in DL vs 14.1% in NL, "
                        "SMD 0.88). Its significance is the reason every model "
                        "is adjusted for it; reading it as a phenotype finding "
                        "would be circular")
    if row.get("sex_driven"):
        return "DROP", ("sex-driven (C13): significant with Age+BMI but "
                        "non-significant in BOTH sex strata once Gender is "
                        "handled (Lead R10) -- the apparent effect is carried by "
                        "the sex composition, not by the lipid state")
    if q_fam is None or not np.isfinite(q_fam):
        return "DROP", "not estimable"
    big = delta >= 0.33 or g >= 0.5
    mid = delta >= 0.20 or g >= 0.30
    adj_ok = q_adj is not None and np.isfinite(q_adj) and q_adj < 0.05
    fam_ok = q_fam < 0.05
    if fam_ok and adj_ok and big and (sig_stab or 0) >= 0.80 and not row["in_ref"]:
        return "A", (f"|delta|={delta:.2f}, family q={q_fam:.3g}, survives "
                     f"adjustment (q_adj={q_adj:.3g}), bootstrap significance "
                     f"stability {sig_stab:.2f}, outside the normal range")
    if fam_ok and adj_ok:
        why = []
        if not big:
            why.append(f"effect below the A threshold (|delta|={delta:.2f})")
        if (sig_stab or 0) < 0.80:
            why.append(f"bootstrap significance stability {sig_stab:.2f} < 0.80")
        if row["in_ref"]:
            why.append("every observation is inside the reference interval, so "
                       "C10(d) caps the grade at B")
        return "B", "family FDR and adjustment both hold, but " + "; ".join(why)
    if fam_ok and not adj_ok:
        return "B", (f"family q={q_fam:.3g} but does not survive Age+Gender+BMI "
                     f"adjustment (q_adj={q_adj:.3g}) -> C3 forbids promotion")
    if mid and (sig_stab or 0) >= 0.60:
        return "C", (f"nominal only (family q={q_fam:.3g}); effect |delta|="
                     f"{delta:.2f} with sign stability {sig_stab:.2f}")
    return "DROP", (f"neither family FDR nor a meaningfully sized, stable effect "
                    f"(|delta|={delta:.2f}, sign stability {sig_stab})")


def main() -> int:
    out = paths.out("01_phenotype", "eda")
    rec = repro.start_run(__file__, output_dir=out,
                          seeds={"base": SEED, "n_boot_stab": N_BOOT_STAB},
                          note="t15: candidate grading + negative-result ledger")
    try:
        md = io.read_metadata()
        uw = pd.read_csv(out / "univariate_wide.tsv", sep="\t")
        ix = pd.read_csv(out / "interaction_2x2.tsv", sep="\t")
        lin = pd.read_csv(out / "shi_doseresponse_linear.tsv", sep="\t")

        # Column suffix per axis.  The wide table spells the two contrasts
        # differently on purpose (delta_ci_low vs delta_ci_low_damp); mapping it
        # once here avoids nine scattered string concatenations.
        SUF = {"lipid": dict(n="n_DL", delta="delta_DL_NL", dlo="delta_ci_low",
                             dhi="delta_ci_high", g="g_DL_NL",
                             pu="p_DL_NL_unadj",
                             ba="beta_DL_NL_adj", blo="ci_low_DL_NL_adj",
                             bhi="ci_high_DL_NL_adj", pa="p_DL_NL_adj",
                             q="q_DL_NL_adj", group="Group1", level="DL"),
                "dampness": dict(n="n_DPN", delta="delta_DPN_ND",
                                 dlo="delta_ci_low_damp",
                                 dhi="delta_ci_high_damp", g="g_DPN_ND",
                                 pu="p_DPN_ND_unadj",
                                 ba="beta_DPN_ND_adj", blo="ci_low_DPN_ND_adj",
                                 bhi="ci_high_DPN_ND_adj", pa="p_DPN_ND_adj",
                                 q="q_DPN_ND_adj", group="Group2", level="DPN")}

        rows = []
        for axis, s in SUF.items():
            for _, r in uw.iterrows():
                var = r["variable"]
                pmin = np.nanmin([r[s["pu"]], r[s["pa"]]])
                bycons = E.is_definitional(var, "DL_vs_NL" if axis == "lipid"
                                           else "DPN_vs_ND")
                if not (np.isfinite(pmin) and pmin < 0.05) and not bycons:
                    continue
                st = stability(md, var, s["group"], s["level"],
                               seed=repro.derive_seed(f"stab::{axis}::{var}"))
                d = dict(axis=axis, variable=var, label=E.LABEL.get(var, var),
                         domain=E.DOMAIN.get(var, ""), by_construction=bycons,
                         design_bias=E.is_design_bias(var),
                         sex_driven=var in E.SEX_DRIVEN,
                         n=int(r[s["n"]]), cliffs_delta=float(r[s["delta"]]),
                         delta_ci_low=float(r[s["dlo"]]),
                         delta_ci_high=float(r[s["dhi"]]),
                         hedges_g=float(r[s["g"]]),
                         beta_unadj=np.nan, p_unadj=float(r[s["pu"]]),
                         beta_adj=float(r[s["ba"]]),
                         ci_low_adj=float(r[s["blo"]]),
                         ci_high_adj=float(r[s["bhi"]]),
                         p_adj=float(r[s["pa"]]), q_adj=float(r[s["q"]]),
                         q_family=float(r[s["q"]]),
                         in_ref=in_reference_range(md, var))
                d.update(st)
                d["grade"], d["reason"] = grade(d)
                rows.append(d)

        # The continuous-exposure scan contributes a third axis.  No Cliff's
        # delta exists for a continuous exposure, so the effect-size arm of the
        # rule is inapplicable and FDR + adjustment decide.
        for _, r in lin[lin.p < 0.05].iterrows():
            d = dict(axis="dose_response", variable=r.variable,
                     label=E.LABEL.get(r.variable, r.variable),
                     domain=r.domain, by_construction=False,
                     design_bias=E.is_design_bias(r.variable),
                     sex_driven=r.variable in E.SEX_DRIVEN,
                     n=int(r.n),
                     cliffs_delta=np.nan, delta_ci_low=np.nan,
                     delta_ci_high=np.nan, hedges_g=np.nan,
                     beta_unadj=np.nan, p_unadj=np.nan,
                     beta_adj=float(r.beta_per10), ci_low_adj=float(r.ci_low),
                     ci_high_adj=float(r.ci_high), p_adj=float(r.p),
                     q_adj=float(r.q_family), q_family=float(r.q_family),
                     in_ref=in_reference_range(md, r.variable))
            d.update(stability(md, r.variable, "Group2", "DPN",
                               seed=repro.derive_seed(f"stab::dose::{r.variable}")))
            if d["q_family"] < 0.05:
                d["grade"] = "B"
                d["reason"] = (f"continuous slope survives family FDR "
                               f"(q={d['q_family']:.3g}); per 10 Shi points "
                               f"beta={d['beta_adj']:+.3f}")
            else:
                d["grade"] = "C"
                d["reason"] = (f"continuous slope nominal only (family "
                               f"q={d['q_family']:.3g}) -> descriptive gradient")
            rows.append(d)

        tiers = pd.DataFrame(rows)
        tiers["statistic_type"] = np.where(tiers.axis == "dose_response",
                                           "slope per 10 Shi points",
                                           "Cliff's delta (DL/DPN vs NL/ND)")
        #: A variable that is *forced into every model* cannot also be a finding.
        #: Gender scores A by the rule because the imbalance is real and large
        #: (11/78 men in NL vs 23/44 in DL), but its role is confounding: it is
        #: adjusted for, not interpreted.  Without this column the table would
        #: invite "the main phenotype finding is sex", which is a misreading.
        tiers["interpretation"] = np.select(
            [tiers.by_construction, tiers.design_bias, tiers.sex_driven,
             tiers.variable.isin(["Age", "Gender", "BMI"]),
             tiers.axis == "dose_response"],
            ["design fact (defines the group) -- not a finding",
             "design bias (sampling frame imbalanced) -- never a finding",
             "sex-driven -- collapses within both sex strata; never a finding",
             "covariate imbalance -- adjusted for, never interpreted as an outcome",
             "continuous-exposure gradient -- descriptive unless FDR survives"],
            default="candidate phenotype signal")
        order = {"A": 0, "B": 1, "C": 2, "DROP": 3}
        tiers["grade_rank"] = tiers.grade.map(order)
        tiers = tiers.sort_values(["grade_rank", "axis", "q_family"]).drop(
            columns="grade_rank")
        tiers = E.round_numeric_except_pq(tiers, ndigits=5)
        repro.save_table(tiers, "candidate_signal_tiers.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="pre-registered grading rule; A/B/C/DROP with reason")

        # ---------------- negative-result ledger --------------------------- #
        neg = []

        def add(hyp, tested, est=np.nan, lo=np.nan, hi=np.nan, p=np.nan,
                q=np.nan, n=122, qual="", rescue="", n1=None, n2=None,
                effect_g=None, effect_r=None):
            # Minimum detectable effect.  A negative conclusion without an MDE
            # is "absence of evidence": the reviewer is entitled to answer "you
            # would not have seen it anyway".  With it the claim becomes "an
            # effect of this size had 80% power, and we observed that instead".
            m = E.mde_two_group(float(n1), float(n2)) \
                if (n1 is not None and n2 is not None) else None
            ms = E.mde_slope(float(n), n_covariates=3) \
                if (n1 is None and np.isfinite(n) and n > 10) else None
            if m is not None:
                mde_g, mde_delta = m["mde_g"], m["mde_delta"]
                obs = effect_g if (effect_g is not None
                                   and np.isfinite(effect_g)) else np.nan
                pw = E.power_two_group(float(n1), float(n2), obs) \
                    if np.isfinite(obs) else np.nan
                basis = (f"two-group normal approx, alpha=0.05, power=0.80, "
                         f"n1={int(n1)}, n2={int(n2)}")
                note = (f"n={int(n1)}+{int(n2)}; at 80% power the smallest "
                        f"detectable effect is |g|={mde_g:.2f} "
                        f"(|delta|={mde_delta:.2f}); the observed effect was "
                        f"|g|={abs(obs):.2f}"
                        if np.isfinite(obs) else
                        f"n={int(n1)}+{int(n2)}; smallest detectable effect "
                        f"|g|={mde_g:.2f}")
            elif ms is not None:
                mde_g, mde_delta = np.nan, np.nan
                mde_r = ms["mde_r"]
                obs_r = effect_r if (effect_r is not None
                                     and np.isfinite(effect_r)) else np.nan
                pw = E.power_slope(float(n), obs_r) if np.isfinite(obs_r) else np.nan
                basis = (f"Fisher-z, alpha=0.05, power=0.80, n={int(n)}, "
                         f"3 covariates")
                note = (f"n={int(n)}; smallest detectable |partial r|={mde_r:.2f}"
                        if not np.isfinite(obs_r) else
                        f"n={int(n)}; smallest detectable |partial r|={mde_r:.2f}; "
                        f"observed |r|={abs(obs_r):.2f}")
            else:
                mde_g = mde_delta = np.nan
                ms = dict(mde_r=np.nan)
                pw, basis, note = np.nan, "", "not estimable for this comparison"
            neg.append(dict(hypothesis=hyp, tested_on=tested, estimate=est,
                            ci_low=lo, ci_high=hi, p=p, q=q, n=n,
                            supported="no", qualifier=qual,
                            what_would_rescue=rescue,
                            mde_g=mde_g, mde_delta=mde_delta,
                            mde_r=ms["mde_r"] if ms is not None else np.nan,
                            power_at_observed=pw, power_note=note,
                            mde_basis=basis))

        n_ix_nom = int((ix.inter_p < 0.05).sum())
        n_ix_fdr = int((ix.inter_q < 0.05).sum())
        # An interaction is powered by the four cells, not by the total: the
        # equivalent balanced two-arm n is 4 / sum(1/n_cell) / 2 per arm, which
        # in this 39/39/22/22 design is ~14 -- the interaction is powered like a
        # 28-subject study. That, not the raw n=122, is the honest MDE basis.
        def eff_arms(cells):
            ne = 4.0 / sum(1.0 / c for c in cells)
            return ne / 2.0, ne / 2.0

        ix_worst = ix.loc[ix.inter_p.idxmin()]
        e1, e2 = eff_arms([ix_worst.n_NLND, ix_worst.n_NLDPN,
                           ix_worst.n_DLND, ix_worst.n_DLDPN])
        add("dampness x lipid interaction (all variables)", "58 variables, 2x2 OLS",
            est=float(ix.inter_beta.abs().max()),
            p=float(ix.inter_p.min()), q=float(ix.inter_q.min()),
            qual=(f"{n_ix_nom}/58 nominal, {n_ix_fdr}/58 survive FDR; min q="
                  f"{ix.inter_q.min():.3f} (minimum raw p={ix.inter_p.min():.4f}). "
                  "Three nominal hits is what 58 tests produce by chance"),
            rescue=("an interaction study needs roughly 4x this n; the effect is "
                    "not estimable to the resolution of this cohort"),
            n1=e1, n2=e2,
            # Interaction coefficients are estimated on the inverse-normal
            # outcome (SD ~ 1), so a beta is already on the standardised scale.
            effect_g=abs(float(ix_worst.inter_beta)))
        for _, r in ix[ix.inter_p < 0.05].iterrows():
            a1, a2 = eff_arms([r.n_NLND, r.n_NLDPN, r.n_DLND, r.n_DLDPN])
            add(f"dampness x lipid interaction on {r.variable}", r.variable,
                est=float(r.inter_beta), lo=float(r.inter_ci_low),
                hi=float(r.inter_ci_high), p=float(r.inter_p),
                q=float(r.inter_q), n=int(r.n_2x2),
                qual=("nominal p<0.05 but q>0.05: does not survive the family "
                      "correction"),
                rescue="a larger sample or a pre-specified single-outcome test",
                n1=a1, n2=a2, effect_g=abs(float(r.inter_beta)))

        dpn_nc = uw[~uw.variable.map(lambda v: E.is_definitional(v, "DPN_vs_ND"))]
        add("dampness main effect on any measured phenotype",
            "57 non-definitional variables",
            est=float(dpn_nc.set_index("variable").loc["TSH", "beta_DPN_ND_adj"]),
            lo=float(dpn_nc.set_index("variable").loc["TSH", "ci_low_DPN_ND_adj"]),
            hi=float(dpn_nc.set_index("variable").loc["TSH", "ci_high_DPN_ND_adj"]),
            p=float(dpn_nc.set_index("variable").loc["TSH", "p_DPN_ND_adj"]),
            q=float(dpn_nc["q_DPN_ND_adj"].min()),
            n1=60.0, n2=60.0,
            effect_g=abs(float(dpn_nc.set_index("variable").loc["TSH", "g_DPN_ND"])),
            qual=(f"smallest adjusted q among the 57 = "
                  f"{dpn_nc['q_DPN_ND_adj'].min():.3f} (TSH). The only variable "
                  f"with q<0.05 is Shi_score, which IS the definition of Group2 "
                  f"(C6b). Nominal hits in order: TSH q="
                  f"{dpn_nc.set_index('variable').loc['TSH','q_DPN_ND_adj']:.3f}, "
                  f"PCT {dpn_nc.set_index('variable').loc['PCT','q_DPN_ND_adj']:.3f}, "
                  f"GLU {dpn_nc.set_index('variable').loc['GLU','q_DPN_ND_adj']:.3f}, "
                  f"PLT {dpn_nc.set_index('variable').loc['PLT','q_DPN_ND_adj']:.3f}"),
            rescue=("a dampness instrument with a documented rubric would allow a "
                    "measurement-error-corrected estimate; none was supplied "
                    "(author query list, item 1)"))

        add("continuous dampness severity tracks biology (gradient, C6b item 3)",
            "52 non-definitional outcomes; linear + RCS(4df), Age+Gender+BMI",
            est=float(lin.set_index("variable").loc["eGFR", "beta_per10"]),
            lo=float(lin.set_index("variable").loc["eGFR", "ci_low"]),
            hi=float(lin.set_index("variable").loc["eGFR", "ci_high"]),
            p=float(lin.set_index("variable").loc["eGFR", "p"]),
            q=float(lin.q_family.min()),
            qual=(f"0/52 outcomes survive family FDR; strongest is eGFR "
                  f"(family q={lin.q_family.min():.3f}, beta/10 points "
                  f"{lin.set_index('variable').loc['eGFR','beta_per10']:+.3f}). "
                  f"{int((lin.p<0.05).sum())}/52 nominal only. The score's own "
                  f"distribution has no values in 20-29, so 'severity' is "
                  f"empirically a two-level factor, not a continuum"),
            rescue=("a validated severity scale with a documented scoring rubric; "
                    "with the current score a dose-response model is misspecified"),
            effect_r=abs(float(lin.set_index("variable").loc["eGFR", "beta_per10"])
                         / float(lin.set_index("variable").loc["eGFR", "se"]))
            / np.sqrt((float(lin.set_index("variable").loc["eGFR", "beta_per10"])
                       / float(lin.set_index("variable").loc["eGFR", "se"])) ** 2
                      + float(lin.set_index("variable").loc["eGFR", "dof"])))
        bsex = pd.read_csv(out / "hepatic_by_sex.tsv", sep="\t")
        ints = bsex[bsex.sex == "interaction_test"].set_index("variable")
        # The sex x group interaction is powered by its four cells.  Using the
        # total n here would overstate the power of a test whose standard error
        # grows as sqrt(sum of reciprocal cell sizes).
        alt_f = bsex[(bsex.variable == "ALT") & (bsex.sex == "female")].iloc[0]
        alt_m = bsex[(bsex.variable == "ALT") & (bsex.sex == "male")].iloc[0]
        # n_DL and n_NL already ARE the two cells of each stratum; subtracting
        # them from one another would invent a nonexistent fifth cell.
        cells = [alt_f.n_DL, alt_f.n_NL, alt_m.n_DL, alt_m.n_NL]
        ne = 4.0 / sum(1.0 / c for c in cells)
        add("the hepatic gradient is sex-specific (effect modification)",
            "AST / ALT / AST:ALT / GGT, sex x group interaction",
            est=float(ints.loc["ALT", "inter_beta"]),
            lo=float(ints.loc["ALT", "inter_ci_low"]),
            hi=float(ints.loc["ALT", "inter_ci_high"]),
            p=float(ints.loc["ALT", "inter_p"]), q=np.nan, n=116,
            n1=ne / 2.0, n2=ne / 2.0,
            qual=(f"all four interaction p > 0.39; the four cells of the ALT "
                  f"interaction are {int(cells[0])}/{int(cells[1])}/{int(cells[2])}/"
                  f"{int(cells[3])}, an effective balanced two-arm n of only "
                  f"{ne:.0f}. The female stratum is significant and the male "
                  f"stratum is not, but difference in significance is not "
                  f"significance of difference; the male ALT median even points "
                  f"the other way (23.5 vs 25.0)"),
            rescue=("a male stratum of ~90 rather than 34 would give the "
                    "interaction test power to separate the two"))

        add("the cohort shows the classic metabolic-syndrome pattern",
            "TG, HDLC, BMI, GLU, UA, SBP, DBP",
            n1=78.0, n2=44.0,
            effect_g=abs(float(uw.set_index("variable").loc["BMI", "g_DL_NL"])),
            qual=("TG median 0.91, HDLC median 1.33, BMI median 22.5 (>=24 in "
                  "29.5%), GLU median 5.1. 65.9% of DL is isolated "
                  "hypercholesterolemia (C10/C11). No MetS variable moves: the "
                  "largest non-definitional MetS effect is BMI |g|=0.32 "
                  "(q=0.99)"),
            rescue=("nothing at this design: the cohort is young and non-obese by "
                    "construction, so classic MetS signals are absent for a "
                    "structural reason, not a biological one"))

        stab = pd.read_csv(out / "clustering_stability.tsv", sep="\t")
        lr = pd.read_csv(out / "unsupervised_vs_labels.tsv", sep="\t")
        pv = pd.read_csv(out / "pca_variance.tsv", sep="\t")
        add("the clinical labels correspond to natural phenotype clusters",
            "PCA + Ward on a 25-variable phenotype block",
            est=float(lr.ari.abs().max()), p=float(lr.p_perm.min()),
            qual=(f"max |ARI| between any cluster solution (k=2..6) and any label "
                  f"= {lr.ari.abs().max():.3f}; min permutation p = "
                  f"{lr.p_perm.min():.2f}; peak excess bootstrap agreement only "
                  f"{stab.excess_agreement.max():+.3f}; PC1 explains "
                  f"{pv.explained_var.iloc[0]:.1%} (permutation p="
                  f"{pv.p_perm.iloc[0]:.3f}), so there IS structure but it is not "
                  f"the clinical labels"),
            rescue=("the labels are cutpoints on continuous axes, not latent "
                    "classes; a cluster-based analysis would be misspecified"))

        add("dyslipidemia is accompanied by systemic inflammation",
            "CRP, IL27, WBC, NEUTP, LYMP, RF, NA-IgA, VCA-IgA",
            est=float(uw.set_index("variable").loc["IL27", "beta_DL_NL_adj"]),
            lo=float(uw.set_index("variable").loc["IL27", "ci_low_DL_NL_adj"]),
            hi=float(uw.set_index("variable").loc["IL27", "ci_high_DL_NL_adj"]),
            p=float(uw.set_index("variable").loc["IL27", "p_DL_NL_adj"]),
            q=float(uw.set_index("variable").loc["IL27", "q_DL_NL_adj"]), n=95,
            n1=34.0, n2=61.0,
            effect_g=abs(float(uw.set_index("variable").loc["IL27", "g_DL_NL"])),
            qual=("IL27 is the strongest inflammatory candidate and is nominal "
                  "only (q>0.2). CRP is missing in 45.1% and floored at 0 in 7 "
                  "subjects, so it cannot carry an inflammatory claim"),
            rescue=("hs-CRP in everyone, or a cytokine panel; the clinical CRP "
                    "assay has a floor effect and belongs in sensitivity only"))

        ng = pd.DataFrame(neg)
        ng = E.round_numeric_except_pq(ng, ndigits=5)
        repro.save_table(ng, "negative_hypotheses.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="hypotheses the data do not support, with the qualifier")

        tally = (tiers.groupby(["axis", "grade"]).size()
                 .unstack(fill_value=0).reset_index())
        repro.save_table(tally, "grade_tally.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False)

        repro.finish_run(rec, status="ok")
        print("[16] candidates graded:")
        print(tiers[["axis", "variable", "grade", "cliffs_delta", "q_family",
                     "q_adj", "sig_stability"]].to_string(index=False))
        print("\n[16] grade tally:")
        print(tally.to_string(index=False))
        print(f"\n[16] negative hypotheses: {len(ng)}")
        return 0
    except Exception as exc:                      # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
