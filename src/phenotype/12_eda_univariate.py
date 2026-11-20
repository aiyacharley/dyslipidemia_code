# -*- coding: utf-8 -*-
"""t15 step 2/5 -- complete univariate between-group scan (no threshold).

Every numeric variable is tested against three contrasts:

* ``DL_vs_NL``   lipid subgroup (Group1).  Contaminated by construction for the
  four lipid criteria variables themselves (C6) -- those rows carry
  ``by_construction=True`` and are never graded above C downstream.
* ``DPN_vs_ND``  dampness subgroup (Group2).  Because Group1 x Group2 is exactly
  orthogonal (39/39/22/22), this contrast is simultaneously the marginal and the
  covariate-conditional dampness effect; it is therefore the primary evidence
  for C7, not a by-product.
* ``four_cell``  Kruskal-Wallis across NL-ND / NL-DPN / DL-ND / DL-DPN.  Model
  free, so it is the honest first look at whether an interaction exists before
  the interaction coefficient is believed.

Both columns are produced for every contrast, side by side, because C3 forbids
reporting an unadjusted sex-imbalanced contrast alone:

``p_unadj``  Mann-Whitney U on the raw scale + Cliff's delta + Hodges-Lehmann
             shift with a bootstrap CI + Hedges g (for comparability with the
             literature that reports standardised mean differences).
``p_adj``    Freedman-Lane permutation p for the group term in a model that
             force-includes Age + Gender + BMI, fitted on the rank
             inverse-normal outcome; the coefficient is in rank-SD units and
             comes with its partial R^2.

Nothing is filtered.  Rows with an unestimable adjusted model (n too small after
complete-case restriction) are written with NaN fields plus ``adj_status``, so
the incompleteness is visible in the table rather than silently dropped.

Three *flags* are attached to every row, and they disqualify a row from being
reported as a phenotype finding without removing it from the table (C13):

``by_construction``  the variable defines the group (C6/C6b).
``design_bias``      the difference is a property of how the groups were
                     assembled -- Gender, 52.3 % male in DL vs 14.1 % in NL.
                     Its significance is the *reason* adjustment is needed, and
                     reading it as a finding is circular.
``sex_driven``       the difference collapses once sex is handled (GGT, GLB,
                     ALB/GLB: Lead R10, non-significant in both sex strata).

``finding_eligible`` is the conjunction of the three negations -- the single
column downstream code should filter on.

Outputs
-------
univariate_results.tsv   long table: contrast x variable, 32 columns
univariate_wide.tsv      one row per variable, unadjusted and adjusted columns
                         for both contrasts next to each other (the table the
                         manuscript supplement would print).  Because
                         eligibility is contrast specific -- ``Shi_score``
                         defines Group2 but not Group1, the four lipid criteria
                         define Group1 but not Group2 -- the wide table carries
                         ``finding_eligible_DL_NL``, ``finding_eligible_DPN_ND``
                         and ``finding_eligible_four_cell``.  The bare
                         ``finding_eligible`` column is kept for backward
                         compatibility and is the *lipid-axis* flag.
interaction_2x2.tsv      dampness / lipid / interaction coefficients per variable
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

from utils import io, paths, repro                 # noqa: E402
from utils import stats as pstats                  # noqa: E402
import eda_vars as E                               # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

N_PERM = 2000
N_BOOT = 2000

#: Definitional flags live in eda_vars.DEFINITIONAL_BY_CONTRAST because the two
#: design axes have *different* tautologies: the lipid four (C6) taint DL vs NL,
#: and Shi_score taints DPN vs ND (C6b: Group2 == Shi_score>=30, 122/122).
BY_CONSTRUCTION = E.BY_CONSTRUCTION


def _round_numeric_except_pq(df: pd.DataFrame, ndigits: int = 6) -> pd.DataFrame:
    """Round numeric columns to ``ndigits`` except p-value / q-value columns.

    p and q columns must keep full precision: the selfcheck (22_eda_selfcheck)
    re-runs BH from the stored p-values and compares against the stored q at
    atol=1e-9, so rounding p to 6 dp breaks exact FDR reproduction (e.g. a
    Wilcoxon p of ~1e-8 stored as 0.0).  Effect sizes / CIs are rounded for
    readability as before.
    """
    import re as _re

    pq = df.columns[df.columns.str.contains(
        r"(^|_)p($|_)|(^|_)q($|_)|^p$|^q$", regex=True)]
    num = df.select_dtypes(include=[np.number]).columns.difference(pq)
    df = df.copy()
    df[num] = df[num].round(ndigits)
    return df


def _nan_row(**kw) -> dict:
    return kw


def two_group_block(md: pd.DataFrame, var: str, group_col: str, level: str,
                    other: str, seed: int) -> dict:
    """Unadjusted + adjusted estimates for one variable and one contrast."""
    # For var in {Age, Gender, BMI} the variable is dropped from its own
    # covariate set (otherwise it would be regressed on itself); the surviving
    # set is reported in ``adjusted_for`` so the thinner model is visible.
    cov_names = [c for c in E.COVARIATES if c != var]
    d = md[[var, group_col, *cov_names]]
    g = d[group_col].astype(str)
    a = d.loc[g == level, var].dropna().to_numpy(dtype=float)
    b = d.loc[g == other, var].dropna().to_numpy(dtype=float)
    row = dict(n=int(len(a) + len(b)), n_level=int(len(a)), n_other=int(len(b)),
               median_level=float(np.median(a)) if len(a) else np.nan,
               median_other=float(np.median(b)) if len(b) else np.nan,
               mean_level=float(np.mean(a)) if len(a) else np.nan,
               mean_other=float(np.mean(b)) if len(b) else np.nan)
    if len(a) >= 2 and len(b) >= 2:
        we = pstats.wilcoxon_effects(a, b, n_boot=N_BOOT, seed=seed)
        cd = E.cliffs_delta(a, b, n_boot=N_BOOT, seed=seed)
        row.update(p_unadj=we["p_value"], hl_shift=we["hl_shift"],
                   hl_ci_low=we["ci_low"], hl_ci_high=we["ci_high"],
                   cliffs_delta=cd["delta"], delta_ci_low=cd["ci_low"],
                   delta_ci_high=cd["ci_high"],
                   hedges_g=pstats.hedges_g(a, b))
    else:
        row.update(p_unadj=np.nan, hl_shift=np.nan, hl_ci_low=np.nan,
                   hl_ci_high=np.nan, cliffs_delta=np.nan, delta_ci_low=np.nan,
                   delta_ci_high=np.nan, hedges_g=np.nan)
    adj = E.adjusted_two_group(md, var, group_col, level, n_perm=N_PERM,
                               seed=seed + 7)
    row.update(n_adj=adj["n"], beta_adj=adj["beta"],
               se_adj=adj["se"], ci_low_adj=adj["ci_low"],
               ci_high_adj=adj["ci_high"], p_adj=adj["p_perm"],
               partial_r2_adj=adj["partial_r2"],
               adjusted_for=adj.get("adjusted_for", ""))
    if adj["n"] < 20:
        row["adj_status"] = "n_adj<20: adjusted estimate unstable"
    elif adj["p_perm"] != adj["p_perm"]:
        row["adj_status"] = "adjusted model not estimable"
    else:
        row["adj_status"] = "ok"
    return row


def main() -> int:
    rec = repro.start_run(__file__, output_dir=paths.out("01_phenotype", "eda"),
                          seeds={"base": repro.BASE_SEED, "n_perm": N_PERM,
                                 "n_boot": N_BOOT},
                          note="t15 phenotype EDA: full univariate scan")
    try:
        md = io.read_metadata()
        rows = []
        for var in E.ALL_NUMERIC:
            if var not in md.columns:
                continue
            meta = dict(variable=var, label=E.LABEL[var], unit=E.UNIT[var],
                        domain=E.DOMAIN[var], role=E.ROLE[var],
                        note=E.NOTE[var])
            seed = repro.derive_seed(f"univ::{var}")

            # --- DL vs NL ------------------------------------------------ #
            r1 = two_group_block(md, var, "Group1", "DL", "NL", seed)
            r1.update(meta, contrast="DL_vs_NL", level="DL", other="NL",
                      by_construction=E.is_definitional(var, "DL_vs_NL"),
                      design_bias=E.is_design_bias(var),
                      demote_reason=E.demote_reason(var, "DL_vs_NL"))
            rows.append(r1)

            # --- DPN vs ND ----------------------------------------------- #
            r2 = two_group_block(md, var, "Group2", "DPN", "ND", seed + 1)
            r2.update(meta, contrast="DPN_vs_ND", level="DPN", other="ND",
                      by_construction=E.is_definitional(var, "DPN_vs_ND"),
                      design_bias=E.is_design_bias(var),
                      demote_reason=E.demote_reason(var, "DPN_vs_ND"))
            rows.append(r2)

            # --- four cell omnibus --------------------------------------- #
            kw = E.kruskal_four_cell(md, var)
            rows.append(dict(meta, contrast="four_cell", level="", other="",
                             by_construction=E.is_definitional(var, "four_cell"),
                             design_bias=E.is_design_bias(var),
                             demote_reason=E.demote_reason(var, "four_cell"),
                             n=kw["n"], n_level=np.nan, n_other=np.nan,
                             kw_k=kw["k"], kw_H=kw["H"], p_unadj=kw["p"],
                             epsilon2=kw["epsilon2"]))

        res = pd.DataFrame(rows)
        #: Rows that may be described as a phenotype finding.  Three distinct
        #: disqualifiers, kept as separate columns because they are argued
        #: differently in the manuscript: a tautology (C6/C6b), a design bias
        #: (C13 Gender), and a signal that only exists because sex was not
        #: handled (C13 GGT/GLB/ALB_GLB).  ``finding_eligible`` is the single
        #: boolean downstream code should filter on.
        res["sex_driven"] = res.variable.isin(E.SEX_DRIVEN)
        res["finding_eligible"] = ~(res.by_construction | res.design_bias
                                    | res.sex_driven)
        # BH is applied *within each contrast*, never across all three at once:
        # the three contrasts answer different questions and pooling them would
        # let the 4 definitional lipid variables inflate the dampness family's
        # denominator (and vice versa).
        parts = []
        for contrast in ("DL_vs_NL", "DPN_vs_ND", "four_cell"):
            sl = res.loc[res.contrast == contrast].copy()
            parts.append(E.add_fdr(sl, contrast))
        res = pd.concat(parts, ignore_index=True)
        order = {"DL_vs_NL": 0, "DPN_vs_ND": 1, "four_cell": 2}
        res["_o"] = res.contrast.map(order)
        res = res.sort_values(["_o", "domain", "variable"]).drop(columns="_o")
        res = res.reset_index(drop=True)

        front = ["contrast", "variable", "label", "domain", "role",
                 "by_construction", "design_bias", "sex_driven",
                 "finding_eligible", "demote_reason",
                 "n", "n_level", "n_other",
                 "median_level", "median_other", "mean_level", "mean_other",
                 "hl_shift", "hl_ci_low", "hl_ci_high",
                 "cliffs_delta", "delta_ci_low", "delta_ci_high", "hedges_g",
                 "p_unadj", "q_unadj", "n_adj", "beta_adj", "se_adj",
                 "ci_low_adj", "ci_high_adj", "p_adj", "q_adj",
                 "partial_r2_adj", "adj_status", "kw_k", "kw_H", "epsilon2",
                 "unit", "note", "family"]
        res = res[[c for c in front if c in res.columns]]
        res = _round_numeric_except_pq(res)
        repro.save_table(res, "univariate_results.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note=f"{len(res)} rows = {res.variable.nunique()} vars x 3 contrasts, unfiltered")

        # ---------------- wide layout ------------------------------------- #
        dl = res.loc[res.contrast == "DL_vs_NL"].set_index("variable")
        dp = res.loc[res.contrast == "DPN_vs_ND"].set_index("variable")
        fc = res.loc[res.contrast == "four_cell"].set_index("variable")
        wide = pd.DataFrame({
            "label": dl.label, "domain": dl.domain, "role": dl.role,
            "by_construction": dl.by_construction,
            "design_bias": dl.design_bias, "sex_driven": dl.sex_driven,
            "finding_eligible": dl.finding_eligible,
            "demote_reason": dl.demote_reason,
            # Eligibility is contrast specific: Shi_score defines Group2 but not
            # Group1, and the four lipid criteria define Group1 but not Group2.
            # A single ``finding_eligible`` column therefore cannot serve both
            # contrasts; it is kept as the lipid-axis flag (documented) and the
            # per-contrast columns below are the ones downstream must use.
            "finding_eligible_DL_NL": dl.finding_eligible,
            "finding_eligible_DPN_ND": dp.finding_eligible,
            "finding_eligible_four_cell": fc.finding_eligible,
            "demote_reason_DL_NL": dl.demote_reason,
            "demote_reason_DPN_ND": dp.demote_reason,
            "n_DL": dl.n_level, "n_NL": dl.n_other,
            "median_DL": dl.median_level, "median_NL": dl.median_other,
            "delta_DL_NL": dl.cliffs_delta,
            "delta_ci_low": dl.delta_ci_low, "delta_ci_high": dl.delta_ci_high,
            "g_DL_NL": dl.hedges_g,
            "p_DL_NL_unadj": dl.p_unadj, "q_DL_NL_unadj": dl.q_unadj,
            "beta_DL_NL_adj": dl.beta_adj,
            "ci_low_DL_NL_adj": dl.ci_low_adj,
            "ci_high_DL_NL_adj": dl.ci_high_adj,
            "p_DL_NL_adj": dl.p_adj, "q_DL_NL_adj": dl.q_adj,
            "n_DPN": dp.n_level, "n_ND": dp.n_other,
            "median_DPN": dp.median_level, "median_ND": dp.median_other,
            "delta_DPN_ND": dp.cliffs_delta,
            "delta_ci_low_damp": dp.delta_ci_low,
            "delta_ci_high_damp": dp.delta_ci_high,
            "g_DPN_ND": dp.hedges_g,
            "p_DPN_ND_unadj": dp.p_unadj, "q_DPN_ND_unadj": dp.q_unadj,
            "beta_DPN_ND_adj": dp.beta_adj,
            "ci_low_DPN_ND_adj": dp.ci_low_adj,
            "ci_high_DPN_ND_adj": dp.ci_high_adj,
            "p_DPN_ND_adj": dp.p_adj, "q_DPN_ND_adj": dp.q_adj,
            "kw_H_four_cell": fc.kw_H, "kw_p_four_cell": fc.p_unadj,
            "kw_q_four_cell": fc.q_unadj, "epsilon2_four_cell": fc.epsilon2,
        })
        wide.insert(0, "variable", wide.index)
        wide = wide.reset_index(drop=True)
        wide = _round_numeric_except_pq(wide)
        repro.save_table(wide, "univariate_wide.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="one row per variable, both contrasts side by side")

        # ---------------- 2x2 interaction model ---------------------------- #
        ints = []
        for var in E.ALL_NUMERIC:
            if var not in md.columns:
                continue
            r = E.two_by_two(md, var, n_perm=N_PERM,
                             seed=repro.derive_seed(f"2x2::{var}"))
            row = dict(variable=var, label=E.LABEL[var], domain=E.DOMAIN[var],
                       role=E.ROLE[var],
                       by_construction=E.is_definitional(var, "four_cell"),
                       design_bias=E.is_design_bias(var),
                       sex_driven=var in E.SEX_DRIVEN,
                       demote_reason=E.demote_reason(var, "four_cell"),
                       n_2x2=r.get("n", 0))
            for cell, cnt in (r.get("n_cells") or {}).items():
                row[f"n_{cell}"] = cnt
            for term in ("damp", "lipid", "inter"):
                t = r.get(term) or {}
                row[f"{term}_beta"] = t.get("beta", np.nan)
                row[f"{term}_ci_low"] = t.get("ci_low", np.nan)
                row[f"{term}_ci_high"] = t.get("ci_high", np.nan)
                row[f"{term}_p"] = t.get("p_perm", np.nan)
                row[f"{term}_partial_r2"] = t.get("partial_r2", np.nan)
            ints.append(row)
        it = pd.DataFrame(ints)
        for term, fam in (("damp", "2x2_dampness"), ("lipid", "2x2_lipid"),
                          ("inter", "2x2_interaction")):
            it[f"{term}_q"] = pstats.bh_fdr(it[f"{term}_p"].to_numpy(dtype=float))
        it["fdr_family_note"] = ("BH within term across all variables; "
                                 "dampness family is the C7 primary test")
        it = _round_numeric_except_pq(it)
        repro.save_table(it, "interaction_2x2.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="lipid + dampness + interaction, Age/Gender/BMI forced")

        repro.finish_run(rec, status="ok")
        print(f"[12] {len(res)} univariate rows; {len(wide)} wide rows; "
              f"{len(it)} 2x2 rows")
        print(f"     DPN_vs_ND p_adj<0.05: "
              f"{int((dp.p_adj < 0.05).sum())}/{len(dp)}")
        print(f"     DL_vs_NL  p_adj<0.05: "
              f"{int((dl.p_adj < 0.05).sum())}/{len(dl)}")
        print(f"     interaction p<0.05:  "
              f"{int((it.inter_p < 0.05).sum())}/{len(it)}")
        for lbl, frame in (("DL_vs_NL", dl), ("DPN_vs_ND", dp)):
            elig = frame[frame.finding_eligible]
            print(f"     {lbl} q_adj<0.05 among finding-eligible: "
                  f"{int((elig.q_adj < 0.05).sum())}/{len(elig)} "
                  f"-> {list(elig.index[elig.q_adj < 0.05])}")
        print(f"     not finding-eligible: design_bias="
              f"{sorted(set(res.variable[res.design_bias]))}, sex_driven="
              f"{sorted(set(res.variable[res.sex_driven]))}")
        return 0
    except Exception as exc:                      # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
