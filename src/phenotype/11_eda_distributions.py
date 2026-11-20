# -*- coding: utf-8 -*-
"""t15 step 1/5 -- distribution, missingness and collinearity scan.

Hypothesis-free: every numeric metadata variable is described, nothing is
filtered, nothing is tested against a group yet.  The point is to know the
shape of each variable *before* any group contrast is computed, because in a
122-subject cohort the shape (floor effects, 6-value ordinal scales, single
extreme values) decides which estimator is defensible.

Outputs (outputs/01_phenotype/eda/)
--------------------------------------
distributions.tsv            one row per numeric variable, 24 shape statistics
distribution_flags.tsv       variables that need a caveat (floor, skew, n<10
                             distinct, >20 % missing, extreme values)
missingness.tsv              per-variable and per-domain missingness, plus the
                             complete-case count under different variable sets
correlation_spearman.tsv     full Spearman matrix (variables x variables)
correlation_pvalues.tsv      BH-adjusted q for every pair (one family)
collinearity_pairs.tsv       pairs with |rho| >= 0.60, with a modelling verdict
vif_blocks.tsv               VIF within the blocks that could actually co-enter
                             a model (all-variable VIF is not estimable at n=122)
"""
from __future__ import annotations

import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))          # src
sys.path.insert(0, str(HERE.parent))              # src/01_phenotype

from utils import io, paths, repro                 # noqa: E402
from utils import stats as pstats                  # noqa: E402
import eda_vars as E                               # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

#: Blocks that are conceptually allowed to co-enter one model.  VIF is computed
#: inside a block, never across all 59 variables: with 122 subjects and up to
#: 24 % missingness, a global VIF would mix "not estimable" with "collinear".
VIF_BLOCKS = {
    "lipids_core": ["TC", "TG", "LDLC", "HDLC"],
    # The 5-variable block is kept deliberately: it is singular (nonHDLC is an
    # exact linear combination), which documents *why* the report never fits a
    # model with all five rather than leaving that as an unwritten rule.
    "lipids_with_identity": ["TC", "TG", "LDLC", "HDLC", "nonHDLC"],
    "anthropometry": ["Age", "Gender", "BMI", "WHR"],
    "liver": ["ALB", "GLB", "TP", "ALT", "AST", "GGT", "TBA"],
    "kidney": ["Urea", "Cr", "UA", "GLU", "eGFR"],
    "thyroid": ["TSH", "FT3", "FT4"],
    "inflammation": ["CRP", "IL27", "RF", "NA_IgA", "VCA_IgA"],
    "wbc_differential_pct": ["NEUTP", "LYMP", "MONOP", "EOSINP", "BASOP"],
    "wbc_differential_abs": ["NEUT", "LYM", "MONO", "EOSIN", "BASO"],
    "erythrocyte_indices": ["RBC", "Hb", "HCT", "MCV", "MCH", "MCHC", "RDW"],
    "platelet": ["PLT", "MPV", "PDW", "PCT"],
    "covariates": ["Age", "Gender", "BMI"],
}


def flag_row(row: pd.Series) -> list[str]:
    """Human-readable caveats for one variable; empty list = nothing to say."""
    f = []
    if row["missing_pct"] > 20:
        f.append(f"{row['missing_pct']:.1f}% missing")
    if row["n"] and row["n_distinct"] <= 10:
        f.append(f"only {int(row['n_distinct'])} distinct values")
    if row["floor_bound"]:
        f.append(f"floor effect ({int(row['n_at_min'])} at minimum)")
    if row["n"] and abs(row["skew"]) >= 1.5:
        f.append(f"skew {row['skew']:+.2f}")
    if row["n"] and row["n_extreme_3iqr"] > 0:
        f.append(f"{int(row['n_extreme_3iqr'])} beyond 3xIQR")
    if row["n"] and row["shapiro_p"] == row["shapiro_p"] and row["shapiro_p"] < 0.01:
        f.append(f"non-normal (Shapiro p={row['shapiro_p']:.1e})")
    return f


def main() -> int:
    rec = repro.start_run(__file__, output_dir=paths.out("01_phenotype", "eda"),
                          seeds={"base": repro.BASE_SEED},
                          note="t15 phenotype EDA: distributions / missing / VIF")
    try:
        md = io.read_metadata()
        out = paths.out("01_phenotype", "eda")

        # ---------------- 1. distributions -------------------------------- #
        rows = []
        for v in E.ALL_NUMERIC:
            if v not in md.columns:
                continue
            d = E.describe_variable(md[v])
            d.update(variable=v, label=E.LABEL[v], unit=E.UNIT[v],
                     domain=E.DOMAIN[v], role=E.ROLE[v], note=E.NOTE[v])
            rows.append(d)
        dist = pd.DataFrame(rows)
        cols = ["variable", "label", "domain", "role", "unit", "n", "n_missing",
                "missing_pct", "n_distinct", "mean", "sd", "median", "q1", "q3",
                "iqr", "min", "max", "p1", "p99", "skew", "kurtosis", "cv",
                "n_at_min", "n_at_max", "n_zero", "n_outlier_15iqr",
                "n_extreme_3iqr", "shapiro_p", "floor_bound", "note"]
        dist = dist[[c for c in cols if c in dist.columns]]
        repro.save_table(E.round_numeric_except_pq(dist, ndigits=4),
                         "distributions.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note=f"{len(dist)} numeric variables")

        # ---------------- 2. flags ---------------------------------------- #
        fr = []
        for _, row in dist.iterrows():
            fl = flag_row(row)
            if fl:
                fr.append(dict(variable=row["variable"], label=row["label"],
                               domain=row["domain"], role=row["role"],
                               flags="; ".join(fl), n=int(row["n"]),
                               missing_pct=row["missing_pct"],
                               n_distinct=int(row["n_distinct"])))
        flags = pd.DataFrame(fr)
        repro.save_table(flags, "distribution_flags.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note=f"{len(flags)} variables with a caveat")

        # ---------------- 3. missingness ---------------------------------- #
        miss_rows = []
        for v in E.ALL_NUMERIC:
            if v not in md.columns:
                continue
            miss_rows.append(dict(variable=v, domain=E.DOMAIN[v],
                                  role=E.ROLE[v],
                                  n=int(md[v].notna().sum()),
                                  n_missing=int(md[v].isna().sum()),
                                  missing_pct=round(100 * md[v].isna().mean(), 2)))
        miss = pd.DataFrame(miss_rows).sort_values(
            ["missing_pct", "variable"], ascending=[False, True])
        repro.save_table(miss, "missingness.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="per-variable missingness, descending")

        # complete-case counts under different analytic sets: this is what
        # actually constrains the adjusted models, so it is reported as data
        # rather than discovered later as a silent n drop.
        cc = []
        sets = {
            "covariates_only": E.COVARIATES,
            "covariates+Shi_score": E.COVARIATES + ["Shi_score"],
            "covariates+lipids4": E.COVARIATES + ["TC", "TG", "LDLC", "HDLC"],
            "covariates+IL27": E.COVARIATES + ["IL27"],
            "covariates+CRP": E.COVARIATES + ["CRP"],
            "all_primary_nonmissing": [v for v in E.CANDIDATE_VARS],
        }
        for name, vs in sets.items():
            vs = [v for v in vs if v in md.columns]
            n = int(md[vs].dropna().shape[0])
            cc.append(dict(set=name, n_variables=len(vs), n_complete=n,
                           pct_complete=round(100 * n / len(md), 1)))
        repro.save_table(pd.DataFrame(cc), "complete_case_counts.tsv",
                         layer="phenotype", subdir="eda", rec=rec, index=False)

        # ---------------- 4. correlation ---------------------------------- #
        vars_c = [v for v in E.ALL_NUMERIC if v in md.columns]
        X = md[vars_c].astype(float)
        rho = X.corr(method="spearman", min_periods=10)
        pmat = pd.DataFrame(np.nan, index=vars_c, columns=vars_c)
        pairs = []
        for a, b in combinations(vars_c, 2):
            sub = X[[a, b]].dropna()
            if len(sub) < 10:
                continue
            res = sps.spearmanr(sub[a], sub[b])
            r = float(res.statistic)
            p = float(res.pvalue)
            pmat.loc[a, b] = pmat.loc[b, a] = p
            pairs.append(dict(var_a=a, var_b=b, n=len(sub),
                              rho=rho.loc[a, b], p=p))
        corr = rho.reset_index().rename(columns={"index": "variable"})
        repro.save_table(corr.round(4), "correlation_spearman.tsv",
                         layer="phenotype", subdir="eda", rec=rec, index=False,
                         note="Spearman rho, pairwise complete, min 10 pairs")

        pr = pd.DataFrame(pairs)
        pr["q_bh"] = pstats.bh_fdr(pr["p"].to_numpy())
        pr["abs_rho"] = pr["rho"].abs()

        #: Exact pair-level reasons.  Anything not listed falls through to
        #: "check VIF", which is honest: a 0.6-0.8 correlation between two
        #: blood-count indices is expected and not disqualifying on its own.
        ALGEBRAIC = {
            frozenset({"TC", "nonHDLC"}):
                "algebraic (nonHDLC = TC - HDLC); never co-enter",
            frozenset({"HDLC", "nonHDLC"}):
                "algebraic (nonHDLC = TC - HDLC); never co-enter",
            frozenset({"TC", "HDLC"}):
                "algebraic pair defining nonHDLC; never co-enter all three",
            frozenset({"TP", "ALB"}):
                "algebraic (TP = ALB + GLB); never co-enter all three",
            frozenset({"TP", "GLB"}):
                "algebraic (TP = ALB + GLB); never co-enter all three",
            frozenset({"ALB", "GLB"}):
                "components of TP; never co-enter all three",
            frozenset({"Cr", "eGFR"}):
                "deterministic (eGFR = f(Cr, Age, Gender)); never co-enter",
            frozenset({"Age", "eGFR"}):
                "eGFR is a function of Age; co-entry only as a sensitivity check",
            frozenset({"Hb", "HCT"}):
                "same erythron (HCT ~ RBC x MCV); pick one",
            frozenset({"RBC", "HCT"}):
                "same erythron (HCT ~ RBC x MCV); pick one",
            frozenset({"RBC", "Hb"}):
                "same erythron; pick one",
            frozenset({"PLT", "PCT"}):
                "algebraic (PCT = PLT x MPV); never co-enter",
            frozenset({"WBC", "NEUT"}):
                "NEUT is a WBC component; the % block already covers it",
            frozenset({"WBC", "LYM"}):
                "LYM is a WBC component; the % block already covers it",
            frozenset({"WBC", "MONO"}):
                "MONO is a WBC component; the % block already covers it",
            frozenset({"NEUTP", "NEUT"}):
                "% vs absolute of the same cell line; pick one scale",
            frozenset({"BASOP", "BASO"}):
                "% vs absolute of the same cell line; pick one scale",
            frozenset({"EOSINP", "EOSIN"}):
                "% vs absolute of the same cell line; pick one scale",
            frozenset({"MCV", "MCH"}):
                "both = Hb x volume ratios; correlated by construction",
            frozenset({"MPV", "PDW"}):
                "both describe platelet size distribution",
            frozenset({"ALT", "AST"}):
                "shared hepatocellular source; AST_ALT ratio summarises them",
            frozenset({"GLB", "ALB_GLB"}):
                "ALB_GLB is the ALB/GLB ratio; ratio is descriptive only",
            frozenset({"ALT", "AST_ALT"}):
                "AST_ALT is the AST/ALT ratio; ratio is descriptive only",
        }
        PCT_BLOCK = frozenset({"NEUTP", "LYMP", "MONOP", "EOSINP", "BASOP"})

        def verdict(a: str, b: str, r: float) -> str:
            """Why a strong pair matters (or does not) for modelling."""
            pair = frozenset({a, b})
            if pair in ALGEBRAIC:
                return ALGEBRAIC[pair]
            if pair <= PCT_BLOCK:
                return "compositional (percentages sum to 100); use CLR or one part"
            if pair <= {"TC", "TG", "LDLC", "HDLC"}:
                return "lipid panel inter-correlation; C6 definitional block"
            if pair <= {"NEUT", "LYM", "MONO", "EOSIN", "BASO"}:
                return "shares the WBC scale; check VIF before joint entry"
            if "Gender" in pair:
                return "sex difference in the trait itself; Gender is a forced covariate"
            return "check VIF before joint entry"

        pr["verdict"] = [verdict(a, b, r) for a, b, r in
                         zip(pr.var_a, pr.var_b, pr.rho)]
        repro.save_table(E.round_numeric_except_pq(pr.drop(columns=["abs_rho"]),
                                                   ndigits=6),
                         "correlation_pvalues.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note=f"{len(pr)} pairs, BH over the whole pair family")
        strong = pr.loc[pr.abs_rho >= 0.60].sort_values("abs_rho", ascending=False)
        repro.save_table(E.round_numeric_except_pq(strong.drop(columns=["abs_rho"]),
                                                   ndigits=6),
                         "collinearity_pairs.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note=f"|rho|>=0.60: {len(strong)} pairs")

        # ---------------- 5. VIF per block -------------------------------- #
        vifs = []
        for block, vs in VIF_BLOCKS.items():
            vs = [v for v in vs if v in md.columns]
            vt = E.vif_block(md, vs)
            vt.insert(0, "block", block)
            vifs.append(vt)
        vif = pd.concat(vifs, ignore_index=True)
        repro.save_table(vif.round(4), "vif_blocks.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="VIF within conceptually joint-entry blocks")

        repro.finish_run(rec, status="ok")
        print(f"[11] {len(dist)} vars described, {len(flags)} flagged, "
              f"{len(pr)} pairs, {len(strong)} |rho|>=0.6, {len(vif)} VIF rows")
        return 0
    except Exception as exc:                      # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
