# -*- coding: utf-8 -*-
"""41 — Power / minimum-detectable-effect curve (t23 deliverable #1).

Why this script is the project's foundation
-------------------------------------------
Every negative result this project will report is only interpretable if the
reader knows *what effect size this sample could have detected*.  At n=122 with
156-589 features per layer, the BH threshold is ``0.05/m``, so the smallest
detectable correlation is far above the naive ``|r| ~ 0.18`` that a single test
at alpha=0.05 would suggest.  Without that number on the record, "no association
was found" is indistinguishable from "the study was blind", and the prior
submission was rejected partly on sample-size/model-complexity grounds.

What is produced
----------------
``power_curve.tsv``  one row per (layer, analysis set), giving for BH-FDR family
sizes m the minimum detectable |r| (at alpha only, and at 80% power) and the
minimum detectable |g| for the two-group contrasts, both analytic (noncentral t)
and Monte-Carlo verified.

``power_mc_validation.tsv``  the Monte-Carlo check that the analytic curve is
right, at three effect sizes, so the analytic formula is not taken on faith.

Two definitions matter and are kept separate in the output
----------------------------------------------------------
* ``min_r_alpha`` = smallest |r| whose p reaches ``alpha/m`` (one true signal,
  all other tests null).  This is the threshold below which a result *cannot*
  be significant regardless of luck -- the honest "we would have missed it" line.
* ``min_r_power80`` = smallest |r| that reaches that threshold with 80%
  probability.  This is what a study needs when planning, and it is larger.

Reporting the first without the second flatters the study; reporting the second
without the first overstates the blindness.  Both are given.
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
for _p in (_HERE.parents[1], _HERE.parents[1] / "01_phenotype"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402

import xlayer_engine as X                            # noqa: E402
from utils import io, paths, repro                   # noqa: E402

N_MC_REP = 400          # MC replicates per validation point (analytic is exact-ish)
N_FPR_REP = 400         # noise-only replicates for the FPR check
ALPHA = 0.05

#: Analysis sets that actually occur in this project.  Sizes are the real ones
#: (data steward t21), not round numbers, because every downstream claim about
#: detectability is tied to them.
ANALYSIS_SETS = [
    # key, label, n_continuous, (n1, n2) for two-group contrasts
    ("all", "All 122 (continuous-exposure models; Age+Gender+BMI complete)",
     122, None),
    ("group1", "DL vs NL (44 vs 78)", None, (44, 78)),
    ("group2", "DPN vs ND (61 vs 61)", None, (61, 61)),
    ("four_cell_min", "smallest 2x2 cell contrast (22 vs 39)", None, (22, 39)),
    ("four_cell_cross", "crossed 2x2 cells (39 vs 22)", None, (39, 22)),
    ("male", "Males only (34; DL 23 / NL 11)", 34, (23, 11)),
    ("female", "Females only (88; DL 21 / NL 67)", 88, (21, 67)),
]

#: Subgroup models lose the covariate dimension accordingly (a sex-stratified
#: model cannot adjust for Gender): n_cov reflects what is actually fitted.
N_COV_BY_SET = {"all": 3, "group1": 3, "group2": 3, "four_cell_min": 3,
                "four_cell_cross": 3, "male": 2, "female": 2}


def layer_family_sizes() -> dict[str, int]:
    """BH family size per layer = features used x 1 (one outcome per family).

    The primary scheme is "clinical outcome x layer", so each family holds
    exactly the features of one layer for one outcome.  Taking m = n_features
    is therefore the real denominator, not a guess.
    """
    out = {}
    for key in X.LAYER_SPECS:
        lay = X.load_layer(key)
        out[key] = int(lay.matrix.shape[1])
    return out


def build_curve(family: dict[str, int]) -> pd.DataFrame:
    rows = []
    for layer, m in family.items():
        for set_key, label, n_cont, pair in ANALYSIS_SETS:
            n_cov = N_COV_BY_SET[set_key]
            row = dict(
                layer=layer,
                layer_label=X.LAYER_SPECS[layer].label,
                analysis_set=set_key,
                analysis_set_label=label,
                m_features=m,
                alpha=ALPHA,
                n_continuous=n_cont,
                n1=pair[0] if pair else np.nan,
                n2=pair[1] if pair else np.nan,
                n_covariates=n_cov,
                bh_threshold_p=ALPHA / m,
            )
            if pair is None:
                row["min_r_alpha"] = X.min_detectable_r(n_cont, m, ALPHA, n_cov)
                row["min_r_power80"] = X.min_detectable_r(
                    n_cont, m, ALPHA, n_cov, power=0.80)
                row["power_at_r_025"] = X.power_at_r(0.25, n_cont, m, ALPHA, n_cov)
                row["power_at_r_030"] = X.power_at_r(0.30, n_cont, m, ALPHA, n_cov)
                row["power_at_r_050"] = X.power_at_r(0.50, n_cont, m, ALPHA, n_cov)
                row["min_g_alpha"] = np.nan
                row["min_g_power80"] = np.nan
            else:
                row["min_r_alpha"] = np.nan
                row["min_r_power80"] = np.nan
                row["power_at_r_025"] = np.nan
                row["power_at_r_030"] = np.nan
                row["power_at_r_050"] = np.nan
                row["min_g_alpha"] = X.min_detectable_g(pair[0], pair[1], m, ALPHA)
                row["min_g_power80"] = X.min_detectable_g(
                    pair[0], pair[1], m, ALPHA, power=0.80)
            # G4 gate from the rubric: |r| >= 0.25 or |g| >= 0.5.  Record whether
            # the study could even *reach* that effect size with 80% power -- if
            # not, a null result at that effect size is uninformative, not
            # evidence of absence.  This flag is what t19 needs.
            g4 = X.G4_ABS_R if pair is None else X.G4_ABS_G
            row["g4_effect_threshold"] = g4
            row["can_reach_g4_at_80pct"] = bool(
                (row["min_r_power80"] <= g4) if pair is None
                else (row["min_g_power80"] <= g4))
            rows.append(row)
    return pd.DataFrame(rows)


def validate_mc(family: dict[str, int]) -> pd.DataFrame:
    """Monte-Carlo check of the analytic curve at fixed, interpretable points."""
    rows = []
    points = [
        # (layer, n, r, n_cov, label)
        ("pathways", 122, 0.20, 3, "n=122, m=402, rho=0.20 (below G4)"),
        ("pathways", 122, 0.30, 3, "n=122, m=402, rho=0.30 (just above G4)"),
        ("pathways", 122, 0.50, 3, "n=122, m=402, rho=0.50 (large)"),
        ("metab_POS", 122, 0.30, 3, "n=122, m=589, rho=0.30"),
        ("species", 122, 0.30, 3, "n=122, m=156, rho=0.30"),
        ("metab_POS", 122, 0.25, 3, "n=122, m=589, rho=0.25 (=G4)"),
        ("pathways", 122, 0.44, 3, "n=122, m=402, rho=0.44 (~min_r_power80)"),
    ]
    for i, (layer, n, r, n_cov, label) in enumerate(points):
        m = family[layer]
        mc = X.mc_power_r(r, n, m, N_MC_REP,
                          seed=repro.derive_seed(f"t23_mc_power_{layer}_{i}"),
                          n_cov=n_cov)
        rows.append(dict(
            layer=layer, n=n, m=m, rho_true=r, n_covariates=n_cov, point=label,
            power_analytic=mc["analytic_power"], power_mc=mc["power_mc"],
            abs_diff=abs(mc["analytic_power"] - mc["power_mc"]),
            mean_r_hat=mc["mean_r_hat"], sd_r_hat=mc["sd_r_hat"],
            n_rep=mc["n_rep"], interpretation=(
                "analytic and MC agree within MC error"
                if abs(mc["analytic_power"] - mc["power_mc"]) < 0.08                else "CHECK: analytic/MC disagreement > 0.08"),
        ))
    return pd.DataFrame(rows)


def validate_fpr(family: dict[str, int]) -> pd.DataFrame:
    """Permutation calibration check: under pure noise, FPR must be ~alpha."""
    rows = []
    for layer, m in family.items():
        mc = X.mc_false_positive_r(122, m, N_FPR_REP,
                                   seed=repro.derive_seed(f"t23_fpr_{layer}"))
        rows.append(dict(
            layer=layer, m=m, n_rep=mc["n_rep"],
            per_test_fpr=mc["per_test_fpr"],
            per_test_fpr_expected=ALPHA,
            family_wise_fpr=mc["family_wise_fpr"],
            family_wise_fpr_expected=ALPHA,
            mean_min_q=mc["mean_min_q"],
            calibration=("ok" if abs(mc["per_test_fpr"] - ALPHA) < 0.015
                         else "CHECK: per-test FPR deviates from alpha"),
        ))
    return pd.DataFrame(rows)


def main() -> None:
    rec = repro.start_run(
        script="04_integration/41_power_curve.py",
        output_dir=paths.out(layer="integration", subdir="power"),
        seeds={"mc_power": "derive_seed('t23_mc_power_*')",
               "fpr": "derive_seed('t23_fpr_*')"},
        note=("minimum detectable effect at n=122 and its subgroups under BH-FDR; "
              "analytic (noncentral t) + Monte-Carlo validation"))

    family = layer_family_sizes()
    print("[t23] BH family sizes (features per layer):", family)

    curve = build_curve(family)
    repro.save_table(curve, "power_curve.tsv", layer="integration", subdir="power",
                     rec=rec, note="min detectable |r|/|g| by layer and analysis set")

    mc = validate_mc(family)
    repro.save_table(mc, "power_mc_validation.tsv", layer="integration",
                     subdir="power", rec=rec, note="MC check of analytic power")

    fpr = validate_fpr(family)
    repro.save_table(fpr, "power_fpr_check.tsv", layer="integration", subdir="power",
                     rec=rec, note="null calibration of the permutation/FDR pipeline")

    fam_df = pd.DataFrame(
        [dict(layer=k, layer_label=X.LAYER_SPECS[k].label, m_features=v,
              fdr_scheme="outcome_x_layer",
              role="BH family size = features used in this layer (one outcome "
                   "per family)")
         for k, v in family.items()])
    repro.save_table(fam_df, "power_inputs_features.tsv", layer="integration",
                     subdir="power", rec=rec, note="feature counts feeding the power curve")

    # Console summary: the two numbers the lead will quote.
    key = curve[(curve.analysis_set == "all")]
    for _, r in key.iterrows():
        print(f"[t23] {r.layer:10s} m={int(r.m_features):4d}  "
              f"min|r|@alpha={r.min_r_alpha:.3f}  min|r|@80%={r.min_r_power80:.3f}  "
              f"power(r=0.30)={r.power_at_r_030:.2f}")
    repro.finish_run(rec, status="ok")


if __name__ == "__main__":
    main()
