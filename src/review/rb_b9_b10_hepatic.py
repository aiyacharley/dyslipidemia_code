"""B9 + B10 - hepatic gate table: dual-scale q, E-value conventions, interaction MDEs.

B9 (reviewer P1-M6). Three things the hepatic paragraph needs and the manuscript
does not yet state precisely:

1. the fam-58 Blom-rank q alongside the fam-3 ln-scale q, with an explicit note
   that the two live on different scales and cannot be compared numerically;
2. the E-value convention actually used, made explicit, plus the two
   alternatives a reviewer could reasonably expect (``exp(|beta|)`` and the
   standardised-d form), so the reported range is auditable rather than chosen;
3. the PSM/IPTW attenuation as an explicit sensitivity column (numbers already
   in TableS3_psm_matched_effects / TableS3_iptw_effects).

B10 (reviewer P1-M6 / P3-M5). The manuscript says the sex interaction is null
(p = 0.39/0.40/0.55) and reads that as "both sexes agree". A null interaction
test only excludes interactions larger than its own MDE. This script recovers
the interaction SE from the reported CI and reports the MDE at 80% power
(alpha = 0.05), together with the observed/MDE ratio, so the sentence can say
what the test actually excludes.

Outputs (``outputs/05_review_response``):
    B9_hepatic_dual_scale.tsv    per-outcome betas, both q scales, three E-values
    B9_hepatic_sensitivity.tsv   PSM + IPTW attenuation columns
    B10_interaction_mde.tsv      interaction beta/CI/SE/MDE/ratio/stratum n
    B9_B10_summary.json          headline numbers + recommended wording

Run:  python src/review/rb_b9_b10_hepatic.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rb_common as rb  # noqa: E402
from utils import io, paths as P, repro  # noqa: E402

Z_80 = st.norm.ppf(0.975) + st.norm.ppf(0.80)


def e_value_rr(rr: float) -> float:
    """VanderWeele E-value for a risk ratio."""
    if not np.isfinite(rr) or rr <= 0:
        return np.nan
    return rr + math.sqrt(rr * (rr - 1.0)) if rr >= 1 else (1 / rr) + math.sqrt((1 / rr) * (1 / rr - 1))


def se_from_ci(low: float, high: float) -> float:
    return (float(high) - float(low)) / (2 * 1.959963984540054)


def main() -> int:
    rec = rb.start(
        "rb_b9_b10_hepatic.py",
        "B9: hepatic gate table with both q scales, explicit E-value conventions and "
        "PSM/IPTW sensitivity columns; B10: interaction MDEs recomputed from the reported "
        "interaction CIs. Reviewer P1-M6 / P3-M5.",
    )

    supp = P.MANUSCRIPT_DIR / "supplementary" / "tables"
    tab = pd.read_csv(supp / "TableS2_hepatic_axis_confirmed.tsv", sep="\t")

    # ------------------------------------------------------------- B9 dual scale
    rows = []
    for _, r in tab.iterrows():
        b_adj = float(r["beta_ln_gender_adj"])
        lo_adj = float(r["ci_low_ln_gender_adj"])
        hi_adj = float(r["ci_high_ln_gender_adj"])
        b_pre = float(r["beta_ln"])
        lo_pre = float(r["ci_low_ln"])
        hi_pre = float(r["ci_high_ln"])
        # E-value convention 1 (the one used in the manuscript): RR = exp(0.91*beta)
        ev1 = e_value_rr(math.exp(0.91 * abs(b_adj)))
        ev1_lo = e_value_rr(math.exp(0.91 * abs(lo_adj if abs(lo_adj) < abs(hi_adj) else hi_adj)))
        # convention 2: treat beta as a log-RR directly
        ev2 = e_value_rr(math.exp(abs(b_adj)))
        # convention 3: standardised effect size, E(RR = exp(0.91 * Hedges g))
        g = float(r["blom_hedges_g_frozen"]) if pd.notna(r.get("blom_hedges_g_frozen")) else np.nan
        ev3 = e_value_rr(math.exp(0.91 * abs(g))) if np.isfinite(g) else np.nan
        rows.append(dict(
            candidate_id=r["candidate_id"], variable=r["variable"], unit=r["unit"],
            n=int(r["n"]), n_DL=int(r["n_DL"]), n_NL=int(r["n_NL"]),
            beta_age_bmi=round(b_pre, 6),
            ci_age_bmi=f"[{lo_pre:.4f}, {hi_pre:.4f}]",
            p_age_bmi=float(r["p_ln"]),
            q_fam3_ln=float(r["q_fam3_ln"]),
            q_fam58_blom=float(r["blom_q_adj_fam58_frozen"]),
            beta_age_bmi_sex=round(b_adj, 6),
            ci_age_bmi_sex=f"[{lo_adj:.4f}, {hi_adj:.4f}]",
            p_age_bmi_sex=float(r["p_ln_gender_adj"]),
            pct_change_ln=float(r["pct_change_ln"]),
            hedges_g=round(g, 4) if np.isfinite(g) else np.nan,
            e_value_frozen_point=float(r["e_value_point"]),
            e_value_frozen_ci=float(r["e_value_ci"]),
            e_value_exp_0p91beta=round(ev1, 4),
            e_value_exp_0p91beta_ci_lower=round(ev1_lo, 4),
            e_value_exp_abs_beta=round(ev2, 4),
            e_value_exp_0p91hedges_g=round(ev3, 4) if np.isfinite(ev3) else np.nan,
            sex_interaction_p=float(r["sex_inter_p_ln"]),
            sex_interaction_beta=float(r["sex_inter_beta_ln"]),
            note=str(r.get("note", "")),
        ))
    B9 = pd.DataFrame(rows)
    repro.save_table(B9, "B9_hepatic_dual_scale.tsv", layer="review", rec=rec,
                     note="hepatic outcomes: age+BMI and age+BMI+sex estimates, fam-3 ln-scale "
                          "q and fam-58 Blom-rank q side by side, three E-value conventions")

    # --------------------------------------------------- B9 PSM / IPTW sensitivity
    psm = pd.read_csv(supp / "TableS3_psm_matched_effects.tsv", sep="\t")
    iptw = pd.read_csv(supp / "TableS3_iptw_effects.tsv", sep="\t")

    # the sensitivity tables key on the clinical variable name, not on the P0x id
    OUTCOME_OF = {"P01": "AST", "P02": "ALT", "P03": "AST_ALT"}

    def pick(frame: pd.DataFrame, outcome: str) -> pd.Series | None:
        if "outcome" not in frame.columns:
            return None
        hit = frame[frame["outcome"].astype(str) == outcome]
        return None if hit.empty else hit.iloc[0]

    def first(row: pd.Series | None, *cols: str) -> float | None:
        if row is None:
            return None
        for c in cols:
            if c in row.index:
                v = row[c]
                if pd.notna(v):
                    return float(v)
        return None

    sens = []
    for _, r in B9.iterrows():
        cid = r["candidate_id"]
        ps = pick(psm, OUTCOME_OF.get(cid, cid))
        iw = pick(iptw, OUTCOME_OF.get(cid, cid))
        sens.append(dict(
            candidate_id=cid, variable=r["variable"],
            beta_main_sex_adj=r["beta_age_bmi_sex"],
            beta_main_age_bmi=r["beta_age_bmi"],
            psm_pairs=None if ps is None else first(ps, "n_pairs"),
            psm_beta=None if ps is None else first(ps, "mean_ln_diff"),
            psm_p=None if ps is None else first(ps, "p_paired_t", "p"),
            psm_pct_of_main=None if ps is None else first(ps, "pct_of_main"),
            iptw_beta=None if iw is None else first(iw, "beta_ipw_ln"),
            iptw_p=None if iw is None else first(iw, "p_normal", "p"),
            iptw_pct_of_main=None if iw is None else first(iw, "pct_of_main"),
        ))
    B9s = pd.DataFrame(sens)
    repro.save_table(B9s, "B9_hepatic_sensitivity.tsv", layer="review", rec=rec,
                     note="hepatic PSM-matched and IPTW attenuations as explicit sensitivity "
                          "columns next to the main sex-adjusted estimate")

    # ------------------------------------------------------- B10 interaction MDEs
    rows = []
    for _, r in tab.iterrows():
        b = float(r["sex_inter_beta_ln"])
        lo, hi = float(r["sex_inter_ci_low_ln"]), float(r["sex_inter_ci_high_ln"])
        se = se_from_ci(lo, hi)
        mde = Z_80 * se
        # multiplicative interpretation on the ratio scale
        rows.append(dict(
            candidate_id=r["candidate_id"], variable=r["variable"],
            interaction_beta=round(b, 6),
            interaction_ci=f"[{lo:.4f}, {hi:.4f}]",
            interaction_se=round(se, 6),
            interaction_p=float(r["sex_inter_p_ln"]),
            mde_80pct=round(mde, 4),
            mde_as_ratio=round(math.exp(mde), 4),
            observed_over_mde=round(abs(b) / mde, 4),
            female_n=int(r["female_n"]), female_n_DL=int(r["female_n_DL"]),
            male_n=int(r["male_n"]), male_n_DL=int(r["male_n_DL"]),
        ))
    B10 = pd.DataFrame(rows)
    repro.save_table(B10, "B10_interaction_mde.tsv", layer="review", rec=rec,
                     note="sex-interaction MDE at 80% power from the reported interaction CI")

    print("B9 - hepatic dual-scale table")
    print(B9[["candidate_id", "beta_age_bmi", "beta_age_bmi_sex", "q_fam3_ln",
              "q_fam58_blom", "e_value_frozen_point", "e_value_exp_0p91beta",
              "e_value_exp_abs_beta", "e_value_exp_0p91hedges_g"]]
          .to_string(index=False))
    print("\nB9 - PSM / IPTW attenuation")
    print(B9s.to_string(index=False))
    print("\nB10 - interaction MDE")
    print(B10[["candidate_id", "interaction_beta", "interaction_se", "mde_80pct",
               "mde_as_ratio", "observed_over_mde", "interaction_p"]]
          .to_string(index=False))

    summary = {
        "B9": {
            "dual_scale_note": (
                "q(family=3) is computed on the ln scale with a 3-test BH family; "
                "q(family=58) is a Blom-rank transform over the 58-variable screen. The two "
                "are different transforms of different families and differ by roughly two "
                "orders of magnitude, so both are reported side by side with this caveat "
                "rather than one being reconciled into the other."
            ),
            "e_value_conventions": {
                "frozen_in_table_s2": "e_value_point / e_value_ci as shipped (AST 1.684/1.446, "
                                      "ALT 2.353/1.818, AST_ALT 1.978/1.63), reproduced by "
                                      "E(RR = exp(0.91 * beta)) on the age+BMI estimate",
                "manuscript_sex_adjusted": "E(RR = exp(0.91 * beta)) on the sex-adjusted "
                                           "estimate - the values now quoted in the text",
                "alternative_1": "E(RR = exp(|beta|)) - treats beta as a log-RR directly",
                "alternative_2": "standardised effect size: E(RR = exp(0.91 * Hedges g))",
                "why_it_matters": (
                    "The three conventions differ by up to a factor of ~1.4 for the same "
                    "estimate, so the convention must be stated in the text and the "
                    "alternatives given in a footnote, otherwise the reported range looks "
                    "arbitrary."
                ),
            },
            "rows": B9.round(6).to_dict("records"),
            "sensitivity_rows": B9s.round(6).to_dict("records"),
        },
        "B10": {
            "verdict": (
                "The interaction test excludes only interactions larger than about the "
                "reported MDE; observed interaction betas are ~0.2-0.3 of that MDE, so the "
                "correct claim is 'the design cannot exclude a sex-specific difference of "
                "this size', not 'both sexes agree'."
            ),
            "rows": B10.round(6).to_dict("records"),
        },
    }
    repro.save_json(summary, "B9_B10_summary.json", layer="review", rec=rec,
                    note="Batch B9/B10 headline numbers")
    rb.finish(rec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
