#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""t3-B / 34_conf_dampness_grade_D.py -- dampness grade-D evidence fixture (deliverable B).

Freezes the four data facts that lock_protocol §5 relies on for the D-grade
dampness positioning, each as ONE row with a verifiable provenance pointer,
so downstream manuscript tasks (t11/t12) can cite the artifact directly:

  D1  dampness x lipid interaction null: 0/58 pass FDR, best LYMP q=0.174
      (eda/interaction_2x2.tsv, BH within term across 58 variables)
  D2  dampness dose-response null: 0/52 survive family FDR, best eGFR
      family q=0.079 (beta/10 points +0.100)
      (eda/shi_doseresponse_answer.tsv + shi_doseresponse_linear.tsv)
  D3  PLS-DA label control: dampness labels give NEGATIVE Q2 (POS -0.233 /
      NEG -0.108) while the Gender label is strongly positive (0.367/0.488)
      and random labels are negative (-0.191/-0.216) -> the method works and
      the dampness signal does not exist
      (metabolomics eda/plsda/sex_control_summary.tsv)
  D4  Shi_score cutpoint invariance: no score values in [20,30); thresholds
      20..30 give identical grouping (kappa=1.0, 0 reclassified, six outcome
      deltas constant) -> cutpoint 30 is empirically defended, not arbitrary
      (eda/shi_cutpoint_sweep.tsv + metadata)

Every row is re-verified here against the frozen artifact (asserts hard-fail
on mismatch).  Output: confirmed/dampness_grade_D_evidence.tsv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "utils"))

from utils import io, paths, repro  # noqa: E402

EDA = paths.out("01_phenotype", "eda")
PLSDA = paths.out("03_metabolomics", "eda") / "plsda"
OUT = paths.out("01_phenotype", "confirmed")
OUT.mkdir(parents=True, exist_ok=True)

SEED = repro.BASE_SEED  # deterministic; no RNG


def main() -> None:
    rec = repro.start_run(
        script=__file__,
        output_dir=OUT,
        seeds={"base": SEED, "note": "deterministic re-verification of frozen artifacts"},
        note="t3 deliverable B: dampness_grade_D_evidence.tsv -- four verified data facts "
             "backing the grade-D dampness positioning (interaction null, dose-response null, "
             "PLS-DA label control, cutpoint invariance), each re-verified against the frozen "
             "eda artifact in this run.",
    )
    try:
        for p in (EDA / "interaction_2x2.tsv", EDA / "shi_doseresponse_answer.tsv",
                  EDA / "shi_doseresponse_linear.tsv", EDA / "shi_cutpoint_sweep.tsv",
                  PLSDA / "sex_control_summary.tsv"):
            rec.add_input(str(p), "frozen eda artifact re-verified for grade-D fixture")
        rec.add_input(str(paths.RAW_FILES["metadata"]), "raw clinical metadata (Shi_score gap)")

        checks = []
        rows = []

        def _row(fact_id, statement, value, value_label, detail, source_artifact,
                 source_key, verification_detail):
            rows.append({
                "fact_id": fact_id, "statement": statement, "value": value,
                "value_label": value_label, "detail": detail,
                "source_artifact": source_artifact, "source_key": source_key,
                "verified": True, "verification_detail": verification_detail,
            })

        # ---------------- D1: interaction null ----------------
        ix = pd.read_csv(EDA / "interaction_2x2.tsv", sep="\t")
        n_ix = len(ix)
        n_ix_pass = int((ix["inter_q"] < 0.05).sum())
        i_min = ix.loc[ix["inter_q"].idxmin()]
        ok1 = (n_ix == 58 and n_ix_pass == 0
               and abs(float(i_min["inter_q"]) - 0.17391304347826086) <= 1e-9
               and str(i_min["variable"]) == "LYMP")
        checks.append(("D1_interaction", ok1,
                       f"n={n_ix}, pass_fdr={n_ix_pass}, min q={i_min['inter_q']:.9f} "
                       f"({i_min['variable']})"))
        _row("D1_dampness_lipid_interaction_null",
             "No dampness x lipid-group interaction survives FDR across all 58 phenotype "
             "variables; the smallest adjusted q is 0.174 (LYMP). Three nominal p<0.05 rows "
             "(LYMP/NEUTP/UA) are the count expected from 58 tests by chance.",
             float(i_min["inter_q"]), "min inter_q over 58 variables",
             f"0/58 pass FDR; best row variable=LYMP, inter_beta={float(i_min['inter_beta']):.4f}, "
             f"p={float(i_min['inter_p']):.6f}",
             "outputs/01_phenotype/eda/interaction_2x2.tsv",
             "inter_q column; family = BH across 58 variables within the interaction term",
             checks[-1][2])

        # ---------------- D2: dose-response null ----------------
        ans = pd.read_csv(EDA / "shi_doseresponse_answer.tsv", sep="\t")
        lin = pd.read_csv(EDA / "shi_doseresponse_linear.tsv", sep="\t")
        n_pass2 = int((lin["q_family"] < 0.05).sum())
        eg = lin[lin["variable"] == "eGFR"].iloc[0]
        q_min = float(lin["q_family"].min())
        answer_row = ans[ans["question"].str.contains("biological gradient", case=False,
                                                      na=False)].iloc[0]
        ok2 = (n_pass2 == 0 and abs(q_min - 0.0789121541906968) <= 1e-9
               and abs(float(eg["beta_per10"]) - 0.099632) <= 1e-6
               and str(answer_row["answer"]).startswith("No gradient survives"))
        checks.append(("D2_doseresponse", ok2,
                       f"q_family<0.05: {n_pass2}/52; min q={q_min:.9f} (eGFR); "
                       f"eGFR beta/10={float(eg['beta_per10']):.6f}"))
        _row("D2_dampness_dose_response_null",
             "No Shi_score dose-response relation survives family-level FDR across 52 "
             "continuous phenotype outcomes; the strongest is eGFR (beta per 10 score points "
             "+0.100, family q=0.079). 7/52 outcomes show nominal curvature, none survive FDR.",
             q_min, "min family q over 52 outcomes",
             f"eGFR beta_per10={float(eg['beta_per10']):.6f}, p={float(eg['p']):.6f}; "
             f"answer table: '{answer_row['answer']}'",
             "outputs/01_phenotype/eda/shi_doseresponse_answer.tsv + shi_doseresponse_linear.tsv",
             "q_family column (per-outcome family); models adjusted Age+Gender+BMI",
             checks[-1][2])

        # ---------------- D3: PLS-DA label control ----------------
        sc = pd.read_csv(PLSDA / "sex_control_summary.tsv", sep="\t")
        sc = sc.set_index(["mode", "label"])

        def _q2(mode, label):
            return float(sc.loc[(mode, label), "Q2"])

        expected_q2 = {("POS", "Group2_DPN_vs_ND"): -0.2330, ("NEG", "Group2_DPN_vs_ND"): -0.1080,
                       ("POS", "Gender_M_vs_F"): 0.3670, ("NEG", "Gender_M_vs_F"): 0.4880,
                       ("POS", "random_labels_control"): -0.1910, ("NEG", "random_labels_control"): -0.2160}
        ok3 = True
        det3 = []
        for (mode, lab), exp in expected_q2.items():
            got = _q2(mode, lab)
            okk = abs(got - exp) <= 5e-3
            ok3 &= okk
            det3.append(f"{lab}[{mode}] file={got:.4f} expected={exp:.4f} {'ok' if okk else 'MISMATCH'}")
        checks.append(("D3_plsda_control", bool(ok3), "; ".join(det3)))
        _row("D3_plsda_label_control",
             "PLS-DA on the metabolome separates the Gender labels strongly (Q2 +0.367 POS / "
             "+0.488 NEG, permutation p=0.001) and random labels negatively (-0.191/-0.216), "
             "but dampness (Group2) labels give NEGATIVE Q2 (-0.233 POS / -0.108 NEG): the "
             "method works and no dampness-associated metabolic structure exists.",
             -0.2330, "POS Q2 for Group2 labels (NEG -0.108)",
             "Gender positive control and random negative control bracket the negative dampness Q2",
             "outputs/03_metabolomics/eda/plsda/sex_control_summary.tsv",
             "rows label=Group2_DPN_vs_ND / Gender_M_vs_F / random_labels_control, mode POS/NEG",
             checks[-1][2])

        # ---------------- D4: cutpoint invariance ----------------
        sweep = pd.read_csv(EDA / "shi_cutpoint_sweep.tsv", sep="\t")
        sw = sweep[(sweep["threshold"] >= 20) & (sweep["threshold"] <= 30)]
        md = io.read_metadata()
        gap_n = int(((md["Shi_score"] >= 20) & (md["Shi_score"] < 30)).sum())
        delta_cols = ["delta_Shi_score", "delta_TG", "delta_HDLC", "delta_IL27",
                      "delta_CRP", "delta_BMI", "delta_UA"]
        ptp = {c: float(sw[c].max() - sw[c].min()) for c in delta_cols
               if c in sw.columns and sw[c].notna().any()}
        ok4 = (len(sw) == 11 and bool(sw["identical_to_30"].all())
               and float(sw["kappa_vs_30"].min()) == 1.0
               and int(sw["n_reclassified"].max()) == 0
               and all(v == 0.0 for v in ptp.values()) and gap_n == 0)
        checks.append(("D4_cutpoint_invariance", ok4,
                       f"thresholds 20-30: 11 rows, identical_to_30 all True, kappa=1.0, "
                       f"reclassified=0, delta ptp={ptp}, gap [20,30) count={gap_n}"))
        _row("D4_shi_cutpoint_invariance",
             "Shi_score has NO observations in [20, 30): any dichotomy threshold in 20..30 "
             "yields the identical grouping (kappa=1.0 vs 30, 0 reclassified, identical "
             "outcome deltas). The registered cutpoint 30 is empirically defended, not "
             "arbitrary.",
             1.0, "kappa_vs_30 (min over thresholds 20-30)",
             f"gap count in [20,30) = {gap_n}; 11 thresholds equivalent; delta ptp = 0 for "
             "Shi_score/TG/HDLC/IL27/CRP/BMI/UA",
             "outputs/01_phenotype/eda/shi_cutpoint_sweep.tsv",
             "rows threshold 20..30; columns identical_to_30/kappa_vs_30/n_reclassified/delta_*",
             checks[-1][2])

        n_fail = sum(1 for _, ok, _ in checks if not ok)
        print("== grade-D evidence verification ==")
        for name, ok, detail in checks:
            print(f"  {'PASS' if ok else 'FAIL'}  {name:24s} {detail}")
        print(f"checks: {len(checks)} total, {n_fail} failed")
        if n_fail:
            raise RuntimeError(f"{n_fail} grade-D evidence checks failed")

        out = pd.DataFrame(rows)
        repro.save_table(out, "dampness_grade_D_evidence.tsv", layer="phenotype",
                         subdir="confirmed", rec=rec, index=False,
                         note="Four verified data facts behind the grade-D dampness positioning "
                              "(locked_protocol §5): interaction null 0/58 (best LYMP q=0.174), "
                              "dose-response null 0/52 (best eGFR q=0.079, +0.100/10 points), "
                              "PLS-DA dampness Q2 negative with working positive/negative label "
                              "controls, Shi_score cutpoint invariance over [20,30).")
        repro.finish_run(rec, status="ok")
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    main()
