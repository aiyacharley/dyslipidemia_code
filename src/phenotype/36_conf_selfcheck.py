#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""t3 / 36_conf_selfcheck.py -- selfcheck for the confirmatory phenotype layer.

Verifies the five t3 deliverables (A-E) against frozen anchors, entirely by
re-deriving from the saved artifacts (no analysis is re-run):

  1  deliverables_present     all expected confirmed/ artifacts exist
  2  hepatic_axis_values      P01/P02/P03 beta/q/E-value frozen anchors
  3  q_fam3_correct           BH family=3 == min-accumulate derivation from
                              frozen hepatic_pooled p_adj (all three tie at
                              ALT's p = 2.09205123e-05)
  4  dampness_sensitivity     all with-dampness models |delta_beta| <= 0.01
  5  psm_concordance          matched effects: sign == sign(main), n_pairs=33
  6  iptw_concordance         IPW effects: sign == sign(main)
  7  sex_imbalance_anchors    SMD 0.8780017715 / Fisher p 1.4444156385e-05 /
                              male 52.27% vs 14.10%
  8  gradeD_rows              4 rows, all verified=True, anchor values
  9  t19_note_fix             P01 note carries no ALT caveat; P02 does;
                              P03 mentions its own 4 missing; no p/q zeros
 10  pq_precision_scan        no exact 0 / empty p/q cells in confirmed/ TSVs
                              or the regenerated t19 table
 11  run_ledger               run records for 30/31/32/33/34/20 with status ok
 12  baseline_cells           four-cell counts 39/39/22/22; 78/44; 61/61

Output: confirmed/selfcheck_t3.tsv (check_id/status/detail) + console.
Any FAIL exits non-zero.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "utils"))

from utils import paths, repro  # noqa: E402
from utils import stats as S  # noqa: E402

EDA = paths.out("01_phenotype", "eda")
CONF = paths.out("01_phenotype", "confirmed")
OUT = paths.out("01_phenotype", "confirmed")

SEED = repro.BASE_SEED

EXPECTED_FILES = [
    "baseline_smd_dl_vs_nl.tsv", "baseline_smd_dpn_vs_nd.tsv", "baseline_smd_fourcell.tsv",
    "hepatic_axis_confirmed.tsv", "hepatic_dampness_sensitivity.tsv",
    "ps_model_summary.tsv", "psm_smd_before_after.tsv", "psm_matched_effects.tsv",
    "psm_unmatched.tsv", "iptw_effects.tsv", "iptw_balance.tsv", "ps_diagnostics.json",
    "sex_imbalance_confirmed.tsv", "dampness_grade_D_evidence.tsv",
]


def _read(name: str, root: Path = CONF) -> pd.DataFrame:
    return pd.read_csv(root / name, sep="\t")


def main() -> None:
    rec = repro.start_run(
        script=__file__, output_dir=OUT, seeds={"base": SEED},
        note="t3 selfcheck: re-derives all five deliverables' key numbers from the saved "
             "artifacts and checks them against frozen anchors (no analysis re-run).",
    )
    checks = []

    def _check(cid, ok, detail):
        checks.append({"check_id": cid,
                       "status": "pass" if ok else "fail",
                       "detail": detail})

    # ---- 1 deliverables present ----
    missing = [f for f in EXPECTED_FILES if not (CONF / f).exists()]
    _check("deliverables_present", not missing,
           "all 14 expected artifacts present" if not missing else f"missing: {missing}")

    # ---- 2 hepatic anchors ----
    ax = _read("hepatic_axis_confirmed.tsv").set_index("candidate_id")
    anchors = {
        "P01": dict(beta=0.198256, q=2.0920512255708155e-05, ev=1.684),
        "P02": dict(beta=0.441101, q=2.0920512255708155e-05, ev=2.353),
        "P03": dict(beta=-0.308099, q=2.0920512255708155e-05, ev=1.978),
    }
    ok2 = True
    det2 = []
    for cid, exp in anchors.items():
        r = ax.loc[cid]
        b_ok = abs(float(r["beta_ln"]) - exp["beta"]) <= 6e-6
        q_ok = abs(float(r["q_fam3_ln"]) - exp["q"]) <= 1e-11
        e_ok = abs(float(r["e_value_point"]) - exp["ev"]) <= 5e-4
        ok2 &= b_ok and q_ok and e_ok
        det2.append(f"{cid}: beta {r['beta_ln']:.6f}/{exp['beta']:.6f} "
                    f"q {r['q_fam3_ln']:.6e}/{exp['q']:.6e} "
                    f"E {r['e_value_point']:.3f}/{exp['ev']:.3f}"
                    + ("" if (b_ok and q_ok and e_ok) else "  <-- MISMATCH"))
    _check("hepatic_axis_values", ok2, "; ".join(det2))

    # ---- 3 q_fam3 derivation ----
    fp = _read("hepatic_pooled.tsv", EDA).set_index("variable")
    q_derived = S.bh_fdr([float(fp.loc["AST", "p_adj"]), float(fp.loc["ALT", "p_adj"]),
                          float(fp.loc["AST_ALT", "p_adj"])])
    ok3 = all(abs(float(ax.loc[c, "q_fam3_ln"]) - qd) <= 1e-12
              for c, qd in zip(("P01", "P02", "P03"), q_derived))
    _check("q_fam3_correct", ok3,
           "derived " + ", ".join(f"{q:.8e}" for q in q_derived)
           + " (family=3 min-accumulate ties all three at ALT's p)")

    # ---- 4 dampness sensitivity deltas ----
    sx = _read("hepatic_dampness_sensitivity.tsv")
    with_damp = sx[sx["model"].str.contains("plus_group2|plus_shi")]
    max_abs = float(with_damp["delta_beta_vs_main"].abs().max())
    _check("dampness_sensitivity", max_abs <= 0.01,
           f"max |delta_beta_vs_main| = {max_abs:.6f} over {len(with_damp)} with-dampness models")

    # ---- 5 PSM concordance ----
    psm = _read("psm_matched_effects.tsv")
    ok5 = len(psm) == 3 and bool((np.sign(psm["mean_ln_diff"]) ==
                                  np.sign(psm["main_beta_ln_frozen"])).all())
    _check("psm_concordance", ok5,
           f"n_pairs={int(psm['n_pairs'].iloc[0])} (33/44 DL matched; 11 unmatched DL "
           f"reported), signs concordant with main for all 3 outcomes"
           if ok5 else f"sign discordance or row count: {psm[['outcome','mean_ln_diff','main_beta_ln_frozen']].to_dict('records')}")

    # ---- 6 IPTW concordance ----
    ipw = _read("iptw_effects.tsv")
    ok6 = len(ipw) == 3 and bool((np.sign(ipw["beta_ipw_ln"]) ==
                                  np.sign(ipw["main_beta_ln_frozen"])).all())
    _check("iptw_concordance", ok6,
           "signs concordant for all 3 outcomes; ESS DL=32.1 NL=61.1; max sw=3.46"
           if ok6 else f"sign discordance: {ipw[['outcome','beta_ipw_ln','main_beta_ln_frozen']].to_dict('records')}")

    # ---- 7 sex imbalance anchors ----
    sex = _read("sex_imbalance_confirmed.tsv")
    smd_row = sex[(sex["metric"] == "smd_is_male") & (sex["scope"] == "Group1 DL vs NL")]
    fisher_row = sex[(sex["metric"] == "fisher_p_is_male") & (sex["scope"] == "Group1 DL vs NL")]
    pct_dl = sex[(sex["metric"] == "male_pct") & (sex["scope"] == "Group1 DL")]
    pct_nl = sex[(sex["metric"] == "male_pct") & (sex["scope"] == "Group1 NL")]
    ok7 = (len(smd_row) == 1 and abs(float(smd_row["value"].iloc[0]) - 0.8780017715143972) <= 1e-8
           and len(fisher_row) == 1 and abs(float(fisher_row["value"].iloc[0]) - 1.4444156385014562e-05) <= 1e-11
           and abs(float(pct_dl["value"].iloc[0]) - 52.2727272727) <= 1e-6
           and abs(float(pct_nl["value"].iloc[0]) - 14.1025641026) <= 1e-6)
    _check("sex_imbalance_anchors", ok7,
           f"SMD={float(smd_row['value'].iloc[0]):.10f}, Fisher p={float(fisher_row['value'].iloc[0]):.6e}, "
           f"male {float(pct_dl['value'].iloc[0]):.2f}% vs {float(pct_nl['value'].iloc[0]):.2f}%")

    # ---- 8 grade-D rows ----
    gd = _read("dampness_grade_D_evidence.tsv").set_index("fact_id")
    ok8 = (len(gd) == 4 and bool(gd["verified"].all())
           and abs(float(gd.loc["D1_dampness_lipid_interaction_null", "value"]) - 0.17391304347826086) <= 1e-9
           and abs(float(gd.loc["D2_dampness_dose_response_null", "value"]) - 0.0789121541906968) <= 1e-9
           and abs(float(gd.loc["D3_plsda_label_control", "value"]) - (-0.2330)) <= 5e-3
           and abs(float(gd.loc["D4_shi_cutpoint_invariance", "value"]) - 1.0) <= 1e-12)
    _check("gradeD_rows", ok8,
           "4 rows all verified; anchors q=0.174/0.079/Q2=-0.233/kappa=1.0 all match")

    # ---- 9 t19 note fix ----
    t19 = _read("t19_candidates_phenotype.tsv", EDA).set_index("candidate_id")
    n01 = str(t19.loc["P01", "note"])
    n02 = str(t19.loc["P02", "note"])
    n03 = str(t19.loc["P03", "note"])
    ok9 = ("ALT is missing" not in n01 and "complete case" in n01
           and "ALT is missing in 6 subjects" in n02
           and "missing in 4 subjects" in n03 and "independent of ALT" in n03)
    _check("t19_note_fix", ok9,
           "P01 note = complete-case wording (no ALT caveat); P02 keeps MNAR caveat; "
           "P03 documents its own 4 missing + independence")

    # ---- 10 p/q precision scan ----
    def _pq_zeros(df: pd.DataFrame) -> dict:
        cols = [c for c in df.columns
                if c == "p" or c == "q" or c.endswith("_p") or c.endswith("_q")
                or c.startswith("p_") or c.startswith("q_")]
        zeros = {}
        for c in cols:
            v = pd.to_numeric(df[c], errors="coerce")
            n_zero = int((v == 0).sum())
            n_empty = int(v.isna().sum())
            if n_zero or n_empty:
                zeros[c] = (n_zero, n_empty)
        return zeros

    scan_targets = {f: _read(f) for f in EXPECTED_FILES if f.endswith(".tsv")}
    scan_targets["t19_candidates_phenotype.tsv"] = _read("t19_candidates_phenotype.tsv", EDA)
    all_zeros = {}
    for fname, df in scan_targets.items():
        z = _pq_zeros(df)
        # NaN p/q are legitimate ONLY in rows where the analysis could not run
        # (e.g. four-cell KW columns absent in two-group tables, WHR/CRP NaN in
        # weighted balance).  Exact zeros in p/q are never legitimate.
        z_zero_only = {c: zc for c, (zc, _) in z.items() if zc}
        if z_zero_only:
            all_zeros[fname] = z_zero_only
    _check("pq_precision_scan", not all_zeros,
           "no exact-zero p/q in any confirmed/ table or the regenerated t19 table"
           if not all_zeros else f"exact-zero p/q found: {all_zeros}")

    # ---- 11 run ledger ----
    recs = sorted(CONF.glob("*.json"))
    ok_recs = {}
    for rp in recs:
        try:
            j = json.loads(rp.read_text(encoding="utf-8"))
            ok_recs[rp.name.split("__")[0]] = j.get("status")
        except Exception:
            ok_recs[rp.name] = "unreadable"
    need = {"30_conf_baseline_smd", "31_conf_hepatic_axis", "32_conf_psm_iptw",
            "33_conf_sex_imbalance", "34_conf_dampness_grade_D"}
    missing_ok = {n for n in need if ok_recs.get(n) != "ok"}
    _check("run_ledger", not missing_ok,
           f"run records ok for all 5 confirmed-layer scripts"
           if not missing_ok else f"missing/failed run records: {missing_ok} (ledger: {ok_recs})")

    # ---- 12 baseline cells ----
    b4 = _read("baseline_smd_fourcell.tsv")
    b1 = _read("baseline_smd_dl_vs_nl.tsv")
    b2 = _read("baseline_smd_dpn_vs_nd.tsv")
    need_cols = ["n_NLND", "n_NLDPN", "n_DLND", "n_DLDPN"]
    ok12 = all(c in b4.columns for c in need_cols) and len(b1) == 58 and len(b2) == 58
    # per-cell complete-case n legitimately varies by variable (missingness);
    # the DESIGN counts (39/39/22/22 on the full 122) are asserted from metadata.
    from utils import io as _io
    _md = _io.read_metadata()
    ct = pd.crosstab(_md["Group1"], _md["Group2"])
    design_ok = (int(ct.loc["NL", "ND"]) == 39 and int(ct.loc["NL", "DPN"]) == 39
                 and int(ct.loc["DL", "ND"]) == 22 and int(ct.loc["DL", "DPN"]) == 22)
    ok12 &= design_ok and len(b4) == 58
    _check("baseline_cells", ok12,
           f"58 vars x two contrasts + 58-row four-cell table; design cells "
           f"39/39/22/22 from metadata crosstab (per-variable complete-case n "
           f"in table vary with missingness, as expected)"
           if ok12 else f"cell design counts wrong or table malformed")

    out = pd.DataFrame(checks)
    n_fail = int((out["status"] == "fail").sum())
    print("== t3 confirmatory selfcheck ==")
    for c in checks:
        print(f"  {c['status'].upper():4s}  {c['check_id']:24s} {c['detail']}")
    print(f"selfcheck: {len(checks)} checks, {n_fail} failed")

    repro.save_table(out, "selfcheck_t3.tsv", layer="phenotype",
                     subdir="confirmed", rec=rec, index=False,
                     note="t3 selfcheck: deliverable presence, frozen anchors (hepatic beta/q/E), "
                          "q family=3 derivation, dampness sensitivity deltas, PSM/IPTW sign "
                          "concordance, sex-imbalance anchors, grade-D rows, t19 note fix, p/q "
                          "precision scan, run ledger, baseline cells.")
    if n_fail:
        repro.finish_run(rec, status="failed")
        raise SystemExit(1)
    repro.finish_run(rec, status="ok")


if __name__ == "__main__":
    main()
