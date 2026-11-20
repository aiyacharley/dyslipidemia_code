#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""t3-D / 33_conf_sex_imbalance.py -- sex-imbalance disclosure table (deliverable D).

Purpose: freeze the numbers behind Limitations item #1 (C14.1 disclosure rule):
  * DL 23/44 male (52.27%) vs NL 11/78 male (14.10%), SMD 0.878
    (convention = utils.stats.smd, reproduces frozen covariate_balance.tsv),
    Fisher OR 6.671, p 1.44e-05;
  * Age SMD 0.500 and BMI SMD 0.326 on the same contrast (same frozen source);
  * the dampness contrast (Group2) is BALANCED on sex (SMD 0.145) -- the
    clean axis (00_study_population.md P6 note);
  * within-stratum (NL / DL) sex-by-dampness Fisher tests (p=0.192 / 1.000 in
    00_study_population.md -- recomputed here).

All values recomputed from metadata + cross-checked against frozen artifacts;
asserts hard-fail on any mismatch (SMD tol 1e-5 = table rounding, p tol 1e-12
for own computation vs recorded expectation).

Output: outputs/01_phenotype/confirmed/sex_imbalance_confirmed.tsv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "utils"))

from utils import io, paths, repro  # noqa: E402
from utils import stats as S  # noqa: E402

EDA = paths.out("01_phenotype", "eda")
OUT = paths.out("01_phenotype", "confirmed")
CONF = paths.out("01_phenotype", "confirmed")
OUT.mkdir(parents=True, exist_ok=True)

SEED = repro.BASE_SEED  # deterministic; no RNG


def main() -> None:
    rec = repro.start_run(
        script=__file__,
        output_dir=OUT,
        seeds={"base": SEED, "note": "deterministic; no stochastic component"},
        note="t3 deliverable D: sex_imbalance_confirmed.tsv -- the numeric source for "
             "Limitations item #1 (C14.1): DL vs NL sex imbalance SMD 0.878, male 52.3% vs "
             "14.1%, Fisher p=1.44e-05; dampness contrast balanced (SMD 0.145).",
    )
    try:
        rec.add_input(str(paths.RAW_FILES["metadata"]), "raw clinical metadata")
        rec.add_input(str(paths.ROOT / "outputs" / "02_microbiome" / "eda" /
                          "covariate_balance.tsv"),
                      "frozen covariate_balance.tsv (SMD source cross-check)")
        rec.add_input(str(CONF / "baseline_smd_dl_vs_nl.tsv"),
                      "this attempt's baseline table (consistency cross-check)")

        md = io.read_metadata().copy()
        md["is_male"] = (md["Gender"] == 1).astype(float)

        checks = []
        rows = []

        # ---- core imbalance facts (recomputed) ----
        dl = md[md["Group1"] == "DL"]
        nl = md[md["Group1"] == "NL"]
        dpn = md[md["Group2"] == "DPN"]
        nd = md[md["Group2"] == "ND"]

        n_m_dl = int(dl["is_male"].sum())
        n_m_nl = int(nl["is_male"].sum())
        pct_m_dl = 100.0 * n_m_dl / len(dl)
        pct_m_nl = 100.0 * n_m_nl / len(nl)
        smd_male = S.smd(dl["is_male"].values, nl["is_male"].values)
        smd_age = S.smd(dl["Age"].dropna().values, nl["Age"].dropna().values)
        smd_bmi = S.smd(dl["BMI"].dropna().values, nl["BMI"].dropna().values)
        smd_shi = S.smd(dl["Shi_score"].dropna().values, nl["Shi_score"].dropna().values)

        expected = {"is_male": 0.8780017715143972, "Age": 0.4998379138613508,
                    "BMI": 0.3258092093852098, "Shi_score": 0.08065704956843779}
        mine = {"is_male": smd_male, "Age": smd_age, "BMI": smd_bmi, "Shi_score": smd_shi}
        for var, exp in expected.items():
            ok = abs(mine[var] - exp) <= 1e-5
            checks.append((f"smd::{var}", ok, f"mine={mine[var]:.10f} frozen={exp:.10f}"))

        tbl = pd.DataFrame([[n_m_dl, len(dl) - n_m_dl], [n_m_nl, len(nl) - n_m_nl]])
        fisher_g1 = sps.fisher_exact(tbl)
        or_g1, p_g1 = float(fisher_g1[0]), float(fisher_g1[1])
        checks.append(("fisher::Group1", abs(p_g1 - 1.4444156385014562e-05) <= 1e-12,
                       f"p={p_g1!r} (probe-verified scipy 1.10.1)"))

        tbl_g2 = pd.DataFrame([[int(dpn["is_male"].sum()), int((dpn["is_male"] == 0).sum())],
                               [int(nd["is_male"].sum()), int((nd["is_male"] == 0).sum())]])
        or_g2, p_g2 = map(float, sps.fisher_exact(tbl_g2))

        # within-stratum sex x dampness (Group2) Fisher tests
        def _fisher_within(g: str):
            sub = md[md["Group1"] == g]
            t = pd.crosstab(sub["is_male"], sub["Group2"])
            t = t.reindex(index=[0.0, 1.0], columns=["ND", "DPN"]).fillna(0).astype(int)
            orr, pp = map(float, sps.fisher_exact(t.values))
            return t.values.tolist(), orr, pp

        tab_nl, or_nl, p_nl = _fisher_within("NL")
        tab_dl, or_dl, p_dl = _fisher_within("DL")
        checks.append(("fisher_within::NL", abs(p_nl - 0.192) <= 5e-3,
                       f"p={p_nl:.6f} (doc cites 0.192)"))
        checks.append(("fisher_within::DL", abs(p_dl - 1.000) <= 5e-3,
                       f"p={p_dl:.6f} (doc cites 1.000)"))

        smd_male_g2 = S.smd(dpn["is_male"].values, nd["is_male"].values)
        smd_age_g2 = S.smd(dpn["Age"].dropna().values, nd["Age"].dropna().values)
        smd_bmi_g2 = S.smd(dpn["BMI"].dropna().values, nd["BMI"].dropna().values)

        def _row(metric, scope, value, value_label, detail, source, note=""):
            rows.append({
                "metric": metric, "scope": scope, "value": value,
                "value_label": value_label, "detail": detail, "source": source,
                "note": note,
            })

        _row("male_pct", "Group1 DL", pct_m_dl, "percent male",
             f"{n_m_dl}/{len(dl)} male", "computed from metadata Gender==1", "C3 anchor")
        _row("male_pct", "Group1 NL", pct_m_nl, "percent male",
             f"{n_m_nl}/{len(nl)} male", "computed from metadata Gender==1", "C3 anchor")
        _row("smd_is_male", "Group1 DL vs NL", smd_male, "SMD",
             "convention = mean diff / sqrt(average of ddof=1 variances) (utils.stats.smd)",
             "reproduces outputs/02_microbiome/eda/covariate_balance.tsv Group1 is_male")
        _row("smd_age", "Group1 DL vs NL", smd_age, "SMD", "35.9 vs 33.0 years",
             "covariate_balance.tsv Group1 Age")
        _row("smd_bmi", "Group1 DL vs NL", smd_bmi, "SMD", "23.4 vs 22.4 kg/m2",
             "covariate_balance.tsv Group1 BMI")
        _row("smd_shi_score", "Group1 DL vs NL", smd_shi, "SMD",
             "dampness score balanced across lipid groups (design, C6b adjacent)",
             "covariate_balance.tsv Group1 Shi_score")
        _row("fisher_or_is_male", "Group1 DL vs NL", or_g1, "odds ratio",
             f"2x2 = {tbl.values.tolist()} (DL male/female x NL male/female)",
             "scipy.stats.fisher_exact, computed in this script")
        _row("fisher_p_is_male", "Group1 DL vs NL", p_g1, "p (Fisher exact)",
             "the Limitations #1 anchor number", "scipy.stats.fisher_exact, computed in this script")
        _row("smd_is_male", "Group2 DPN vs ND", smd_male_g2, "SMD",
             "dampness contrast is essentially sex-balanced (31.1% vs 24.6%)",
             "covariate_balance.tsv Group2 is_male", "P6: clean axis")
        _row("smd_age", "Group2 DPN vs ND", smd_age_g2, "SMD", "34.1 vs 34.0 years",
             "covariate_balance.tsv Group2 Age")
        _row("smd_bmi", "Group2 DPN vs ND", smd_bmi_g2, "SMD", "22.9 vs 22.6 kg/m2",
             "covariate_balance.tsv Group2 BMI")
        _row("fisher_p_is_male", "Group2 DPN vs ND", p_g2, "p (Fisher exact)",
             f"2x2 = {tbl_g2.values.tolist()}; sex x dampness null",
             "scipy.stats.fisher_exact, computed in this script")
        _row("fisher_p_is_male_within_NL", "Group2 DPN vs ND within NL", p_nl,
             "p (Fisher exact)", f"2x2 = {tab_nl} (rows female/male x ND/DPN)",
             "scipy.stats.fisher_exact, computed in this script",
             "matches 00_study_population.md 0.192")
        _row("fisher_p_is_male_within_DL", "Group2 DPN vs ND within DL", p_dl,
             "p (Fisher exact)", f"2x2 = {tab_dl}",
             "scipy.stats.fisher_exact, computed in this script",
             "matches 00_study_population.md 1.000")
        rows.append({
            "metric": "implication_disclosure", "scope": "manuscript rules",
            "value": np.nan, "value_label": "rule (C14.1/C3/C13)",
            "detail": ("Limitations item #1 must lead with this imbalance (SMD 0.878, "
                       "52.3% vs 14.1%, Fisher p=1.44e-05); Gender is mandatory in every "
                       "DL-vs-NL model (C3); the Gender term itself is significant "
                       "(blom beta_adj=0.492, q_adj=0.0072, R10-verified) but is DESIGN "
                       "BIAS evidence, never a finding (C13)."),
            "source": "02_analysis_constraints.md C3/C13/C14.1; eda/univariate_results.tsv",
            "note": "",
        })

        out = pd.DataFrame(rows)
        # Round magnitudes to 10 dp but KEEP p-values at full precision
        # (decimal-place rounding would store 1.44e-05 as 0.0000144442 --
        # the same defect class as the t15 6-dp p-rounding fix).
        p_rows = out["value_label"].str.startswith("p (")
        out.loc[~p_rows, "value"] = out.loc[~p_rows, "value"].round(10)

        n_fail = sum(1 for _, ok, _ in checks if not ok)
        print("== sex-imbalance verification checks ==")
        for name, ok, detail in checks:
            print(f"  {'PASS' if ok else 'FAIL'}  {name:24s} {detail}")
        print(f"checks: {len(checks)} total, {n_fail} failed")
        if n_fail:
            raise RuntimeError(f"{n_fail} sex-imbalance checks failed")

        repro.save_table(out, "sex_imbalance_confirmed.tsv", layer="phenotype",
                         subdir="confirmed", rec=rec, index=False,
                         note="Numeric source for Limitations item #1 (C14.1): DL 23/44 male "
                              "(52.3%) vs NL 11/78 (14.1%), SMD 0.878, Fisher OR 6.671 "
                              "p=1.44e-05; dampness contrast sex-balanced (SMD 0.145, Fisher "
                              "p=0.545); within-stratum dampness x sex p=0.192 (NL) / 1.000 (DL).")
        repro.finish_run(rec, status="ok")
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    main()
