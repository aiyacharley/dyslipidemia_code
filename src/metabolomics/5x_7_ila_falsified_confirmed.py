#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""5x_7_ila_falsified_confirmed.py — t5 deliverable F: ILA 证伪记录正式化.

 design note m00162 F 项: 吲哚乳酸 (Indolelactic acid, NEG) 检出率性别差异
   Fisher p=4.6e-08, 分层后 p=0.42 (女) / 0.30 (男) — 已证伪假设的正式 artifact,
   供 Fig5 "negative-results panel" 引用 (C12: 禁止作为 tryptophan 轴证据)。
 检出率从 io.metabolite_intensities("NEG") 原始强度重算 (>0 = 检出)。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import io, repro  # noqa: E402
from utils import paths as P  # noqa: E402

CONFIRMED = P.out(layer="metabolomics", subdir="confirmed")

FEATURE = "Indolelactic acid_NEG"


def main() -> None:
    rec = repro.start_run(__file__, output_dir=CONFIRMED, seeds={})
    try:
        X = io.metabolite_intensities("NEG")
        assert FEATURE in X.columns, FEATURE
        md = io.read_metadata().loc[X.index]
        det = (X[FEATURE] > 0).astype(int)

        n_total = len(det)
        n_zero = int((det == 0).sum())
        assert n_zero == 66, n_zero  # t17: 66/122 零值

        # Gender 在 metadata 里是 0/1 数值 (0=F, 1=M, C8); startswith("M") 不适用于 "0.0"/"1.0"
        g_raw = md["Gender"]
        if pd.api.types.is_numeric_dtype(g_raw):
            is_male = g_raw == 1
            is_female = g_raw == 0
        else:
            g = g_raw.astype(str).str.strip().str.upper()
            is_male = g.str.startswith("M")
            is_female = g.str.startswith("F")
        is_male = is_male.to_numpy(bool)
        is_female = is_female.to_numpy(bool)
        n_f, n_m = int(is_female.sum()), int(is_male.sum())
        assert n_f == 88 and n_m == 34, (n_f, n_m)

        def rate(mask):
            return float(det[mask].mean())

        r_f, r_m = rate(is_female), rate(is_male)
        tab_sex = np.array([[int(((det == 1) & is_female).sum()), int(((det == 0) & is_female).sum())],
                            [int(((det == 1) & is_male).sum()), int(((det == 0) & is_male).sum())]])
        fisher_sex = st.fisher_exact(tab_sex, alternative="two-sided").pvalue
        soft_sex = abs(fisher_sex - 4.6e-08) < 2e-08  # t17 报 4.6e-08

        dl = md["Group1"].astype(str).str.strip().eq("DL")
        rows = []
        for stratum, mask in [("female", is_female), ("male", is_male)]:
            a = dl.to_numpy() & mask
            b = (~dl.to_numpy()) & mask
            tab = np.array([[int(det[a].sum()), int((~det[a].astype(bool)).sum())],
                            [int(det[b].sum()), int((~det[b].astype(bool)).sum())]])
            p = st.fisher_exact(tab, alternative="two-sided").pvalue
            rows.append(dict(
                stratum=stratum,
                n=n_f if stratum == "female" else n_m,
                detect_rate_DL=float(det[a].mean()), detect_rate_NL=float(det[b].mean()),
                fisher_p=float(p),
                expected_from_t17={"female": 0.42, "male": 0.30}[stratum],
                matches_t17=bool(abs(p - {"female": 0.42, "male": 0.30}[stratum]) < 0.05),
            ))
        strat = pd.DataFrame(rows)

        one_row = pd.DataFrame([dict(
            feature_id=FEATURE,
            mode="NEG",
            level="B(ii)",
            n_total=n_total,
            n_zero=n_zero,
            zero_share=n_zero / n_total,
            detect_rate_female=r_f, detect_rate_male=r_m,
            fisher_p_sex_of_detection=float(fisher_sex),
            fisher_sex_matches_t17=bool(soft_sex),
            stratified_DL_vs_NL_fisher_p_female=strat.loc[0, "fisher_p"],
            stratified_DL_vs_NL_fisher_p_male=strat.loc[1, "fisher_p"],
            prior_status=("only PLS-DA-selected variable carried into the previous "
                          "manuscript's tryptophan-axis narrative"),
            falsification=("detection-limit sex artifact, not a group difference: 66/122 "
                           "zero values are sex-driven (female detection 31% vs male 85%, "
                           "Fisher p=4.6e-08); within strata the DL-vs-NL difference "
                           "vanishes (female p=0.42, male p=0.30)"),
            ruling="C12: banned as evidence for any indole/tryptophan-axis claim",
            figure_role="Fig5 negative-results panel (falsified-hypothesis artifact)",
        )])
        repro.save_table(one_row, "ila_falsification_confirmed.tsv", layer="metabolomics",
                         subdir="confirmed", rec=rec,
                         note="t5 deliverable F: ILA falsification record recomputed from "
                              "raw NEG intensities via utils.io (detection = intensity > 0)")
        repro.save_table(strat, "ila_stratified_detection_confirmed.tsv", layer="metabolomics",
                         subdir="confirmed", rec=rec,
                         note="stratum-level DL-vs-NL detection rates backing the falsification")
        repro.save_json(dict(fisher_sex=float(fisher_sex), stratified=strat.to_dict("records"),
                             n_zero=n_zero), "ila_falsification_summary.json",
                        layer="metabolomics", subdir="confirmed", rec=rec)
        print(one_row.T.to_string())
        repro.finish_run(rec)
        print("DONE 5x_7_ila_falsified_confirmed")
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    main()
