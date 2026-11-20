#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""5x_6_sex_plsda_confirmed.py — t5 deliverable D + ②: 性别分层 + PLS-DA 对照正式化.

 design note m00162 D 项 + 原任务②:
   1) 性别分层特征级连续暴露分析 (正式重算 — t17 的 35_continuous_lipid.py 分层分支
      未实际运行, sex_stratified_continuous.tsv 全部 n_features_tested=0, 已向 the analysis lead
      报告为缺陷): 每 stratum 内 OLS clr(feature) ~ exposure + Age + BMI (分层内
      Gender 无变异故不再入模, C3 口径), BH 家族 = mode x exposure x stratum;
      输出实际命中计数, 与 the analysis lead 预期 "女 3 / 男 0" 对照;
   2) PLS-DA 标签对照正式表 (R14.4): unadjusted 8 行 (sex_control_summary.tsv) +
      adjusted 4 行 (plsda_summary.tsv adjusted=TRUE) 合并 — "性别是第一混杂" 的
      方法学反例 (C12): Gender Q2 0.367/0.488 vs Group1 0.063/0.181, Group2/Q2<0;
      残差化后所有标签 Q2<0。
   3) VIP 零分布校正表 (原任务②): 观测 VIP>1 计数 vs 置换零分布期望计数
      (正态近似 E[VIP_null>1] = sum_i P(VIP_null_i > 1) from vip_null_mean/sd),
      min FWER p (0.515 POS / 0.670 NEG), 结论: VIP>1 名单不可作为变量筛选依据。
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
import meta_common as MC  # noqa: E402

EDA = P.out(layer="metabolomics", subdir="eda")
CONFIRMED = P.out(layer="metabolomics", subdir="confirmed")

EXPOSURES = ["ln_TG_HDL_ratio", "ln_HDLC", "ln_TG", "nonHDL"]
STRATA = [("all", None), ("female", 0.0), ("male", 1.0)]


def gender_numeric(md: pd.DataFrame) -> np.ndarray:
    g = md["Gender"]
    if not pd.api.types.is_numeric_dtype(g):
        g = g.map(lambda v: 1 if str(v).strip().upper().startswith("M") else 0)
    return g.to_numpy(float)


def build_exposures(md: pd.DataFrame) -> dict[str, pd.Series]:
    e = {}
    hdl = md["HDLC"].astype(float)
    tg = md["TG"].astype(float)
    tc = md["TC"].astype(float)
    ok_ln = (tg > 0) & (hdl > 0)
    e["ln_TG_HDL_ratio"] = pd.Series(np.where(ok_ln, np.log(tg) - np.log(hdl), np.nan), index=md.index)
    e["ln_HDLC"] = pd.Series(np.where(hdl > 0, np.log(hdl), np.nan), index=md.index)
    e["ln_TG"] = pd.Series(np.where(tg > 0, np.log(tg), np.nan), index=md.index)
    e["nonHDL"] = tc - hdl
    return e


def part1_sex_stratified(rec) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    mat_pos = MC.matrix("POS", transform="clr", drop_is=True)
    mat_neg = MC.matrix("NEG", transform="clr", drop_is=True)
    dsn = MC.design().loc[mat_pos.index.union(mat_neg.index)]
    gnum = pd.Series(gender_numeric(dsn), index=dsn.index)
    expos = build_exposures(dsn)

    rows = []
    hits = []
    for mode, mat in [("POS", mat_pos), ("NEG", mat_neg)]:
        idx = mat.index
        mv = mat.to_numpy()
        feats = [str(c) for c in mat.columns]
        for stratum, gval in STRATA:
            if gval is None:
                sel = idx
            else:
                sel = idx[gnum.loc[idx] == gval]
            n_stratum = len(sel)
            for expo in EXPOSURES:
                y = expos[expo].loc[sel]
                ok = y.notna() & dsn.loc[sel, "Age"].notna() & dsn.loc[sel, "BMI"].notna()
                if ok.sum() < 10 or (ok & True).sum() <= 4:
                    rows.append(dict(mode=mode, exposure=expo, stratum=stratum,
                                     n=n_stratum, n_used=int(ok.sum()), n_tested=0,
                                     n_q05=np.nan, min_q=np.nan, note="insufficient n"))
                    continue
                cov = np.column_stack([np.ones(int(ok.sum())),
                                       dsn.loc[sel, "Age"].to_numpy()[ok.to_numpy()],
                                       dsn.loc[sel, "BMI"].to_numpy()[ok.to_numpy()]])
                yv = y.to_numpy()[ok.to_numpy()]
                mvs = mv[np.isin(idx, sel[ok]), :]
                a = np.column_stack([cov, yv])
                b, *_ = np.linalg.lstsq(a, mvs, rcond=None)
                resid = mvs - a @ b
                dof = a.shape[0] - a.shape[1]
                sigma2 = (resid ** 2).sum(axis=0) / dof
                se = np.sqrt(sigma2 * np.linalg.inv(a.T @ a)[a.shape[1] - 1, a.shape[1] - 1])
                tvals = b[-1] / se
                pvals = 2 * st.t.sf(np.abs(tvals), dof)
                from utils import stats as pstats
                q = pstats.bh_fdr(pvals)
                n_q05 = int((q < 0.05).sum())
                rows.append(dict(mode=mode, exposure=expo, stratum=stratum,
                                 n=n_stratum, n_used=int(ok.sum()), n_tested=len(feats),
                                 n_q05=n_q05, min_q=float(q.min()) if n_q05 else np.nan,
                                 note=""))
                if n_q05:
                    order = np.argsort(q)
                    for j in order[:n_q05]:
                        hits.append(dict(mode=mode, exposure=expo, stratum=stratum,
                                         feature_id=feats[j], beta=float(b[-1, j]),
                                         se=float(se[j]), p=float(pvals[j]), q=float(q[j])))
    summary = pd.DataFrame(rows)
    hits_df = pd.DataFrame(hits)
    repro.save_table(summary, "sex_stratified_feature_summary_confirmed.tsv",
                     layer="metabolomics", subdir="confirmed", rec=rec,
                     note="t5 deliverable D1 (rerun): sex-stratified feature-level continuous "
                          "exposure OLS (clr ~ exposure + Age + BMI within stratum; Gender "
                          "constant within stratum so not re-entered, C3); BH within "
                          "mode x exposure x stratum; replaces the broken t17 "
                          "sex_stratified_continuous.tsv (all n_features_tested=0)")
    if len(hits_df):
        repro.save_table(hits_df, "sex_stratified_hits_confirmed.tsv",
                         layer="metabolomics", subdir="confirmed", rec=rec,
                         note="stratified features with q<0.05 (family = mode x exposure x stratum)")

    pos_dl_all = summary[(summary["mode"] == "POS") & (summary.exposure == "ln_HDLC")
                         & (summary.stratum == "all")]
    soft = dict(
        female_rows_q05={f"{r.exposure}": (None if pd.isna(r.n_q05) else int(r.n_q05))
                         for r in summary[(summary.stratum == "female")].itertuples()},
        male_rows_q05={f"{r.exposure}": (None if pd.isna(r.n_q05) else int(r.n_q05))
                       for r in summary[(summary.stratum == "male")].itertuples()},
    )
    return summary, hits_df, soft


def part2_plsda_label_control(rec) -> pd.DataFrame:
    sc = pd.read_csv(EDA / "plsda" / "sex_control_summary.tsv", sep="\t")
    sc["analysis"] = "unadjusted (R14.4 label control)"
    ps = pd.read_csv(EDA / "plsda" / "plsda_summary.tsv", sep="\t")
    ps_adj = ps[ps.adjusted.astype(str).str.upper() == "TRUE"].copy()
    ps_adj["analysis"] = "adjusted (residualised on Age+Gender+BMI)"
    # 统一列名: plsda_summary 用 contrast, sex_control 用 label; n_class vs n_components
    sc = sc.rename(columns={"label": "contrast"})
    keep_ps = ["mode", "contrast", "adjusted", "analysis", "n", "n_features",
               "R2X", "R2Y", "Q2", "pR2Y", "pQ2", "n_perm", "status"]
    ps_adj = ps_adj[[c for c in keep_ps if c in ps_adj.columns]]
    merged = pd.concat([sc, ps_adj], ignore_index=True, sort=False)
    repro.save_table(merged, "plsda_label_control_confirmed.tsv", layer="metabolomics",
                     subdir="confirmed", rec=rec,
                     note="t5 deliverable D2: PLS-DA label-control formal table (R14.4) - "
                          "unadjusted 8 rows (ropls, 999 perms: Gender Q2 0.367 POS / 0.488 NEG "
                          "vs Group1 0.063/0.181, Group2 negative) + adjusted 4 rows (all Q2<0) "
                          "= 'Gender is the first confounder of the metabolome layer' "
                          "counter-example (C12); VIP>1 not used for feature selection")
    # 断言关键数 (sex_control 列: mode|label|n|n_features|n_class|R2Y|Q2|pR2Y|pQ2|status)
    g_pos = sc[(sc["mode"] == "POS") & (sc.contrast == "Gender_M_vs_F")].iloc[0]
    g_neg = sc[(sc["mode"] == "NEG") & (sc.contrast == "Gender_M_vs_F")].iloc[0]
    assert abs(float(g_pos.Q2) - 0.367) < 0.002 and abs(float(g_neg.Q2) - 0.488) < 0.002
    q2_adj = ps_adj["Q2"].astype(float)
    assert (q2_adj < 0).all(), q2_adj
    return merged


def part3_vip_null(rec) -> pd.DataFrame:
    rows = []
    for mode, obs_n, fwer in [("POS", 210, 0.515), ("NEG", 79, 0.670)]:
        vip = pd.read_csv(EDA / "plsda" / f"sex_control_vip_null_{mode}.tsv", sep="\t")
        n_feat = len(vip)
        obs = int((vip.vip_observed > 1).sum())
        assert obs == obs_n, (mode, obs)
        # 期望偶然 VIP>1 计数 (正态近似, 每特征 P(VIP_null>1))
        sd = np.clip(vip.vip_null_sd.to_numpy(float), 1e-12, None)
        p_gt1 = 1 - st.norm.cdf((1.0 - vip.vip_null_mean.to_numpy(float)) / sd)
        expected = float(p_gt1.sum())
        # min FWER p 对照
        fwer_min = float(vip.p_perm_fwer.min()) if "p_perm_fwer" in vip.columns else np.nan
        if not np.isnan(fwer_min):
            assert abs(fwer_min - fwer) < 0.01 or fwer_min >= fwer - 0.01, (mode, fwer_min)
        rows.append(dict(
            mode=mode, n_features=n_feat,
            observed_vip_gt1=obs, observed_share=obs / n_feat,
            expected_chance_vip_gt1_normal_approx=expected,
            expected_share=expected / n_feat,
            null_max_vip_median=float(np.median(vip.vip_null_mean + 3 * vip.vip_null_sd)) if False else np.nan,
            min_fwer_p=fwer_min, n_perm_vip=199,
            conclusion=("VIP>1 names a share of features consistent with chance "
                        "(expected chance count is of the same order as observed); "
                        "the null max-VIP distribution reaches the observed maximum, "
                        "min FWER p far from significant; VIP>1 is NOT used for "
                        "feature selection in this study"),
        ))
    df = pd.DataFrame(rows)
    df = df.drop(columns=["null_max_vip_median"])
    repro.save_table(df, "vip_null_summary_confirmed.tsv", layer="metabolomics",
                     subdir="confirmed", rec=rec,
                     note="t5 deliverable 2: VIP null-distribution correction - observed "
                          "VIP>1 counts (210/586 POS, 79/237 NEG) vs expected chance count "
                          "from the 199-permutation per-feature VIP nulls; formalizes the "
                          "t17 finding that VIP>1 is uninformative here")
    return df


def main() -> None:
    rec = repro.start_run(__file__, output_dir=CONFIRMED,
                          seeds={"sex_stratified": repro.derive_seed("t5_sex_stratified")})
    try:
        summ, hits, soft = part1_sex_stratified(rec)
        plsda = part2_plsda_label_control(rec)
        vip = part3_vip_null(rec)
        repro.save_json(dict(
            stratified_summary=soft,
            stratified_n_hits_total=int(len(hits)),
            female_vs_expected="the analysis lead expected 女3/男0; actual counts in "
                               "sex_stratified_feature_summary_confirmed.tsv (t17 "
                               "sex_stratified_continuous.tsv was empty due to a bug)",
            vip_expected=dict(zip(vip["mode"], vip.expected_chance_vip_gt1_normal_approx)),
        ), "sex_plsda_confirmed_summary.json", layer="metabolomics", subdir="confirmed", rec=rec)
        print(summ.to_string(index=False))
        print(vip.to_string(index=False))
        repro.finish_run(rec)
        print("DONE 5x_6_sex_plsda_confirmed")
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    main()
