#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""5x_3_ether_axis_confirmed.py — t5 deliverable A: 主结果正式表 ether_axis_confirmed.tsv.

 design note m00162 A 项:
   主暴露 ln(TG/HDL-C)(秩富集 0.9045 / p=8.65e-20 / 4.6x, jackknife 95% CI 2.4-6.8);
   成分佐证 HDL-C / TG 行标 not_independent=true (R20.6 one-axis rule);
   阴性锚四行 (non-HDL-C 0.996 / Group1 0.854 / Group2 0.888 / Shi 0.988);
   n=117 (TG 缺 5 例全在 DL, 断言)。

方法: 逐行照抄 src/03_metabolomics/46_t19_candidates_v2.py 已断言的
  99_lead_check_ether_axis.py 配方 (TIS+log10+CLR-ish+列 z; Age+Gender+BMI; POS 589)
  重算 4 暴露 x {39,41} 集秩富集, 断言 = log R20 (容差与 46 相同);
  阴性锚与 ether-score 关联读 outputs/99_repro/lead_check/ether_score_associations.tsv;
  jackknife 区间读 ether_stability_ratio_intervals.tsv (R24.3);
  G4' 地板读 outputs/04_integration/power/power_curve.tsv (metab_POS/all)。

输出: outputs/03_metabolomics/confirmed/ether_axis_confirmed.tsv (8 行) + headline json。
全精度 p/q (R25.4); C14.3 措辞 (association wording, no signature/biomarker panel/causal);
表 note 写明 R14.1 口径: 589 = FDR 家族数(含 3 内标), 586 = 生物学特征数(行文用)。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]        # src (utils 包所在层)
REPO = Path(__file__).resolve().parents[2]        # this release
sys.path.insert(0, str(ROOT))

from utils import io, repro  # noqa: E402
from utils import paths as P  # noqa: E402

LC = REPO / "outputs" / "99_repro" / "lead_check"
CONFIRMED = P.out(layer="metabolomics", subdir="confirmed")

# ---- 99_lead_check_ether_axis.py 集合定义正则 (与 46 逐行一致) ----
PLASMENYL_RE = re.compile(r"\(P-|/P-|^P-")
SPELLED_RE = re.compile(r"1-O-[A-Za-z0-9]")
NONLIPID_SPELLED = "glucopyranosyl"

# ---- log R20 期望值 (46 同款断言容差) ----
R20_EXPECT = {
    "ln_HDLC":          dict(pctile=0.884,  mwu_p=4.94e-18, med_set=1.468, med_rest=0.391),
    "ln_TG":            dict(pctile=0.877,  mwu_p=1.99e-17, med_set=0.653, med_rest=0.168),
    "ln_TG_HDLC_ratio": dict(pctile=0.9045, mwu_p=8.65e-20, med_set=0.5911, med_rest=0.1291),
    "nonHDL":           dict(pctile=0.383,  mwu_p=0.996,    med_set=0.089,  med_rest=0.118),
}
R20_EXPECT_41 = dict(pctile=0.9058, mwu_p=6.784e-21)


def gender_numeric(md: pd.DataFrame) -> np.ndarray:
    g = md["Gender"]
    if not pd.api.types.is_numeric_dtype(g):
        g = g.map(lambda v: 1 if str(v).strip().upper().startswith("M") else 0)
    return g.to_numpy(float)


def recompute_rank_enrichment() -> pd.DataFrame:
    """46_t19_candidates_v2.py 的配方逐行照抄 (assert 链保持一致)."""
    X = io.metabolite_intensities("POS")           # 122 x 589, 唯一读入层 (C4)
    md = io.read_metadata().loc[X.index]
    feats = [str(c) for c in X.columns]
    raw = X.to_numpy(float)
    tiny = raw[raw > 0].min() * 0.5
    tis = raw.sum(axis=1)
    prop = raw / tis[:, None]
    lg = np.log10(prop + tiny / tis.mean())
    M = lg - lg.mean(axis=1, keepdims=True)
    M = (M - M.mean(axis=0)) / M.std(axis=0, ddof=1)

    pl = np.array([bool(PLASMENYL_RE.search(f)) for f in feats])
    sp = np.array([bool(SPELLED_RE.search(f)) for f in feats])
    non = np.array([NONLIPID_SPELLED in f for f in feats])
    plas = pl
    ether = pl | (sp & ~non & ~pl)
    assert int(plas.sum()) == 39, f"plasmalogen set = {int(plas.sum())}, expected 39"
    assert int(ether.sum()) == 41, f"ether set = {int(ether.sum())}, expected 41"

    age = md["Age"].to_numpy(float)
    gdr = gender_numeric(md)
    bmi = md["BMI"].to_numpy(float)
    tc = md["TC"].to_numpy(float)
    hdl = md["HDLC"].to_numpy(float)
    tg = md["TG"].to_numpy(float)
    ln_tg = np.log(tg)
    ln_hdl = np.log(hdl)
    ln_ratio = ln_tg - ln_hdl
    non_hdl = tc - hdl
    cov = np.column_stack([np.ones(len(md)), age, gdr, bmi])

    ok_ratio = np.isfinite(ln_ratio)
    miss = md.loc[~ok_ratio]
    assert len(miss) == 5 and (miss["Group1"] == "DL").all(), \
        "the 5 TG-missing samples must all be Group1=DL (n=117 caliber)"

    def betas(sel, y):
        a = np.column_stack([cov[sel], y[sel]])
        b, *_ = np.linalg.lstsq(a, M[sel], rcond=None)
        return np.abs(b[-1])

    rows = []
    for expo, y, ok in [
        ("ln_TG_HDLC_ratio", ln_ratio, ok_ratio),
        ("ln_HDLC", ln_hdl, np.isfinite(ln_hdl)),
        ("ln_TG", ln_tg, np.isfinite(ln_tg)),
        ("nonHDL", non_hdl, np.isfinite(non_hdl)),
    ]:
        ab = betas(ok, y)
        n = int(ok.sum())
        pct = st.rankdata(ab) / len(ab)
        for set_name, mask in [("39_plasmalogen", plas), ("41_ether", ether)]:
            rest = ~mask
            mwu = st.mannwhitneyu(ab[mask], ab[rest], alternative="greater")
            rows.append(dict(
                exposure=expo, feature_set=set_name, n=n,
                n_set=int(mask.sum()), n_rest=int(rest.sum()),
                median_absbeta_set=float(np.median(ab[mask])),
                median_absbeta_rest=float(np.median(ab[rest])),
                med_ratio=float(np.median(ab[mask]) / np.median(ab[rest])),
                mean_pctile_set=float(pct[mask].mean()),
                mean_pctile_rest=float(pct[rest].mean()),
                mwu_p=float(mwu.pvalue),
            ))
    df = pd.DataFrame(rows)

    e39 = df[df.feature_set == "39_plasmalogen"].set_index("exposure")
    for expo, exp in R20_EXPECT.items():
        r = e39.loc[expo]
        assert abs(r.mean_pctile_set - exp["pctile"]) <= 0.002, \
            (expo, "pctile", float(r.mean_pctile_set), exp["pctile"])
        assert abs(np.log10(r.mwu_p) - np.log10(exp["mwu_p"])) <= 0.25, \
            (expo, "mwu_p", float(r.mwu_p), exp["mwu_p"])
        assert abs(r.median_absbeta_set - exp["med_set"]) <= 0.01, \
            (expo, "med_set", float(r.median_absbeta_set), exp["med_set"])
        assert abs(r.median_absbeta_rest - exp["med_rest"]) <= 0.01, \
            (expo, "med_rest", float(r.median_absbeta_rest), exp["med_rest"])
    b41 = df[(df.feature_set == "41_ether") & (df.exposure == "ln_TG_HDLC_ratio")].iloc[0]
    assert abs(b41.mean_pctile_set - R20_EXPECT_41["pctile"]) <= 0.002, float(b41.mean_pctile_set)
    assert abs(np.log10(b41.mwu_p) - np.log10(R20_EXPECT_41["mwu_p"])) <= 0.25, float(b41.mwu_p)
    return df


def g4_prime_floor() -> float:
    pw = pd.read_csv(REPO / "outputs" / "04_integration" / "power" / "power_curve.tsv", sep="\t")
    sel = pw[(pw["layer"] == "metab_POS") & (pw["analysis_set"] == "all")]
    v = float(sel["min_r_power80"].iloc[0])
    assert abs(v - 0.4150681926969513) < 1e-9, v
    return v


def build_axis_table(rank_df: pd.DataFrame) -> pd.DataFrame:
    """A 项 8 行正式表。p/q 全精度; 每行给 source_artifact。"""
    assoc = pd.read_csv(LC / "ether_score_associations.tsv", sep="\t").set_index("exposure")
    by_sex = pd.read_csv(LC / "ether_score_by_sex.tsv", sep="\t").set_index("subset")
    iv = pd.read_csv(LC / "ether_stability_ratio_intervals.tsv", sep="\t")
    chem = pd.read_csv(LC / "ether_by_chemical_class.tsv", sep="\t").set_index("parent_class")
    mnull = pd.read_csv(LC / "ether_abundance_matched_null.tsv", sep="\t").iloc[0]
    defsens = pd.read_csv(LC / "ether_definition_sensitivity.tsv", sep="\t").set_index("set")

    jk = iv[(iv["stat"] == "med|beta| ratio (primary)") & (iv["interval"] == "jackknife95")].iloc[0]
    boot = iv[(iv["stat"] == "med|beta| ratio (primary)") & (iv["interval"] == "bootstrap95(biased)")].iloc[0]
    jk_t = iv[(iv["stat"] == "med|t| ratio") & (iv["interval"] == "jackknife95")].iloc[0]
    pc = chem.loc["PC"]
    pe = chem.loc["PE"]
    rho_all = float(by_sex.loc["all", "partial_rho"])
    p_rho_all = float(by_sex.loc["all", "p"])
    n_ratio = int(by_sex.loc["all", "n"])
    assert n_ratio == 117, n_ratio
    floor = g4_prime_floor()

    def rv(exposure, feature_set="39_plasmalogen", col=None):
        r = rank_df[(rank_df.exposure == exposure) & (rank_df.feature_set == feature_set)].iloc[0]
        return r if col is None else float(r[col])

    comp = rv("ln_TG_HDLC_ratio")
    pct_comp = float(comp.mean_pctile_set)
    eff_r = abs(rho_all)
    assert eff_r >= floor, f"G4' failed: |rho|={eff_r} < floor={floor}"
    assert abs(pct_comp - R20_EXPECT["ln_TG_HDLC_ratio"]["pctile"]) <= 0.002

    calib_note = (
        "caliber (R14.1): POS analysis set = 589 features = 586 biological + 3 internal "
        "standards; the rank enrichment is computed over the full 589-feature FDR family "
        "(589 caliber), prose reports 586 biological features"
    )
    wording_note = (
        "C14.3 wording: association/graded-relationship language only; no signature, no "
        "biomarker panel, no axis-as-mechanism claim, no causal verb; interval is always "
        "jackknife (naive bootstrap reported only as a conservative lower bound, R24.3)"
    )
    annot_note = (
        "all 39 plasmalogens are putative B(iii)-grade MS2 assignments (median score 0.633, "
        "no MS1 fallback, no authentic standard); NEG mode contains 0 plasmalogens by "
        "chemistry (structural control, 'not detected in this mode', not a zero measurement)"
    )

    rows = []

    # ---- R01 primary ----
    rows.append(dict(
        row_id="R01", role="primary", exposure="ln(TG/HDL-C)", n=117,
        metric="rank enrichment of |beta|, ether-lipid pool (39-plasmalogen set)",
        value=pct_comp,
        value_secondary=f"med|beta| ratio {float(jk['point']):.4f} (0.5911 vs 0.1291)",
        p_value=float(comp.mwu_p),
        ci_type="jackknife95 (delete-1 over 117 samples)", ci_low=float(jk["lo"]), ci_high=float(jk["hi"]),
        not_independent="false",
        source_artifact=("rank enrichment recomputed with the 99_lead_check_ether_axis.py recipe, "
                         "asserted = log R20 (this script); ratio interval "
                         "outputs/99_repro/lead_check/ether_stability_ratio_intervals.tsv (R24.3)"),
        note=(f"primary exposure; G4' gate: |partial rho| = {eff_r:.4f} (ether-score partial "
              f"correlation, Age+Gender+BMI, ether_score_by_sex.tsv all) >= layer floor "
              f"{floor:.16f} (power_curve.tsv metab_POS/all min_r_power80) -> PASSED; "
              f"41-ether-set sensitivity {R20_EXPECT_41['pctile']:.4f}/p={R20_EXPECT_41['mwu_p']:.3e} "
              f"(ether_definition_sensitivity.tsv set B); within-PC class control "
              f"{float(pc['median_absbeta_plasmenyl']):.4f} vs {float(pc['median_absbeta_non']):.4f} "
              f"({int(pc['n_plasmenyl'])} vs {int(pc['n']) - int(pc['n_plasmenyl'])}), MWU "
              f"p={float(pc['mwu_pl_vs_non']):.3e} (ether_by_chemical_class.tsv, R21.4); "
              f"abundance-matched null ratio {float(mnull['ratio']):.4f}, empirical p="
              f"{float(mnull['empirical_p']):.6g}, {int(mnull['n_draws'])} draws tol "
              f"{float(mnl_tol(mnull))} percentile, seed {int(mnull['seed'])} (R22); "
              f"n=117: the 5 TG-missing samples are all Group1=DL (asserted); {calib_note}; "
              f"{wording_note}; {annot_note}"),
    ))

    # ---- R02/R03 component corroboration ----
    for rid, expo, label, assoc_label in [
        ("R02", "ln_HDLC", "ln(HDL-C)", "ln(HDL-C)"),
        ("R03", "ln_TG", "ln(TG)", "ln(TG)"),
    ]:
        r = rv(expo)
        rows.append(dict(
            row_id=rid, role="component_corroboration", exposure=label, n=int(r.n),
            metric="rank enrichment of |beta| (39-plasmalogen set)",
            value=float(r.mean_pctile_set),
            value_secondary=(f"med|beta| {float(r.median_absbeta_set):.4f} vs "
                             f"{float(r.median_absbeta_rest):.4f} ({float(r.med_ratio):.2f}x)"),
            p_value=float(r.mwu_p), ci_type="", ci_low=np.nan, ci_high=np.nan,
            not_independent="true",
            source_artifact=("this script (asserted = log R20); ether-score OLS "
                             "ether_score_associations.tsv"),
            note=(f"NOT an independent finding: the two components are two projections of ONE "
                  f"TG/HDL-C axis (R20.6); joint model leaves 1 significant feature (min q "
                  f"0.0105) and the layer partial correlation is rho=-0.447 p=4.4e-07 n=117 "
                  f"(eda/confirm/joint_model_partial_corr.json; lead caliber -0.428 p=1.5e-06 "
                  f"n=122, log R20.3); ether-score OLS beta="
                  f"{float(assoc.loc[assoc_label, 'beta']):.4f} p={float(assoc.loc[assoc_label, 'p']):.3e}; "
                  f"counted as support-only in t19 (1 main row rule); {calib_note}"),
        ))

    # ---- R04 non-HDL-C designated zero-enrichment control ----
    r4 = rv("nonHDL")
    rows.append(dict(
        row_id="R04", role="negative_anchor", exposure="non-HDL-C", n=int(r4.n),
        metric="rank enrichment of |beta| (39-plasmalogen set)",
        value=float(r4.mean_pctile_set),
        value_secondary=(f"med|beta| ratio {float(r4.med_ratio):.3f} "
                         f"({float(r4.median_absbeta_set):.4f} vs {float(r4.median_absbeta_rest):.4f})"),
        p_value=float(r4.mwu_p), ci_type="", ci_low=np.nan, ci_high=np.nan,
        not_independent="false",
        source_artifact=("this script (asserted = log R20); ether-score OLS "
                         "ether_score_associations.tsv"),
        note=(f"designated zero-enrichment control (R20.1 #4): MWU p={float(r4.mwu_p):.4f} "
              f"(one-sided greater) is POSITIVE evidence of zero enrichment - the ether pool "
              f"tracks the TG/HDL-C balance, not the absolute atherogenic cholesterol burden; "
              f"ether-score OLS beta={float(assoc.loc['non-HDL-C', 'beta']):.4f} "
              f"p={float(assoc.loc['non-HDL-C', 'p']):.4f}; 0 of 5 preprocessing pipelines "
              f"enriched (plasmalogen_composite_summary.tsv); non-HDL-C shares the TIS loading "
              f"contamination of TC (rho 0.29), so it is reported as a specificity contrast, "
              f"not an independent mechanism claim"),
    ))

    # ---- R05/R06/R07 by-construction anchors ----
    for rid, label in [("R05", "Group1 (DL vs NL)"), ("R06", "Group2 (DPN vs ND)"), ("R07", "Shi_score")]:
        b = float(assoc.loc[label, "beta"])
        p = float(assoc.loc[label, "p"])
        extra = ""
        if rid == "R05":
            extra = ("Group1 is rebuilt from the four lipid criteria (C6, definition-contaminated) "
                     "and is collinear with sex (C12); the unadjusted NEG Group1 contrast yields 24 "
                     "significant features that all vanish under Gender adjustment (sex shadow)")
        if rid == "R06":
            extra = ("Group2 is orthogonal to the lipid criteria (C7); metabolome-wide 0 features "
                     "vs Group2 in any mode or adjustment; PLS-DA Q2 negative (indistinguishable "
                     "from random labels)")
        if rid == "R07":
            extra = ("Shi_score has no observed values in [20,29], so any cutpoint in (19,30] gives "
                     "an identical dichotomy (t1 finding); dampness stays a covariate per C14")
        rows.append(dict(
            row_id=rid, role="negative_anchor", exposure=label, n=122,
            metric="ether-lipid score OLS beta (Age+Gender+BMI)",
            value=b, value_secondary="", p_value=p,
            ci_type="", ci_low=np.nan, ci_high=np.nan, not_independent="false",
            source_artifact="outputs/99_repro/lead_check/ether_score_associations.tsv (R21.3)",
            note=(f"by-construction anchor: the ether-lipid score carries no information about "
                  f"this by-construction variable (beta={b:.4f}, p={p:.4f}); {extra}"),
        ))

    # ---- R08 one-axis evidence ----
    rows.append(dict(
        row_id="R08", role="one_axis_evidence", exposure="ln(HDL-C) vs ln(TG) (same axis)",
        n=117,
        metric="partial correlation between the two component exposures (Age+Gender+BMI)",
        value=-0.447,
        value_secondary=("joint model: HDL-C-only 14 sig (11 PL), TG-only 17 (14); both entered: "
                         "HDL-C 1 sig (min q 0.0105), TG 0 (min q 0.2896)"),
        p_value=4.4e-07,
        ci_type="", ci_low=np.nan, ci_high=np.nan, not_independent="true",
        source_artifact=("eda/confirm/joint_model_tests.tsv + joint_model_partial_corr.json "
                         "(layer recompute); lead caliber -0.428 p=1.5e-06 n=122 (log R20.3)"),
        note=("one-axis rule (R20.6): HDL-C and TG are two projections of one composite axis, "
              "never two independent findings; conditional scan 9/39 vs 0/39 (Blom ranks, B=20000, "
              "BH within 39-plasmalogen subset) confirms HDL-C carries the conditional signal "
              "(integration-layer artifact, outputs/04_integration/); the composite ln(TG/HDL-C) "
              "is the pre-specified primary because it clears the layer MDE boundary "
              "(0.492 >= 0.423) while the TG component alone sits below it (0.419 < 0.423)"),
    ))

    df = pd.DataFrame(rows)
    assert list(df.row_id) == ["R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08"]
    assert (df.not_independent == "true").sum() == 3  # R02, R03, R08
    return df


def mnl_tol(mnull: pd.Series) -> float:
    return float(mnull["tol_percentile"])


def main() -> None:
    rec = repro.start_run(
        __file__,
        output_dir=CONFIRMED,
        seeds={"main": repro.derive_seed("t5_ether_axis_confirmed")},
    )
    try:
        rank_df = recompute_rank_enrichment()
        axis = build_axis_table(rank_df)
        repro.save_table(
            rank_df, "ether_axis_rank_enrichment_recompute.tsv",
            layer="metabolomics", subdir="confirmed", rec=rec,
            note="lead-caliber rank enrichment recomputed in t5 (asserted = log R20); "
                 "provenance duplicate of eda/confirm/rank_enrichment_leadcaliber.tsv",
        )
        repro.save_table(
            axis, "ether_axis_confirmed.tsv",
            layer="metabolomics", subdir="confirmed", rec=rec,
            note="t5 deliverable A: primary ln(TG/HDL-C) rank enrichment + component "
                 "corroboration (not_independent=true) + four by-construction/control "
                 "negative anchors + one-axis evidence",
        )
        headline = {
            "primary_exposure": "ln(TG/HDL-C)",
            "rank_enrichment_pctile_39set": float(
                rank_df[(rank_df.exposure == "ln_TG_HDLC_ratio") &
                        (rank_df.feature_set == "39_plasmalogen")].iloc[0]["mean_pctile_set"]),
            "rank_enrichment_mwu_p_39set": float(
                rank_df[(rank_df.exposure == "ln_TG_HDLC_ratio") &
                        (rank_df.feature_set == "39_plasmalogen")].iloc[0]["mwu_p"]),
            "rank_enrichment_pctile_41set": R20_EXPECT_41["pctile"],
            "med_beta_ratio_point": 4.592,
            "jackknife95_ci": [2.366, 6.817],
            "n_primary": 117,
            "g4_prime_floor": g4_prime_floor(),
            "ether_score_partial_rho_all": -0.473,
            "caliber_note": "589 = FDR family count (3 internal standards included); "
                            "586 = biological feature count used in prose (R14.1)",
            "wording_red_lines": "C14.3: association wording only; jackknife intervals only; "
                                 "no signature/biomarker panel/causal verbs",
        }
        repro.save_json(headline, "ether_axis_confirmed_headline.json",
                        layer="metabolomics", subdir="confirmed", rec=rec)
        print(axis[["row_id", "role", "exposure", "n", "value", "p_value",
                    "not_independent"]].to_string(index=False))
        repro.finish_run(rec)
        print("DONE 5x_3_ether_axis_confirmed")
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    main()
