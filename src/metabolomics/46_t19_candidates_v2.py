#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""46_t19_candidates_v2.py — t19 代谢组候选表 v2：按 lead 口径（R20/R21/R22/R24）重定基。

背景：42_t19_candidates.py 产出 8 行分析员口径表（层内逐特征复算，rank_enrichment_by_exposure.tsv）。
队长 m00042/m00206 指令：候选表重定基为 lead-verification 口径——
  R20 秩富集（lead 的 4 行只存在于 04_lead_verification_log.md L563-611 正文，从未落盘为 tsv）
  R21 ether-score OLS（ether_score_associations.tsv / ether_score_by_sex.tsv）+ 化学类别内对照
      （ether_by_chemical_class.tsv）+ 醚脂定义敏感性（ether_definition_sensitivity.tsv）
  R22 丰度配平零分布（ether_abundance_matched_null.tsv / ether_abundance_confound.tsv）
  R24 稳定性（ether_stability_leave_one_out_summary.tsv / ether_stability_splithalf_summary.tsv /
      ether_stability_ratio_intervals.tsv）

本脚本做两件事：
  1) 按 99_lead_check_ether_axis.py 的配方逐行照抄（TIS+log10+CLR-ish+列 z；Age+Gender+BMI），
     重算 4 暴露 × 39/41 两套集合的秩富集，断言与 log R20 数值一致
     （百分位 tol 0.002、log10(p) tol 0.25、中位|β| tol 0.01）后存
     eda/confirm/rank_enrichment_leadcaliber.tsv —— 补齐 lead 未落盘的 provenance 缺口；
  2) 产出 15 行候选表 M01–M15（42 的 38 列 PHENO_COLUMNS + not_independent + row_type 追加表尾），
     断言行数=15、proceed=True 恰 1 行（M01 primary），覆盖 eda/confirm/t19_candidates_metabolomics.tsv。

行结构（队长 m00206）：
  M01 primary          ln(TG/HDL-C)            A 级，G4' 通过（|ρ|=0.473 ≥ 0.415），proceed=True
  M02/M03 candidate    ln(HDLC) / ln(TG)       B 级组分佐证（not_independent=TRUE）
  M04/M05 candidate    TC / LDLC               D 级出局（TIS/上样量污染）
  M06  negative_anchor Group1 (DL vs NL)       E 级（定义污染 + 性别影子，方法学反例）
  M07/M08 negative_anchor Group2 / Shi_score   D 级湿证阴性锚点（C14.2）
  M09  negative_anchor non-HDL-C 对照          D 级（轴特异性硬阴性）
  M10–M15 support      丰度配平/PC 类别内/LOO/拆半/jackknife 区间/定义敏感性   A 级支撑证据
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]        # src（utils 包所在层）
REPO = Path(__file__).resolve().parents[2]        # this release（数据与输出的锚）
sys.path.insert(0, str(ROOT))

from utils import io, repro  # noqa: E402
from utils import paths as P  # noqa: E402

LC = REPO / "outputs" / "99_repro" / "lead_check"
CONFIRM = P.out(layer="metabolomics", subdir="eda/confirm")

# ---- 99_lead_check_ether_axis.py 的集合定义正则，逐行照抄 ----
PLASMENYL_RE = re.compile(r"\(P-|/P-|^P-")
SPELLED_RE = re.compile(r"1-O-[A-Za-z0-9]")
NONLIPID_SPELLED = "glucopyranosyl"

# ---- 04_lead_verification_log.md R20（L563-611）期望值：39 缩醛磷脂集 ----
R20_EXPECT = {
    "ln_HDLC":          dict(pctile=0.884,  mwu_p=4.94e-18, med_set=1.468, med_rest=0.391),
    "ln_TG":            dict(pctile=0.877,  mwu_p=1.99e-17, med_set=0.653, med_rest=0.168),
    "ln_TG_HDLC_ratio": dict(pctile=0.9045, mwu_p=8.65e-20, med_set=0.5911, med_rest=0.1291),
    "nonHDL":           dict(pctile=0.383,  mwu_p=0.996,    med_set=0.089,  med_rest=0.118),
}
# ether_definition_sensitivity.tsv B 行（41 醚脂集，ln(TG/HDL-C)）
R20_EXPECT_41 = dict(pctile=0.9058, mwu_p=6.784e-21)

PHENO_COLUMNS = [
    "candidate_id", "hypothesis", "axis", "exposure", "outcome", "n",
    "effect_unadj_delta", "effect_r", "p_unadj", "beta_adj",
    "ci_low_adj", "ci_high_adj", "q_adj",
    "G1", "G1_reason", "G2", "G2_reason", "G3", "G3_reason",
    "G4", "G4_reason", "G5", "G5_reason",
    "gates_passed_all", "grade_t15", "proceed", "eliminate_reason", "caveat",
    "mde_g", "mde_delta", "mde_r", "observed_over_mde", "power_at_observed", "mde_basis",
    "G4_prime", "G4_prime_reason", "section_if_supported", "note",
]
EXTRA_COLUMNS = ["not_independent", "row_type"]  # v2 追加列（置于表尾，前 38 列与 42 兼容）


# ---------- MDE / power 助手（与 42_t19_candidates.py 完全同式） ----------

def mde_partial_r(n, n_covariates=3, alpha=0.05, power=0.80):
    if n is None or not np.isfinite(n) or (n - 3 - n_covariates) < 2:
        return np.nan
    z_a = st.norm.ppf(1 - alpha / 2)
    z_b = st.norm.ppf(power)
    return float(np.tanh((z_a + z_b) / np.sqrt(n - 3 - n_covariates)))


def power_partial_r(n, r, n_covariates=3, alpha=0.05):
    if r is None or not np.isfinite(r) or n is None or not np.isfinite(n):
        return np.nan
    r = min(abs(float(r)), 0.999999)
    z = np.arctanh(r) * np.sqrt(n - 3 - n_covariates)
    z_a = st.norm.ppf(1 - alpha / 2)
    return float(st.norm.cdf(z - z_a) + st.norm.cdf(-z - z_a))


def g4_prime_floor():
    pw = pd.read_csv(REPO / "outputs" / "04_integration" / "power" / "power_curve.tsv", sep="\t")
    sel = pw[(pw["layer"] == "metab_POS") & (pw["analysis_set"] == "all")]
    v = float(sel["min_r_power80"].iloc[0])
    assert abs(v - 0.4150681926969513) < 1e-9, v
    return v


def blank_row(**kw):
    r = {c: np.nan for c in PHENO_COLUMNS}
    r["not_independent"] = "false"
    r["row_type"] = "candidate"
    r.update(kw)
    return r


def _gender_numeric(md):
    g = md["Gender"]
    if not pd.api.types.is_numeric_dtype(g):
        g = g.map(lambda v: 1 if str(v).strip().upper().startswith("M") else 0)
    return g.to_numpy(float)


# ---------- 1) lead 口径秩富集复算（ether_axis 配方逐行照抄） ----------

def recompute_rank_enrichment():
    X = io.metabolite_intensities("POS")  # 122 x 589（唯一读入层）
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
    plas = pl                                # 39 缩醛磷脂
    ether = pl | (sp & ~non & ~pl)           # 41 醚脂（39 + 2 个真烷基醚 1-O-，糖苷被排除）
    assert int(plas.sum()) == 39, f"plasmalogen set = {int(plas.sum())}, expected 39"
    assert int(ether.sum()) == 41, f"ether set = {int(ether.sum())}, expected 41"

    age = md["Age"].to_numpy(float)
    gdr = _gender_numeric(md)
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
        sel = ok
        ab = betas(sel, y)
        n = int(sel.sum())
        pct = st.rankdata(ab) / len(ab)  # percentile over FEATURES (589), not samples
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

    # --- 断言：与 log R20 一致 ---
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

    df["r20_match"] = True
    df["provenance"] = (
        "recomputed by src/03_metabolomics/46_t19_candidates_v2.py with the "
        "99_lead_check_ether_axis.py recipe (TIS+log10+CLR-ish+column z; Age+Gender+BMI; "
        "POS 589 features; 39 plasmenyl set \\(P-|/P-|^P-, 41 ether set adds spelled 1-O- "
        "alkyl ethers excluding the glucopyranosyl glycoside); asserted equal to "
        "04_lead_verification_log.md R20 (percentile tol 0.002, log10-p tol 0.25, "
        "median|beta| tol 0.01); closes the provenance gap: the lead's R20 rank table "
        "existed only in the verification log and was never saved as a tsv"
    )
    return df


# ---------- 2) lead_check / 层内源表读取 ----------

def load_sources():
    s = {}
    s["assoc"] = pd.read_csv(LC / "ether_score_associations.tsv", sep="\t").set_index("exposure")
    s["by_sex"] = pd.read_csv(LC / "ether_score_by_sex.tsv", sep="\t").set_index("subset")
    s["ratio_iv"] = pd.read_csv(LC / "ether_stability_ratio_intervals.tsv", sep="\t")
    s["loo"] = pd.read_csv(LC / "ether_stability_leave_one_out_summary.tsv", sep="\t").set_index("metric")
    s["split"] = pd.read_csv(LC / "ether_stability_splithalf_summary.tsv", sep="\t").iloc[0]
    s["mnull"] = pd.read_csv(LC / "ether_abundance_matched_null.tsv", sep="\t").iloc[0]
    s["confound"] = pd.read_csv(LC / "ether_abundance_confound.tsv", sep="\t").set_index("metric")
    s["chemclass"] = pd.read_csv(LC / "ether_by_chemical_class.tsv", sep="\t").set_index("parent_class")
    s["defsens"] = pd.read_csv(LC / "ether_definition_sensitivity.tsv", sep="\t").set_index("set")
    s["rank_by_exp"] = pd.read_csv(CONFIRM / "rank_enrichment_by_exposure.tsv", sep="\t")  # 分析员口径（对比列）
    return s


# ---------- 3) 15 行候选表 ----------

def build_candidates(s, rank_df, floor):
    assoc = s["assoc"]

    def assoc_val(label, col):
        return float(assoc.loc[label, col])

    def rank_val(exposure, feature_set="39_plasmalogen", col=None):
        r = rank_df[(rank_df.exposure == exposure) & (rank_df.feature_set == feature_set)].iloc[0]
        return r if col is None else float(r[col])

    comp = rank_val("ln_TG_HDLC_ratio")
    iv = s["ratio_iv"]
    iv_jk = iv[(iv["stat"] == "med|beta| ratio (primary)") & (iv["interval"] == "jackknife95")].iloc[0]
    iv_boot = iv[(iv["stat"] == "med|beta| ratio (primary)") & (iv["interval"] == "bootstrap95(biased)")].iloc[0]
    iv_tj = iv[(iv["stat"] == "med|t| ratio") & (iv["interval"] == "jackknife95")].iloc[0]
    mn = s["mnull"]
    loo = s["loo"]
    sp = s["split"]
    pc = s["chemclass"].loc["PC"]
    pe = s["chemclass"].loc["PE"]
    rho_all = float(s["by_sex"].loc["all", "partial_rho"])
    p_rho_all = float(s["by_sex"].loc["all", "p"])
    n_ratio = int(s["by_sex"].loc["all", "n"])
    floor = float(floor)
    mde_r_117 = mde_partial_r(117)
    mde_r_122 = mde_partial_r(122)
    caveat_annot = (
        "annotation: all plasmalogens are B(iii)-grade MS2 assignments (median score 0.633) with "
        "no MS1 fallback and no authentic standard, so the molecular identity is tentative even "
        "though the statistical association is robust; conditional on positive-mode detection "
        "(plasmalogens are absent from the NEG acquisition by chemistry, not biology); "
        "cross-sectional design; no external validation cohort; medication history not recorded (C1)"
    )

    rows = []

    # ---- M01 primary ----
    p_comp = float(comp.mwu_p)
    pct_comp = float(comp.mean_pctile_set)
    pct_rest = float(comp.mean_pctile_rest)
    eff_r = abs(rho_all)
    assert eff_r >= floor, f"G4' failed: |rho|={eff_r} < floor={floor}"
    m01 = blank_row(
        candidate_id="M01", row_type="primary",
        hypothesis=("ln(TG/HDL-C) is associated with the plasma ether-lipid pool in positive-mode "
                    "LC-MS (primary exposure; lead-caliber rank enrichment, R20/R24 rebase)"),
        axis="lipid_continuous", exposure="ln_TG_HDL_ratio",
        outcome=("ether-lipid pool: rank enrichment of |beta| across 586 POS CLR features "
                 "(39-plasmalogen set; rank_enrichment_leadcaliber.tsv, asserted = log R20)"),
        n=n_ratio,
        effect_unadj_delta=float(iv_jk["point"]),
        effect_r=eff_r,
        p_unadj=p_comp,
        beta_adj=assoc_val("ln(TG/HDL-C)", "beta"),
        ci_low_adj=float(iv_jk["lo"]), ci_high_adj=float(iv_jk["hi"]),
        q_adj=p_comp,
        G1=True, G1_reason=("metabolites never enter the four lipid criteria, so the "
                            "exposure-outcome pair cannot be circular"),
        G2=True, G2_reason=("ether-lipid effect-size/abundance distribution is a "
                            "non-definitional family"),
        G3=True, G3_reason=("rank enrichment survives Age+Gender+BMI (MWU p=8.7e-20); ether-score "
                            "OLS p=7.9e-08; holds in 5/5 preprocessing pipelines (R19) and in both "
                            "sexes (women p=1.1e-05, men p=2.2e-03, R21.6)"),
        G4=True, G4_reason=f"|partial rho| = {eff_r:.3f} >= 0.25 floor",
        G5=True, G5_reason=("R24: LOO over 41 drops worst MWU p=3.50e-20; split-half 399/400 "
                            "p<0.05, all <0.001 same direction; jackknife 95% CI [2.37, 6.82] "
                            "excludes 1"),
        gates_passed_all=True, grade_t15="A", proceed=True, eliminate_reason="",
        caveat=caveat_annot,
        mde_r=mde_r_117,
        observed_over_mde=eff_r / mde_r_117,
        power_at_observed=power_partial_r(n_ratio, eff_r),
        mde_basis=("observed_over_mde uses the per-row Fisher-z MDE (n=117, 3 covariates); the G4' "
                   "gate uses the layer floor power_curve.tsv metab_POS/all min_r_power80 "
                   "(m=589, n=122, alpha=0.05, 3 covariates) per R24.4 #10"),
        G4_prime=True,
        G4_prime_reason=(f"|rho| = {eff_r:.3f} (ether-score partial correlation with ln(TG/HDL-C), "
                         f"Age+Gender+BMI) >= layer floor {floor:.6f} -> G4' PASSED (R24.4 #10)"),
        section_if_supported="Results main (composite exposure) + Figure 3B + Table S rank enrichment",
        note=(f"lead caliber (authoritative for t19): rank enrichment mean|beta| percentile "
              f"{pct_comp:.4f} vs non-ether {pct_rest:.4f}, MWU p={p_comp:.3e} (39-plasmalogen set, "
              f"POS 589, n={n_ratio}); med|beta| ratio point {float(iv_jk['point']):.3f} "
              f"(jackknife95 {float(iv_jk['lo']):.3f}-{float(iv_jk['hi']):.3f}, "
              f"{int(iv_jk['n_folds'])} folds; R24.3, manuscript wording '4.6-fold (jackknife 95% CI "
              f"2.4-6.8)'); ether-score OLS beta={assoc_val('ln(TG/HDL-C)', 'beta'):.4f} "
              f"p={assoc_val('ln(TG/HDL-C)', 'p'):.3e} (R21.3); partial rho={rho_all:.4f} "
              f"p={p_rho_all:.3e} (ether_score_by_sex.tsv all); 41-ether-set sensitivity "
              f"{R20_EXPECT_41['pctile']:.4f}/{R20_EXPECT_41['mwu_p']:.3e}; analyst parallel "
              f"recompute (0.830/9.0e-14/3.67x, rank_enrichment_by_exposure.tsv) kept as "
              f"transparency row; q_adj=p_unadj because the rank enrichment is a single "
              f"pre-specified test (BH over one test is the identity); ci_low_adj/ci_high_adj are "
              f"the jackknife 95% CI of the med|beta| enrichment ratio (R24.3), NOT a CI of beta_adj"),
    )
    rows.append(m01)

    # ---- M02 / M03 component corroboration ----
    for cid, expo, assoc_label, r20, pct_analyst in [
        ("M02", "ln_HDLC", "ln(HDL-C)", R20_EXPECT["ln_HDLC"], 0.797),
        ("M03", "ln_TG", "ln(TG)", R20_EXPECT["ln_TG"], 0.794),
    ]:
        r = rank_val(expo)
        rows.append(blank_row(
            candidate_id=cid, row_type="candidate", not_independent="true",
            hypothesis=(f"{assoc_label} component corroboration of the same TG/HDL-C axis "
                        "(not an independent finding; R20.6 one-axis rule)"),
            axis="lipid_continuous", exposure=expo,
            outcome="ether-lipid pool: rank enrichment of |beta| (39-plasmalogen set; lead caliber)",
            n=int(r.n),
            effect_unadj_delta=float(r.med_ratio),
            p_unadj=float(r.mwu_p),
            beta_adj=assoc_val(assoc_label, "beta"),
            q_adj=float(r.mwu_p),
            G1=True, G1_reason=("metabolites never enter the four lipid criteria, so the "
                                "exposure-outcome pair cannot be circular"),
            G2=True, G2_reason="ether-lipid effect-size distribution is a non-definitional family",
            G3=True, G3_reason=("passes individually but collapses when entered jointly with the "
                                "other component (1 feature q<0.05, R20.3; layer recompute partial "
                                "rho=-0.447 p=4.4e-07 n=117, joint_model_partial_corr.json) -> "
                                "one axis, component corroboration only"),
            G4=True, G4_reason=("magnitude gate carried by the rank enrichment "
                                f"({float(r.med_ratio):.2f}x med|beta| ratio); no single partial r "
                                "is defined for a component corroboration row"),
            G5=True, G5_reason=("direction consistent in both sexes (R21.6) and in 5/5 pipelines "
                                "(R19 Fisher grid 5/5)"),
            gates_passed_all=True, grade_t15="B", proceed=False, eliminate_reason="",
            caveat=caveat_annot,
            mde_r=mde_r_122 if expo == "ln_HDLC" else mde_r_117,
            mde_basis=("per-row Fisher-z MDE; observed_over_mde left empty because no single "
                       "partial r is defined for this row"),
            G4_prime=np.nan,
            G4_prime_reason=("not an independent candidate; the detectability gate is carried by "
                             "M01 (R20.6 one-axis rule)"),
            section_if_supported="Results corroboration + Figure 3B facet",
            note=(f"lead caliber: mean|beta| percentile {float(r.mean_pctile_set):.4f}, MWU "
                  f"p={float(r.mwu_p):.3e}, med|beta| {float(r.median_absbeta_set):.4f} vs "
                  f"{float(r.median_absbeta_rest):.4f} ({float(r.med_ratio):.2f}x); analyst parallel "
                  f"recompute percentile {pct_analyst:.3f} kept as transparency row "
                  "(rank_enrichment_by_exposure.tsv); R20 rounded values "
                  f"{r20['pctile']:.3f}/{r20['mwu_p']:.2e}/{r20['med_set']:.3f} vs "
                  f"{r20['med_rest']:.3f}"),
        ))

    # ---- M04 / M05 eliminated (TIS contamination) ----
    for cid, expo, label, or_grid, tis_rho in [
        ("M04", "TC", "TC", 0.365, 0.391),
        ("M05", "LDLC", "LDL-C", 0.269, 0.294),
    ]:
        rows.append(blank_row(
            candidate_id=cid, row_type="candidate",
            hypothesis=f"{label} is associated with the plasma plasmalogen pool in positive-mode LC-MS",
            axis="lipid_continuous", exposure=expo,
            outcome="plasmalogen CLR abundance (POS)",
            n=122,
            G1=True, G1_reason=("metabolites never enter the four lipid criteria, so the "
                                "exposure-outcome pair cannot be circular"),
            G2=True, G2_reason="metabolite abundance is a non-definitional family",
            G3=False, G3_reason=(f"fails G3: Fisher grid 0/5 pipelines, OR {or_grid:.3f} "
                                 "(plasmalogen_composite_summary.tsv); the axis is contaminated by "
                                 f"sample loading (rho with log10 TIS = {tis_rho:.3f}); 40-cell grid "
                                 "0/10 (R19.6)"),
            G4=False, G4_reason="no effect size clears the 0.25 floor after TIS control",
            G5=np.nan, G5_reason="not applicable to an eliminated axis",
            gates_passed_all=False, grade_t15="D", proceed=False,
            eliminate_reason=("eliminate: total-ion-intensity (sample-loading) contamination; the "
                              "axis is real in the data but not attributable to the lipid phenotype; "
                              "kept only as a robustness contrast"),
            caveat=("this axis is real in the data but is confounded with sample loading: holding "
                    "TIS constant removes the plasmalogen enrichment; reported only as a "
                    "robustness contrast, never as a lipid-phenotype mechanism"),
            mde_r=mde_r_122,
            mde_basis="per-row Fisher-z MDE (n=122, 3 covariates)",
            G4_prime=False,
            G4_prime_reason="no continuous effect size survives the TIS control",
            section_if_supported="supplementary robustness",
            note=f"lead-check Fisher grid 0/5, OR {or_grid:.3f} (plasmalogen_composite_summary.tsv)",
        ))

    # ---- M06 negative_anchor: Group1 (E, sex-shadow methodological counter-example) ----
    rows.append(blank_row(
        candidate_id="M06", row_type="negative_anchor",
        hypothesis=("the binary lipid label (DL vs NL) shows no ether-lipid association once the "
                    "definition contamination and the sex shadow are handled (R21.3/R24.4)"),
        axis="methodological", exposure="Group1 (DL vs NL)",
        outcome="ether-lipid score association with the binary lipid label",
        n=122,
        p_unadj=assoc_val("Group1 (DL vs NL)", "p"),
        beta_adj=assoc_val("Group1 (DL vs NL)", "beta"),
        G1=False, G1_reason=("Group1 is rebuilt from the four lipid criteria (C6), so the contrast "
                             "is definition-contaminated by construction"),
        G2=False, G2_reason="the outcome is the group label itself",
        G3=False, G3_reason=("ether-score association beta=-0.0217 p=0.854 (null); the unadjusted "
                             "NEG Group1 contrast yields 24 significant features but 0 survive "
                             "Gender adjustment = sex shadow (C12)"),
        G4=False, G4_reason="no adjusted effect survives",
        G5=False, G5_reason="not applicable: nothing to stabilise",
        gates_passed_all=False, grade_t15="E", proceed=False,
        eliminate_reason=("eliminate as a finding: definition-contaminated (C6) and collinear with "
                          "sex (C12); retained only as the methodological counter-example"),
        caveat=("kept as a methodological counter-example rather than a candidate: any "
                "metabolite-group association is partly circular, and the residual signal tracks "
                "sex rather than lipids"),
        mde_r=mde_r_122,
        mde_basis=("per-feature MDE (80% power) is in eda/confirm/mde_by_exposure.tsv; no single "
                   "partial r applies to a group contrast with no effect to size"),
        G4_prime=np.nan,
        G4_prime_reason="no continuous effect size for this row; G4' is only defined for continuous-exposure candidates",
        section_if_supported="Discussion (why categorical exposures mislead)",
        note=("NEG structural control: 0 plasmalogens are chemically possible in NEG (NEG 240 "
              "features contain none), so NEG is a structural negative control; NEG Group1 PLS-DA "
              "Q2=0.181 vs Gender alone Q2=0.488 in the same mode (eda/plsda/"
              "sex_control_summary.tsv) - the lipid 'separation' is weaker than the sex axis; "
              "the ILA axis is falsified as a sex detection-rate artefact (women 31% vs men 85%)"),
    ))

    # ---- M07 / M08 dampness negative anchors (D, C14.2) ----
    for cid, expo, label, assoc_label, extra in [
        ("M07", "Group2 (DPN vs ND)", "Group2", "Group2 (DPN vs ND)",
         "metabolome-wide 0 features vs Group2 in any mode or adjustment (layer limma/Wilcoxon)"),
        ("M08", "Shi_score", "Shi_score", "Shi_score",
         "Shi_score has no values in [20,29], so any cutpoint in (19,30] gives an identical "
         "dichotomy (t1 finding) - the cutpoint is not arbitrary"),
    ]:
        rows.append(blank_row(
            candidate_id=cid, row_type="negative_anchor",
            hypothesis=(f"dampness ({label}) shows no ether-lipid association and no metabolome-wide "
                        "difference (C14.2 minimum-grade negative)"),
            axis="dampness", exposure=expo,
            outcome="ether-lipid score association with the dampness variable",
            n=122,
            p_unadj=assoc_val(assoc_label, "p"),
            beta_adj=assoc_val(assoc_label, "beta"),
            G1=True, G1_reason="Group2 is orthogonal to the lipid criteria and to the omics (C14.1 matched design)",
            G2=True, G2_reason="metabolites are non-definitional for dampness",
            G3=False, G3_reason=(f"ether-score association beta={assoc_val(assoc_label, 'beta'):.4f} "
                                 f"p={assoc_val(assoc_label, 'p'):.3f}; {extra}"),
            G4=False, G4_reason="no effect to grade; see the MDE table for the smallest detectable effect",
            G5=np.nan, G5_reason="not applicable",
            gates_passed_all=False, grade_t15="D", proceed=False, eliminate_reason="",
            caveat=("the negative is bounded by power, not by biology: at n=122 with FDR over 586 "
                    "features the smallest detectable effect is large (mde_by_exposure.tsv), so "
                    "effects below that remain compatible with the data; must be written as 'not "
                    "detected at this sample size and multiplicity burden', never as 'metabolites "
                    "are unrelated to dampness'"),
            mde_r=mde_r_122,
            mde_basis="per-feature MDE is in eda/confirm/mde_by_exposure.tsv; no single partial r applies",
            G4_prime=np.nan,
            G4_prime_reason="no continuous effect size for this row",
            section_if_supported="Results (negative) + Supplementary",
            note=(f"C14.2: dampness stays minimum-grade (D) in this layer; ether-score OLS "
                  f"beta={assoc_val(assoc_label, 'beta'):.4f} p={assoc_val(assoc_label, 'p'):.3f} "
                  f"(ether_score_associations.tsv); {extra}"),
        ))

    # ---- M09 negative_anchor: non-HDL-C specificity control ----
    r9 = rank_val("nonHDL")
    rows.append(blank_row(
        candidate_id="M09", row_type="negative_anchor",
        hypothesis=("the atherogenic cholesterol burden (non-HDL-C) shows NO ether-lipid enrichment "
                    "-> axis specificity of M01 (hard negative, R20.1 #4)"),
        axis="lipid_continuous", exposure="nonHDL",
        outcome="ether-lipid pool: rank enrichment of |beta| (39-plasmalogen set; lead caliber)",
        n=int(r9.n),
        effect_unadj_delta=float(r9.med_ratio),
        p_unadj=float(r9.mwu_p),
        beta_adj=assoc_val("non-HDL-C", "beta"),
        G1=True, G1_reason="metabolites never enter the four lipid criteria",
        G2=True, G2_reason="ether-lipid effect-size distribution is a non-definitional family",
        G3=True, G3_reason=("the null itself is the evidence: MWU p=0.996 (one-sided greater) is "
                            "positive evidence of zero enrichment, not a failed test"),
        G4=False, G4_reason=(f"med|beta| ratio {float(r9.med_ratio):.2f} (ether "
                             f"{float(r9.median_absbeta_set):.3f} vs non-ether "
                             f"{float(r9.median_absbeta_rest):.3f}): no enrichment"),
        G5=np.nan, G5_reason="not applicable to a specificity control",
        gates_passed_all=False, grade_t15="D", proceed=False, eliminate_reason="",
        caveat=("non-HDL-C shares the TIS contamination of TC (rho 0.29), so the null is reported "
                "as an axis-specificity contrast rather than as an independent mechanism claim"),
        mde_r=mde_r_122,
        mde_basis="per-row Fisher-z MDE (n=122, 3 covariates)",
        G4_prime=np.nan,
        G4_prime_reason="negative-anchor row; no effect size to benchmark",
        section_if_supported="Results (specificity control) + Figure 3B",
        note=(f"lead caliber: mean|beta| percentile {float(r9.mean_pctile_set):.3f}, MWU "
              f"p={float(r9.mwu_p):.3f} (R20 rounded 0.383/0.996); ether-score OLS "
              f"beta={assoc_val('non-HDL-C', 'beta'):.4f} p={assoc_val('non-HDL-C', 'p'):.4f} "
              "(ether_score_associations.tsv) -> the ether axis tracks the TG/HDL-C balance, not "
              "the absolute atherogenic cholesterol burden"),
    ))

    # ---- M10 support: abundance-matched null (R22) ----
    rows.append(blank_row(
        candidate_id="M10", row_type="support",
        hypothesis=("the ether-lipid enrichment survives abundance matching (it is not a "
                    "compositional high-abundance artefact; R22.4)"),
        axis="methodological", exposure="ln(TG/HDL-C), abundance-matched null",
        outcome="median |beta| of ether lipids vs an abundance-matched null distribution",
        n=117,
        effect_unadj_delta=float(mn["ratio"]),
        p_unadj=float(mn["empirical_p"]),
        beta_adj=float(mn["observed_median_absbeta"]),
        ci_low_adj=float(mn["null_ci_lo"]), ci_high_adj=float(mn["null_ci_hi"]),
        q_adj=float(mn["empirical_p"]),
        G1=True, G1_reason="a matching test on the same features cannot introduce circularity with the Group1 definition",
        G2=True, G2_reason="the outcome is the effect-size distribution, not a clinical outcome",
        G3=True, G3_reason=(f"0 of {int(mn['n_draws'])} abundance-matched draws reached the observed "
                            "median |beta| (tolerance 0.03 percentile)"),
        G4=True, G4_reason=(f"fold excess {float(mn['ratio']):.2f} over the null mean "
                            f"{float(mn['null_mean']):.4f} (SD {float(mn['null_sd']):.4f}); null 95% "
                            f"CI {float(mn['null_ci_lo']):.4f}-{float(mn['null_ci_hi']):.4f}"),
        G5=np.nan, G5_reason=("not applicable to a null-distribution comparison (no resampling "
                              "direction; same convention as v1 M08)"),
        gates_passed_all=True, grade_t15="A", proceed=False, eliminate_reason="",
        caveat=("ether lipids are genuinely over-represented among high-abundance features (median "
                "abundance percentile 0.8285 vs 0.4728, MWU p=2.36e-10, "
                "ether_abundance_confound.tsv), so the matching is not a formality; the claim is "
                "restricted to the abundance strata where ether features actually occur (Q3-Q5), "
                "because Q1-Q2 contain 0-2 ether features and cannot support any statement"),
        mde_r=mde_r_117,
        mde_basis="no single partial r applies to a null-distribution comparison",
        G4_prime=np.nan,
        G4_prime_reason="support row; no continuous effect size to benchmark",
        section_if_supported="Methods + Figure 3 (abundance-matched control panel)",
        note=("R22.4 manuscript sentence: 'The ether-lipid enrichment is not a compositional "
              "high-abundance artefact: the observed median |beta| (0.591) lies outside the 95% "
              "range of an abundance-matched null (0.083-0.185) and is 4.6-fold above the null mean "
              f"(0.129).' {int(mn['n_draws'])} draws, tolerance {float(mn['tol_percentile'])} "
              f"percentile, seed {int(mn['seed'])}; empirical p uses the (1+k)/(B+1) bound form; "
              "lead caliber (0.591/0.129/4.59x) replaces the v1 analyst-caliber numbers "
              "(0.235/0.046/5.15x), which remain in rank_enrichment_by_exposure.tsv as the "
              "transparency row"),
    ))

    # ---- M11 support: within-chemical-class control (R21.4) ----
    rows.append(blank_row(
        candidate_id="M11", row_type="support",
        hypothesis=("the enrichment holds WITHIN the PC lipid class (same headgroup, same detection "
                    "chemistry): plasmalogen vs non-plasmalogen (R21.4)"),
        axis="methodological", exposure="PC within-class control",
        outcome="median |beta| of plasmalogen vs non-plasmalogen PCs",
        n=122,
        effect_unadj_delta=float(pc["median_absbeta_plasmenyl"]) / float(pc["median_absbeta_non"]),
        p_unadj=float(pc["mwu_pl_vs_non"]),
        beta_adj=float(pc["median_absbeta_plasmenyl"]),
        G1=True, G1_reason="a within-class contrast cannot be driven by class-level detection differences",
        G2=True, G2_reason="the outcome is the effect-size distribution, not a clinical outcome",
        G3=True, G3_reason=(f"MWU p={float(pc['mwu_pl_vs_non']):.2e} within PC "
                            f"(n={int(pc['n'])}, {int(pc['n_plasmenyl'])} plasmalogen)"),
        G4=True, G4_reason=(f"{float(pc['median_absbeta_plasmenyl']) / float(pc['median_absbeta_non']):.2f}x "
                            f"within PC; PE direction consistent ({int(pe['n_plasmenyl'])}/"
                            f"{int(pe['n'])} plasmalogen, {float(pe['median_absbeta_plasmenyl']):.4f} vs "
                            f"{float(pe['median_absbeta_non']):.4f}, p={float(pe['mwu_pl_vs_non']):.4f})"),
        G5=np.nan, G5_reason="support row (stability carried by M12-M14)",
        gates_passed_all=True, grade_t15="A", proceed=False, eliminate_reason="",
        caveat=caveat_annot,
        mde_r=mde_r_122,
        mde_basis="no single partial r applies to a within-class contrast",
        G4_prime=np.nan,
        G4_prime_reason="support row; no continuous effect size to benchmark",
        section_if_supported="Results (within-class control) + Figure 3",
        note=(f"ether_by_chemical_class.tsv PC row: n={int(pc['n'])}, plasmenyl "
              f"{int(pc['n_plasmenyl'])}, median |beta| {float(pc['median_absbeta_plasmenyl']):.4f} vs "
              f"{float(pc['median_absbeta_non']):.4f}, MWU p={float(pc['mwu_pl_vs_non']):.3e}; "
              f"PE row: n={int(pe['n'])}, plasmenyl {int(pe['n_plasmenyl'])}, "
              f"{float(pe['median_absbeta_plasmenyl']):.4f} vs {float(pe['median_absbeta_non']):.4f}, "
              f"p={float(pe['mwu_pl_vs_non']):.4f}"),
    ))

    # ---- M12 support: leave-one-out stability (R24.1) ----
    rows.append(blank_row(
        candidate_id="M12", row_type="support",
        hypothesis="the enrichment is not driven by any single sample (leave-one-out, R24.1)",
        axis="methodological", exposure="ln(TG/HDL-C), LOO stability",
        outcome="mean |beta| percentile and med|beta| ratio across 41 leave-one-out drops",
        n=117,
        p_unadj=float(loo.loc["mwu_p_max_over_41_drops", "max"]),
        G1=True, G1_reason="a within-feature stability check cannot introduce circularity",
        G2=True, G2_reason="the outcome is the effect-size distribution, not a clinical outcome",
        G3=True, G3_reason=(f"worst-case MWU p over 41 drops = {float(loo.loc['mwu_p_max_over_41_drops', 'max']):.3e}"),
        G4=True, G4_reason=(f"med|beta| ratio range {float(loo.loc['med_ratio', 'min']):.3f}-"
                            f"{float(loo.loc['med_ratio', 'max']):.3f} across drops"),
        G5=True, G5_reason="this row IS the stability evidence (R24.1)",
        gates_passed_all=True, grade_t15="A", proceed=False, eliminate_reason="",
        caveat=caveat_annot,
        mde_r=mde_r_117,
        mde_basis="stability row; no single partial r applies",
        G4_prime=np.nan,
        G4_prime_reason="support row; the detectability gate is carried by M01",
        section_if_supported="Results (robustness) + Supplementary",
        note=(f"ether_stability_leave_one_out_summary.tsv: mean percentile "
              f"{float(loo.loc['mean_pctile', 'min']):.4f}-"
              f"{float(loo.loc['mean_pctile', 'max']):.4f} (median "
              f"{float(loo.loc['mean_pctile', 'median']):.4f}), med|beta| ratio "
              f"{float(loo.loc['med_ratio', 'min']):.3f}-"
              f"{float(loo.loc['med_ratio', 'max']):.3f} (median "
              f"{float(loo.loc['med_ratio', 'median']):.3f}), worst MWU p "
              f"{float(loo.loc['mwu_p_max_over_41_drops', 'max']):.3e}"),
    ))

    # ---- M13 support: split-half stability (R24.2) ----
    rows.append(blank_row(
        candidate_id="M13", row_type="support",
        hypothesis=("the enrichment replicates in random split-halves (both halves significant in "
                    "the same direction; R24.2)"),
        axis="methodological", exposure="ln(TG/HDL-C), split-half stability",
        outcome=("200 random split-halves x 2 half-tests: rank enrichment p and med|beta| ratio "
                 "distribution"),
        n=117,
        G1=True, G1_reason="a within-feature stability check cannot introduce circularity",
        G2=True, G2_reason="the outcome is the effect-size distribution, not a clinical outcome",
        G3=True, G3_reason=(f"{int(sp['n_tests'])} tests: {float(sp['pct_tests_p_lt_05']) * 100:.2f}% "
                            f"p<0.05 ({int(round(float(sp['pct_tests_p_lt_05']) * int(sp['n_tests'])))}"
                            f"/{int(sp['n_tests'])}), all <0.001 in the same direction"),
        G4=True, G4_reason=(f"median percentile {float(sp['pctile_median']):.4f} (range "
                            f"{float(sp['pctile_min']):.4f}-{float(sp['pctile_max']):.4f}); med|beta| "
                            f"ratio median {float(sp['med_ratio_median']):.3f} (range "
                            f"{float(sp['med_ratio_min']):.3f}-{float(sp['med_ratio_max']):.3f})"),
        G5=True, G5_reason="this row IS the stability evidence (R24.2)",
        gates_passed_all=True, grade_t15="A", proceed=False, eliminate_reason="",
        caveat=("the split-half med|beta| ratio (median 3.10) is lower than the full-sample point "
                "(4.59) because each half has lower effective n, which inflates the non-ether "
                "median |beta| denominator - the same bias documented for the naive bootstrap in "
                "R24.3; this is a n-dependence property, not instability"),
        mde_r=mde_r_117,
        mde_basis="stability row; no single partial r applies",
        G4_prime=np.nan,
        G4_prime_reason="support row; the detectability gate is carried by M01",
        section_if_supported="Results (robustness) + Supplementary",
        note=(f"ether_stability_splithalf_summary.tsv: n_splits={int(sp['n_splits'])}, "
              f"n_tests={int(sp['n_tests'])}, pct p<0.05 {float(sp['pct_tests_p_lt_05']):.4f}, "
              f"pct p<0.001 {float(sp['pct_tests_p_lt_001']):.4f}, percentile "
              f"{float(sp['pctile_min']):.4f}/{float(sp['pctile_median']):.5f}/"
              f"{float(sp['pctile_max']):.4f}, med ratio "
              f"{float(sp['med_ratio_min']):.3f}/{float(sp['med_ratio_median']):.3f}/"
              f"{float(sp['med_ratio_max']):.3f}"),
    ))

    # ---- M14 support: jackknife interval (R24.3, C14: intervals are always jackknife) ----
    rows.append(blank_row(
        candidate_id="M14", row_type="support",
        hypothesis=("the med|beta| enrichment ratio has a jackknife 95% CI that excludes 1 "
                    "(R24.3; C14: intervals are always jackknife)"),
        axis="methodological", exposure="ln(TG/HDL-C), med|beta| ratio interval",
        outcome="delete-1 jackknife 95% CI of the med|beta| enrichment ratio",
        n=int(iv_jk["n_folds"]),
        effect_unadj_delta=float(iv_jk["point"]),
        ci_low_adj=float(iv_jk["lo"]), ci_high_adj=float(iv_jk["hi"]),
        G1=True, G1_reason="an interval on the same statistics cannot introduce circularity",
        G2=True, G2_reason="the outcome is the effect-size distribution, not a clinical outcome",
        G3=True, G3_reason=("jackknife delete-1 over 117 folds is immune to the effective-n loss "
                            "that biases the sample-level bootstrap"),
        G4=True, G4_reason=(f"point {float(iv_jk['point']):.3f}, jackknife95 "
                            f"[{float(iv_jk['lo']):.3f}, {float(iv_jk['hi']):.3f}] excludes 1"),
        G5=True, G5_reason="this row IS the interval evidence (R24.3)",
        gates_passed_all=True, grade_t15="A", proceed=False, eliminate_reason="",
        caveat=("the naive sample-level bootstrap CI "
                f"[{float(iv_boot['lo']):.3f}, {float(iv_boot['hi']):.3f}] is biased LOW "
                "(resampling duplicates subjects -> lower effective n -> inflates the non-ether "
                "median |beta| denominator) and is reported only as a conservative lower bound "
                "(R24.3); per C14 all intervals in this project are jackknife"),
        mde_r=mde_r_117,
        mde_basis="interval row; no single partial r applies",
        G4_prime=np.nan,
        G4_prime_reason="support row; the detectability gate is carried by M01",
        section_if_supported="Results (robustness) + Table S",
        note=(f"med|beta| ratio point {float(iv_jk['point']):.3f}, jackknife95 "
              f"[{float(iv_jk['lo']):.3f}, {float(iv_jk['hi']):.3f}], {int(iv_jk['n_folds'])} folds; "
              f"bootstrap95(biased) [{float(iv_boot['lo']):.3f}, {float(iv_boot['hi']):.3f}] "
              f"conservative bound only; med|t| ratio point {float(iv_tj['point']):.2f}, jackknife95 "
              f"[{float(iv_tj['lo']):.3f}, {float(iv_tj['hi']):.3f}] (t is SE-normalised); "
              "manuscript wording: '4.6-fold (jackknife 95% CI 2.4-6.8)'"),
    ))

    # ---- M15 support: ether-definition sensitivity (R21.1) ----
    ds = s["defsens"]
    ds_parts = "; ".join(
        f"{k}: {float(v['mean_pctile']):.4f}/p={float(v['mwu_p']):.2e} (n_set={int(v['n_set'])})"
        for k, v in ds.iterrows()
    )
    rows.append(blank_row(
        candidate_id="M15", row_type="support",
        hypothesis=("the enrichment is robust to the ether-lipid set definition (41-ether primary "
                    "set vs 39-plasmalogen and restricted sets; R21.1)"),
        axis="methodological", exposure="ln(TG/HDL-C), ether-definition sensitivity",
        outcome="rank enrichment per ether-set definition (ether_definition_sensitivity.tsv)",
        n=117,
        p_unadj=R20_EXPECT_41["mwu_p"],
        effect_unadj_delta=float(rank_val("ln_TG_HDLC_ratio", "41_ether").med_ratio),
        G1=True, G1_reason="a definition sensitivity check cannot introduce circularity",
        G2=True, G2_reason="the outcome is the effect-size distribution, not a clinical outcome",
        G3=True, G3_reason=(f"41-ether set p={R20_EXPECT_41['mwu_p']:.3e}; every lipid-restricted "
                            "definition (A/B/C/D) stays significant"),
        G4=True, G4_reason=(f"41-set percentile {R20_EXPECT_41['pctile']:.4f} vs 39-set "
                            f"{R20_EXPECT['ln_TG_HDLC_ratio']['pctile']:.4f}: the 2 spelled alkyl "
                            "ethers add nothing material"),
        G5=True, G5_reason="this row IS the definition-robustness evidence (R21.1)",
        gates_passed_all=True, grade_t15="A", proceed=False, eliminate_reason="",
        caveat=("primary ether set = 41 features: 39 plasmenyl (regex \\(P-|/P-|^P-) + 2 true "
                "alkyl-ether 1-O- features (regex 1-O-[A-Za-z0-9] minus the glucopyranosyl "
                "glycoside 1-O-b-D-glucopyranosyl-1,3-octanediol, which is a glycolipid-like "
                "non-lipid spelling artefact)"),
        mde_r=mde_r_117,
        mde_basis="definition-sensitivity row; no single partial r applies",
        G4_prime=np.nan,
        G4_prime_reason="support row; the detectability gate is carried by M01",
        section_if_supported="Methods (feature-set definition) + Supplementary",
        note=f"ether_definition_sensitivity.tsv all rows: {ds_parts}",
    ))

    df = pd.DataFrame(rows)
    df = df[PHENO_COLUMNS + EXTRA_COLUMNS]

    # ---- 断言：行数与 proceed 唯一性 ----
    assert len(df) == 15, f"candidate rows = {len(df)}, expected 15"
    assert sorted(df.candidate_id) == [f"M{i:02d}" for i in range(1, 16)]
    proc = df[df.proceed == True]  # noqa: E712
    assert len(proc) == 1 and proc.iloc[0].candidate_id == "M01", \
        f"proceed=True must be exactly M01, got {list(proc.candidate_id)}"
    assert df.loc[df.candidate_id == "M01", "G4_prime"].iloc[0] is True or \
        bool(df.loc[df.candidate_id == "M01", "G4_prime"].iloc[0]), "M01 G4_prime must be True"
    ni = set(df.loc[df.not_independent == "true", "candidate_id"])
    assert ni == {"M02", "M03"}, f"not_independent rows must be M02/M03, got {sorted(ni)}"
    grades = dict(zip(df.candidate_id, df.grade_t15))
    assert grades["M01"] == "A" and grades["M02"] == "B" and grades["M03"] == "B"
    assert grades["M04"] == "D" and grades["M05"] == "D" and grades["M06"] == "E"
    assert grades["M07"] == "D" and grades["M08"] == "D" and grades["M09"] == "D"
    assert all(grades[f"M{i:02d}"] == "A" for i in range(10, 16))
    return df


def main():
    rec = repro.start_run(
        __file__,
        output_dir=str(CONFIRM),
        seeds={"main": repro.derive_seed("t17_candidates_v2")},
    )
    rank_df = recompute_rank_enrichment()
    floor = g4_prime_floor()
    s = load_sources()
    cand = build_candidates(s, rank_df, floor)

    repro.save_table(rank_df, "rank_enrichment_leadcaliber.tsv",
                     layer="metabolomics", subdir="eda/confirm", rec=rec,
                     note="lead-caliber rank enrichment recomputed with the ether_axis recipe; "
                          "asserted equal to log R20; closes the lead provenance gap")
    repro.save_table(cand, "t19_candidates_metabolomics.tsv",
                     layer="metabolomics", subdir="eda/confirm", rec=rec,
                     note="t19 candidate table v2 (15 rows M01-M15), rebased on the lead caliber "
                          "(R20/R21/R22/R24); supersedes the 8-row analyst-caliber v1")

    print("=== rank_enrichment_leadcaliber.tsv (39-set rows) ===")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(rank_df[rank_df.feature_set == "39_plasmalogen"][
            ["exposure", "n", "median_absbeta_set", "median_absbeta_rest", "med_ratio",
             "mean_pctile_set", "mwu_p"]].to_string(index=False))
        print("=== 41-ether composite row ===")
        print(rank_df[(rank_df.feature_set == "41_ether") &
                      (rank_df.exposure == "ln_TG_HDLC_ratio")][
            ["exposure", "feature_set", "n", "median_absbeta_set", "median_absbeta_rest",
             "med_ratio", "mean_pctile_set", "mwu_p"]].to_string(index=False))
    print("=== candidate table: 15 rows, proceed=True ->",
          list(cand.loc[cand.proceed == True, "candidate_id"]), "==")  # noqa: E712
    print(cand[["candidate_id", "row_type", "axis", "exposure", "n", "grade_t15",
                "proceed", "not_independent", "G4_prime"]].to_string(index=False))
    repro.finish_run(rec)
    print("DONE 46_t19_candidates_v2")


if __name__ == "__main__":
    main()
