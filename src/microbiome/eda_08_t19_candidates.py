# -*- coding: utf-8 -*-
"""eda_08_t19_candidates.py — t16 收口：生成 t19_candidates_microbiome.tsv.

从五方法 DA 并列表 (candidates_species.tsv / candidates_pathway.tsv) 中取出
grade == "G2b"（≥2 方法名义 p<0.05 且方向一致、无 FDR 存活）的候选行，
套用 t19 决策规则（docs/03_t19_decision_rubric.md G1–G5 + G4′）逐格判级，
并附 G4′ 功效句所需的 MDE（来自 outputs/04_integration/power/power_curve.tsv）。

设计要点（均为上游已锁定的口径）：
- G1: MetaPhlAn 物种/通路相对丰度未参与任何分组定义（Group1=4 条血脂判据,
  Group2=Shi_score≥30）→ 全部 pass。
- G2: 结局为组间对比（DL vs NL / DPN vs ND），组定义不含 omics 变量 → 全部 pass。
  （DPN vs ND 为定义上干净的对比；DL vs NL 的污染注释进 caveat。）
- G3: 需 FDR q<0.05 —— 五方法并列表全部 n_methods_q_lt_0.05=0 → 全部 fail。
- G4/G4′: 组间 MDE |g|（power=0.80, α=0.05, BH 校正 m 特征）来自 power_curve.tsv；
  DA 效应为 CLR/对数倍数尺度，不可直接换算 g —— 观测 g 尺度代理（α 多样性与
  冗余指数的最大 |g|）远低于 MDE，且无一特征过 FDR → 全部 fail。
- G5: 方向稳定性重采样属于确认性分析（t19），EDA 阶段不执行 → not_run。
- UA×ARGSYN-PWY 属整合层（t23 跨层扫描），不进本表。

输出：outputs/02_microbiome/eda/t19_candidates_microbiome.tsv
列结构对齐 outputs/01_phenotype/eda/t19_candidates_phenotype.tsv（schema 参考），
新增 effect_metric 列；mde_* 列按层与对比填充。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJ / "src" / "utils"))

import paths  # noqa: E402
import repro  # noqa: E402

EDA = paths.out("eda", layer="microbiome")
POWER = paths.out("power_curve.tsv", layer="integration", subdir="power")

# power_curve.tsv 行键: feature_set x contrast -> min_g_power80 / min_r_power80
MDE_G_BASIS = "power_curve.tsv: n=122, BH alpha=0.05, power=0.80, two-sample group contrast"
MDE_R_BASIS = "power_curve.tsv: n=122, BH alpha=0.05, power=0.80, continuous association"

METHOD_COLS = ["ancombc2", "maaslin2", "aldex2", "wilcox_clr", "ols_clr"]

HYP = {
    "species": "物种差异丰度（探索性：≥2 方法名义显著且方向一致）",
    "pathway": "通路差异丰度（探索性：≥2 方法名义显著且方向一致）",
}
AXIS = {"species": "microbiome_species", "pathway": "microbiome_pathway"}
OUTCOME = {
    "DL_vs_NL": "Group1 (DL vs NL)",
    "DPN_vs_ND": "Group2 (DPN vs ND)",
}


def load_power() -> pd.DataFrame:
    pw = pd.read_csv(POWER, sep="\t")
    return pw


def mde_for(pw: pd.DataFrame, feature_set: str, contrast: str) -> tuple[float, float]:
    """返回 (组间 MDE |g| power80, 连续关联 MDE |r| power80)。"""
    setname = {"species": "species", "pathway": "pathways"}[feature_set]
    aset = {"DL_vs_NL": "group1", "DPN_vs_ND": "group2"}[contrast]
    row = pw[(pw["layer"] == setname) & (pw["analysis_set"] == aset)]
    return float(row["min_g_power80"].iloc[0]), float(
        pw[(pw["layer"] == setname) & (pw["analysis_set"] == "all")]["min_r_power80"].iloc[0]
    )


def min_pq(row: pd.Series) -> tuple[float, float]:
    ps, qs = [], []
    for m in METHOD_COLS:
        p, q = row.get(f"{m}_p"), row.get(f"{m}_q")
        if pd.notna(p):
            ps.append(float(p))
        if pd.notna(q):
            qs.append(float(q))
    return min(ps), min(qs)


def build_rows(cand: pd.DataFrame, feature_set: str, pw: pd.DataFrame) -> list[dict]:
    rows: list[dict] = []
    cand = cand[cand["grade"] == "G2b"].reset_index(drop=True)
    layer_label = {"species": "物种", "pathway": "通路"}[feature_set]
    for i, r in cand.iterrows():
        contrast = r["contrast"]
        mde_g, mde_r = mde_for(pw, feature_set, contrast)
        p_min, q_min = min_pq(r)
        nm = int(r["n_methods_p_lt_0.05"])
        eff = float(r["effect_median"])
        cid = f"MIC-{'S' if feature_set == 'species' else 'P'}{i + 1:03d}"
        # 归一化上游逗号引号伪影（raw HUMAnN 名内嵌双引号；eda_05 normalise_pathway_id 同款处理）
        feature_name = str(r["feature"]).replace('"', "").strip()
        caveat_bits = [f"效应量为 CLR/对数倍数尺度（effect_median={eff:+.4f}），不可直接换算 Hedges g"]
        if contrast == "DL_vs_NL":
            caveat_bits.append("DL 为 OR 逻辑混合组（29/44 孤立高胆固醇），对比为保守偏倚方向（C11）")
        rows.append({
            "candidate_id": cid,
            "hypothesis": HYP[feature_set],
            "axis": AXIS[feature_set],
            "exposure": feature_name,
            "outcome": OUTCOME[contrast],
            "n": 122,
            "effect_metric": "median log-scale effect across DA methods (CLR/logFC family)",
            "effect_unadj_delta": round(eff, 4),
            "effect_r": "NA",
            "p_unadj": round(p_min, 6),
            "beta_adj": "NA",
            "ci_low_adj": "NA",
            "ci_high_adj": "NA",
            "q_adj": round(q_min, 6),
            "G1": "pass",
            "G1_reason": "MetaPhlAn 相对丰度未参与任何分组定义（Group1=4 条血脂判据; Group2=Shi_score>=30）",
            "G2": "pass",
            "G2_reason": "结局为组间对比，组定义不含 omics 变量；omics 未进入分组",
            "G3": "fail",
            "G3_reason": (
                f"五方法 FDR 后均无 q<0.05（本特征 min q={q_min:.3f}）；"
                "协变量五档分解 40 拟合 n_q_lt_0.05 全 0（da_covariate_summary.tsv）"
            ),
            "G4": "fail",
            "G4_reason": (
                f"G4': minimum detectable |g| at 80% power was {mde_g:.3f} "
                f"({contrast}, {feature_set}, m={'156' if feature_set == 'species' else '402'}); "
                "observed g-scale proxies <=0.24 (alpha diversity / redundancy index) and "
                "no DA feature survived FDR"
            ),
            "G5": "not_run",
            "G5_reason": "候选未过 G3/G4；方向稳定性重采样属确认性分析（t19），EDA 阶段不执行",
            "gates_passed_all": "False",
            "grade_t16": "G2b",
            "proceed": "False",
            "eliminate_reason": (
                f"层功效不足：MDE |g|={mde_g:.3f} vs 观测 g 尺度效应<=0.24；"
                f"名义一致（{nm}/5 方法 p<0.05 同向）不能排除多重性期望内的假阳性"
            ),
            "caveat": "；".join(caveat_bits),
            "mde_g": round(mde_g, 4),
            "mde_delta": "NA",
            "mde_r": round(mde_r, 4),
            "observed_over_mde": "NA",
            "power_at_observed": "NA",
            "mde_basis": MDE_G_BASIS + "; MDE_R_BASIS: " + MDE_R_BASIS,
            "section_if_supported": "n/a（未达支持门槛）",
            "note": (
                f"{layer_label}层 G2b 候选；n_methods_p_lt_0.05={nm}/"
                f"{int(r['n_methods_available'])}；sign_unanimous={r['sign_unanimous']}; "
                f"min q across methods={q_min:.3f}（层内全局：ancombc2 组效应 min q "
                "0.969/0.357，见 method_concordance_summary.json）"
            ),
        })
    return rows


def main() -> None:
    rec = repro.start_run(
        script="eda_08_t19_candidates.py",
        seeds={"seed_policy": "t19:candidates:microbiome:static-derivation(no-stochasticity)"},
        note="t16 收口：从五方法 DA 并列表提取 G2b 候选，套 G1–G5 判级生成 t19 候选行",
    )
    rec.add_input(str(EDA / "candidates_species.tsv"), "五方法 DA 并列表（物种）")
    rec.add_input(str(EDA / "candidates_pathway.tsv"), "五方法 DA 并列表（通路）")
    rec.add_input(str(POWER), "功效曲线（G4' MDE 来源）")

    pw = load_power()
    frames = []
    for fs, fname in (("species", "candidates_species.tsv"), ("pathway", "candidates_pathway.tsv")):
        cand = pd.read_csv(EDA / fname, sep="\t")
        rows = build_rows(cand, fs, pw)
        frames.append(pd.DataFrame(rows))
        print(f"[{fs}] G2b rows -> {len(rows)}")
    out = pd.concat(frames, ignore_index=True)

    # 断言：不允许任何 q<0.05 / G3 pass 混入（EDA 阶段 FDR 全零的铁律）
    assert (out["G3"] == "fail").all(), "G3 必须 fail（层内 FDR 全零）"
    assert (out["proceed"] == "False").all()
    assert (pd.to_numeric(out["q_adj"]) >= 0.05).all()

    repro.save_table(
        out, "t19_candidates_microbiome.tsv",
        layer="microbiome", subdir="eda", rec=rec,
        note="t16 -> t19 移交候选行（26 行 G2b：7 物种 + 19 通路），全部 gate_fail",
    )
    print(f"total rows: {len(out)}")

    summary = {
        "n_rows": int(len(out)),
        "n_species": int((out["axis"] == "microbiome_species").sum()),
        "n_pathway": int((out["axis"] == "microbiome_pathway").sum()),
        "all_g3_fail": bool((out["G3"] == "fail").all()),
        "all_proceed_false": bool((out["proceed"] == "False").all()),
        "mde_g_species": {"DL_vs_NL": 0.86032, "DPN_vs_ND": 0.82623},
        "mde_g_pathway": {"DL_vs_NL": 0.91013, "DPN_vs_ND": 0.87407},
        "note": "UA x ARGSYN-PWY 属整合层（t23 跨层扫描唯一存活功能层关联），不在本表",
    }
    repro.save_json(summary, "eda_08_summary.json", layer="microbiome", subdir="eda", rec=rec)
    repro.finish_run(rec)


if __name__ == "__main__":
    main()
