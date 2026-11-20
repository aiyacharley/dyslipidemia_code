"""Lead 独立抽查：功能冗余指数的核心关系（不改动 t16 的正式交付）。

目的：在 t16 正式交付前，先回答 `03_t19_decision_rubric.md` 里 S-A 故事的
生死线问题 —— 冗余指数与 alpha 多样性（Shannon / 丰富度）之间是
"同一件事"还是"独立信息"。若偏相关接近 0，S-A 可直接按 G 门槛出局。

输出：outputs/99_repro/lead_check/redundancy_probe.tsv
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from utils import io  # noqa: E402

OUT = ROOT / "outputs" / "99_repro" / "lead_check"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> int:
    meta = io.read_metadata()
    pathways = io.pathways_unstratified()
    species = io.read_species()

    # ---- 分层通路表：每 (pathway, species) 一行 -------------------------
    raw = pd.read_csv(ROOT / "data" / "raw" / "pathabundance_relab.tsv",
                      sep="\t", index_col=0)
    raw = raw.loc[:, meta.index]
    idx = raw.index.astype(str)
    is_strat = idx.str.contains(r"\|g__|\|s__", regex=True)
    strat = raw.loc[is_strat].copy()
    pw = np.array([x.split("|")[0] for x in strat.index])
    sp = np.array([x.split("|")[1] for x in strat.index])
    mat = strat.values.astype(float)

    # ---- 逐通路算 N_eff = 1 / sum(p_i^2) --------------------------------
    rows = []
    for name in pd.unique(pw):
        sel = pw == name
        m = mat[sel]
        total = m.sum(axis=0)
        # 只有该通路在该样本有贡献时才定义 N_eff
        p = np.divide(m, total, out=np.zeros_like(m), where=total > 0)
        hhi = (p ** 2).sum(axis=0)
        neff = np.divide(1.0, hhi, out=np.full_like(hhi, np.nan), where=hhi > 0)
        n_contrib = (m > 0).sum(axis=0)
        for j, s in enumerate(meta.index):
            rows.append((name, s, total[j], neff[j], n_contrib[j]))
    per_pw = pd.DataFrame(rows, columns=["pathway", "SampleID", "abund",
                                         "n_eff", "n_contrib"])

    # 以通路丰度为权重，得到每样本的"群落加权冗余"
    per_pw["w"] = per_pw["abund"]
    def wavg(g):
        ok = g["n_eff"].notna() & (g["w"] > 0)
        if not ok.any():
            return np.nan
        return float(np.average(g.loc[ok, "n_eff"], weights=g.loc[ok, "w"]))
    community = per_pw.groupby("SampleID").apply(wavg)
    community = community.reindex(meta.index).rename("n_eff_weighted")

    # 冗余指数 R = 实际贡献的 (通路,物种) 名义容量 / 有效容量
    cap = per_pw.groupby("SampleID").apply(
        lambda g: float(g["n_contrib"].sum())
    ).reindex(meta.index)
    eff = per_pw.groupby("SampleID").apply(
        lambda g: float(g.loc[g["n_eff"].notna(), "n_eff"].sum())
    ).reindex(meta.index)
    redundancy = (cap / eff).rename("redundancy_ratio")

    # ---- alpha 多样性（物种层，10% 流行率过滤后） -----------------------
    sp_prev = (species > 0).mean(axis=0)
    sp_f = species.loc[:, sp_prev >= 0.10]
    prop = sp_f.div(sp_f.sum(axis=1), axis=0)
    shannon = -(prop * np.log(prop.where(prop > 0))).sum(axis=1).rename("shannon")
    richness = (sp_f > 0).sum(axis=1).rename("richness")

    df = pd.concat([community, redundancy, shannon, richness], axis=1)
    df["Gender"] = meta["Gender"]
    df["Age"] = meta["Age"]
    df["BMI"] = meta["BMI"]
    df["Group1"] = meta["Group1"]
    df["Group2"] = meta["Group2"]
    df["Shi_score"] = meta["Shi_score"]
    df.to_csv(OUT / "redundancy_probe.tsv", sep="\t")

    def partial_r(x, y, z):
        d = pd.DataFrame({"x": x, "y": y, "z": z}).dropna()
        if len(d) < 10:
            return np.nan, np.nan, len(d)
        rx = stats.rankdata(d.x); ry = stats.rankdata(d.y); rz = stats.rankdata(d.z)
        rx = rx - rz * np.cov(rx, rz)[0, 1] / np.var(rz)
        ry = ry - rz * np.cov(ry, rz)[0, 1] / np.var(rz)
        res = stats.pearsonr(rx, ry)
        return float(res.statistic), float(res.pvalue), len(d)

    print("== 描述 ==")
    print(df[["n_eff_weighted", "redundancy_ratio", "shannon",
              "richness"]].describe().round(4).to_string())

    print("\n== S-A 生死线：冗余 vs 多样性的偏相关 ==")
    tests = [
        ("redundancy_ratio", "shannon", None),
        ("redundancy_ratio", "shannon", "richness"),
        ("redundancy_ratio", "richness", "shannon"),
        ("n_eff_weighted", "shannon", "richness"),
    ]
    out_rows = []
    for x, y, z in tests:
        if z is None:
            d = df[[x, y]].dropna()
            r, p = stats.spearmanr(d[x], d[y])
            n = len(d)
        else:
            r, p, n = partial_r(df[x], df[y], df[z])
        tag = f"{x} ~ {y}" + (f" | {z}" if z else " (zero-order)")
        print(f"  {tag:45s} r={r:+.4f}  p={p:.4g}  n={n}")
        out_rows.append((tag, r, p, n))

    print("\n== 冗余与分组 / 性别 ==")
    for col in ["Group1", "Group2"]:
        for metric in ["redundancy_ratio", "n_eff_weighted", "shannon"]:
            lv = sorted(df[col].dropna().unique())
            a = df.loc[df[col] == lv[0], metric].dropna()
            b = df.loc[df[col] == lv[1], metric].dropna()
            p = stats.mannwhitneyu(a, b).pvalue
            print(f"  {metric:20s} {col} {lv[0]} vs {lv[1]}: p={p:.4g}")
    for metric in ["redundancy_ratio", "n_eff_weighted"]:
        a = df.loc[df.Gender == 0, metric].dropna()
        b = df.loc[df.Gender == 1, metric].dropna()
        print(f"  {metric:20s} sex: p={stats.mannwhitneyu(a, b).pvalue:.4g}")

    pd.DataFrame(out_rows, columns=["test", "r", "p", "n"]).to_csv(
        OUT / "redundancy_partial_corr.tsv", sep="\t", index=False)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



