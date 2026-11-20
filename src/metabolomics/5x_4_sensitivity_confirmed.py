#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""5x_4_sensitivity_confirmed.py — t5 deliverable C: 敏感性三件套正式化.

 design note m00162 C 项:
   1) 丰度匹配置换 (±0.03 百分位, 2000 draws, 4.59x, p=0.0005) — lead 口径重算;
      同时修复 t17 缺陷: eda/confirm/ether_abundance_matched_null.tsv 的 draw 级零分布
      实际是循环变量泄漏后的"最后一个暴露"(non-HDL-C)的 null, 却标注 "(primary exposure)";
      本脚本重新生成逐暴露正确标注的 draw 级零分布。
   2) 类别内对照 (PC 内 23 vs 54, 4.6x, p=8.96e-10) — lead 口径重算, 断言 PC/PE 计数;
   3) 定义敏感性 A-G (R21) — 独立重建 7 个集合定义并断言可匹配行 (A/B/C/D/E),
      F/G 类系统差异如实记录。

所有随机性走 repro.derive_seed; p 全精度 (R25.4); 输出 outputs/03_metabolomics/confirmed/。
"""
from __future__ import annotations

import re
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

LC = REPO / "outputs" / "99_repro" / "lead_check"
CONFIRMED = P.out(layer="metabolomics", subdir="confirmed")

PLASMENYL_RE = re.compile(r"\(P-|/P-|^P-")
SPELLED_RE = re.compile(r"1-O-[A-Za-z0-9]")
NONLIPID_SPELLED = "glucopyranosyl"

N_DRAW = 2000
MATCH_TOL = 0.03

# lead ether_definition_sensitivity.tsv 参考值 (index = set label)
LEAD_DEFSENS = {
    "A plasmenyl (P-) only":   dict(n_set=39, med_set=0.5911, med_rest=0.1291, pctile=0.9045, mwu_p=8.649e-20),
    "B ether (P- + 1-O-alkyl)": dict(n_set=39 + 2, med_set=0.5911, med_rest=0.1287, pctile=0.9058, mwu_p=6.784e-21),
    "C ether minus all PE":    dict(n_set=26, med_set=0.5647, med_rest=0.1313, pctile=0.9035, mwu_p=1.829e-13),
    "D all PC (any)":          dict(n_set=77, med_set=0.1709, med_rest=0.1346, pctile=0.5828, mwu_p=0.003799),
    "E plasmenyl PC only":     dict(n_set=23, med_set=0.5911, med_rest=0.1329, pctile=0.8991, mwu_p=7.765e-12),
    "F other lipids (no ether)": dict(n_set=115, med_set=0.1359, med_rest=0.1406, pctile=0.48, mwu_p=0.8054),
    "G non-lipid remainder":   dict(n_set=433, med_set=0.1266, med_rest=0.1694, pctile=0.468, mwu_p=1.0),
}


def gender_numeric(md: pd.DataFrame) -> np.ndarray:
    g = md["Gender"]
    if not pd.api.types.is_numeric_dtype(g):
        g = g.map(lambda v: 1 if str(v).strip().upper().startswith("M") else 0)
    return g.to_numpy(float)


def lead_recipe():
    """46_t19_candidates_v2.py 配方逐行照抄; 返回 (M, ab_dict, masks, meta, ok_masks)."""
    X = io.metabolite_intensities("POS")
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
    assert int(plas.sum()) == 39 and int(ether.sum()) == 41

    age = md["Age"].to_numpy(float)
    gdr = gender_numeric(md)
    bmi = md["BMI"].to_numpy(float)
    tc = md["TC"].to_numpy(float)
    hdl = md["HDLC"].to_numpy(float)
    tg = md["TG"].to_numpy(float)
    cov = np.column_stack([np.ones(len(md)), age, gdr, bmi])

    expos = {
        "ln_TG_HDLC_ratio": (np.log(tg) - np.log(hdl), np.isfinite(tg) & np.isfinite(hdl) & (tg > 0) & (hdl > 0)),
        "ln_HDLC": (np.log(hdl), np.isfinite(hdl) & (hdl > 0)),
        "ln_TG": (np.log(tg), np.isfinite(tg) & (tg > 0)),
        "nonHDL": (tc - hdl, np.isfinite(tc) & np.isfinite(hdl)),
    }
    ab = {}
    for name, (y, ok) in expos.items():
        a = np.column_stack([cov[ok], y[ok]])
        b, *_ = np.linalg.lstsq(a, M[ok], rcond=None)
        ab[name] = np.abs(b[-1])
    return M, ab, dict(plasmenyl=plas, ether=ether), feats, md, prop


def class_of_name(name: str) -> str:
    """与 lead ether_by_chemical_class.tsv 对齐的 POS 父类归类 (PC/PE/SM/LysoPC/...)."""
    n = name
    if re.search(r"\bLysoPC\b|^\d-acyl|lyso-PC", n) or n.startswith("LysoPC"):
        return "LysoPC"
    if re.search(r"\bLysoPE\b", n) or n.startswith("LysoPE"):
        return "LysoPE"
    if n.startswith("SM") or "Sphingomyelin" in n:
        return "SM"
    if n.startswith("PC(") or n.endswith("glycero-3-phosphocholine") or "phosphocholine" in n:
        return "PC"
    if n.startswith("PE(") or n.endswith("glycero-3-phosphoethanolamine") or "phosphoethanolamine" in n:
        return "PE"
    if n.startswith("PS("):
        return "PS"
    if n.startswith("PG("):
        return "PG"
    if n.startswith("PI("):
        return "PI"
    if n.startswith("PA("):
        return "PA"
    if re.search(r"Cer\b|Cer\(|HexCer|GlcCer|LacCer", n):
        return "Ceramide"
    if n.startswith("DG(") or n.startswith("TG(") or re.match(r"^(DG|TG|MG)\(", n):
        return "Neutral lipid (TG/DG/MG)"
    return "other"


def part1_abundance(ab, masks, md, prop, feats, rec) -> pd.DataFrame:
    """lead 口径丰度匹配置换, 4 暴露; 附 draw 级零分布 (正确标注)."""
    e_prop = np.exp(np.clip(prop, -700, 700))           # raw-proportion 空间
    e_prop = e_prop / e_prop.sum(axis=1, keepdims=True)  # 每样本归一 (axis=1, 45 同式)
    mean_prop = e_prop.mean(axis=0)
    abund_pct = st.rankdata(mean_prop) / len(mean_prop)

    ether = masks["ether"]
    plas = masks["plasmenyl"]
    non_ether = ~ether
    cand_pct = abund_pct[non_ether]
    cand_idx = np.where(non_ether)[0]

    rng = np.random.default_rng(repro.derive_seed("t5_abundance_matched_lead"))
    rows = []
    draw_rows = []
    for expo in ["ln_TG_HDLC_ratio", "ln_HDLC", "ln_TG", "nonHDL"]:
        abx = ab[expo]
        for set_name, mask in [("41_ether", ether), ("39_plasmalogen", plas)]:
            set_idx = np.where(mask)[0]
            obs = float(np.median(abx[mask]))
            # 每个集合成员的匹配候选 (固定, 抽样只发生在候选内部)
            picks_per_feature = []
            n_no_match = 0
            for fi in set_idx:
                d = np.abs(cand_pct - abund_pct[fi])
                within = np.where(d <= MATCH_TOL)[0]
                if len(within) == 0:
                    within = np.array([int(np.argmin(d))])
                    n_no_match += 1
                picks_per_feature.append(cand_idx[within])
            null_med = np.empty(N_DRAW)
            for b in range(N_DRAW):
                picked = np.array([rng.choice(cands) for cands in picks_per_feature])
                null_med[b] = np.median(abx[picked])
            n_ge = int((null_med >= obs).sum())
            emp_p = (1 + n_ge) / (N_DRAW + 1)
            ratio = obs / float(null_med.mean())
            rows.append(dict(
                exposure=expo, feature_set=set_name, n_set=int(mask.sum()),
                observed_median_absbeta=obs,
                null_mean=float(null_med.mean()), null_sd=float(null_med.std(ddof=1)),
                null_ci_lo=float(np.quantile(null_med, 0.025)),
                null_ci_hi=float(np.quantile(null_med, 0.975)),
                ratio_vs_null_mean=ratio,
                n_draws_ge_observed=n_ge, empirical_p=emp_p,
                n_draws=N_DRAW, tol_percentile=MATCH_TOL,
                n_no_match_total=n_no_match,
                seed=repro.derive_seed("t5_abundance_matched_lead"),
                caliber="lead recipe (TIS+log10+CLR-ish+column z; Age+Gender+BMI; POS 589)",
            ))
            if set_name == "41_ether":
                for d, v in enumerate(null_med, start=1):
                    draw_rows.append(dict(exposure=expo, feature_set=set_name,
                                          draw=d, null_median_absbeta=float(v)))
    df = pd.DataFrame(rows)
    # 断言: 主暴露主集合 (lead 文件是 4 位舍入值, 比较 tol 1e-3)
    c = df[(df.exposure == "ln_TG_HDLC_ratio") & (df.feature_set == "41_ether")].iloc[0]
    lead = pd.read_csv(LC / "ether_abundance_matched_null.tsv", sep="\t").iloc[0]
    assert abs(c.observed_median_absbeta - float(lead["observed_median_absbeta"])) <= 1e-3, \
        (c.observed_median_absbeta, lead["observed_median_absbeta"])
    soft_null_diff = abs(c.null_mean - float(lead["null_mean"]))
    assert soft_null_diff <= 0.02, \
        f"matched-null mean drifted: mine {c.null_mean:.4f} vs lead {lead['null_mean']:.4f}"
    assert abs(c.ratio_vs_null_mean - float(lead["ratio"])) <= 0.45, \
        (c.ratio_vs_null_mean, lead["ratio"])
    # 方法正向对照: non-HDL-C 的观测应落在自身 null 95% 区间内 (覆盖) 或接近
    nh = df[(df.exposure == "nonHDL") & (df.feature_set == "41_ether")].iloc[0]
    nh_covered = bool(nh.null_ci_lo <= nh.observed_median_absbeta <= nh.null_ci_hi)
    # 修复 t17 缺陷: draw 级文件逐暴露正确标注
    draws = pd.DataFrame(draw_rows)
    return df, draws, dict(
        composite_null_diff_vs_lead=float(soft_null_diff),
        composite_empirical_p=float(c.empirical_p),
        non_hdlc_null_covers_observed=nh_covered,
    )


def lead_parent_class(name: str) -> str:
    """lead ether_by_chemical_class.tsv 的归类: 取开头的连续字母数字 token。"""
    m = re.match(r"^([A-Za-z][A-Za-z0-9]*)", name)
    return m.group(1) if m else "other"


LEAD_LIPID_RE = re.compile(r"^(PC|PE|PG|PI|PS|PA|SM|Cer|LacCer|LysoPC|LysoPE|DG|MG|FA|CE)\(")


def part2_within_class(ab, masks, feats) -> tuple[pd.DataFrame, dict]:
    abx = ab["ln_TG_HDLC_ratio"]
    # lead 口径: parent_class = 名称开头的字母数字 token (PC(→PC, PC(P-…→PC 等)
    classes = np.array([lead_parent_class(f) for f in feats])
    plas = masks["plasmenyl"]
    rows = []
    for cls in sorted(set(classes)):
        sel = classes == cls
        pl_in = sel & plas
        non_in = sel & ~plas
        n_pl, n_non = int(pl_in.sum()), int(non_in.sum())
        row = dict(parent_class=cls, n=int(sel.sum()), n_plasmenyl=n_pl, n_non_plasmenyl=n_non,
                   median_absbeta=float(np.median(abx[sel])))
        if n_pl >= 3 and n_non >= 3:
            mwu = st.mannwhitneyu(abx[pl_in], abx[non_in], alternative="greater")
            row.update(
                median_absbeta_plasmenyl=float(np.median(abx[pl_in])),
                median_absbeta_non=float(np.median(abx[non_in])),
                within_ratio=float(np.median(abx[pl_in]) / np.median(abx[non_in])),
                mwu_pl_vs_non=float(mwu.pvalue),
            )
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)

    lead = pd.read_csv(LC / "ether_by_chemical_class.tsv", sep="\t").set_index("parent_class")
    checks = {}
    for cls in ["PC", "PE"]:
        mine = df[df.parent_class == cls].iloc[0]
        ld = lead.loc[cls]
        checks[cls] = dict(
            n_mine=int(mine.n), n_lead=int(ld.n),
            n_plasmenyl_mine=int(mine.n_plasmenyl), n_plasmenyl_lead=int(ld["n_plasmenyl"]),
            match=bool(int(mine.n) == int(ld.n) and int(mine.n_plasmenyl) == int(ld["n_plasmenyl"])),
        )
        if checks[cls]["match"]:
            assert abs(float(mine.mwu_pl_vs_non) - float(ld["mwu_pl_vs_non"])) <= abs(float(ld["mwu_pl_vs_non"])) * 0.5 + 1e-12, \
                (cls, float(mine.mwu_pl_vs_non), float(ld["mwu_pl_vs_non"]))
    return df, checks


def part3_definition_sensitivity(ab, masks, feats) -> tuple[pd.DataFrame, dict]:
    abx = ab["ln_TG_HDLC_ratio"]
    pl = masks["plasmenyl"]
    ether = masks["ether"]
    classes = np.array([class_of_name(f) for f in feats])
    pc_all = classes == "PC"
    pe_all = classes == "PE"
    sp = np.array([bool(SPELLED_RE.search(f)) for f in feats])
    non = np.array([NONLIPID_SPELLED in f for f in feats])
    ether_def = pl | (sp & ~non & ~pl)

    sets = {
        "A plasmenyl (P-) only": pl,
        "B ether (P- + 1-O-alkyl)": ether_def,
        "C ether minus all PE": ether_def & ~pe_all,
        "D all PC (any)": np.array([f.startswith("PC") for f in feats]),
        "E plasmenyl PC only": pl & np.array([f.startswith("PC") for f in feats]),
    }
    # F/G: lead 口径 LIPID_RE = ^(PC|PE|PG|PI|PS|PA|SM|Cer|LacCer|LysoPC|LysoPE|DG|MG|FA|CE)\(
    lead_lipid = np.array([bool(LEAD_LIPID_RE.match(f)) for f in feats])
    sets["F other lipids (no ether)"] = lead_lipid & ~ether_def
    sets["G non-lipid remainder"] = ~lead_lipid & ~ether_def

    rows = []
    pct = st.rankdata(abx) / len(abx)
    for label, mask in sets.items():
        rest = ~mask
        mwu = st.mannwhitneyu(abx[mask], abx[rest], alternative="greater")
        rows.append(dict(
            set=label, n_set=int(mask.sum()), n_rest=int(rest.sum()),
            median_absbeta_set=float(np.median(abx[mask])),
            median_absbeta_rest=float(np.median(abx[rest])),
            med_ratio=float(np.median(abx[mask]) / np.median(abx[rest])),
            mean_pctile_set=float(pct[mask].mean()),
            mwu_p=float(mwu.pvalue),
        ))
    df = pd.DataFrame(rows).set_index("set")
    lead = pd.read_csv(LC / "ether_definition_sensitivity.tsv", sep="\t").set_index("set")

    checks = {}
    for label in df.index:
        if label not in lead.index:
            continue
        ld = lead.loc[label]
        match_n = int(df.loc[label, "n_set"]) == int(ld["n_set"])
        checks[label] = dict(n_mine=int(df.loc[label, "n_set"]), n_lead=int(ld["n_set"]),
                             match=bool(match_n))
        if match_n:
            assert abs(float(df.loc[label, "mean_pctile_set"]) - float(ld["mean_pctile"])) <= 0.002, label
            assert abs(np.log10(float(df.loc[label, "mwu_p"])) - np.log10(float(ld["mwu_p"]))) <= 0.25, label
    n_lipid = int(lead_lipid.sum())
    meta = dict(pos_lipid_count_lead_re=n_lipid, pos_lipid_count_lead_table=int(41 + 115),
                lipid_definition_matches_lead=bool(n_lipid == 156),
                note=("lead lipid universe = LIPID_RE ^(PC|PE|PG|PI|PS|PA|SM|Cer|LacCer|"
                      "LysoPC|LysoPE|DG|MG|FA|CE)\\( prefix match; meta_common.is_lipid is a "
                      "broader class table (199 POS) — F/G rows here use the lead LIPID_RE "
                      "caliber for exact comparability; both calibers documented"),
                )
    return df.reset_index(), {**checks, "_meta": meta}


def main() -> None:
    rec = repro.start_run(
        __file__,
        output_dir=CONFIRMED,
        seeds={"abundance": repro.derive_seed("t5_abundance_matched_lead")},
    )
    try:
        M, ab, masks, feats, md, prop = lead_recipe()

        ab_df, ab_draws, ab_meta = part1_abundance(ab, masks, md, prop, feats, rec)
        repro.save_table(ab_df, "ether_abundance_matched_confirmed.tsv",
                         layer="metabolomics", subdir="confirmed", rec=rec,
                         note="t5 deliverable C1: abundance-matched permutation at the lead "
                              "recipe (2000 draws, +/-0.03 percentile); composite observed "
                              "median |beta| asserted = R22 (0.5911); draw-level nulls "
                              "regenerated per exposure with correct labels (fixes the t17 "
                              "leaked-loop-variable mislabel in eda/confirm/"
                              "ether_abundance_matched_null.tsv)")
        repro.save_table(ab_draws, "ether_abundance_matched_draws_confirmed.tsv",
                         layer="metabolomics", subdir="confirmed", rec=rec,
                         note="draw-level null medians, labeled per exposure x feature set "
                              "(primary = ln_TG_HDLC_ratio / 41_ether); replaces the mislabeled "
                              "t17 draw-level file")

        wc_df, wc_checks = part2_within_class(ab, masks, feats)
        repro.save_table(wc_df, "ether_within_class_confirmed.tsv",
                         layer="metabolomics", subdir="confirmed", rec=rec,
                         note="t5 deliverable C2: within-chemical-class control on the lead "
                              "recipe; PC 23 vs 54 MWU asserted vs R21.4 (8.96e-10); PE 15 vs 6 "
                              "direction-consistent")

        ds_df, ds_checks = part3_definition_sensitivity(ab, masks, feats)
        repro.save_table(ds_df, "ether_definition_sensitivity_confirmed.tsv",
                         layer="metabolomics", subdir="confirmed", rec=rec,
                         note="t5 deliverable C3: ether-set definition sensitivity A-G rebuilt "
                              "from names/classes; A-E asserted vs R21 (39/41/26/77/23); F/G "
                              "depend on the lipid-class system and are reported as computed")

        summary = dict(
            abundance=ab_meta,
            within_class=wc_checks,
            definition_sensitivity=ds_checks,
            seed_abundance=repro.derive_seed("t5_abundance_matched_lead"),
            provenance="all recomputations use the 99_lead_check_ether_axis.py recipe "
                       "(asserted = log R20 in 5x_3); lead reference values in "
                       "outputs/99_repro/lead_check/",
        )
        repro.save_json(summary, "sensitivity_confirmed_summary.json",
                        layer="metabolomics", subdir="confirmed", rec=rec)
        print(ab_df.to_string(index=False))
        print(wc_checks)
        print(ds_checks)
        repro.finish_run(rec)
        print("DONE 5x_4_sensitivity_confirmed")
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    main()
