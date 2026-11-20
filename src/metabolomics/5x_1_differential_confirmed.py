#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""5x_1_differential_confirmed.py — t5 deliverable ①: 差异分析正式化.

内容 (design note m00162 + 原任务①):
  - limma (Age+Gender+BMI 强制协变量, C3) 与 Wilcoxon 交叉验证的正式合并表:
    每个 feature × mode × contrast × {unadjusted, adjusted} 一行, 带
    level / ms2_score / chemical_class / AUC / hedges_g / 两种方法的 p/q;
  - BH-replay 自检 (R25.4 永久项): 对两个方法各自按家族重算 BH, 断言与表中 q 一致;
  - AUC 用 MC.matrix(mode, transform="clr", drop_is=True) 重算 (方向: a 组 > b 组
    的概率, Mann-Whitney U 口径), 与 G4 的 ΔAUC>=0.03 门槛对照 (|AUC-0.5|);
  - 汇总: POS DL_vs_NL adjusted Wilcoxon 11 = B(ii) 3 + B(iii) 8; NEG adjusted 0;
    limma adjusted 0 (两 mode, 两 contrast); DPN_vs_ND 全 0。
输入只读 t17 已交付的 eda/limma/limma_all.tsv 与 eda/univariate/wilcoxon_all.tsv
(不重做探索); 矩阵读入全部走 utils.io / meta_common (C4)。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sst

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import io, repro  # noqa: E402
from utils import paths as P  # noqa: E402
import meta_common as MC  # noqa: E402

EDA = P.out(layer="metabolomics", subdir="eda")
CONFIRMED = P.out(layer="metabolomics", subdir="confirmed")

CONTRASTS = ["DL_vs_NL", "DPN_vs_ND"]


def bh_replay(df: pd.DataFrame, p_col: str, q_col: str, group_cols: list[str]) -> dict:
    """R25.4: 按家族重算 BH 并对照; 返回 mismatch 统计 (自适应家族口径)。"""
    from utils import stats as pstats

    res = {"grouping": "+".join(group_cols), "n_groups": 0, "n_rows": 0,
           "max_abs_diff": 0.0, "n_mismatch": 0}
    sub = df.dropna(subset=[p_col]).copy()
    for _, g in sub.groupby(group_cols, sort=False):
        res["n_groups"] += 1
        res["n_rows"] += len(g)
        q_rep = pstats.bh_fdr(g[p_col].to_numpy(float))
        diff = np.abs(q_rep - g[q_col].to_numpy(float))
        res["max_abs_diff"] = max(res["max_abs_diff"], float(np.nanmax(diff)) if len(diff) else 0.0)
        res["n_mismatch"] += int((diff > 1e-9).sum())
    return res


def auc_mwu(vals_a: np.ndarray, vals_b: np.ndarray) -> float:
    """P(x_a > x_b) via Mann-Whitney U (ties -> 0.5)."""
    vals_a = vals_a[~np.isnan(vals_a)]
    vals_b = vals_b[~np.isnan(vals_b)]
    if len(vals_a) == 0 or len(vals_b) == 0:
        return np.nan
    u = sst.mannwhitneyu(vals_a, vals_b, alternative="two-sided").statistic
    return float(u / (len(vals_a) * len(vals_b)))


def main() -> None:
    rec = repro.start_run(__file__, output_dir=CONFIRMED, seeds={})
    try:
        limma = pd.read_csv(EDA / "limma" / "limma_all.tsv", sep="\t")
        wilcox = pd.read_csv(EDA / "univariate" / "wilcoxon_all.tsv", sep="\t")

        # ---- C3 验证: adjusted 行协变量必须是 Age+Gender+BMI ----
        adj_l = limma[limma.adjusted.astype(str).str.upper().eq("TRUE")]
        covs = sorted(set(str(c) for c in adj_l["covariates"].dropna()))
        assert covs == ["Age+Gender+BMI"], f"limma adjusted covariates = {covs}"
        adj_w = wilcox[wilcox.adjusted.astype(str).str.upper() == "TRUE"]
        assert len(adj_w) > 0 and len(adj_l) > 0

        # ---- BH replay 自检 (R25.4) ----
        limma_rep = bh_replay(limma, "p_value", "adj_p_BH", ["mode", "contrast", "adjusted"])
        assert limma_rep["n_mismatch"] == 0, limma_rep
        # Wilcoxon: 先试 (mode, contrast, stratum, adjusted), 不行退 (mode, contrast, adjusted)
        wrep = bh_replay(wilcox, "p_value", "q_BH", ["mode", "contrast", "stratum", "adjusted"])
        if wrep["n_mismatch"] != 0:
            wrep2 = bh_replay(wilcox[wilcox["stratum"] == "all"], "p_value", "q_BH",
                              ["mode", "contrast", "adjusted"])
            if wrep2["n_mismatch"] == 0:
                wrep = {**wrep2, "note": "stratum=all families only; stratum rows re-BH'd "
                                         "within (mode, contrast, stratum, adjusted)"}
                wstrat = bh_replay(wilcox[wilcox["stratum"] != "all"], "p_value", "q_BH",
                                   ["mode", "contrast", "stratum", "adjusted"])
                assert wstrat["n_mismatch"] == 0, wstrat
        assert wrep["n_mismatch"] == 0, wrep

        # ---- AUC 重算 (CLR 矩阵, 生物学特征) ----
        auc_rows = []
        for mode in MC.MODES:
            mat = MC.matrix(mode, transform="clr", drop_is=True)
            dsn = MC.design().loc[mat.index]
            g1 = (dsn["Group1"] == "NL").to_numpy() if mode else None
            for contrast in CONTRASTS:
                a_lab, b_lab = contrast.split("_vs_")
                if contrast == "DL_vs_NL":
                    ia = (dsn["Group1"] == a_lab).to_numpy()
                    ib = (dsn["Group1"] == b_lab).to_numpy()
                else:
                    ia = (dsn["Group2"] == a_lab).to_numpy()
                    ib = (dsn["Group2"] == b_lab).to_numpy()
                mva = mat.to_numpy()[ia]
                mvb = mat.to_numpy()[ib]
                for j, f in enumerate(mat.columns):
                    auc_rows.append((mode, str(f), contrast, auc_mwu(mva[:, j], mvb[:, j])))
        auc = pd.DataFrame(auc_rows, columns=["mode", "feature_id", "contrast", "auc"])
        assert auc.auc.notna().all()

        # ---- 正式合并表 ----
        w_all = wilcox[wilcox["stratum"] == "all"].copy()
        key = ["mode", "feature_id", "contrast"]
        ann_cols = ["level", "ms2_score", "chemical_class", "is_plasmalogen",
                    "definition_contaminated", "contrast_note"]
        ann = (w_all[key + ann_cols].drop_duplicates(subset=key))
        m = limma.merge(ann, on=key, how="left")
        w_keep = w_all[key + ["adjusted", "p_value", "q_BH", "n_a", "n_b", "median_a",
                              "median_b", "hl_shift", "hedges_g", "mde_80"]].rename(
            columns={"p_value": "p_wilcoxon", "q_BH": "q_wilcoxon"})
        m = m.merge(w_keep, on=key + ["adjusted"], how="outer")
        m = m.merge(auc, on=key, how="left")
        m["auc_minus_half"] = (m["auc"] - 0.5).abs()
        m["g4_dauc_003"] = m["auc_minus_half"] >= 0.03
        m["cross_val_both_q05"] = (m["q_wilcoxon"] < 0.05) & (m["adj_p_BH"] < 0.05)
        m = m.rename(columns={"p_value": "p_limma", "adj_p_BH": "q_limma"})
        m = m.sort_values(["mode", "contrast", "adjusted", "feature_id"]).reset_index(drop=True)
        repro.save_table(m, "differential_confirmed.tsv", layer="metabolomics",
                         subdir="confirmed", rec=rec,
                         note="t5 deliverable 1: formal differential table joining t17 limma "
                              "(covariates Age+Gender+BMI, asserted) and Wilcoxon rows with "
                              "recomputed AUC (CLR matrix, MWU orientation a>b); BH replay "
                              "asserted on both methods (R25.4); definition_contaminated "
                              "carries the C6 flag for DL_vs_NL")

        # ---- 汇总 ----
        is_adj = m.adjusted.astype(str).str.upper() == "TRUE"
        rows = []
        for (mode, contrast, adj), g in m.groupby(["mode", "contrast", "adjusted"]):
            glm = g.dropna(subset=["q_limma"])
            gwi = g.dropna(subset=["q_wilcoxon"])
            hit_w = gwi[gwi.q_wilcoxon < 0.05]
            row = dict(
                mode=mode, contrast=contrast, adjusted=adj,
                n_rows=len(g),
                n_limma=int(len(glm)), n_q05_limma=int((glm.q_limma < 0.05).sum()),
                min_q_limma=float(glm.q_limma.min()) if len(glm) else np.nan,
                n_wilcoxon=int(len(gwi)), n_q05_wilcoxon=int((gwi.q_wilcoxon < 0.05).sum()),
                min_q_wilcoxon=float(gwi.q_wilcoxon.min()) if len(gwi) else np.nan,
                n_both_methods=int(g.cross_val_both_q05.fillna(False).sum()),
                n_hits_Bii=int((hit_w.level == "B(ii)").sum()),
                n_hits_Biii=int((hit_w.level == "B(iii)").sum()),
                n_hits_plasmalogen=int(hit_w.is_plasmalogen.astype(str)
                                       .str.upper().eq("TRUE").sum()) if len(hit_w) else 0,
                n_hits_g4_dauc=int((hit_w.g4_dauc_003).sum()) if len(hit_w) else 0,
            )
            rows.append(row)
        summ = pd.DataFrame(rows)
        repro.save_table(summ, "differential_confirmed_summary.tsv", layer="metabolomics",
                         subdir="confirmed", rec=rec,
                         note="per family: n_q05_limma / n_q05_wilcoxon / both / by-level counts")

        # ---- 断言 t17 已知结论 ----
        s = summ.set_index(["mode", "contrast", "adjusted"])
        pos_adj = s.loc[("POS", "DL_vs_NL", True)]
        assert int(pos_adj.n_q05_wilcoxon) == 11, pos_adj
        assert int(pos_adj.n_hits_Bii) == 3 and int(pos_adj.n_hits_Biii) == 8, pos_adj
        neg_adj = s.loc[("NEG", "DL_vs_NL", True)]
        assert int(neg_adj.n_q05_wilcoxon) == 0 and int(neg_adj.n_q05_limma) == 0, neg_adj
        pos_adj_lm = int(s.loc[("POS", "DL_vs_NL", True)].n_q05_limma)
        assert pos_adj_lm == 0, pos_adj_lm
        dpn = s.loc[("POS", "DPN_vs_ND", True)]
        assert int(dpn.n_q05_wilcoxon) == 0 and int(dpn.n_q05_limma) == 0, dpn

        headline = dict(
            bh_replay_limma=limma_rep,
            bh_replay_wilcoxon=wrep,
            auc_n=len(auc),
            pos_dl_adj_wilcoxon=int(pos_adj.n_q05_wilcoxon),
            pos_dl_adj_Bii=int(pos_adj.n_hits_Bii),
            pos_dl_adj_Biii=int(pos_adj.n_hits_Biii),
            pos_dl_adj_limma=pos_adj_lm,
            neg_dl_adj_any=0,
            dpn_adj_any=0,
            covariates_asserted="Age+Gender+BMI",
            c6_flag="definition_contaminated=True on DL_vs_NL rows (lipid criteria define Group1)",
            wording="no causal verbs; negatives carry MDE/boundary (C14.3)",
        )
        repro.save_json(headline, "differential_confirmed_headline.json", layer="metabolomics",
                        subdir="confirmed", rec=rec)
        print(summ.to_string(index=False))
        repro.finish_run(rec)
        print("DONE 5x_1_differential_confirmed")
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    main()
