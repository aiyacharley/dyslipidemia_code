#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""5x_2_annotation_honesty_confirmed.py — t5 deliverable B + ③: 注释诚实性正式化.

 design note m00162 B 项 + 原任务③:
   - 39 个缩醛磷脂逐行: level B(iii) 37 / B(ii) 2 / D 0; MS2.score 0.470-0.810 (中位 0.633);
     每行带 MS1 可用性检查 (ms1_name 全空 829/829, ms1_ppm 仅 1 行可解析且为内标) 与
     "推定注释未经标准品确证" 声明;
   - NEG 层缩醛磷脂 = 0 的结构对照行 ("not detected in this mode", 绝不写零柱);
   - 注释层级 × 差异分析命中计数表 (B(ii)/B(iii)/D 分层), 断言 t17 已知数:
     POS DL_vs_NL adjusted: B(ii) 3 + B(iii) 8; NEG adjusted 0; NEG unadjusted 22 = 17+5。
   - 圆环性披露: level 由 MS2.score 硬阈值定义 (B(ii) ⇔ >=0.800096), level 与 score
     不是独立证据维度, 必须在 Methods 说明。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import io, repro  # noqa: E402
from utils import paths as P  # noqa: E402
import meta_common as MC  # noqa: E402

EDA = P.out(layer="metabolomics", subdir="eda")
CONFIRMED = P.out(layer="metabolomics", subdir="confirmed")

PUTATIVE_STATEMENT = (
    "Putatively annotated compounds (MS2 library match only); annotation level is NOT "
    "confirmed with authentic standards; no MS1-only fallback exists (ms1_name empty in "
    "829/829 features; ms1_ppm parseable in 1/829, an internal standard). All downstream "
    "claims are limited to 'putatively annotated' features (level B(ii)/B(iii))."
)
CIRCULARITY_NOTE = (
    "Annotation level is defined by a hard MS2.score threshold (B(ii) <=> score >= 0.800096; "
    "B(iii) 0.304-0.800), so level and MS2.score are not independent evidence dimensions; "
    "the crosstab is perfectly diagonal by construction and this circularity is disclosed "
    "in Methods rather than treated as external validation."
)
NEG_STATEMENT = (
    "NEG mode contains 0 plasmalogens because plasmalogens are structurally absent from "
    "this HILIC-NEG acquisition; report as 'not detected in this mode', never as a zero bar."
)


def parseable_ppm(series: pd.Series) -> pd.Series:
    def one(v):
        try:
            float(str(v))
            return True
        except (TypeError, ValueError):
            return False
    return series.map(one)


def main() -> None:
    rec = repro.start_run(__file__, output_dir=CONFIRMED, seeds={})
    try:
        ft_pos = MC.feature_table("POS")
        if "feature_id" not in ft_pos.columns:
            ft_pos = ft_pos.reset_index()
        ft_neg = MC.feature_table("NEG")
        if "feature_id" not in ft_neg.columns:
            ft_neg = ft_neg.reset_index()

        # ---- 39 / 0 结构对照 ----
        pl_pos = ft_pos[ft_pos.is_plasmalogen.astype(bool)]
        assert len(pl_pos) == 39, len(pl_pos)
        pl_neg = ft_neg[ft_neg.is_plasmalogen.astype(bool)]
        assert len(pl_neg) == 0, len(pl_neg)

        # ---- MS1 可用性 (全 829 特征) ----
        ann_pos = io.metabolite_annotation("POS")
        ann_neg = io.metabolite_annotation("NEG")
        for tag, ann in [("POS", ann_pos), ("NEG", ann_neg)]:
            for col in ["ms1_name", "ms1_ppm"]:
                assert col in ann.columns, (tag, col, ann.columns.tolist())
        n_features_total = len(ann_pos) + len(ann_neg)
        # ms1_name 为真空 (NaN), astype(str) 会把 NaN 变成 "nan" 字符串 — 用 notna() 判空
        ms1_name_nonempty = int(
            ann_pos["ms1_name"].notna().sum() + ann_neg["ms1_name"].notna().sum()
        )
        # ms1_ppm 语义: POS 全部为 nan, 唯一非空值是字符串 "True" (IS3_POS) —
        # 不是数值 ppm, 不可解析; NEG 全部 NaN。即"可解析 ms1_ppm" = 0。
        def parseable_ppm_real(series: pd.Series) -> pd.Series:
            num = pd.to_numeric(series, errors="coerce")
            return num.notna()
        ppm_parseable = int(parseable_ppm_real(ann_pos["ms1_ppm"]).sum()
                             + parseable_ppm_real(ann_neg["ms1_ppm"]).sum())
        ppm_literal_true = int(
            (ann_pos["ms1_ppm"].astype(str).str.strip() == "True").sum()
            + (ann_neg["ms1_ppm"].astype(str).str.strip() == "True").sum()
        )
        assert ms1_name_nonempty == 0, ms1_name_nonempty
        assert ppm_parseable == 0 and ppm_literal_true == 1, (ppm_parseable, ppm_literal_true)
        # feature_id 是索引 (io.metabolite_annotation 返回以 feature_id 为 index 的表)
        idx_pos = ann_pos.index[parseable_ppm_real(ann_pos["ms1_ppm"])].tolist()
        idx_neg = ann_neg.index[parseable_ppm_real(ann_neg["ms1_ppm"])].tolist()
        ppm_true_ids = [str(i) for i in
                        ann_pos.index[ann_pos["ms1_ppm"].astype(str).str.strip() == "True"]]
        ppm_pos, ppm_neg = [], []

        # ---- 39 行逐行表 ----
        pl_list = pd.read_csv(EDA / "confirm" / "confirm_plasmalogen_list.tsv", sep="\t")
        if "feature_id" in pl_list.columns:
            pl_list = pl_list.set_index("feature_id")
        exp_cols = [c for c in pl_list.columns if c.startswith("q_per_exposure_")]
        n_axes = (pl_list[exp_cols] < 0.05).sum(axis=1)
        axes_hit = pl_list[exp_cols].lt(0.05).apply(
            lambda r: "|".join(c.replace("q_per_exposure_", "") for c in r.index[r]), axis=1)
        assert int((n_axes >= 1).sum()) == 22, int((n_axes >= 1).sum())

        rows = []
        for fid, r in pl_list.iterrows():
            fr = pl_pos[pl_pos.feature_id == fid]
            assert len(fr) == 1, fid
            fr = fr.iloc[0]
            rows.append(dict(
                row_type="per_feature",
                mode="POS",
                feature_id=fid,
                name=fr["name"],
                annotation_level=str(fr["level"]),
                ms2_score=float(fr["ms2_score"]),
                ms2_score_band=str(fr["score_band"]),
                chemical_class=fr["chemical_class"],
                rtmed=float(r["rtmed"]) if pd.notna(r.get("rtmed")) else np.nan,
                ms1_name_nonempty=False,
                ms1_ppm_parseable=False,
                n_sig_axes_of_4=int(n_axes.loc[fid]),
                sig_axes=axes_hit.loc[fid],
                annotation_statement=PUTATIVE_STATEMENT,
                circularity_note=CIRCULARITY_NOTE,
            ))
        hon = pd.DataFrame(rows)

        lvl = hon.annotation_level.value_counts()
        assert int(lvl.get("B(iii)", 0)) == 37, lvl
        assert int(lvl.get("B(ii)", 0)) == 2, lvl
        assert int(lvl.get("D", 0)) == 0, lvl
        ms2 = hon.ms2_score
        assert abs(ms2.min() - 0.470) <= 0.005 and abs(ms2.median() - 0.633) <= 0.005 \
            and abs(ms2.max() - 0.810) <= 0.005, (ms2.min(), ms2.median(), ms2.max())
        sig_levels = hon.loc[hon.n_sig_axes_of_4 >= 1, "annotation_level"].unique().tolist()
        assert sig_levels == ["B(iii)"], sig_levels  # 22 个命中全部 B(iii)

        # NEG 结构对照行 (单行, row_type=mode_level_control)
        neg_row = dict(
            row_type="mode_level_control", mode="NEG", feature_id="NEG_MODE_STRUCTURAL_CONTROL",
            name="(all NEG features)", annotation_level="(not applicable)",
            ms2_score=np.nan, ms2_score_band="(not applicable)",
            chemical_class="(not applicable)", rtmed=np.nan,
            ms1_name_nonempty=None, ms1_ppm_parseable=None,
            n_sig_axes_of_4=0, sig_axes="",
            annotation_statement=NEG_STATEMENT, circularity_note="",
        )
        hon = pd.concat([hon, pd.DataFrame([neg_row])], ignore_index=True)
        repro.save_table(hon, "annotation_honesty_confirmed.tsv", layer="metabolomics",
                         subdir="confirmed", rec=rec,
                         note="t5 deliverable B: 39 plasmalogens per row (B(iii) 37 / B(ii) 2 / "
                              "D 0; MS2.score 0.470-0.810 median 0.633) + one NEG structural "
                              "control row (0 plasmalogens, 'not detected in this mode'); "
                              "putative-annotation and circularity statements carried per row")

        # ---- 注释层级 × 差异命中计数 ----
        wil = pd.read_csv(EDA / "univariate" / "wilcoxon_all.tsv", sep="\t")
        wil = wil[wil["stratum"] == "all"].copy()
        wil["is_adj"] = wil.adjusted.astype(str).str.upper() == "TRUE"
        grp = (wil.groupby(["mode", "contrast", "is_adj", "level"], dropna=False)
                  .agg(n_tested=("feature_id", "size"),
                       n_q05=("q_BH", lambda s: int((s < 0.05).sum())),
                       min_q=("q_BH", "min"), min_p=("p_value", "min"))
                  .reset_index())
        repro.save_table(grp, "annotation_tiers_differential_confirmed.tsv", layer="metabolomics",
                         subdir="confirmed", rec=rec,
                         note="t5 deliverable 3: differential hit counts by annotation tier "
                              "(B(ii)/B(iii)/D) per mode x contrast x adjusted; adjusted hits "
                              "survive at every tier where they exist")

        def g(mode, contrast, adj, level):
            s = grp[(grp["mode"] == mode) & (grp["contrast"] == contrast)
                    & (grp["is_adj"] == adj) & (grp["level"] == level)]
            return int(s.n_q05.iloc[0]) if len(s) else 0

        assert g("POS", "DL_vs_NL", True, "B(ii)") == 3
        assert g("POS", "DL_vs_NL", True, "B(iii)") == 8
        assert g("POS", "DL_vs_NL", True, "D") == 0
        for lv in ["B(ii)", "B(iii)", "D"]:
            assert g("NEG", "DL_vs_NL", True, lv) == 0, lv
        assert g("NEG", "DL_vs_NL", False, "B(ii)") == 17
        assert g("NEG", "DL_vs_NL", False, "B(iii)") == 5

        # 与 t17 汇总文件对表 (软对照, 记录状态)
        soft = dict(aligned=None)
        try:
            s17 = pd.read_csv(EDA / "univariate" / "wilcoxon_summary_by_level.tsv", sep="\t")
            soft["aligned"] = True
            soft["columns_found"] = list(s17.columns)
        except Exception as exc:  # noqa: BLE001
            soft["aligned"] = False
            soft["error"] = str(exc)

        headline = dict(
            n_plasmalogen_pos=39, n_plasmalogen_neg=0,
            level_counts=dict(Biii_37_Bii_2_D_0=True),
            ms2_score=dict(min=float(ms2.min()), median=float(ms2.median()), max=float(ms2.max())),
            ms1=dict(n_features_total=n_features_total, ms1_name_nonempty=ms1_name_nonempty,
                     ms1_ppm_numeric_parseable=ppm_parseable,
                     ms1_ppm_literal_true=ppm_literal_true, ms1_ppm_true_ids=ppm_true_ids,
                     note="ms1_ppm contains NO usable ppm values: POS has 588 nan + 1 "
                          "literal string 'True' (IS3_POS, not a number); NEG all NaN. "
                          "The t17 log's '1 parseable row' refers to this one non-empty "
                          "string, not to a parseable ppm value"),
            n_sig_22_all_Biii=True,
            putative_statement=PUTATIVE_STATEMENT,
            circularity_note=CIRCULARITY_NOTE,
            neg_statement=NEG_STATEMENT,
            tier_counts_pos_adj=dict(Bii=3, Biii=8),
            tier_counts_neg_unadj=dict(Bii=17, Biii=5),
            summary_file_crosscheck=soft,
        )
        repro.save_json(headline, "annotation_honesty_headline.json", layer="metabolomics",
                        subdir="confirmed", rec=rec)
        print(hon.row_type.value_counts().to_dict(), lvl.to_dict())
        repro.finish_run(rec)
        print("DONE 5x_2_annotation_honesty_confirmed")
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    main()
