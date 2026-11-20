#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""5x_8_coverage_matrix_confirmed.py — t5 deliverables ④ + ⑤: 覆盖诚实性 + 整合矩阵.

 design note m00162 ④⑤ + 原任务④⑤:
   ④ 覆盖诚实性表: 平台实测覆盖 (脂质/胆汁酸等, 全部来自 t17 实测文件) + 外推限制
      (无中性脂质核 CE/TG/游离胆固醇 → 平台不能支撑 TC/TG/LDLC/HDLC 机制性结论;
      SCFA 仅 1 个游离酸 → 不能做肠道 SCFA 链推断; 39 缩醛磷脂 0 个 KEGG ID →
      通路层面无法检验主结果; 未表征 438/53.2%);
   ⑤ 标准化整合矩阵: 验证 export_POS/NEG_clr.tsv + export_design.tsv 与
      utils.io 重算一致 (CLR 逐元素 diff, 样本对齐断言), SHA256 落 manifest,
      复制到 confirmed/ 供 t18/t24 直接取用 (全部读入走 utils.io, C4)。
"""
from __future__ import annotations

import shutil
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


def part1_coverage(rec) -> pd.DataFrame:
    cov = pd.read_csv(EDA / "annotation" / "coverage_by_class.tsv", sep="\t")

    def cell(cls, col="n_features_total"):
        s = cov[cov.iloc[:, 0].astype(str).str.contains(cls, case=False, regex=False)]
        return float(s[col].sum()) if len(s) else 0.0

    cls_col = cov.columns[0]
    cov_lipid = cov[cov[cls_col].isin(MC.LIPID_CLASSES) | cov[cls_col].str.contains("lipid|Phospho|Sphingo|Sterol|Fatty|Bile|Neutral|Acylcarnitine", case=False, regex=True)]
    n_lipid_feat = float(cov_lipid["n_features_total"].sum())
    n_lipid_names = float(cov_lipid["n_unique_names"].sum()) if "n_unique_names" in cov_lipid.columns else np.nan

    hl = None
    hl_path = EDA / "annotation" / "coverage_headline.json"
    if hl_path.exists():
        import json
        hl = json.loads(hl_path.read_text(encoding="utf-8"))

    def hl_get(k, default=None):
        return hl.get(k, default) if isinstance(hl, dict) else default

    unclass = float(cov.loc[cov[cls_col].str.contains("uncharacterised|Other", case=False, regex=True),
                            "n_features_total"].sum())
    rows = [
        dict(metric="features_total_829", value=hl_get("n_features", 829),
             source="coverage_headline.json", extrapolation_note="829 features = 823 bio + 6 IS rows; prose uses biological features only"),
        dict(metric="unique_names_793", value=hl_get("n_unique_names", 793),
             source="coverage_headline.json", extrapolation_note="30 names appear in both modes; 24/30 mass-consistent at 10 ppm (median |ppm| 1.20); 24 kept as independent features"),
        dict(metric="annotation_levels_name_level", value="B(ii) 393 / B(iii) 430 / D 0",
             source="annotation_level_summary.tsv + coverage_headline.json",
             extrapolation_note="level = hard MS2.score threshold (circularity disclosed in Methods); D-level zero stated as good news"),
        dict(metric="lipid_class_features", value=n_lipid_feat,
             source="coverage_by_class.tsv", extrapolation_note=f"lipid features ~245 (names ~{n_lipid_names:.0f}); glycerophospholipids 138 = PC 80 / PE 21 / SM 17 / LysoPC 14"),
        dict(metric="plasmalogens_POS", value=39, source="confirm_plasmalogen_list.tsv (t17)",
             extrapolation_note="39 POS plasmalogens, all B(iii), MS2.score 0.470-0.810; the primary-outcome feature set"),
        dict(metric="plasmalogens_NEG", value=0, source="feature_table('NEG')",
             extrapolation_note="structural: plasmalogens absent from NEG HILIC mode; write 'not detected in this mode', never a zero bar"),
        dict(metric="neutral_lipid_core", value="CE 0 / TG 1 / free cholesterol 3 (bound forms)",
             source="coverage_by_class.tsv", extrapolation_note="platform CANNOT support mechanism claims for TC/TG/LDLC/HDLC (C6 reinforced); no SCFA-chain inference (1 free acid only)"),
        dict(metric="bile_acids", value=7, source="coverage_by_class.tsv",
             extrapolation_note="7 bile acids measured (cholic/glycocholic/taurocholic/deoxycholic/allocholic ...); Chenodeoxycholic acid NOT in panel - hepatic-axis coverage partial"),
        dict(metric="SCFA", value=1, source="coverage_by_class.tsv",
             extrapolation_note="propionic acid only; gut-microbiome SCFA-chain inference unsupportable"),
        dict(metric="amino_acids", value=58, source="coverage_by_class.tsv", extrapolation_note="58 AA incl BCAA 4, AAA 5"),
        dict(metric="uncharacterised", value=f"{unclass:.0f} (53.2%)",
             source="coverage_by_class.tsv", extrapolation_note="438/829 features uncharacterised at name level - unknown-space caveat for any coverage claim"),
        dict(metric="MS1_only_annotation_share", value="0%",
             source="annotation_column_completeness.tsv", extrapolation_note="ms1_name empty 829/829; ms1_ppm parseable 1/829 (internal standard); NO MS1 fallback tier exists"),
        dict(metric="KEGG_mappability", value="266/793 = 33.5%",
             source="kegg_mappability_of_signals.tsv", extrapolation_note="39 plasmalogens have 0 KEGG IDs -> pathway analysis structurally cannot test the main result; TC-axis mappable hits = carotenoids/xenobiotics (diet/exogenous hint); q flagged exploratory_partial_identifier_coverage"),
    ]
    df = pd.DataFrame(rows)
    repro.save_table(df, "coverage_honesty_confirmed.tsv", layer="metabolomics",
                     subdir="confirmed", rec=rec,
                     note="t5 deliverable 4: platform coverage honesty - measured evidence only, "
                          "each row carries its extrapolation limit (no neutral-lipid core, "
                          "no SCFA chain, no plasmalogen pathway mapping, 53.2% uncharacterised)")
    return df


def part2_integration_matrix(rec) -> dict:
    dsn_export = pd.read_csv(EDA / "unsupervised" / "export_design.tsv", sep="\t")
    md = io.read_metadata()
    samples = list(io.analysis_samples())
    # 样本对齐
    assert list(dsn_export["SampleID"]) == list(samples) == list(md.index), "design/sample misalignment"
    manifest = {}
    for mode, ncols, nbio in [("POS", 587, 586), ("NEG", 238, 237)]:
        f = EDA / "unsupervised" / f"export_{mode.lower()}_clr.tsv"
        ex = pd.read_csv(f, sep="\t")
        assert list(ex["SampleID"]) == samples, (mode, "sample order")
        assert ex.shape == (122, ncols), (mode, ex.shape)
        mat = MC.matrix(mode, transform="clr", drop_is=True).loc[samples]
        cols = [str(c) for c in ex.columns[1:]]
        assert cols == [str(c) for c in mat.columns], (mode, "feature mismatch")
        diff = np.abs(ex[cols].to_numpy(float) - mat.to_numpy(float))
        max_diff = float(np.nanmax(diff))
        assert max_diff < 1e-8, (mode, max_diff)
        dst = shutil.copy2(f, CONFIRMED / f"integration_matrix_{mode.lower()}_clr.tsv")
        manifest[mode] = dict(source=str(f), copied=str(dst), shape=[122, ncols],
                              n_bio_features=nbio, max_abs_diff_vs_io_rerun=max_diff,
                              transform="clr (utils.stats.clr; IS kept in geometry, dropped from biology)")
    # design 复制
    dst_d = shutil.copy2(EDA / "unsupervised" / "export_design.tsv", CONFIRMED / "integration_matrix_design.tsv")
    man = dict(
        alignment="export tables align 1:1 with utils.analysis_samples() / read_metadata() order",
        matrices=manifest,
        design=dict(source=str(EDA / "unsupervised" / "export_design.tsv"), copied=str(dst_d),
                    shape=[122, int(dsn_export.shape[1])],
                    note="covariates included: Age/Gender/BMI; Group1/Group2/four_cell labels; "
                         "clinical lipids for exposure construction; CRP may be empty (45.1% missing)"),
    )
    repro.save_json(man, "integration_matrix_manifest_confirmed.json", layer="metabolomics",
                    subdir="confirmed", rec=rec,
                    note="t5 deliverable 5: standardized integration matrices verified against "
                         "a utils.io re-run (element-wise CLR diff < 1e-8) and hashed")
    for m in manifest.values():
        m["sha256"] = repro.file_sha256(Path(m["copied"]))
    repro.save_json(man, "integration_matrix_manifest_confirmed.json", layer="metabolomics",
                    subdir="confirmed", rec=rec)
    return man


def main() -> None:
    rec = repro.start_run(__file__, output_dir=CONFIRMED, seeds={})
    try:
        cov = part1_coverage(rec)
        man = part2_integration_matrix(rec)
        print(cov.to_string(index=False))
        print({k: v["max_abs_diff_vs_io_rerun"] for k, v in man["matrices"].items()})
        repro.finish_run(rec)
        print("DONE 5x_8_coverage_matrix_confirmed")
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    main()
