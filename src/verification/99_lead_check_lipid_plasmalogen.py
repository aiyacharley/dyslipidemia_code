"""Independent re-derivation：连续血脂 × POS 代谢组的稳健性（R12 备料）。

三个问题：
1. 归一化方案敏感性 —— 原始 ln+CLR vs log2+分位数归一化+CLR，显著集是否一致；
2. 缩醛磷脂富集是否显著（Fisher 精确检验，以全体特征为背景）；
3. 缩醛磷脂 ↔ TG/HDLC 的关联在性别分层后是否仍在（女性子集 / 男性子集）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from utils import io  # noqa: E402

OUT = ROOT / "outputs" / "99_repro" / "lead_check"
OUT.mkdir(parents=True, exist_ok=True)

LIPIDS = ["TC", "TG", "LDLC", "HDLC"]


def clr(df: pd.DataFrame) -> pd.DataFrame:
    logged = np.log(df.clip(lower=1e-9))
    return logged.sub(logged.mean(axis=1), axis=0)


def fit_matrix(Z: pd.DataFrame, meta: pd.DataFrame, exposure: str,
               stratify_sex: float | None = None) -> pd.DataFrame:
    cols = [exposure, "Age", "BMI", "Gender"]
    sub = meta[cols].dropna()
    if stratify_sex is not None:
        sub = sub[sub["Gender"] == stratify_sex]
    idx = sub.index.intersection(Z.index)
    design = pd.DataFrame({
        "x": np.log(meta.loc[idx, exposure]),
        "age": meta.loc[idx, "Age"],
        "bmi": meta.loc[idx, "BMI"],
    })
    if stratify_sex is None:
        design["male"] = meta.loc[idx, "Gender"]
    cov = sm.add_constant(design)
    rows = []
    for c in Z.columns:
        f = sm.OLS(Z.loc[idx, c].values, cov).fit()
        rows.append((c, f.params["x"], f.bse["x"], f.pvalues["x"]))
    out = pd.DataFrame(rows, columns=["feature", "beta", "se", "p"])
    out["q"] = multipletests(out["p"], method="fdr_bh")[1]
    out["n"] = len(idx)
    return out


def main() -> int:
    meta = io.read_metadata()
    raw = io.metabolite_intensities("POS")
    qn = io.read_metabolites("POS")
    Z_raw = clr(raw)
    Z_qn = clr(qn)
    # 缩醛磷脂（plasmalogen）标识：乙烯基醚键在命名中写作 "(P-" 或词首 "P-"
    pl_mask = Z_raw.columns.str.contains(r"\(P-|\bP-", regex=True)

    # ---- 1. 归一化方案敏感性 -------------------------------------------
    print("== 1. 归一化方案敏感性（显著特征数，层内 BH q<0.05）==")
    sens = []
    for exposure in LIPIDS:
        r_raw = fit_matrix(Z_raw, meta, exposure)
        r_qn = fit_matrix(Z_qn, meta, exposure)
        ov = len(set(r_raw.loc[r_raw.q < 0.05, "feature"]) &
                 set(r_qn.loc[r_qn.q < 0.05, "feature"]))
        rc = np.corrcoef(r_raw.beta, r_qn.beta)[0, 1]
        sens.append({
            "exposure": exposure,
            "n_sig_raw_clr": int((r_raw.q < 0.05).sum()),
            "n_sig_qn_clr": int((r_qn.q < 0.05).sum()),
            "overlap": ov,
            "corr_beta": round(float(rc), 4),
        })
        print(f"  {exposure:5s} raw={int((r_raw.q<0.05).sum()):2d}  "
              f"qn={int((r_qn.q<0.05).sum()):2d}  overlap={ov:2d}  "
              f"corr(beta)={rc:+.3f}")
    pd.DataFrame(sens).to_csv(OUT / "lipid_normalisation_sensitivity.tsv",
                              sep="\t", index=False)

    # ---- 2. 缩醛磷脂富集 -------------------------------------------------
    print("\n== 2. 缩醛磷脂富集（Fisher，背景 = 全部 589 个 POS 特征）==")
    print("  背景缩醛磷脂 %d/%d = %.1f%%"
          % (int(pl_mask.sum()), len(pl_mask), 100 * pl_mask.mean()))
    enr = []
    for exposure in LIPIDS:
        r = fit_matrix(Z_raw, meta, exposure)
        r["is_pl"] = r["feature"].map(dict(zip(Z_raw.columns, pl_mask)))
        sig = r.q < 0.05
        k = int(sig.sum())
        kp = int((sig & r.is_pl).sum())
        tab = [[kp, k - kp],
               [int((~sig & r.is_pl).sum()), int((~sig & ~r.is_pl).sum())]]
        or_, p = stats.fisher_exact(tab)
        enr.append({"exposure": exposure, "n_sig": k, "n_sig_plasmalogen": kp,
                    "pct": round(100 * kp / max(k, 1), 1),
                    "fisher_or": round(float(or_), 2),
                    "fisher_p": float(p)})
        print("  %-5s sig=%2d 其中缩醛磷脂=%2d (%.0f%%)  OR=%.1f  p=%.2g"
              % (exposure, k, kp, 100 * kp / max(k, 1), or_, p))
    enr_df = pd.DataFrame(enr)
    enr_df.to_csv(OUT / "plasmalogen_enrichment.tsv", sep="\t", index=False)

    # ---- 3. 性别分层 -----------------------------------------------------
    print("\n== 3. 缩醛磷脂轴在性别分层后是否仍在 ==")
    strat = []
    for exposure in ["TG", "HDLC"]:
        for sex, lab in [(None, "ALL"), (0.0, "F"), (1.0, "M")]:
            r = fit_matrix(Z_raw, meta, exposure, stratify_sex=sex)
            r["is_pl"] = r["feature"].map(dict(zip(Z_raw.columns, pl_mask)))
            sig = r.q < 0.05
            row = {"exposure": exposure, "stratum": lab, "n": int(r.n.iloc[0]),
                   "n_sig": int(sig.sum()),
                   "n_sig_plasmalogen": int((sig & r.is_pl).sum()),
                   "min_q": float(r.q.min())}
            strat.append(row)
            print("  %-5s %-3s n=%3d  sig=%2d  缩醛磷脂=%2d  min q=%.2g"
                  % (exposure, lab, row["n"], row["n_sig"],
                     row["n_sig_plasmalogen"], row["min_q"]))
        print()
    pd.DataFrame(strat).to_csv(OUT / "plasmalogen_by_sex.tsv", sep="\t",
                               index=False)

    # ---- 4. 全局 FDR（不按血脂分层）-------------------------------------
    print("== 4. 四种血脂合并一套 FDR（最保守口径）==")
    allp = []
    for exposure in LIPIDS:
        r = fit_matrix(Z_raw, meta, exposure).assign(exposure=exposure)
        allp.append(r)
    pooled = pd.concat(allp, ignore_index=True)
    pooled["q_global"] = multipletests(pooled["p"], method="fdr_bh")[1]
    g = pooled[pooled.q_global < 0.05]
    print(f"  总检验数 {len(pooled)}，q_global<0.05 共 {len(g)} 个")
    n_pl_global = int(g.feature.str.contains(r"\(P-|\bP-", regex=True).sum())
    print("  其中缩醛磷脂 %d 个" % n_pl_global)
    print(g.sort_values("q_global").head(15)[
        ["exposure", "feature", "beta", "p", "q_global"]].to_string(index=False))
    pooled.to_csv(OUT / "lipid_global_fdr.tsv", sep="\t", index=False)

    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
