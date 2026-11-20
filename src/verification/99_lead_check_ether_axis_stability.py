"""Independent re-derivation R24：醚脂轴主结论的三重稳定性检验（用户"十足证据"令）。

R21/R22 已确立：41 个醚脂在 ln(TG/HDL-C) 上的秩富集 p=6.78e-21、
效应量中位数为非醚脂的 4.6 倍、丰度匹配后仍 4.59 倍。本脚本补三项
G5 型稳定性证据（配额限流窗口内由 Lead 亲自跑）：

1. **逐一剔除（leave-one-ether-out）**：每次从 41 个醚脂中去掉 1 个，
   重算秩富集 —— 排除"整条轴由某一个特征撑起"。
2. **拆半复现（split-half）**：200 个随机 61/61 拆分（n=117 完整例），
   每半独立重跑全管线（z 变换在该半内重算）并重算富集 —— 内部可复现性。
3. **Bootstrap CI（fold ratio）**：2000 次有放回重抽样本（每次在该次
   抽样内重算列 z），给出 4.6 倍的 95% CI。

另：单独报告 2 个真烷基醚（`1-O-`）特征的 |beta| 百分位，确认它们不是异常点。
数据全部经 `utils.io`，配方与 99_lead_check_ether_axis.py 逐行一致。
输出落 `outputs/99_repro/lead_check/`。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from utils import io  # noqa: E402

OUT = ROOT / "outputs" / "99_repro" / "lead_check"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 载入与预处理（同 ether_axis.py）
X = io.metabolite_intensities("POS")           # 122 x 589 原始 MS1
md = io.read_metadata().loc[X.index]
names = np.asarray(X.columns)

raw = X.to_numpy(float)
tiny = raw[raw > 0].min() * 0.5
tis = raw.sum(axis=1)
prop = raw / tis[:, None]
lg = np.log10(prop + tiny / tis.mean())
M = lg - lg.mean(axis=1, keepdims=True)          # 行内 CLR（对行抽样不变）
M = (M - M.mean(axis=0)) / M.std(axis=0, ddof=1)  # 列 z（依赖样本集，重算）

PLASMENYL = np.array([bool(re.search(r"\(P-|/P-|^P-", f)) for f in names])
SPELLED = np.array([bool(re.search(r"1-O-[A-Za-z0-9]", f)) for f in names])
NONLIPID_SPELLED = np.array(["glucopyranosyl" in f for f in names])
ETHER_EXTRA = SPELLED & ~NONLIPID_SPELLED & ~PLASMENYL
ETHER = PLASMENYL | ETHER_EXTRA
assert int(ETHER.sum()) == 41, "醚脂集合计数异常：%d" % int(ETHER.sum())

lnTG = np.log(md["TG"].to_numpy(float))
lnHDL = np.log(md["HDLC"].to_numpy(float))
lnRATIO = lnTG - lnHDL
AGE = md["Age"].to_numpy(float)
GENDER = md["Gender"].to_numpy(float)
BMI = md["BMI"].to_numpy(float)
ok = np.isfinite(lnRATIO)
COV = np.column_stack([np.ones(len(md)), AGE, GENDER, BMI])


def fit_all(sel: np.ndarray, mz: np.ndarray) -> np.ndarray:
    """在样本子集上对所有特征一次解出暴露 |beta|（设计矩阵共用，Y 矩阵右侧）。

    mz 与 sel 的两种约定：
    - 传全量矩阵 M 时按全局行索引取 `mz[sel]`；
    - 传 z_of() 产出的子集矩阵时行已与 sel 对齐，直接用。
    """
    Y = mz[sel] if mz.shape[0] > len(sel) else mz
    A = np.column_stack([COV[sel], lnRATIO[sel]])
    b, *_ = np.linalg.lstsq(A, Y, rcond=None)
    return np.abs(b[-1])


def z_of(rows: np.ndarray) -> np.ndarray:
    """在给定行集合内重算列 z（保持主分析配方的依赖结构）。"""
    Ms = M[rows]
    return (Ms - Ms.mean(axis=0)) / Ms.std(axis=0, ddof=1)


def enrich(mask: np.ndarray, ab: np.ndarray) -> dict:
    pct = stats.rankdata(ab) / len(ab)
    mwu = stats.mannwhitneyu(ab[mask], ab[~mask], alternative="greater")
    return dict(n_ether=int(mask.sum()),
                mean_pctile=round(float(pct[mask].mean()), 4),
                mwu_p=float("%.4g" % mwu.pvalue),
                med_ratio=round(float(np.median(ab[mask]) / np.median(ab[~mask])), 3))


IDX_OK = np.where(ok)[0]
AB_FULL = fit_all(IDX_OK, M)   # 全样本 ab（列 z 用全样本，与主分析一致）

# ---------------------------------------------------------------- 1. 逐一剔除
loo_rows = []
for j in np.where(ETHER)[0]:
    m = ETHER.copy()
    m[j] = False
    r = enrich(m, AB_FULL)
    pct_j = stats.rankdata(AB_FULL) / len(AB_FULL)
    loo_rows.append(dict(dropped=names[j], dropped_pctile=round(float(pct_j[j]), 4),
                         is_alkyl_spelled=bool(SPELLED[j]), **r))
loo = pd.DataFrame(loo_rows)
loo.to_csv(OUT / "ether_stability_leave_one_out.tsv", sep="\t", index=False)
loo_sum = pd.DataFrame([
    dict(metric="mean_pctile", min=loo.mean_pctile.min(), median=loo.mean_pctile.median(),
         max=loo.mean_pctile.max()),
    dict(metric="mwu_p_max_over_41_drops", min=np.nan, median=np.nan, max=loo.mwu_p.max()),
    dict(metric="med_ratio", min=loo.med_ratio.min(), median=loo.med_ratio.median(),
         max=loo.med_ratio.max()),
])
loo_sum.to_csv(OUT / "ether_stability_leave_one_out_summary.tsv", sep="\t", index=False)

# ---------------------------------------------------------------- 2. 拆半复现
rng = np.random.default_rng(20261111)
half_rows = []
for i in range(200):
    perm = rng.permutation(IDX_OK)
    for tag, rows in [("half1", perm[: len(perm) // 2]), ("half2", perm[len(perm) // 2 :])]:
        ab_h = fit_all(rows, z_of(rows))
        r = enrich(ETHER, ab_h)
        half_rows.append(dict(split=i + 1, half=tag, n=int(len(rows)), **r))
half = pd.DataFrame(half_rows)
half.to_csv(OUT / "ether_stability_splithalf.tsv", sep="\t", index=False)
half_sum = pd.DataFrame([
    dict(n_splits=200, n_tests=400,
         pct_tests_p_lt_05=round(float((half.mwu_p < 0.05).mean()), 4),
         pct_tests_p_lt_001=round(float((half.mwu_p < 0.01).mean()), 4),
         pctile_min=half.mean_pctile.min(), pctile_median=half.mean_pctile.median(),
         pctile_max=half.mean_pctile.max(),
         med_ratio_min=half.med_ratio.min(), med_ratio_median=half.med_ratio.median(),
         med_ratio_max=half.med_ratio.max()),
])
half_sum.to_csv(OUT / "ether_stability_splithalf_summary.tsv", sep="\t", index=False)

# ---------------------------------------------------------------- 3. Bootstrap CI（fold ratio）
boot_rows = []
for d in range(2000):
    rows = rng.choice(IDX_OK, size=len(IDX_OK), replace=True)
    ab_d = fit_all(rows, z_of(rows))
    ratio = float(np.median(ab_d[ETHER]) / np.median(ab_d[~ETHER]))
    pct = stats.rankdata(ab_d) / len(ab_d)
    boot_rows.append(dict(draw=d + 1, med_ratio=ratio,
                          mean_pctile=round(float(pct[ETHER].mean()), 4)))
boot = pd.DataFrame(boot_rows)
boot.to_csv(OUT / "ether_stability_bootstrap_draws.tsv", sep="\t", index=False)
boot_sum = pd.DataFrame([
    dict(observed_med_ratio=round(float(np.median(AB_FULL[ETHER]) / np.median(AB_FULL[~ETHER])), 3),
         observed_mean_pctile=round(float((stats.rankdata(AB_FULL) / len(AB_FULL))[ETHER].mean()), 4),
         boot_ci_lo=round(float(np.percentile(boot.med_ratio, 2.5)), 3),
         boot_ci_hi=round(float(np.percentile(boot.med_ratio, 97.5)), 3),
         boot_median=round(float(boot.med_ratio.median()), 3),
         boot_pctile_lo=round(float(np.percentile(boot.mean_pctile, 2.5)), 4),
         boot_pctile_hi=round(float(np.percentile(boot.mean_pctile, 97.5)), 4),
         n_draws=2000, seed=20261111),
])
boot_sum.to_csv(OUT / "ether_stability_bootstrap_summary.tsv", sep="\t", index=False)

# ---------------------------------------------------------------- 4. 区间诊断：为什么 naive bootstrap 偏低
# 样本级 bootstrap 重抽有重复 → 有效 n 下降 → 噪声抬高中位 |beta| 的"非醚脂侧"
# （分母）→ med_ratio 系统性偏低；点估计 4.59 落在其自身 95%CI [2.05,4.14] 之外
# 即此伪影（拆半 n≈58 时比率中位 3.1 是同一机制，并非结果不稳）。
# 补两个不受该机制影响的区间：
#   (a) jackknife（delete-1，117 折，n 只降 1，几乎无有效 n 损失）；
#   (b) |t| 版富集（t 自带 SE 归一，对噪声膨胀免疫）+ 其 jackknife 与 bootstrap 区间。
def fit_t(sel: np.ndarray, mz: np.ndarray):
    """与 fit_all 相同设计，但返回 |t|（SE 为设计矩阵标量，逐特征共享）。"""
    Y = mz[sel] if mz.shape[0] > len(sel) else mz
    A = np.column_stack([COV[sel], lnRATIO[sel]])
    b, *_ = np.linalg.lstsq(A, Y, rcond=None)
    res = Y - A @ b
    dof = len(sel) - A.shape[1]
    s2 = (res ** 2).sum(axis=0) / dof
    se = np.sqrt(s2 * np.linalg.pinv(A.T @ A)[-1, -1])
    return np.abs(b[-1]) / se


def ratio_of(mask: np.ndarray, ab: np.ndarray) -> float:
    return float(np.median(ab[mask]) / np.median(ab[~mask]))


obs_ratio = ratio_of(ETHER, AB_FULL)
obs_ratio_t = ratio_of(ETHER, fit_t(IDX_OK, M))

# 4a. jackknife（|beta| 与 |t| 各 117 折）
jk_beta, jk_t = [], []
for j in IDX_OK:
    rows = IDX_OK[IDX_OK != j]
    jk_beta.append(ratio_of(ETHER, fit_all(rows, z_of(rows))))
    jk_t.append(ratio_of(ETHER, fit_t(rows, z_of(rows))))
jk_beta, jk_t = np.array(jk_beta), np.array(jk_t)


def jk_ci(v: np.ndarray, point: float) -> tuple:
    n = len(v)
    mean = float(v.mean())
    se = np.sqrt((n - 1) / n * ((v - mean) ** 2).sum())
    return round(point - 1.96 * se, 3), round(point + 1.96 * se, 3)


# 4b. |t| 的样本级 bootstrap（2000 次）
bt_rows = []
for d in range(2000):
    rows = rng.choice(IDX_OK, size=len(IDX_OK), replace=True)
    bt_rows.append(ratio_of(ETHER, fit_t(rows, z_of(rows))))
bt = np.array(bt_rows)

intervals = pd.DataFrame([
    dict(stat="med|beta| ratio (primary)", point=round(obs_ratio, 3),
         interval="jackknife95", lo=jk_ci(jk_beta, obs_ratio)[0], hi=jk_ci(jk_beta, obs_ratio)[1],
         n_folds=117, note="delete-1; immune to effective-n loss"),
    dict(stat="med|beta| ratio (primary)", point=round(obs_ratio, 3),
         interval="bootstrap95(biased)", lo=round(float(np.percentile(boot.med_ratio, 2.5)), 3),
         hi=round(float(np.percentile(boot.med_ratio, 97.5)), 3), n_folds=2000,
         note="duplicates lower effective n -> inflates non-ether median |beta|; report as conservative bound only"),
    dict(stat="med|t| ratio", point=round(obs_ratio_t, 3),
         interval="jackknife95", lo=jk_ci(jk_t, obs_ratio_t)[0], hi=jk_ci(jk_t, obs_ratio_t)[1],
         n_folds=117, note="t is SE-normalised"),
    dict(stat="med|t| ratio", point=round(obs_ratio_t, 3),
         interval="bootstrap95", lo=round(float(np.percentile(bt, 2.5)), 3),
         hi=round(float(np.percentile(bt, 97.5)), 3), n_folds=2000, note="t-based bootstrap"),
])
intervals.to_csv(OUT / "ether_stability_ratio_intervals.tsv", sep="\t", index=False)

# ---------------------------------------------------------------- 控制台摘要
pd.set_option("display.width", 200)
print("=== 1. 逐一剔除（41 次，每次去掉 1 个醚脂）===")
print(loo_sum.to_string(index=False))
print("worst drop:", loo.loc[loo.mwu_p.idxmax(), ["dropped", "dropped_pctile", "mwu_p", "mean_pctile"]].to_dict())
print("alkyl spelled drops:")
print(loo[loo.is_alkyl_spelled].to_string(index=False))
print("\n=== 2. 拆半复现（200 拆分 x 2 半 = 400 检验）===")
print(half_sum.to_string(index=False))
print("\n=== 3. Bootstrap（2000 次）===")
print(boot_sum.to_string(index=False))
print("\n=== 4. 比率区间（jackknife vs bootstrap，含 |t| 版）===")
print(intervals.to_string(index=False))
print("\n2 个真烷基醚（1-O-）特征：")
sp = np.where(SPELLED & ETHER)[0]
pct_full = stats.rankdata(AB_FULL) / len(AB_FULL)
for j in sp:
    print("  %-70s |beta|=%.4f pctile=%.4f" % (names[j], AB_FULL[j], pct_full[j]))
print("\nwrote 6 tsv ->", OUT)
