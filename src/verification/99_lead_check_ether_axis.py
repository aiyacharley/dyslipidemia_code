"""Independent re-derivation R21：醚脂（缩醛磷脂 plasmenyl + 烷基醚磷脂 alkyl-ether）整体轴的定量。

背景
----
R20 已确认 POS 层 589 个特征中 39 个 plasmenyl（`(P-` / `/P-` / `^P-`）在
ln(TG/HDL-C) 上的效应量是非缩醛磷脂的 4.6 倍。但"缩醛磷脂 vs 其余全部 550 个"
这个对照里混入了大量非脂质/低注释特征。本脚本做三件事：

1. **扩大醚脂定义**：把 3 个拼写式烷基醚（`1-O-...`）并入，并去掉其中非脂质的
   `1-O-b-D-glucopyranosyl-1,3-octanediol`，得 42 个醚脂。检验更宽定义下富集是否
   依旧、以及扣除全部 PE 后是否仍成立（防止富集只由 PE 一类撑起）。
2. **逐化学类别的特异性**：把 589 个特征按母体类别分组，看富集是"醚脂特有"还是
   "所有脂质都有"。
3. **把醚脂池压成一个分数**（42 个特征的 z 分数均值），检验它与血脂轴、与
   Group1/Group2/Shi_score 的关联 —— 这是正文"轴的特异性"与"湿证无关"的关键
   量化。特别做三分位剂量-反应与性别分层偏相关。

数据全部经 `utils.io`，不直读 raw。输出落 `outputs/99_repro/lead_check/`。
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

# ---------------------------------------------------------------- 载入与预处理
X = io.metabolite_intensities("POS")           # 122 x 589 原始 MS1
md = io.read_metadata().loc[X.index]
names = np.asarray(X.columns)

raw = X.to_numpy(float)
tiny = raw[raw > 0].min() * 0.5
tis = raw.sum(axis=1)
prop = raw / tis[:, None]
lg = np.log10(prop + tiny / tis.mean())
M = lg - lg.mean(axis=1, keepdims=True)
M = (M - M.mean(axis=0)) / M.std(axis=0, ddof=1)   # TIS + log + CLR-ish + z


# ---------------------------------------------------------------- 特征集定义
PLASMENYL = np.array([bool(re.search(r"\(P-|/P-|^P-", f)) for f in names])
SPELLED = np.array([bool(re.search(r"1-O-[A-Za-z0-9]", f)) for f in names])
NONLIPID_SPELLED = np.array(["glucopyranosyl" in f for f in names])
ETHER_EXTRA = SPELLED & ~NONLIPID_SPELLED & ~PLASMENYL
ETHER = PLASMENYL | ETHER_EXTRA

LIPID_RE = re.compile(r"^(PC|PE|PG|PI|PS|PA|SM|Cer|LacCer|LysoPC|LysoPE|DG|MG|FA|CE)\(")


def parent_class(f: str) -> str:
    m = re.match(r"^([A-Za-z][A-Za-z0-9]*)", f)
    return m.group(1) if m else "other"


CLASSES = np.array([parent_class(f) for f in names])

# ---------------------------------------------------------------- 暴露
lnTG = np.log(md["TG"].to_numpy(float))
lnHDL = np.log(md["HDLC"].to_numpy(float))
lnRATIO = lnTG - lnHDL
nonHDL = (md["TC"] - md["HDLC"]).to_numpy(float)
IS_DL = (md["Group1"] == "DL").to_numpy()
IS_DPN = (md["Group2"] == "DPN").to_numpy()
GENDER = md["Gender"].to_numpy(float)
AGE = md["Age"].to_numpy(float)
BMI = md["BMI"].to_numpy(float)
SHI = md["Shi_score"].to_numpy(float)

ok_ratio = np.isfinite(lnRATIO)
COV = np.column_stack([np.ones(len(md)), AGE, GENDER, BMI])


# ---------------------------------------------------------------- 工具
def betas(y: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """cov 末列为暴露，返回其标准化系数（逐特征）。"""
    b, *_ = np.linalg.lstsq(cov, y, rcond=None)
    return b[-1]


def rank_enrich(mask: np.ndarray, ab: np.ndarray, label: str, rows: list) -> None:
    """mask 为待检特征集，ab 为该暴露下逐特征 |beta|。"""
    n_set = int(mask.sum())
    n_rest = int((~mask).sum())
    if n_set < 3 or n_rest < 3:
        rows.append(dict(set=label, n_set=n_set, n_rest=n_rest,
                         med_set=np.nan, med_rest=np.nan,
                         mean_pctile=np.nan, mwu_p=np.nan, note="too few"))
        return
    pct = stats.rankdata(ab) / len(ab)
    mwu = stats.mannwhitneyu(ab[mask], ab[~mask], alternative="greater")
    rows.append(dict(set=label, n_set=n_set, n_rest=n_rest,
                     med_set=round(float(np.median(ab[mask])), 4),
                     med_rest=round(float(np.median(ab[~mask])), 4),
                     mean_pctile=round(float(pct[mask].mean()), 4),
                     mwu_p=float(f"%.4g" % mwu.pvalue), note=""))


def ols_simple(y: np.ndarray, x: np.ndarray, cov: np.ndarray):
    k = np.isfinite(x) & np.isfinite(y)
    A = np.column_stack([cov[k], x[k]])
    b, *_ = np.linalg.lstsq(A, y[k], rcond=None)
    res = y[k] - A @ b
    dof = int(len(y[k]) - A.shape[1])
    s2 = float((res ** 2).sum() / dof)
    se = np.sqrt(np.diag(np.linalg.pinv(A.T @ A) * s2))
    t = b[-1] / se[-1]
    return float(b[-1]), float(2 * stats.t.sf(abs(t), dof)), int(k.sum())


def partial_rho(x, y, zs):
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rz = np.column_stack([np.ones(len(rx))] + [stats.rankdata(z) for z in zs])
    ex = rx - rz @ np.linalg.lstsq(rz, rx, rcond=None)[0]
    ey = ry - rz @ np.linalg.lstsq(rz, ry, rcond=None)[0]
    return stats.pearsonr(ex, ey)


# ---------------------------------------------------------------- 1. 定义敏感性
k = ok_ratio
ab = np.abs(betas(M[k], np.column_stack([COV[k], lnRATIO[k]])))
# 39 plasmenyl + 2 真正的烷基醚磷脂（第 3 个 `1-O-b-D-glucopyranosyl...` 是糖苷，已排除）= 41
assert int(ETHER.sum()) == 41, "醚脂集合计数异常：%d" % int(ETHER.sum())
assert int(SPELLED.sum()) == 3, "拼写式 1-O- 计数异常：%d" % int(SPELLED.sum())

sets = {
    "A plasmenyl (P-) only": PLASMENYL,
    "B ether (P- + 1-O-alkyl)": ETHER,
    "C ether minus all PE": ETHER & ~np.array([f.startswith("PE") for f in names]),
    "D all PC (any)": np.array([f.startswith("PC") for f in names]),
    "E plasmenyl PC only": ETHER & np.array([f.startswith("PC") for f in names]),
    "F other lipids (no ether)": np.array([bool(LIPID_RE.match(f)) for f in names]) & ~ETHER,
    "G non-lipid remainder": ~np.array([bool(LIPID_RE.match(f)) for f in names]) & ~ETHER,
}
rows: list = []
for lab, mask in sets.items():
    rank_enrich(mask, ab, lab, rows)
defn = pd.DataFrame(rows)
defn.to_csv(OUT / "ether_definition_sensitivity.tsv", sep="\t", index=False)

# ---------------------------------------------------------------- 2. 逐类别
cls_rows: list = []
for c in pd.Series(CLASSES).value_counts().index:
    mask = (CLASSES == c)
    n_pl = int((mask & PLASMENYL).sum())
    n_non = int((mask & ~PLASMENYL).sum())
    pct = stats.rankdata(ab) / len(ab)
    row = dict(parent_class=c, n=int(mask.sum()), n_plasmenyl=n_pl,
               n_non_plasmenyl=n_non,
               median_absbeta=round(float(np.median(ab[mask])), 4),
               mean_pctile=round(float(pct[mask].mean()), 4))
    if n_pl >= 3 and n_non >= 3:
        row["mwu_pl_vs_non"] = float("%.4g" % stats.mannwhitneyu(
            ab[mask & PLASMENYL], ab[mask & ~PLASMENYL], alternative="greater").pvalue)
        row["median_absbeta_plasmenyl"] = round(float(np.median(ab[mask & PLASMENYL])), 4)
        row["median_absbeta_non"] = round(float(np.median(ab[mask & ~PLASMENYL])), 4)
    cls_rows.append(row)
cls = pd.DataFrame(cls_rows).sort_values("n", ascending=False)
cls.to_csv(OUT / "ether_by_chemical_class.tsv", sep="\t", index=False)

# ---------------------------------------------------------------- 3. 醚脂分数
score = M[:, ETHER].mean(axis=1)

assoc_rows: list = []
for lab, x in [("ln(TG/HDL-C)", lnRATIO), ("ln(TG)", lnTG), ("ln(HDL-C)", lnHDL),
               ("non-HDL-C", nonHDL), ("Group1 (DL vs NL)", IS_DL.astype(float)),
               ("Group2 (DPN vs ND)", IS_DPN.astype(float)), ("Shi_score", SHI),
               ("Age", AGE), ("BMI", BMI), ("Gender (1=male)", GENDER)]:
    b, p, n = ols_simple(score, np.asarray(x, float), COV)
    assoc_rows.append(dict(exposure=lab, beta=round(b, 4), p=float("%.4g" % p), n=n))
assoc = pd.DataFrame(assoc_rows)
assoc.to_csv(OUT / "ether_score_associations.tsv", sep="\t", index=False)

# 三分位剂量-反应
tert_rows: list = []
for lab, sel in [("all", np.ones(len(md), bool)), ("NL only", ~IS_DL), ("DL only", IS_DL)]:
    s = sel & ok_ratio
    q = np.asarray(pd.qcut(lnRATIO[s], 3, labels=["T1", "T2", "T3"]), dtype=object)
    df = pd.DataFrame({"q": q, "s": score[s]})
    means = df.groupby("q")["s"].mean()
    kw = stats.kruskal(*[v.values for _, v in df.groupby("q")["s"]])
    tert_rows.append(dict(subset=lab, n=int(s.sum()),
                          T1=round(float(means["T1"]), 4),
                          T2=round(float(means["T2"]), 4),
                          T3=round(float(means["T3"]), 4),
                          kruskal_p=float("%.4g" % kw.pvalue)))
tert = pd.DataFrame(tert_rows)
tert.to_csv(OUT / "ether_score_tertiles.tsv", sep="\t", index=False)

# 性别分层偏相关
strat_rows: list = []
r, p = partial_rho(score[k], lnRATIO[k], [AGE[k], GENDER[k], BMI[k]])
strat_rows.append(dict(subset="all", n=int(k.sum()), partial_rho=round(r, 4),
                       p=float("%.4g" % p), raw_rho=np.nan))
for lab, sel in [("women", GENDER == 0), ("men", GENDER == 1)]:
    s = sel & ok_ratio
    r, p = partial_rho(score[s], lnRATIO[s], [AGE[s], BMI[s]])
    raw = stats.spearmanr(score[s], lnRATIO[s])
    strat_rows.append(dict(subset=lab, n=int(s.sum()), partial_rho=round(r, 4),
                           p=float("%.4g" % p),
                           raw_rho=float("%.4g" % raw.correlation)))
strat = pd.DataFrame(strat_rows)
strat.to_csv(OUT / "ether_score_by_sex.tsv", sep="\t", index=False)

# ---------------------------------------------------------------- 3b. 丰度混杂检验
# 醚脂天然丰度高（血浆缩醛磷脂本来就占磷脂的相当份额），而高丰度特征在 CLR
# 空间里更容易出大 |beta|。必须证明富集不是丰度的人造产物：按均值丰度百分位
# 把每个醚脂匹配一个"丰度相近的非醚特征"（容差 ±0.03 百分位），重复抽取 2000
# 次，比较观测的 |beta| 中位数与匹配零分布。
pct_ab = stats.rankdata(prop.mean(axis=0)) / len(ab)
rng = np.random.default_rng(20261111)
obs_med = float(np.median(ab[ETHER]))
idx_non = np.where(~ETHER)[0]
idx_eth = np.where(ETHER)[0]
null_meds = []
for _ in range(2000):
    picks = []
    for i in idx_eth:
        cand = idx_non[np.abs(pct_ab[idx_non] - pct_ab[i]) <= 0.03]
        picks.append(rng.choice(cand if len(cand) else idx_non))
    null_meds.append(float(np.median(ab[np.array(picks)])))
null_meds = np.array(null_meds)
abund = pd.DataFrame([
    dict(metric="abundance percentile, median", ether=round(float(np.median(pct_ab[ETHER])), 4),
         non_ether=round(float(np.median(pct_ab[~ETHER])), 4),
         mwu_p=float("%.4g" % stats.mannwhitneyu(pct_ab[ETHER], pct_ab[~ETHER]).pvalue)),
    dict(metric="observed median |beta|", ether=round(obs_med, 4), non_ether=np.nan, mwu_p=np.nan),
    dict(metric="abundance-matched null median |beta|", ether=round(float(null_meds.mean()), 4),
         non_ether=np.nan, mwu_p=np.nan),
])
abund.to_csv(OUT / "ether_abundance_confound.tsv", sep="\t", index=False)
abund_null = pd.DataFrame([dict(
    observed_median_absbeta=round(obs_med, 4),
    null_mean=round(float(null_meds.mean()), 4),
    null_sd=round(float(null_meds.std(ddof=1)), 4),
    null_ci_lo=round(float(np.percentile(null_meds, 2.5)), 4),
    null_ci_hi=round(float(np.percentile(null_meds, 97.5)), 4),
    n_draws=2000, tol_percentile=0.03,
    empirical_p=float("%.4g" % max((null_meds >= obs_med).mean(), 1 / 2001)),
    ratio=round(obs_med / float(null_meds.mean()), 3),
    seed=int(rng.integers(1 << 30)),
)])
abund_null.to_csv(OUT / "ether_abundance_matched_null.tsv", sep="\t", index=False)

# 丰度分位层内富集（分位数分层后仍成立？）
qab = pd.qcut(pct_ab, 5, labels=False)
q_rows = []
for bi in range(5):
    m = (qab == bi)
    row = dict(abundance_quintile=int(bi + 1), n_ether=int((m & ETHER).sum()),
               n_other=int((m & ~ETHER).sum()))
    if (m & ETHER).sum() >= 3 and (m & ~ETHER).sum() >= 3:
        row["median_absbeta_ether"] = round(float(np.median(ab[m & ETHER])), 4)
        row["median_absbeta_other"] = round(float(np.median(ab[m & ~ETHER])), 4)
        row["mwu_p"] = float("%.4g" % stats.mannwhitneyu(
            ab[m & ETHER], ab[m & ~ETHER], alternative="greater").pvalue)
    q_rows.append(row)
pd.DataFrame(q_rows).to_csv(OUT / "ether_abundance_quintile.tsv", sep="\t", index=False)

# ---------------------------------------------------------------- 4. 表型混杂检查
tg_hi = md["TG"].to_numpy(float) >= 1.7
hdl_lo = md["HDLC"].to_numpy(float) < 1.0
phen = pd.DataFrame([
    dict(cell="TG>=1.7 & HDL-C<1.0", n_dl=int((tg_hi & hdl_lo & IS_DL).sum())),
    dict(cell="TG>=1.7 only", n_dl=int((tg_hi & ~hdl_lo & IS_DL).sum())),
    dict(cell="HDL-C<1.0 only", n_dl=int((~tg_hi & hdl_lo & IS_DL).sum())),
    dict(cell="neither (isolated hypercholesterolaemia)", n_dl=int((~tg_hi & ~hdl_lo & IS_DL).sum())),
])
phen.to_csv(OUT / "ether_axis_phenotype_split.tsv", sep="\t", index=False)

# ---------------------------------------------------------------- 控制台摘要
pd.set_option("display.width", 200)
print("=== 1. 醚脂定义敏感性（暴露 ln(TG/HDL-C)，n=%d）===" % int(k.sum()))
print(defn.to_string(index=False))
print("\n=== 2. 逐化学类别 ===")
print(cls.to_string(index=False))
print("\n=== 3. 醚脂分数关联（调整 Age+Gender+BMI）===")
print(assoc.to_string(index=False))
print("\n=== 4. 三分位剂量-反应 ===")
print(tert.to_string(index=False))
print("\n=== 5. 性别分层偏相关 ===")
print(strat.to_string(index=False))
print("\n=== 6. DL 组在 TG/HDL 轴上的表型构成 ===")
print(phen.to_string(index=False))
print("\n=== 7. 丰度混杂检验 ===")
print(abund.to_string(index=False))
print(abund_null.to_string(index=False))
print(pd.DataFrame(q_rows).to_string(index=False))
print("\nwrote 9 tsv ->", OUT)
