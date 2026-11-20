"""Study-population definition, sample-availability matrix and missingness audit.

Answers three questions that every downstream analysis depends on:

  1. Do the three grouping variables agree?  Is ``Group`` just ``Group1`` x
     ``Group2``, and can ``Group1`` be rebuilt from the four lipid criteria?
  2. For each sample and each data layer, is the sample actually usable -- and
     therefore what is the *real* n for each analysis, rather than the nominal
     122?
  3. Is the missingness random, or is it structural (tied to group / sex)?
     Structural missingness has to be disclosed in Limitations and forbids
     complete-case reasoning.

Writes into ``outputs/00_qc/``:

  * ``group_cross_tabs.tsv``             -- Group x Group1 x Group2 counts
  * ``group1_lipid_criteria.tsv``        -- per-sample criterion flags + rebuild audit
  * ``sample_availability_matrix.tsv``   -- 122 x layer status + eligibility label
  * ``analysis_layer_n.tsv``             -- actual n per analysis scenario
  * ``missingness_patterns.tsv``         -- ranked missing-value patterns
  * ``missingness_association.tsv``      -- per-variable missingness vs group/sex
  * ``missingness_mcar.tsv``             -- Little's MCAR test + EM estimates
  * ``study_population.json``            -- machine-readable summary

Usage:
    python src/utils/02_study_population.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from utils import io as pio  # noqa: E402
from utils import repro  # noqa: E402
from utils import stats as pstats  # noqa: E402
from utils.paths import OUTPUT_SUBDIRS, rel  # noqa: E402

QC = OUTPUT_SUBDIRS["qc"]

#: Lipid criteria that reproduce ``Group1``.  (threshold, operator, label)
LIPID_CRITERIA = (
    ("TC", ">=", 5.2, "TC >= 5.2 mmol/L"),
    ("TG", ">=", 1.7, "TG >= 1.7 mmol/L"),
    ("LDLC", ">=", 3.4, "LDLC >= 3.4 mmol/L"),
    ("HDLC", "<", 1.0, "HDLC < 1.0 mmol/L"),
)

#: A sample is flagged as a per-layer QC outlier when its signal lies more than
#: ``QC_MAD_K`` robust SDs (1.4826 x MAD) from the layer median.  This is used
#: instead of a fixed percentage-of-median cut because low species richness is
#: normal biological variation, whereas a MAD outlier is unusual by the layer's
#: own distribution.  Presence (有/无) is judged separately and never confounded
#: with quality.
QC_MAD_K = 3.5

#: Phenotypic completeness buckets (number of missing variables out of the
#: non-derived phenotype columns).  Labels use the same 有/部分缺失 vocabulary as
#: the omics cells so a single legend covers the whole matrix.
PHENO_BUCKETS = ((0, 0, "有"), (1, 3, "部分缺失(轻度)"),
                 (4, 9, "部分缺失(中度)"), (10, 10_000, "部分缺失(重度)"))


# --------------------------------------------------------------------------- #
# 1. Grouping consistency
# --------------------------------------------------------------------------- #
def check_group_structure(md: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Cross-tabulate the three grouping variables and rebuild Group1."""
    tabs = []
    for a, b in [("Group1", "Group2"), ("Group1", "Group"), ("Group2", "Group")]:
        ct = pd.crosstab(md[a], md[b], margins=True)
        long = (ct.reset_index()
                  .melt(id_vars=a, var_name=b, value_name="n")
                  .rename(columns={a: "row_var_level"}))
        long.insert(0, "row_var", a)
        long.insert(1, "col_var", b)
        long = long.rename(columns={"row_var_level": "row_level"})
        tabs.append(long)
    cross = pd.concat(tabs, ignore_index=True)

    # --- rebuild Group1 from the four lipid criteria ------------------------
    flags = pd.DataFrame(index=md.index)
    for var, op, thr, label in LIPID_CRITERIA:
        col = md[var]
        hit = (col >= thr) if op == ">=" else (col < thr)
        flags[label] = hit.fillna(False).astype(int)
    n_crit = flags.sum(axis=1)
    rebuilt = np.where(n_crit >= 1, "DL", "NL")

    recon = flags.copy()
    recon.insert(0, "Group1_declared", md["Group1"].astype(str))
    recon["n_criteria"] = n_crit
    recon["Group1_rebuilt"] = rebuilt
    recon["agrees"] = (recon["Group1_declared"].to_numpy() == rebuilt)
    #: Which criteria decided each DL sample (useful to show the definition is
    #: not carried by a single measurement).
    recon["decided_by"] = [
        "; ".join(c for c in flags.columns if flags.loc[i, c] == 1) for i in flags.index
    ]
    recon = recon.reset_index().rename(columns={"index": "SampleID"})

    summary = {
        "n_declared_DL": int((md["Group1"] == "DL").sum()),
        "n_declared_NL": int((md["Group1"] == "NL").sum()),
        "n_agree": int(recon["agrees"].sum()),
        "n_total": int(len(recon)),
        "all_agree": bool(recon["agrees"].all()),
        "criteria_hits": {c: int(flags[c].sum()) for c in flags.columns},
        "criteria_count_dist": {
            str(k): int(v) for k, v in n_crit.value_counts().sort_index().items()
        },
        #: Are the criteria independent enough that DL is not defined by one
        #: measurement alone?  Count how many DL cases need each criterion.
        "nl_all_zero": bool((n_crit[md["Group1"] == "NL"] == 0).all()),
        "dl_all_positive": bool((n_crit[md["Group1"] == "DL"] >= 1).all()),
    }

    # --- orthogonality of Group2 w.r.t. Group1 -----------------------------
    ct12 = pd.crosstab(md["Group1"], md["Group2"])
    chi2, chi_p, dof, _ = sps.chi2_contingency(ct12.values)
    summary["group1_group2_chi2"] = float(chi2)
    summary["group1_group2_chi2_p"] = float(chi_p)
    summary["group1_group2_cramers_v"] = float(pstats.cramers_v(ct12.values))
    summary["group1_group2_expected_min"] = float(
        sps.chi2_contingency(ct12.values)[3].min())
    return cross, recon, summary


# --------------------------------------------------------------------------- #
# 2. Sample availability
# --------------------------------------------------------------------------- #
def _mad_flag(x: pd.Series, k: float = QC_MAD_K) -> pd.Series:
    """Robust outlier flag: |x - median| > k * 1.4826 * MAD."""
    med = float(x.median())
    mad = float((x - med).abs().median()) * 1.4826
    if mad == 0 or not np.isfinite(mad):
        return pd.Series(False, index=x.index)
    return ((x - med).abs() > k * mad).fillna(False)


def build_availability(md: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    """Per-sample availability across every layer, plus per-layer n.

    Two orthogonal judgements per layer:

    * ``_status``   -- does the layer hold a profile at all?  Drives the real n;
      "无" means the sample cannot enter that analysis.
    * ``_qc_flag``  -- is the profile an outlier by the layer's own spread?
      Drives a sensitivity analysis only; it is never a silent exclusion.
    """
    samples = md.index.tolist()
    avail = pd.DataFrame(index=pd.Index(samples, name="SampleID"))

    # ---- phenotype ---------------------------------------------------------
    derived = ("Group", "Group1", "Group2", "four_cell",
               "DL_by_lipids", "Shi_score_band", "n_lipid_criteria")
    pheno_vars = [c for c in md.columns if c not in derived]
    n_miss = md[pheno_vars].isna().sum(axis=1)
    avail["pheno_n_missing"] = n_miss
    avail["pheno_n_vars"] = len(pheno_vars)
    core = ["Age", "BMI", "Gender", "Shi_score", "TC", "TG", "LDLC", "HDLC"]
    avail["pheno_core_complete"] = md[core].notna().all(axis=1)
    status = pd.Series("部分缺失(重度)", index=md.index)
    for lo, hi, label in PHENO_BUCKETS:
        status[(n_miss >= lo) & (n_miss <= hi)] = label
    avail["pheno_status"] = status

    # ---- omics layers -----------------------------------------------------
    layer_frames, layer_qc = {}, {}
    for name, getter, signal, metric_name in [
        ("species", lambda: pio.read_species(), lambda d: (d > 0).sum(axis=1),
         "nonzero species count"),
        ("pathways_unstratified", lambda: pio.pathways_unstratified(),
         lambda d: (d > 0).sum(axis=1), "nonzero pathway count"),
        ("pathways_stratified", lambda: pio.pathways_stratified(),
         lambda d: (d > 0).sum(axis=1), "nonzero stratified-row count"),
        ("metab_POS", lambda: pio.metabolite_intensities("POS"),
         lambda d: d.sum(axis=1), "total intensity"),
        ("metab_NEG", lambda: pio.metabolite_intensities("NEG"),
         lambda d: d.sum(axis=1), "total intensity"),
    ]:
        frame = getter()
        layer_frames[name] = frame
        metric = signal(frame).reindex(samples).astype(float)
        avail[f"{name}_signal"] = metric
        present = metric.notna() & np.isfinite(metric) & (metric > 0)
        flag = _mad_flag(metric[present])
        avail[f"{name}_pct_of_median"] = (metric / float(metric.median()) * 100).round(1)
        qc_flag = [bool(flag.get(s, False)) for s in samples]
        avail[f"{name}_qc_flag"] = qc_flag
        # Three-state status as required by the deliverable spec:
        #   有 = present and within normal spread
        #   部分缺失 = present but a QC outlier by the layer's own distribution
        #   无 = no profile at all
        avail[f"{name}_status"] = [
            "无" if not p else ("部分缺失" if f else "有")
            for p, f in zip(present.tolist(), qc_flag)]
        layer_qc[name] = dict(
            metric=metric_name,
            n_present=int(present.sum()),
            n_qc_flagged=int(avail[f"{name}_qc_flag"].sum()),
            qc_flagged_samples="; ".join(
                avail.index[avail[f"{name}_qc_flag"]].tolist()),
            signal_min=round(float(metric.min()), 4),
            signal_median=round(float(metric.median()), 4),
            signal_max=round(float(metric.max()), 4))

    # ---- eligibility label ------------------------------------------------
    #: "Usable" means the layer holds a profile, whether or not it is a QC
    #: outlier -- QC outliers feed a sensitivity analysis, they are not dropped.
    omics = [c for c in avail.columns
             if c.endswith("_status") and not c.startswith("pheno")]
    labels, n_ok = [], []
    for sid in samples:
        ok = [c.replace("_status", "") for c in omics
              if avail.at[sid, c] != "无"]
        labels.append(";".join(["phenotype"] + ok))
        n_ok.append(len(ok) + 1)
    avail["eligible_analyses"] = labels
    avail["n_layers_available"] = n_ok
    avail["complete_multiomics"] = avail["n_layers_available"] == len(omics) + 1
    qc_cols = [c for c in avail.columns if c.endswith("_qc_flag")]
    avail["complete_and_qc_clean"] = (avail["complete_multiomics"]
                                      & ~avail[qc_cols].any(axis=1))
    return avail.reset_index(), layer_frames, layer_qc


def analysis_layer_n(md: pd.DataFrame, layer_frames: dict) -> pd.DataFrame:
    """The actual n behind each analysis scenario downstream will run."""
    rows = []

    def add(scenario, layer, n, denominator, note, n_features=None):
        rows.append(dict(scenario=scenario, layer=layer, n=int(n),
                         denominator=int(denominator),
                         used_pct=round(100.0 * n / denominator, 1),
                         n_features="" if n_features is None else int(n_features),
                         note=note))

    N = len(md)
    add("All samples (nominal)", "all", N, N, "元数据中 122 个唯一 SampleID")

    # --- phenotype: covariate-adjusted models ------------------------------
    core = ["Age", "BMI", "Gender"]
    add("Covariate-adjusted model (primary)", "phenotype",
        int(md[core].notna().all(axis=1).sum()), N,
        "Age+BMI+Gender 完整；三者无缺失，故 n=122。任何主分析的实际 n 即此值")
    for var, why in [
        ("CRP", "缺失 45.1%，且有地板效应（13 个取值，0–0.4）"),
        ("WHR", "缺失 43.4%，仅 6 个离散取值"),
        ("SBP", "缺失 26.2%"),
        ("DBP", "缺失 23.0%"),
        ("IL27", "缺失 22.1%"),
        ("NA_IgA", "缺失 18.0%"),
        ("VCA_IgA", "缺失 23.8%"),
        ("TBA", "缺失 12.3%"),
        ("TG", "缺失 4.1%，且缺失**全部集中在 DL 组**（见 missingness_association.tsv）"),
        ("ALT", "缺失 4.9%，缺失集中在 DL 组与男性"),
    ]:
        add(f"Unadjusted analysis of {var}", "phenotype",
            int(md[core + [var]].notna().all(axis=1).sum()), N, why)
    #: Fully adjusted (core + one lab covariate) is the realistic ceiling.
    add("Core + one lab covariate (max adjustment)", "phenotype",
        int(md[core].notna().all(axis=1).sum()), N,
        "受 C1 约束：可调整变量仅 Age/BMI/Gender；再加入任何实验室指标都会因缺失降至下表各行")

    # --- omics ------------------------------------------------------------
    spec = [
        ("species", "species"),
        ("pathways_unstratified", "pathways"),
        ("pathways_stratified", "pathways_stratified"),
        ("metab_POS", "metabolomics"),
        ("metab_NEG", "metabolomics"),
    ]
    for name, layer in spec:
        frame = layer_frames[name]
        present = frame.index.intersection(md.index)
        n_feat = int(frame.shape[1])
        add(f"{name}: all cohort samples", layer, len(present), N,
            f"{n_feat} 个特征；本队列 122 例全部存在", n_features=n_feat)
        # prevalence-filtered feature counts (the usual downstream default)
        if name in ("species", "pathways_unstratified"):
            prev = (frame > 0).mean(axis=0)
            surviving = {t: int((prev > t).sum()) for t in (0.10, 0.20, 0.50)}
            add(f"{name}: after 10% prevalence filter (primary)", layer,
                len(present), N,
                f"{surviving[0.10]}/{n_feat} 个特征保留；样本数不变",
                n_features=surviving[0.10])
            add(f"{name}: after 20% prevalence filter (sensitivity)", layer,
                len(present), N,
                f"{surviving[0.20]}/{n_feat} 个特征保留", n_features=surviving[0.20])
            add(f"{name}: after 50% prevalence filter (core features)", layer,
                len(present), N,
                f"{surviving[0.50]}/{n_feat} 个特征保留", n_features=surviving[0.50])
        if name in ("metab_POS", "metab_NEG"):
            nonzero = int(((frame > 0).any(axis=0)).sum())
            add(f"{name}: features detected in >=1 sample", layer, len(present), N,
                "文件内无 NaN；零值比例 <3%，无样本被剔除", n_features=nonzero)

    # --- layer x group cells ----------------------------------------------
    for name, _ in spec:
        for g in ("Group1", "Group2"):
            for lvl in md[g].cat.categories:
                n = int(((md[g] == lvl)).sum())
                add(f"{name}: {g}={lvl}", "cell", n, n,
                    "该层该格的实际样本数；四格最小 22")

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 3. Missingness structure
# --------------------------------------------------------------------------- #
def missingness_patterns(md: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in md.columns if md[c].isna().any()]
    miss = md[cols].isna()
    pat = miss.apply(lambda r: "".join("1" if v else "0" for v in r), axis=1)
    counts = pat.value_counts()
    rows = []
    for rank, (p, cnt) in enumerate(counts.items(), start=1):
        members = [cols[i] for i, ch in enumerate(p) if ch == "1"]
        sub = md.index[pat == p]
        rows.append(dict(
            rank=rank, pattern=p, n_samples=int(cnt),
            pct=round(100.0 * cnt / len(md), 1),
            n_missing_vars=len(members),
            missing_vars="; ".join(members) if members else "(complete case)",
            examples="; ".join(sub[:3]),
            group1="; ".join(f"{k}={v}" for k, v in
                             md.loc[sub, "Group1"].value_counts().items()),
            group2="; ".join(f"{k}={v}" for k, v in
                             md.loc[sub, "Group2"].value_counts().items()),
        ))
    return pd.DataFrame(rows)


def missingness_association(md: pd.DataFrame) -> pd.DataFrame:
    """Is each variable's missingness tied to group or sex? (Fisher + BH)"""
    rows = []
    for var in md.columns:
        m = md[var].isna()
        if m.sum() == 0:
            continue
        for grp in ("Group1", "Group2", "Gender"):
            tab = pd.crosstab(m, md[grp])
            if tab.shape != (2, 2) or (tab.values.sum(0) == 0).any():
                continue
            orr, p = sps.fisher_exact(tab.values)
            rows.append(dict(variable=var, n_missing=int(m.sum()),
                             missing_rate=round(float(m.mean()), 4),
                             stratifier=grp, odds_ratio=float(orr),
                             p=float(p),
                             missing_by_level=json.dumps(
                                 {str(k): int(v) for k, v in m.groupby(
                                     md[grp], observed=True).sum().items()},
                                 ensure_ascii=False)))
    df = pd.DataFrame(rows)
    df["q"] = np.nan
    for grp in df["stratifier"].unique():
        idx = df["stratifier"] == grp
        df.loc[idx, "q"] = pstats.bh_fdr(df.loc[idx, "p"].to_numpy())
    df["significant_fdr_05"] = df["q"] < 0.05
    return df.sort_values(["q", "p"]).reset_index(drop=True)


def _em_mvn(X: np.ndarray, max_iter: int = 500, tol: float = 1e-8):
    """EM for multivariate normal with missing data (Little & Rubin 2002)."""
    n, p = X.shape
    obs = ~np.isnan(X)
    mu = np.nanmean(X, axis=0)
    # start from the complete-observation covariance, then regularise
    cov = np.zeros((p, p))
    for i in range(p):
        for j in range(p):
            ok = obs[:, i] & obs[:, j]
            if ok.sum() > 2:
                cov[i, j] = np.cov(X[ok, i], X[ok, j])[0, 1]
    cov = cov + np.eye(p) * 1e-6

    def loglik(mu, cov):
        ll = 0.0
        for k in np.unique(obs, axis=0):
            sel = (obs == k).all(axis=1)
            Xi = X[np.ix_(sel, k)]
            m = mu[k]
            S = cov[np.ix_(k, k)]
            d = Xi - m
            sign, logdet = np.linalg.slogdet(S)
            if sign <= 0:
                return -np.inf
            ll += -0.5 * (k.sum() * np.log(2 * np.pi) + logdet
                          + np.einsum("ij,jk,ik->i", d, np.linalg.inv(S), d).sum())
        return ll

    prev = loglik(mu, cov)
    for _ in range(max_iter):
        T1 = np.zeros(p); T2 = np.zeros((p, p))
        for k in np.unique(obs, axis=0):
            sel = (obs == k).all(axis=1)
            Xi = X[np.ix_(sel, k)]
            m = mu[k]
            S = cov[np.ix_(k, k)]
            S_inv = np.linalg.inv(S)
            # conditional expectation of the missing block
            for r in np.where(sel)[0]:
                filled = mu.copy()
                filled[k] = X[r, k]
                mis = ~k
                if mis.any():
                    C = cov[np.ix_(mis, k)] @ S_inv
                    filled[mis] = mu[mis] + C @ (X[r, k] - m)
                    cond_cov = cov[np.ix_(mis, mis)] - C @ cov[np.ix_(k, mis)]
                else:
                    cond_cov = np.zeros((0, 0))
                T1 += filled
                T2 += np.outer(filled, filled)
                if mis.any():
                    T2[np.ix_(mis, mis)] += cond_cov
        mu_new = T1 / n
        cov_new = T2 / n - np.outer(mu_new, mu_new)
        cov_new = (cov_new + cov_new.T) / 2
        mu, cov = mu_new, cov_new
        cur = loglik(mu, cov)
        if abs(cur - prev) < tol:
            break
        prev = cur
    return mu, cov


def littles_mcar(md: pd.DataFrame, variables: list[str]) -> dict:
    """Little's (1988) MCAR test.

    d2 = sum_j n_j (xbar_j - mu)^T Sigma_j^-1 (xbar_j - mu)  ~  chi2 with
    df = sum_j p_j - p, where j indexes the observed missing-data patterns.
    Requires multivariate normality, which is only approximately true here
    (CRP is floored, WHR discrete), so a significant result is informative but
    a non-significant one does not prove MCAR.
    """
    X = md[variables].to_numpy(dtype=float)
    obs = ~np.isnan(X)
    mu, cov = _em_mvn(X)
    p = len(variables)
    d2, df = 0.0, 0
    for k in np.unique(obs, axis=0):
        sel = (obs == k).all(axis=1)
        n_j = int(sel.sum())
        if not k.any() or n_j == 0:
            continue
        xbar = np.nanmean(X[np.ix_(sel, k)], axis=0)
        S = cov[np.ix_(k, k)]
        diff = xbar - mu[k]
        try:
            d2 += n_j * float(diff @ np.linalg.inv(S) @ diff)
        except np.linalg.LinAlgError:
            continue
        df += int(k.sum())
    df -= p
    pval = float(sps.chi2.sf(d2, df)) if df > 0 else float("nan")
    return dict(n=int(len(md)), n_variables=int(p), n_patterns=int(len(np.unique(obs, axis=0))),
                d2=float(d2), df=int(df), p_value=pval,
                rejects_mcar=bool(pval < 0.05) if df > 0 else None,
                variables="; ".join(variables))


def _selftest_mcar(n_rep: int = 300, seed: int = 7) -> int:
    """Simulation check that ``littles_mcar`` is calibrated.

    A hand-rolled MCAR test is worthless if nobody checks it, so this asserts
    three things against known-truth simulations:

    * under MCAR the rejection rate at alpha=0.05 is near nominal;
    * under MAR (deletion depends on an *observed* variable) it rejects;
    * under MNAR (deletion depends on the *unobserved* value) it rejects.

    Returns 0 when all three hold.
    """
    rng = np.random.default_rng(seed)
    n, p = 150, 4
    C = np.array([[1, .5, .3, .2], [.5, 1, .4, .3],
                  [.3, .4, 1, .5], [.2, .3, .5, 1]])
    base = rng.multivariate_normal(np.zeros(p), C, size=n)
    cols = ["a", "b", "c", "d"]
    ok = True

    def one(X):
        return littles_mcar(pd.DataFrame(X, columns=cols), cols)

    # calibration under MCAR
    rejects = 0
    tested = 0
    for _ in range(n_rep):
        X = base.copy()
        for j in range(p):
            idx = rng.choice(n, int(.25 * n), replace=False)
            X[idx, j] = np.nan
        r = one(X)
        if r["df"] > 0:
            tested += 1
            rejects += int(r["p_value"] < 0.05)
    rate = rejects / max(tested, 1)
    print(f"[selftest] MCAR false-positive rate {rejects}/{tested} = {rate*100:.1f}% "
          f"(nominal 5%)")
    ok &= rate < 0.10

    # MAR: missingness driven by an observed variable
    X = base.copy()
    X[np.where(base[:, 0] > 0.5)[0], 1] = np.nan
    r = one(X)
    print(f"[selftest] MAR  d2={r['d2']:.2f} df={r['df']} p={r['p_value']:.3g} "
          f"-> {'rejects' if r['rejects_mcar'] else 'DOES NOT REJECT (bad)'}")
    ok &= bool(r["rejects_mcar"])

    # MNAR: missingness driven by the unobserved value itself
    X = base.copy()
    X[np.argsort(base[:, 0])[:int(.25 * n)], 0] = np.nan
    r = one(X)
    print(f"[selftest] MNAR d2={r['d2']:.2f} df={r['df']} p={r['p_value']:.3g} "
          f"-> {'rejects' if r['rejects_mcar'] else 'DOES NOT REJECT (bad)'}")
    ok &= bool(r["rejects_mcar"])

    print(f"[selftest] {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if "--selftest" in args:
        return _selftest_mcar()
    repro.assert_environment()
    rec = repro.start_run(__file__, seeds={"BASE_SEED": repro.BASE_SEED},
                          note="study population, availability matrix, missingness audit")
    QC.mkdir(parents=True, exist_ok=True)
    try:
        md = pio.read_metadata()
        N = len(md)

        cross, recon, gsum = check_group_structure(md)
        cross.to_csv(QC / "group_cross_tabs.tsv", sep="\t", index=False)
        recon.to_csv(QC / "group1_lipid_criteria.tsv", sep="\t", index=False)

        avail, layer_frames, layer_qc = build_availability(md)
        avail.to_csv(QC / "sample_availability_matrix.tsv", sep="\t", index=False)

        layer_n = analysis_layer_n(md, layer_frames)
        layer_n.to_csv(QC / "analysis_layer_n.tsv", sep="\t", index=False)

        patterns = missingness_patterns(md)
        patterns.to_csv(QC / "missingness_patterns.tsv", sep="\t", index=False)

        assoc = missingness_association(md)
        assoc.to_csv(QC / "missingness_association.tsv", sep="\t", index=False)

        # Little's MCAR on the variables that actually carry missingness, split
        # into blocks so the normality assumption is not stretched across the
        # whole 25-variable block at once.
        numeric = [c for c in md.columns
                   if md[c].dtype != object and str(md[c].dtype) != "category"]
        blocks = {
            "all_missing_vars": [c for c in numeric if md[c].isna().any()],
            "vitals_sbp_dbp_whr": ["SBP", "DBP", "WHR"],
            "inflammation_immunity": ["CRP", "IL27", "RF", "NA_IgA", "VCA_IgA"],
            "liver_renal": ["TBA", "ALT", "GGT", "AST_ALT"],
        }
        mcar_rows = []
        for label, vars_ in blocks.items():
            vars_ = [v for v in vars_ if v in md.columns]
            if len(vars_) < 2:
                continue
            res = littles_mcar(md, vars_)
            res["block"] = label
            mcar_rows.append(res)
        mcar = pd.DataFrame(mcar_rows)[
            ["block", "n", "n_variables", "n_patterns", "d2", "df", "p_value",
             "rejects_mcar", "variables"]]
        mcar.to_csv(QC / "missingness_mcar.tsv", sep="\t", index=False)

        # ---- summary -----------------------------------------------------
        summary = {
            "n_samples": N,
            "group_structure": gsum,
            "layer_quality": layer_qc,
            "layer_n": {r["scenario"]: r["n"] for _, r in layer_n.iterrows()
                        if r["layer"] != "cell"},
            "layer_n_cells": {r["scenario"]: r["n"] for _, r in layer_n.iterrows()
                              if r["layer"] == "cell"},
            "availability": {
                "complete_multiomics": int(avail["complete_multiomics"].sum()),
                "complete_and_qc_clean": int(avail["complete_and_qc_clean"].sum()),
                "phenotype_complete": int((avail["pheno_status"] == "有").sum()),
                "phenotype_light_missing": int((avail["pheno_status"] == "部分缺失(轻度)").sum()),
                "phenotype_moderate_missing": int((avail["pheno_status"] == "部分缺失(中度)").sum()),
                "phenotype_heavy_missing": int((avail["pheno_status"] == "部分缺失(重度)").sum()),
            },
            "missingness": {
                "n_vars_with_missing": int(len([c for c in md.columns if md[c].isna().any()])),
                "n_patterns": int(patterns.shape[0]),
                "largest_pattern_share": float(patterns.loc[0, "pct"]),
                "fdr_significant_assoc": int(assoc["significant_fdr_05"].sum()),
                "mcar_rejected_blocks": [b for b, r in zip(mcar["block"], mcar["rejects_mcar"])
                                         if r is True],
                "mcar_not_rejected_blocks": [b for b, r in zip(mcar["block"], mcar["rejects_mcar"])
                                             if r is False],
            },
        }
        path_json = QC / "study_population.json"
        path_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                        default=str), encoding="utf-8")
        for p in [QC / "group_cross_tabs.tsv", QC / "sample_availability_matrix.tsv",
                  QC / "analysis_layer_n.tsv", path_json]:
            rec.add_output(p)

        # ---- console -----------------------------------------------------
        print(f"[pop] samples={N}")
        print(f"[pop] Group1 rebuild: {gsum['n_agree']}/{gsum['n_total']} agree "
              f"(DL={gsum['n_declared_DL']}, NL={gsum['n_declared_NL']})")
        print(f"[pop] Group1 x Group2 Cramer's V={gsum['group1_group2_cramers_v']:.3f} "
              f"(chi2 p={gsum['group1_group2_chi2_p']:.3g})")
        print(f"[pop] complete multi-omics samples: "
              f"{summary['availability']['complete_multiomics']}/{N} "
              f"(QC-clean: {summary['availability']['complete_and_qc_clean']})")
        print(f"[pop] phenotype completeness: complete="
              f"{summary['availability']['phenotype_complete']}, light="
              f"{summary['availability']['phenotype_light_missing']}, moderate="
              f"{summary['availability']['phenotype_moderate_missing']}, heavy="
              f"{summary['availability']['phenotype_heavy_missing']}")
        for name, q in layer_qc.items():
            print(f"[pop] layer {name:24s} n={q['n_present']:3d} "
                  f"qc_flag={q['n_qc_flagged']} "
                  f"(metric={q['metric']}, median={q['signal_median']})")
        print(f"[pop] missing patterns: {patterns.shape[0]} "
              f"(largest = {patterns.loc[0, 'pct']}% of cohort)")
        print(f"[pop] FDR-significant missingness associations: "
              f"{int(assoc['significant_fdr_05'].sum())}")
        for _, r in mcar.iterrows():
            print(f"[pop] Little MCAR [{r['block']}]: d2={r['d2']:.2f} df={r['df']} "
                  f"p={r['p_value']:.4g} -> {'REJECT MCAR' if r['rejects_mcar'] else 'not rejected'}")

        repro.finish_run(rec, status="ok")
        return 0
    except Exception as exc:  # pragma: no cover
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
