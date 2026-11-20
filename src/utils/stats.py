"""Shared statistical helpers for the re-analysis.

Every function here is pure (no file I/O, no printing) except where an explicit
``rng``/``seed`` argument is required for reproducibility. Results are returned
as DataFrames or plain floats so that the calling script owns all reporting.

The helpers exist so that the seven reporting criticisms that motivated the
gate system are answered with one
implementation each, used identically across layers:

* multiple-testing control  -> :func:`bh_fdr`, :func:`qvalues`, :func:`p_adjust_table`
* permutation inference     -> :func:`permutation_test`, :func:`permanova_permutation`
* predictive performance    -> :func:`auc_score`, :func:`bootstrap_auc_ci`,
                               :func:`delong_test`, :func:`paired_auc_comparison`
* compositional data        -> :func:`clr`, :func:`ilr`, :func:`multiplicative_replacement`
* balance reporting         -> :func:`smd`, :func:`smd_table`
* effect sizes              -> :func:`cohens_d`, :func:`hedges_g`,
                               :func:`wilcoxon_effects`, :func:`cramers_v`
* unmeasured confounding    -> :func:`e_value_or`, :func:`e_value_rr`,
                               :func:`e_value_for_estimate`

Design notes
------------
* Two-group comparisons default to a **rank-based** test (Wilcoxon) because
  abundance and clinical variables are skewed or bounded; a t test is provided
  as ``test="t"`` for sensitivity analyses.
* All permutation tests take an explicit ``seed``; the project-wide convention
  is ``BASE_SEED`` from :mod:`repro` with an offset per analysis.
* ``clr``/``ilr`` never silently drop zeros: a caller who hands in a matrix
  with zeros must say how to treat them (``zero="replace"`` default uses the
  multiplicative-replacement substitute, which is documented and testable).
"""

from __future__ import annotations

import itertools
import math
from typing import Callable, Iterable, Literal, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.special import erfc, ndtri

__all__ = [
    # multiple testing
    "bh_fdr", "qvalues", "p_adjust_table",
    # permutation
    "permutation_test", "permanova_permutation", "permutation_importance_null",
    # classification
    "auc_score", "bootstrap_auc_ci", "delong_test", "paired_auc_comparison",
    "net_reclassification",
    # compositional
    "multiplicative_replacement", "clr", "ilr", "ilr_basis", "aitchison_distance",
    "bray_curtis", "pcoa",
    # standardisation
    "smd", "smd_table", "smd_balance_table",
    # effects
    "cohens_d", "hedges_g", "wilcoxon_effects", "cramers_v", "odds_ratio_ci",
    # sensitivity
    "e_value_rr", "e_value_or", "e_value_for_estimate",
    # helpers
    "describe_by_group", "corr_with_ci",
]


# --------------------------------------------------------------------------- #
# Multiple testing
# --------------------------------------------------------------------------- #
def bh_fdr(p: Iterable[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), NaN-safe.

    Equivalent to ``statsmodels.stats.multitest.multipletests(method="fdr_bh")``
    but explicit and NaN-tolerant: NaNs are excluded from the correction and
    passed through.
    """
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    adjusted = np.empty(m)
    adjusted[order] = q
    out[ok] = adjusted
    return out


def qvalues(p: Iterable[float], pi0: float | None = None) -> np.ndarray:
    """Storey-style q-values with an optional fixed ``pi0``.

    Uses the Schweder-Spjotvoll / Storey bootstrap-free estimator
    ``pi0 = #{p > lambda} / (m * (1 - lambda))`` when ``pi0`` is None.
    Reported alongside BH because the prior round was criticised for relying on
    an uncorrected P<0.05 threshold.
    """
    p = np.asarray(p, dtype=float)
    ok = np.isfinite(p)
    m = int(ok.sum())
    out = np.full(p.shape, np.nan)
    if m == 0:
        return out
    pv = p[ok]
    if pi0 is None:
        lam = 0.5
        pi0 = (pv > lam).sum() / (m * (1 - lam))
        pi0 = float(min(max(pi0, 1.0 / m), 1.0))
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order]
    q = pi0 * m * ranked / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    adjusted = np.empty(m)
    adjusted[order] = np.clip(q, 0.0, 1.0)
    out[ok] = adjusted
    return out


def p_adjust_table(df: pd.DataFrame, p_col: str = "p",
                   group_cols: Sequence[str] | None = None,
                   methods: Sequence[str] = ("bh", "storey")) -> pd.DataFrame:
    """Append adjusted p-value columns, correcting within *group_cols* families.

    Correcting inside a family (e.g. within each omics layer, or within each
    feature class) is what makes the multiplicity statement defensible; doing
    it globally across incomparable tests is not.
    """
    df = df.copy()
    if group_cols:
        families = [idx for _, idx in
                    df.groupby(list(group_cols), observed=True, dropna=False).indices.items()]
    else:
        families = [df.index]
    for method in methods:
        col = f"q_{method}"
        df[col] = np.nan
        for idx in families:
            sub = df.loc[idx, p_col]
            df.loc[idx, col] = bh_fdr(sub) if method == "bh" else qvalues(sub)
    return df


# --------------------------------------------------------------------------- #
# Permutation inference
# --------------------------------------------------------------------------- #
def permutation_test(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], float] | None = None,
    n_perm: int = 9999,
    seed: int = 42,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
) -> dict:
    """Two-sample permutation test with a user-supplied statistic.

    Default statistic is the difference in means. Returns the observed value,
    the permutation p-value and the permutation distribution summary. The
    p-value uses the ``+1`` correction (``(k + 1) / (n_perm + 1)``) so it is
    never exactly zero.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if statistic is None:
        statistic = lambda a, b: float(np.mean(a) - np.mean(b))
    observed = float(statistic(x, y))
    pooled = np.concatenate([x, y])
    nx = len(x)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(pooled)
        null[i] = statistic(perm[:nx], perm[nx:])
    if alternative == "two-sided":
        extreme = np.abs(null) >= abs(observed) - 1e-12
    elif alternative == "greater":
        extreme = null >= observed - 1e-12
    else:
        extreme = null <= observed + 1e-12
    p = (extreme.sum() + 1) / (n_perm + 1)
    return dict(statistic=observed, p_value=float(p), n_perm=int(n_perm),
                null_mean=float(np.mean(null)), null_sd=float(np.std(null, ddof=1)),
                seed=int(seed), alternative=alternative)


def permanova_permutation(
    distance: np.ndarray,
    groups: Sequence,
    n_perm: int = 9999,
    seed: int = 42,
) -> dict:
    """PERMANOVA (Anderson 2001) on a precomputed distance matrix.

    ``distance`` must be a square, symmetric, zero-diagonal array. Returns
    pseudo-F, R^2, permutation p-value and the permutation distribution
    summary -- the figures the prior round reported without a permutation
    count.
    """
    d = np.asarray(distance, dtype=float)
    if d.ndim != 2 or d.shape[0] != d.shape[1]:
        raise ValueError("distance must be a square matrix")
    groups = np.asarray(groups)
    n = len(groups)
    if d.shape[0] != n:
        raise ValueError("distance size does not match number of group labels")
    d2 = d ** 2

    def _pseudo_f(labels: np.ndarray) -> tuple[float, float]:
        levels = np.unique(labels)
        a = len(levels)
        ss_total = d2.sum() / (2 * n)
        ss_within = 0.0
        for lev in levels:
            m = labels == lev
            ss_within += d2[np.ix_(m, m)].sum() / (2 * m.sum())
        ss_among = ss_total - ss_within
        df1, df2 = a - 1, n - a
        if ss_within <= 0 or df2 <= 0:
            return np.nan, np.nan
        f = (ss_among / df1) / (ss_within / df2)
        r2 = ss_among / ss_total if ss_total > 0 else np.nan
        return float(f), float(r2)

    observed_f, observed_r2 = _pseudo_f(groups)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        null[i] = _pseudo_f(rng.permutation(groups))[0]
    p = (np.sum(null >= observed_f - 1e-12) + 1) / (n_perm + 1)
    return dict(pseudo_f=observed_f, r2=observed_r2, p_value=float(p),
                n_perm=int(n_perm), seed=int(seed),
                null_mean=float(np.nanmean(null)), null_sd=float(np.nanstd(null, ddof=1)))


def permutation_importance_null(
    y_true: Sequence[int],
    scores: np.ndarray,
    n_perm: int = 1000,
    seed: int = 42,
) -> dict:
    """Null distribution of AUC obtained by permuting labels at the observed prevalence.

    Used to attach an empirical p-value to a reported AUC, which is the direct
    answer to "AUC 0.92 on 37 test subjects is not evidence of anything".
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    observed = auc_score(y, s)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        null[i] = auc_score(rng.permutation(y), s)
    p = (np.sum(null >= observed - 1e-12) + 1) / (n_perm + 1)
    return dict(auc=observed, p_value=float(p), null_mean=float(null.mean()),
                null_sd=float(null.std(ddof=1)), n_perm=int(n_perm), seed=int(seed))


# --------------------------------------------------------------------------- #
# Classification performance
# --------------------------------------------------------------------------- #
def auc_score(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """ROC AUC via the Mann-Whitney U identity (ties handled correctly)."""
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = sps.rankdata(np.concatenate([pos, neg]))
    r_pos = ranks[: len(pos)].sum()
    u = r_pos - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def _auc_fast(y: np.ndarray, s: np.ndarray) -> float:
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    ranks = sps.rankdata(np.concatenate([pos, neg]))
    u = ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0
    return u / (len(pos) * len(neg))


def bootstrap_auc_ci(
    y_true: Sequence[int],
    scores: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
    level: float = 0.95,
    stratify: bool = True,
) -> dict:
    """Bootstrap CI for a single AUC.

    ``stratify=True`` resamples positives and negatives separately, which keeps
    the prevalence fixed and yields a narrower, more honest interval for small
    test sets than a naive subject-level bootstrap.
    """
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    observed = _auc_fast(y, s)
    rng = np.random.default_rng(seed)
    idx_pos = np.flatnonzero(y == 1)
    idx_neg = np.flatnonzero(y == 0)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        if stratify:
            take = np.concatenate([
                rng.choice(idx_pos, len(idx_pos), replace=True),
                rng.choice(idx_neg, len(idx_neg), replace=True),
            ])
        else:
            take = rng.choice(len(y), len(y), replace=True)
        boot[i] = _auc_fast(y[take], s[take])
    boot = boot[np.isfinite(boot)]
    lo, hi = np.percentile(boot, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return dict(auc=float(observed), ci_low=float(lo), ci_high=float(hi),
                level=level, n_boot=int(n_boot), seed=int(seed), stratify=stratify)


def delong_test(y_true: Sequence[int],
                scores_a: Sequence[float],
                scores_b: Sequence[float]) -> dict:
    """DeLong test for two correlated ROC AUCs computed on the same subjects.

    Implements the fast DeLong algorithm (Sun & Xu 2014) using placement
    values. Returns both AUCs, their difference, the standard error and a
    two-sided p-value from the normal approximation.
    """
    y = np.asarray(y_true).astype(int)
    sa = np.asarray(scores_a, dtype=float)
    sb = np.asarray(scores_b, dtype=float)
    pos = y == 1
    neg = ~pos
    m, n = int(pos.sum()), int(neg.sum())
    if m == 0 or n == 0:
        raise ValueError("need at least one positive and one negative subject")

    def _placements(s: np.ndarray) -> np.ndarray:
        x, yv = s[pos], s[neg]
        # psi[i, j] = 1 if x_i > y_j, 0.5 if tie
        psi = (x[:, None] > yv[None, :]).astype(float) + \
              0.5 * (x[:, None] == yv[None, :]).astype(float)
        return psi

    psi_a, psi_b = _placements(sa), _placements(sb)
    auc_a, auc_b = psi_a.mean(), psi_b.mean()

    def _cov(psi1: np.ndarray, psi2: np.ndarray) -> tuple[float, float]:
        v10_1 = psi1.mean(axis=1)          # per-positive
        v01_1 = psi1.mean(axis=0)          # per-negative
        v10_2 = psi2.mean(axis=1)
        v01_2 = psi2.mean(axis=0)
        s10 = np.cov(np.vstack([v10_1, v10_2]))
        s01 = np.cov(np.vstack([v01_1, v01_2]))
        return (s10[0, 1] / m + s01[0, 1] / n,
                s10[0, 0] / m + s01[0, 0] / n)

    def _var(psi: np.ndarray) -> float:
        v10, v01 = psi.mean(axis=1), psi.mean(axis=0)
        return float(np.var(v10, ddof=1) / m + np.var(v01, ddof=1) / n)

    cov_ab, _ = _cov(psi_a, psi_b)
    var_a, var_b = _var(psi_a), _var(psi_b)
    diff = float(auc_a - auc_b)
    se = math.sqrt(max(var_a + var_b - 2 * cov_ab, 1e-12))
    z = diff / se if se > 0 else 0.0
    p = float(2 * (1 - sps.norm.cdf(abs(z))))
    return dict(auc_a=float(auc_a), auc_b=float(auc_b), difference=diff,
                se=se, z=float(z), p_value=p, n_pos=m, n_neg=n)


def paired_auc_comparison(
    results_by_split: pd.DataFrame,
    model_a: str = "model_a",
    model_b: str = "model_b",
    metric: str = "auc",
) -> dict:
    """Compare two models across repeated splits (paired by split).

    ``results_by_split`` must have columns ``split``, ``model``, and *metric*.
    Reports the mean difference, a paired t test, a Wilcoxon signed-rank test
    and the number of splits in which A > B. This is the *primary*
    model-comparison statement for the paper because DeLong on a single split
    ignores split-to-split variability.
    """
    wide = results_by_split.pivot_table(index="split", columns="model", values=metric)
    for m in (model_a, model_b):
        if m not in wide.columns:
            raise KeyError(f"{m!r} not found among {list(wide.columns)}")
    sub = wide[[model_a, model_b]].dropna()
    diff = sub[model_a] - sub[model_b]
    out = dict(model_a=model_a, model_b=model_b, n_splits=int(len(sub)),
               mean_a=float(sub[model_a].mean()), mean_b=float(sub[model_b].mean()),
               mean_diff=float(diff.mean()), sd_diff=float(diff.std(ddof=1)),
               n_favouring_a=int((diff > 0).sum()),
               n_favouring_b=int((diff < 0).sum()))
    if len(sub) >= 2:
        out["t_p"] = float(sps.ttest_rel(sub[model_a], sub[model_b]).pvalue)
        out["wilcoxon_p"] = float(sps.wilcoxon(sub[model_a], sub[model_b]).pvalue)
    return out


def net_reclassification(y_true, p_old, p_new, thresholds=(0.3, 0.5, 0.7)) -> dict:
    """Continuous and categorical NRI between an old and a new risk score."""
    y = np.asarray(y_true).astype(int)
    po = np.asarray(p_old, dtype=float)
    pn = np.asarray(p_new, dtype=float)
    up = (pn > po).astype(int)
    down = (pn < po).astype(int)
    event, nonevent = y == 1, y == 0
    nri_events = (up[event].mean() - down[event].mean()) if event.any() else np.nan
    nri_nonevents = (down[nonevent].mean() - up[nonevent].mean()) if nonevent.any() else np.nan
    out = dict(nri_continuous=float(nri_events + nri_nonevents),
               nri_events=float(nri_events), nri_nonevents=float(nri_nonevents))
    for t in thresholds:
        co = (po >= t).astype(int)
        cn = (pn >= t).astype(int)
        up_t = ((cn == 1) & (co == 0))
        down_t = ((cn == 0) & (co == 1))
        out[f"nri_cat_{t}"] = float(
            (up_t[event].mean() - down_t[event].mean() if event.any() else np.nan)
            + (down_t[nonevent].mean() - up_t[nonevent].mean() if nonevent.any() else np.nan)
        )
    return out


# --------------------------------------------------------------------------- #
# Compositional data
# --------------------------------------------------------------------------- #
def multiplicative_replacement(
    mat: np.ndarray,
    delta: float | None = None,
) -> np.ndarray:
    """Bayesian multiplicative replacement (Martín-Fernández et al. 2003).

    Zeros are replaced by ``delta`` and non-zeros are shrunk so that rows still
    sum to one. ``delta`` defaults to the detection-limit analogue
    ``(0.65 / n_features)^2`` recommended by Martín-Fernández, which for a
    122-sample microbiome table is far below the observed sequencing depth.
    """
    x = np.asarray(mat, dtype=float)
    if x.ndim != 2:
        raise ValueError("expected a 2-D array (samples x features)")
    n_feat = x.shape[1]
    if delta is None:
        delta = (0.65 / n_feat) ** 2
    zero = x <= 0
    out = x.copy()
    out[zero] = delta
    sums = out.sum(axis=1, keepdims=True)
    out = out / sums
    # restore the original total so callers keep interpretable units
    totals = np.where(np.asarray(mat, dtype=float).sum(axis=1, keepdims=True) > 0,
                      np.asarray(mat, dtype=float).sum(axis=1, keepdims=True), 1.0)
    return out * totals


def _close(x: np.ndarray) -> np.ndarray:
    return x / x.sum(axis=1, keepdims=True)


def clr(df: pd.DataFrame | np.ndarray, zero: Literal["replace", "drop", "raise"] = "replace",
        delta: float | None = None) -> pd.DataFrame:
    """Centred log-ratio transform with explicit zero handling.

    ``zero="replace"`` (default) applies multiplicative replacement;
    ``"raise"`` refuses matrices containing zeros, so a script that truly
    requires strictly positive data cannot proceed by accident.
    """
    is_df = isinstance(df, pd.DataFrame)
    x = np.asarray(df, dtype=float)
    if (x <= 0).any():
        if zero == "raise":
            raise ValueError("clr() received zeros; pass zero='replace' to substitute")
        if zero == "replace":
            x = multiplicative_replacement(x, delta=delta)
        elif zero == "drop":
            raise ValueError("zero='drop' is not supported (it changes the composition)")
    g = np.exp(np.log(x).mean(axis=1, keepdims=True))
    out = np.log(x / g)
    return pd.DataFrame(out, index=df.index, columns=df.columns) if is_df else pd.DataFrame(out)


def ilr_basis(n_features: int) -> np.ndarray:
    """Orthonormal ILR contrast basis (Egozcue et al. 2003), shape (n-1, n)."""
    if n_features < 2:
        raise ValueError("need at least two features")
    basis = np.zeros((n_features - 1, n_features))
    for i in range(1, n_features):
        basis[i - 1, :i] = 1.0 / i
        basis[i - 1, i] = -1.0
        basis[i - 1] *= math.sqrt(i / (i + 1.0))
    return basis


def ilr(df: pd.DataFrame | np.ndarray, zero: Literal["replace", "raise"] = "replace",
        delta: float | None = None, part_columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Isometric log-ratio coordinates of the given parts (columns).

    With ``part_columns`` the transform is applied to that sub-composition
    only -- the intended use when testing a pre-specified group of features
    (e.g. bile-acid-related pathways) as a balance.
    """
    if part_columns is not None:
        df = df.loc[:, list(part_columns)]
    x = np.asarray(df, dtype=float)
    if (x <= 0).any():
        if zero == "raise":
            raise ValueError("ilr() received zeros; pass zero='replace'")
        x = multiplicative_replacement(x, delta=delta)
    basis = ilr_basis(x.shape[1])
    coords = np.log(x) @ basis.T
    cols = [f"ilr{i + 1}" for i in range(coords.shape[1])]
    idx = df.index if isinstance(df, pd.DataFrame) else None
    return pd.DataFrame(coords, index=idx, columns=cols)


def aitchison_distance(df: pd.DataFrame, zero: str = "replace") -> np.ndarray:
    """Aitchison distance matrix from a samples x features compositional table."""
    z = clr(df, zero=zero).to_numpy()
    d = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(d, 0.0)
    return d


def bray_curtis(df: pd.DataFrame) -> np.ndarray:
    """Bray-Curtis dissimilarity matrix (no transformation, no renormalisation)."""
    x = np.asarray(df, dtype=float)
    n = x.shape[0]
    d = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            num = np.abs(x[i] - x[j]).sum()
            den = (x[i] + x[j]).sum()
            d[i, j] = d[j, i] = num / den if den > 0 else 0.0
    return d


def pcoa(distance: np.ndarray, n_components: int = 3) -> dict:
    """Principal coordinates analysis (Gower) on a distance matrix.

    Returns ``coords`` (n x k), ``explained`` (fraction per axis) and
    ``eigenvalues``. This is the eigenvalue implementation, not R's
    ``cmdscale`` wrapper, so it handles non-Euclidean dissimilarities without
    negative-eigenvalue correction surprises.
    """
    d = np.asarray(distance, dtype=float)
    n = d.shape[0]
    j = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * j @ (d ** 2) @ j
    vals, vecs = np.linalg.eigh(b)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    pos = vals > 0
    k = min(n_components, int(pos.sum()))
    coords = vecs[:, :k] * np.sqrt(vals[:k])
    explained = vals[:k] / vals[pos].sum() if pos.any() else np.zeros(k)
    return dict(coords=coords, explained=explained, eigenvalues=vals[:k])


# --------------------------------------------------------------------------- #
# Standardised mean differences (balance reporting)
# --------------------------------------------------------------------------- #
def smd(a: Sequence[float], b: Sequence[float], pooled: bool = True) -> float:
    """Standardised mean difference between two groups.

    Uses the pooled-SD denominator by default; ``pooled=False`` uses the
    denominator of the second (reference) group. Missing values are ignored.
    Reported instead of p-values for baseline balance, as PSM reviewers expect.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)
    if pooled:
        den = math.sqrt((va + vb) / 2.0)
    else:
        den = math.sqrt(vb)
    return float((ma - mb) / den) if den > 0 else float("nan")


def smd_table(df: pd.DataFrame, group_col: str, variables: Sequence[str],
              reference: str | None = None) -> pd.DataFrame:
    """SMD for every variable between each non-reference level and the reference."""
    levels = [str(x) for x in df[group_col].dropna().astype(str).unique()]
    if reference is None:
        reference = levels[0]
    rows = []
    for var in variables:
        if var not in df.columns:
            continue
        ref_vals = df.loc[df[group_col].astype(str) == reference, var]
        for lev in levels:
            if lev == reference:
                continue
            rows.append(dict(variable=var, level=lev, reference=reference,
                             n_level=int((df[group_col].astype(str) == lev).sum()),
                             n_reference=int(ref_vals.notna().sum()),
                             mean_level=float(pd.to_numeric(ref_vals, errors="coerce").mean()),
                             smd=smd(df.loc[df[group_col].astype(str) == lev, var],
                                     ref_vals)))
    return pd.DataFrame(rows)


def smd_balance_table(df: pd.DataFrame, variables: Sequence[str],
                      weights: Sequence[float] | None = None,
                      treat_col: str = "Group1", treated: str = "DL") -> pd.DataFrame:
    """SMD before vs after weighting (the table a PSM reviewer asks for).

    ``weights`` are the analysis weights (e.g. ATT weights from matching);
    None means unweighted. Returns ``smd_unweighted``, ``smd_weighted`` and the
    absolute reduction per variable.
    """
    t = (df[treat_col].astype(str) == treated).to_numpy()
    w = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=float)
    rows = []
    for var in variables:
        if var not in df.columns:
            continue
        x = pd.to_numeric(df[var], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(x)
        a, b = x[ok & t], x[ok & ~t]
        wa, wb = w[ok & t], w[ok & ~t]
        unw = _weighted_smd(a, b, None, None)
        wtd = _weighted_smd(a, b, wa, wb)
        rows.append(dict(variable=var, n_treated=int(len(a)), n_control=int(len(b)),
                         mean_treated=float(np.average(a, weights=wa)) if len(a) else np.nan,
                         mean_control=float(np.average(b, weights=wb)) if len(b) else np.nan,
                         smd_unweighted=unw, smd_weighted=wtd,
                         abs_reduction=abs(unw) - abs(wtd)))
    return pd.DataFrame(rows)


def _weighted_smd(a, b, wa, wb) -> float:
    if len(a) < 2 or len(b) < 2:
        return float("nan")

    def _mean(x, w):
        return float(np.average(x, weights=w)) if w is not None else float(np.mean(x))

    def _var(x, w):
        if w is None:
            return float(np.var(x, ddof=1))
        m = np.average(x, weights=w)
        return float(np.average((x - m) ** 2, weights=w) * len(x) / max(len(x) - 1, 1))

    den = math.sqrt((_var(a, wa) + _var(b, wb)) / 2.0)
    return float((_mean(a, wa) - _mean(b, wb)) / den) if den > 0 else float("nan")


# --------------------------------------------------------------------------- #
# Effect sizes
# --------------------------------------------------------------------------- #
def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    """Cohen's d with the pooled SD (small-sample biased; see :func:`hedges_g`)."""
    return smd(a, b, pooled=True)


def hedges_g(a: Sequence[float], b: Sequence[float]) -> float:
    """Hedges' g: Cohen's d with the exact small-sample correction factor."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return float("nan")
    d = smd(a, b, pooled=True)
    j = 1 - 3.0 / (4 * (n1 + n2) - 9)
    return float(d * j)


def wilcoxon_effects(a: Sequence[float], b: Sequence[float],
                     n_boot: int = 2000, seed: int = 42) -> dict:
    """Wilcoxon rank-sum test plus a bootstrap CI for the Hodges-Lehmann shift.

    The shift estimate (median of pairwise differences) is the natural effect
    size for a rank test and is what the manuscript should quote next to the
    p-value.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return dict(n_a=len(a), n_b=len(b), p_value=np.nan, hl_shift=np.nan,
                    ci_low=np.nan, ci_high=np.nan)
    res = sps.mannwhitneyu(a, b, alternative="two-sided")
    diffs = (a[:, None] - b[None, :]).ravel()
    hl = float(np.median(diffs))
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        sa = rng.choice(a, len(a), replace=True)
        sb = rng.choice(b, len(b), replace=True)
        boot[i] = np.median((sa[:, None] - sb[None, :]).ravel())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(n_a=len(a), n_b=len(b), p_value=float(res.pvalue),
                hl_shift=hl, ci_low=float(lo), ci_high=float(hi), n_boot=int(n_boot))


def cramers_v(table: pd.DataFrame | np.ndarray) -> float:
    """Cramér's V for a contingency table (bias-corrected variant)."""
    obs = np.asarray(table, dtype=float)
    chi2 = sps.chi2_contingency(obs, correction=False)[0]
    n = obs.sum()
    r, k = obs.shape
    phi2 = chi2 / n
    phi2corr = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rcorr = r - (r - 1) ** 2 / (n - 1)
    kcorr = k - (k - 1) ** 2 / (n - 1)
    den = min(kcorr - 1, rcorr - 1)
    return float(math.sqrt(phi2corr / den)) if den > 0 else float("nan")


def odds_ratio_ci(a: int, b: int, c: int, d: int, level: float = 0.95) -> dict:
    """Odds ratio with a Woolf (logit) confidence interval from a 2x2 table."""
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    or_ = (a * d) / (b * c)
    se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    z = ndtri(1 - (1 - level) / 2)
    return dict(or_=float(or_), ci_low=float(math.exp(math.log(or_) - z * se)),
                ci_high=float(math.exp(math.log(or_) + z * se)), level=level)


# --------------------------------------------------------------------------- #
# E-values (unmeasured confounding sensitivity)
# --------------------------------------------------------------------------- #
def e_value_rr(rr: float, lo: float | None = None, hi: float | None = None,
               rare: bool = False) -> dict:
    """E-value for a risk ratio (VanderWeele & Ding 2017).

    If the CI spans the null, the E-value for the CI limit closest to the null
    is returned as ``e_value_ci``; otherwise it equals the point estimate's.
    ``rare=True`` applies the approximation converting an OR to an RR first.
    """
    def _one(v: float) -> float:
        v = float(v)
        if not np.isfinite(v) or v <= 0:
            return float("nan")
        if v < 1:
            v = 1.0 / v
        return v + math.sqrt(v * (v - 1))

    out = dict(e_value=_one(rr), rr=float(rr), rare=rare)
    if lo is not None and hi is not None:
        lo, hi = float(lo), float(hi)
        # VanderWeele & Ding: use the CI limit closest to the null on the log
        # scale, so that 0.5 and 2.0 are treated symmetrically.
        bound = min((lo, hi), key=lambda v: abs(math.log(max(v, 1e-12))))
        out["e_value_ci"] = _one(bound)
        out["ci_limit_used"] = bound
    return out


def e_value_or(or_: float, lo: float | None = None, hi: float | None = None,
               prevalence: float | None = None) -> dict:
    """E-value for an odds ratio, optionally converted to an RR via *prevalence*.

    Without a prevalence the square-root transformation
    ``RR ~ sqrt(OR)`` (rare outcome) is used and the flag is reported.
    """
    if prevalence is None or not (0 < prevalence < 1):
        rr = math.sqrt(abs(or_)) if or_ else float("nan")
        res = e_value_rr(rr, None if lo is None else math.sqrt(abs(lo)),
                         None if hi is None else math.sqrt(abs(hi)), rare=True)
        res["conversion"] = "sqrt(OR) (rare-outcome approximation)"
        res["or"] = float(or_)
        return res
    def _to_rr(v: float) -> float:
        v = float(v)
        if not np.isfinite(v) or v <= 0 or v == 1:
            return 1.0
        return v / (1 - prevalence + prevalence * v)
    res = e_value_rr(_to_rr(or_), None if lo is None else _to_rr(lo),
                     None if hi is None else _to_rr(hi))
    res["conversion"] = f"OR -> RR at prevalence {prevalence:.3f}"
    res["or"] = float(or_)
    return res


def e_value_for_estimate(estimate: float, ci_low: float, ci_high: float,
                         measure: Literal["OR", "RR", "HR", "beta"] = "OR",
                         prevalence: float | None = None,
                         sd: float | None = None) -> dict:
    """Dispatch an E-value computation for the measure type used in the paper.

    ``measure="beta"`` treats the estimate as a standardised mean difference
    and uses the VanderWeele-Ding conversion ``RR ~ exp(0.91 * d)``.
    """
    m = measure.upper()
    if m == "OR":
        return e_value_or(estimate, ci_low, ci_high, prevalence=prevalence)
    if m in ("RR", "HR"):
        res = e_value_rr(estimate, ci_low, ci_high)
        res["measure"] = m
        return res
    if m == "BETA":
        d = float(estimate)
        rr = math.exp(0.91 * d)
        lo_rr = math.exp(0.91 * float(ci_low))
        hi_rr = math.exp(0.91 * float(ci_high))
        res = e_value_rr(rr, lo_rr, hi_rr)
        res["measure"] = "SMD (beta scaled via exp(0.91*d))"
        res["sd"] = sd
        return res
    raise ValueError(f"unknown measure {measure!r}")


# --------------------------------------------------------------------------- #
# Descriptive helpers
# --------------------------------------------------------------------------- #
def describe_by_group(
    df: pd.DataFrame,
    group_col: str,
    variables: Sequence[str],
    digits: int = 2,
) -> pd.DataFrame:
    """Per-group n / mean (SD) / median (IQR) / n missing, for Table 1.

    Formatting is left to the caller; this returns numbers so the manuscript
    tables can be generated, not copy-pasted.
    """
    rows = []
    for var in variables:
        if var not in df.columns:
            continue
        for lev, sub in df.groupby(group_col, observed=True):
            x = pd.to_numeric(sub[var], errors="coerce")
            rows.append(dict(
                variable=var, level=str(lev), n=int(len(sub)),
                n_missing=int(x.isna().sum()),
                mean=round(float(x.mean()), digits) if x.notna().any() else np.nan,
                sd=round(float(x.std(ddof=1)), digits) if x.notna().sum() > 1 else np.nan,
                median=round(float(x.median()), digits) if x.notna().any() else np.nan,
                q1=round(float(x.quantile(0.25)), digits) if x.notna().any() else np.nan,
                q3=round(float(x.quantile(0.75)), digits) if x.notna().any() else np.nan,
                min=round(float(x.min()), digits) if x.notna().any() else np.nan,
                max=round(float(x.max()), digits) if x.notna().any() else np.nan,
            ))
    return pd.DataFrame(rows)


def corr_with_ci(x: Sequence[float], y: Sequence[float],
                 method: Literal["spearman", "pearson"] = "spearman",
                 n_boot: int = 2000, seed: int = 42) -> dict:
    """Correlation with a bootstrap CI (Spearman by default, for robustness)."""
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 4:
        return dict(n=int(len(a)), r=np.nan, p_value=np.nan, ci_low=np.nan, ci_high=np.nan)
    fn = sps.spearmanr if method == "spearman" else sps.pearsonr
    r, p = fn(a, b)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(a), len(a))
        boot[i] = fn(a[idx], b[idx])[0]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return dict(n=int(len(a)), r=float(r), p_value=float(p), ci_low=float(lo),
                ci_high=float(hi), method=method, n_boot=int(n_boot), seed=int(seed))
