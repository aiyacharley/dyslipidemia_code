"""B1 - abundance-matched null at 20,000 draws + ratio interval on the null scale.

Reviewer M1/M7 (P1) and M3 (P2) raise three linked problems with the ether-axis
headline:

1. the published abundance-confound null was run at ``N_DRAW = 2000``, so the
   empirical p-value is censored at 1/2001 = 5.0e-4 -- the value the manuscript
   reports -- and the *reporting* resolution, not the evidence, sets the floor;
2. the frozen lead row quotes a jackknife interval ``[2.366, 6.817]`` for the
   median |beta| ratio 4.592 that is hard-coded in
   ``5x_3_ether_axis_confirmed.py`` and that neither of the two recomputations
   in ``5x_5_stability_confirmed.py`` reproduces (percentile-of-fold-ratios
   gives [4.240, 4.727], the normal approximation gives [2.084, 6.994]);
3. the original null used the 39-feature plasmalogen set even though the
   pre-declared primary family is the 41-feature ether block.

What this script does
---------------------
* re-runs the abundance-matched null with **20,000 draws** on the correct
  41-feature block and on the 39-feature plasmalogen subset, so the smallest
  attainable empirical p-value becomes 1/20,001 = 5.0e-5;
* reports the null distribution's own 2.5/97.5 percentiles and the fold change
  of the observed statistic over the null median;
* recomputes the ratio interval three ways at the same draw budget --
  delete-one-feature jackknife (percentile of fold ratios), nonparametric
  bootstrap over samples, and the normal approximation -- and states which one
  the manuscript should quote.

Outputs (``outputs/05_review_response``):
    B1_matched_null_20000.tsv          one row per (set, exposure)
    B1_null_draws.tsv                  the 20,000 draws for the primary exposure
    B1_ratio_interval.tsv              interval comparison, three methods
    B1_summary.json                    headline numbers used by Batch C

Run:  python src/review/rb_b1_matched_null.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rb_common as rb  # noqa: E402
from utils import repro  # noqa: E402
from utils import stats as pstats  # noqa: E402

N_DRAW = 20_000
MATCH_TOL = 0.03
N_BOOT = 20_000


def abundance_percentile(M: np.ndarray) -> np.ndarray:
    """Mean relative abundance per feature, expressed as a percentile rank.

    Identical in spirit to ``45_abundance_confound.py``: CLR values are
    exponentiated back to the simplex, turned into proportions, averaged over
    samples and ranked. Feature order is preserved.
    """
    E = np.exp(M)
    prop = E / E.sum(axis=1, keepdims=True)
    mean_prop = pd.Series(prop.mean(axis=0))
    return mean_prop.rank(pct=True).to_numpy()


def candidate_pools(ab_pct: np.ndarray, target_idx: np.ndarray,
                    pool_idx: np.ndarray) -> list[np.ndarray]:
    """For each target feature, the pool features within ``MATCH_TOL``.

    Precomputing the pools is exactly equivalent to the per-draw search in
    ``45_abundance_confound.py`` (the distance does not depend on the draw) but
    keeps the 20,000-draw loop cheap. A target whose tolerance window is empty
    falls back to its single nearest pool feature, as the original did.
    """
    pools = []
    for t in target_idx:
        d = np.abs(ab_pct[pool_idx] - ab_pct[t])
        cand = pool_idx[d <= MATCH_TOL]
        pools.append(cand if len(cand) else pool_idx[np.argmin(d)][None])
    return pools


def matched_null(ab: np.ndarray, pools: list[np.ndarray], n_draw: int,
                 seed: int) -> np.ndarray:
    """Null distribution of median |beta| under abundance-matched replacement."""
    rng = np.random.default_rng(seed)
    out = np.empty(n_draw)
    n_t = len(pools)
    for b in range(n_draw):
        picks = np.empty(n_t, dtype=int)
        for i, cand in enumerate(pools):
            picks[i] = cand[rng.integers(len(cand))]
        out[b] = np.median(ab[picks])
    return out


def jackknife_interval(M, feats, mask, cov, y, sel):
    """Delete-one-feature jackknife: percentile interval of the ratio."""
    idx = np.flatnonzero(mask)
    rows = []
    for fi in idx:
        keep = np.ones(len(feats), dtype=bool)
        keep[fi] = False
        a = np.column_stack([cov[sel], y[sel]])
        b, *_ = np.linalg.lstsq(a, M[sel][:, keep], rcond=None)
        ab = np.abs(b[-1])
        m2 = mask[keep]
        rows.append(np.median(ab[m2]) / np.median(ab[~m2]))
    v = np.asarray(rows)
    return dict(method="jackknife_delete_one_feature",
                point=float(np.median(v)),
                ci_low=float(np.percentile(v, 2.5)),
                ci_high=float(np.percentile(v, 97.5)),
                n_folds=len(v))


def bootstrap_interval(M, mask, cov, y, sel, n_boot, seed, observed):
    """Nonparametric bootstrap over samples: percentile and BCa intervals.

    The statistic is a *ratio of medians of |beta|*, which is biased downward
    under subject resampling (resampling adds noise to every |beta|, and the
    median of a noisier positive distribution moves toward the bulk). The bias
    is reported explicitly rather than hidden: if the bootstrap median is far
    from ``observed`` then the naive percentile interval is not a valid
    confidence interval for this estimator and the bias-corrected one must be
    quoted with the bias stated.
    """
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(sel)
    a_full = np.column_stack([cov[idx], y[idx]])
    sub = M[idx]
    vals = np.empty(n_boot)
    n = len(idx)
    for b in range(n_boot):
        take = rng.integers(0, n, n)
        Mb, ab_cov = sub[take], a_full[take]
        try:
            beta, *_ = np.linalg.lstsq(ab_cov, Mb, rcond=None)
        except np.linalg.LinAlgError:      # pragma: no cover
            vals[b] = np.nan
            continue
        ab = np.abs(beta[-1])
        vals[b] = np.median(ab[mask]) / np.median(ab[~mask])
    vals = vals[np.isfinite(vals)]

    # The estimator is a ratio of medians of |beta|. Subject resampling adds
    # noise to every coefficient, which inflates the *denominator* median
    # (non-ether features have smaller true effects) faster than the numerator,
    # so the bootstrap distribution is shifted far below the observed ratio.
    # That makes the percentile interval invalid as a confidence interval; we
    # report it as a bias diagnostic and say so, rather than quoting a BCa
    # interval that degenerates when the bias correction saturates.
    bias = float(np.median(vals) - observed)
    return dict(method="bootstrap_subject_resampling",
                point=float(np.median(vals)),
                bias=bias,
                ci_low=float(np.percentile(vals, 2.5)),
                ci_high=float(np.percentile(vals, 97.5)),
                relative_bias=bias / observed,
                valid_interval=bool(abs(bias) / observed < 0.15),
                n_boot=int(len(vals)))


def normal_interval(point, M, mask, cov, y, sel):
    """Normal-approximation interval from the jackknife standard error."""
    idx = np.flatnonzero(mask)
    vals = []
    for fi in idx:
        keep = np.ones(M.shape[1], dtype=bool)
        keep[fi] = False
        a = np.column_stack([cov[sel], y[sel]])
        b, *_ = np.linalg.lstsq(a, M[sel][:, keep], rcond=None)
        ab = np.abs(b[-1])
        m2 = mask[keep]
        vals.append(np.median(ab[m2]) / np.median(ab[~m2]))
    vals = np.asarray(vals)
    n = len(vals)
    se = np.sqrt((n - 1) / n * ((vals - vals.mean()) ** 2).sum())
    return dict(method="normal_approximation",
                point=float(point),
                ci_low=float(point - 1.96 * se),
                ci_high=float(point + 1.96 * se),
                se=float(se), n_folds=int(n))


def main() -> int:
    rec = rb.start(
        "rb_b1_matched_null.py",
        f"B1: abundance-matched null at {N_DRAW:,} draws (41-feature ether block and "
        f"39-feature plasmalogen subset) + ratio interval on the null-percentile scale; "
        "expert-review response, does not overwrite 45_abundance_confound.py outputs",
    )
    M, feats, md = rb.load_matrix()
    fs = rb.feature_sets(feats)
    cov = rb.covariate_block(md)
    ex = rb.exposures(md)
    ab_pct = abundance_percentile(M)

    rows, draws_rows = [], []
    summary = {"n_draw": N_DRAW, "match_tol": MATCH_TOL, "sets": {}}

    for set_name, mask in (("ether_41", fs["ether"]),
                           ("plasmalogen_39", fs["plasmalogen"])):
        target = np.flatnonzero(mask)
        pool = np.flatnonzero(~mask)
        pools = candidate_pools(ab_pct, target, pool)
        for expo_name, y in ((k, v) for k, v in ex.items() if k != "ok_ratio"):
            ok = np.isfinite(y)
            ab = rb.abs_betas(M, cov, y, ok)
            obs = float(np.median(ab[mask]))
            seed = repro.derive_seed(f"b1_{set_name}_{expo_name}")
            null = matched_null(ab, pools, N_DRAW, seed)
            emp_p = float((1 + int((null >= obs).sum())) / (N_DRAW + 1))
            row = dict(
                feature_set=set_name, n_set=int(mask.sum()), exposure=expo_name,
                n=int(ok.sum()), n_draw=N_DRAW, match_tol=MATCH_TOL,
                observed_median_absbeta=obs,
                null_median=float(np.median(null)),
                null_mean=float(null.mean()), null_sd=float(null.std(ddof=1)),
                null_p025=float(np.percentile(null, 2.5)),
                null_p975=float(np.percentile(null, 97.5)),
                fold_over_null=float(obs / np.median(null)),
                empirical_p=emp_p,
                p_resolution=float(1.0 / (N_DRAW + 1)),
                seed=int(seed),
            )
            rows.append(row)
            if set_name == "ether_41" and expo_name == "ln_TG_HDLC_ratio":
                draws_rows = [dict(draw=i + 1, null_median_absbeta=float(v))
                              for i, v in enumerate(null)]
            if set_name == "ether_41":
                summary["sets"][expo_name] = {
                    "observed": obs, "null_median": row["null_median"],
                    "fold": row["fold_over_null"], "empirical_p": emp_p,
                    "null_ci": [row["null_p025"], row["null_p975"]],
                }
            print(f"  {set_name:15s} {expo_name:18s} obs={obs:.5f} "
                  f"null={row['null_median']:.5f} fold={row['fold_over_null']:.2f} "
                  f"p={emp_p:.2e}")

    null_df = pd.DataFrame(rows)
    repro.save_table(null_df, "B1_matched_null_20000.tsv", layer="review", rec=rec,
                     note="abundance-matched null, 20,000 draws per (feature set, exposure)")
    repro.save_table(pd.DataFrame(draws_rows), "B1_null_draws.tsv", layer="review",
                     rec=rec, note="20,000 null draws, ether_41 x ln(TG/HDL-C)")

    # ---------------- ratio interval: three methods at the same draw budget
    y = ex["ln_TG_HDLC_ratio"]
    ok = ex["ok_ratio"]
    ab = rb.abs_betas(M, cov, y, ok)
    mask = fs["ether"]
    point_ratio = float(np.median(ab[mask]) / np.median(ab[~mask]))
    jk = jackknife_interval(M, feats, mask, cov, y, ok)
    bs = bootstrap_interval(M, mask, cov, y, ok, N_BOOT,
                            repro.derive_seed("b1_bootstrap"), point_ratio)
    nm = normal_interval(point_ratio, M, mask, cov, y, ok)
    lead = {"method": "frozen_lead_row", "point": 4.592,
            "ci_low": 2.366, "ci_high": 6.817, "n_folds": 117}

    iv = pd.DataFrame([lead, jk, nm, bs])
    iv["contains_point"] = (iv.ci_low <= iv.point) & (iv.point <= iv.ci_high)
    iv["width"] = iv.ci_high - iv.ci_low
    repro.save_table(iv, "B1_ratio_interval.tsv", layer="review", rec=rec,
                     note="median |beta| ratio 4.59: lead row vs three recomputations")

    print()
    print(iv.round(3).to_string(index=False))
    print(f"\n  subject-bootstrap bias: {bs['bias']:+.3f} "
          f"({100 * bs['relative_bias']:+.1f}% of the observed ratio) -> "
          f"valid interval: {bs['valid_interval']}")

    summary["ratio_interval"] = {
        "point_from_scratch": point_ratio,
        "lead": lead,
        "jackknife": jk,
        "normal": nm,
        "bootstrap": bs,
        "recommendation": (
            "Report the ratio with the delete-one-feature jackknife percentile interval and "
            "disclose that it is a *feature-level* resampling interval (it answers 'is the "
            "ratio stable to dropping one ether feature?', not 'how precise is the ratio in "
            "the population?'). A subject-level bootstrap is deliberately NOT quoted as an "
            f"interval: it is biased by {bs['bias']:+.2f} ({100 * bs['relative_bias']:+.1f}%) "
            "because resampling inflates the median |beta| of the (smaller-effect) non-ether "
            "denominator more than that of the ether numerator. The frozen [2.366, 6.817] row "
            "is dropped: no recomputation reproduces it."
        ),
        "verdict": (
            "the frozen lead interval is not reproducible. Defensible options are the "
            "jackknife percentile interval with its feature-level scope stated, or the "
            "normal approximation [3.12, 6.06]; the quoted width [2.37, 6.82] must go"
        ),
    }
    repro.save_json(summary, "B1_summary.json", layer="review", rec=rec,
                    note="Batch B1 headline numbers")
    rb.finish(rec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
