#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""t23 step 3: prove the engine can find what is there -- and cannot fake it.

Three self-checks, all on the *real* data structure rather than on idealised
simulations, because the failure modes that matter here are the ones created by
this dataset's pathologies (58 % zeros in the species layer, 0.7 % in the
metabolites, a 0.878 sex SMD between groups):

1. ``spike_recovery``  -- inject a known correlation into a real layer, re-run
   the *identical* pipeline (Blom -> covariate residuals -> permutation ->
   BH within the real family size) and record the detection rate.  Answers
   "at n=122, what is our power for rho=0.2/0.3/0.5?" with an empirical number
   instead of an asymptotic one.

2. ``fpr``  -- pure noise, same pipeline: the per-test rate of p_perm<0.05 must
   be ~0.05 and the family-wise rate of any q<0.05 must be ~0.05.  If either
   drifts, every negative result downstream is suspect.

3. ``zero_inflation`` -- the pathology this dataset actually has.  A feature
   that is 83 % zeros can correlate with an outcome purely through
   presence/absence, and the CLR zero-replacement then launders that into an
   apparently quantitative association.  For every leading species hit we
   therefore recompute the association among non-zero samples only and report
   the presence/absence (Mann-Whitney) test separately.  If the abundance-only
   association collapses while presence/absence survives, the hit is a
   detection artifact and must be reported as one.

The spike is injected into the *residual* space so the covariate structure is
untouched: y_spiked = sqrt(1-rho^2)*y + rho*x_residual, applied to a Blom
rank vector, which preserves the marginal distribution's shape.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

_HERE = Path(__file__).resolve()
for _p in (_HERE.parents[1], _HERE.parents[1] / "01_phenotype"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import xlayer_engine as X                            # noqa: E402
from utils import io, paths, repro, stats as ustats  # noqa: E402

RHO_GRID = (0.0, 0.2, 0.3, 0.5)
N_REP = 500             # injection replicates per rho
ALPHA = 0.05
DIAG_LAYERS = ("species", "metab_POS")


def n_perm_for(m: int, alpha: float = ALPHA) -> int:
    """Permutations that make q<0.05 *reachable* for a family of size ``m``.

    Same rule as the scan: a permutation p cannot go below 1/(n_perm+1), and BH
    needs the smallest p to clear alpha/m, so n_perm >= m/alpha is the floor.
    A self-check that cannot return q<0.05 would report a detection rate of zero
    for every rho and prove nothing about the engine.
    """
    need = int(np.ceil(m / alpha))
    for cand in (2000, 4000, 8000, 12000, 16000, 24000, 40000):
        if cand >= need:
            return cand
    return need


def _std(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    A = A - A.mean(axis=0, keepdims=True)
    sd = A.std(axis=0, keepdims=True)
    return np.nan_to_num(A / np.where(sd > 0, sd, 1.0), nan=0.0, posinf=0.0,
                         neginf=0.0)


def _resid(Y, Xd):
    beta, *_ = np.linalg.lstsq(Xd, Y, rcond=None)
    return np.asarray(Y, float) - Xd @ beta


def _spike_column(pl: X.PreparedLayer, raw: pd.DataFrame) -> tuple:
    """Pick the most continuous feature to inject into.

    Injecting into an arbitrary column would be a rigged test in the *wrong*
    direction: 58 % of species features are >50 % zeros, and a masked vector
    cannot carry a rank correlation, so the measured "power" would just be the
    zero rate in disguise.  We therefore inject into the least-masked feature
    and report which one, so the number means "power for a well-measured
    feature" -- the optimistic end -- and the zero-inflation diagnostic covers
    the pessimistic end separately.
    """
    zero_rate = (raw == 0).mean(axis=0)
    j = raw.columns.get_loc(zero_rate.idxmin())
    return int(j), str(zero_rate.idxmin()), float(zero_rate.min())


def one_replicate(pl: X.PreparedLayer, cov: np.ndarray, rho: float,
                  rng: np.random.Generator, n_perm: int,
                  col: int = 0) -> dict:
    """Inject one correlation into feature ``col`` and run the full pipeline."""
    n = pl.n
    Xd = X.design(cov)
    base = rng.standard_normal((n, 1))          # a fresh outcome, not real data
    yb = _std(_resid(_std(X.blom(base)), Xd))[:, 0]
    xb = pl.Zr[:, col]
    y = np.sqrt(max(1.0 - rho ** 2, 0.0)) * yb + rho * xb
    y = _std(y)

    r = (pl.Zr.T @ y) / n
    null = X._perm_null(pl.Zr, y, n_perm, int(rng.integers(0, 2**31 - 1)))
    p_perm = X.p_from_null(r, null)
    q = ustats.bh_fdr(p_perm)
    p_an = X.analytic_p(r, n, n_cov=cov.shape[1])
    q_an = ustats.bh_fdr(p_an)

    true_i = col
    return dict(
        r_feature0=float(r[true_i]), p_feature0=float(p_perm[true_i]),
        q_feature0=float(q[true_i]),
        # "detected" = the spiked feature itself is called at q<0.05
        detected_perm=bool(q[true_i] < ALPHA),
        detected_param=bool(q_an[true_i] < ALPHA),
        # family-wise: does BH call anything at all?
        any_q_perm=bool(np.nanmin(q) < ALPHA),
        any_q_param=bool(np.nanmin(q_an) < ALPHA),
        n_p_below_05=int(np.nansum(p_perm < ALPHA)),
        n_q_below_05=int(np.nansum(q < ALPHA)),
        m=int(len(r)),
    )


def spike_recovery(md: pd.DataFrame, layers: dict) -> pd.DataFrame:
    cov = md.loc[:, list(X.COVARIATES)].to_numpy(dtype=float)
    rows = []
    for key in DIAG_LAYERS:
        pl = layers[key]
        raw = X.load_raw_layer(key)
        col, feat_name, zero_rate = _spike_column(pl, raw)
        m = len(pl.features)
        n_perm = n_perm_for(m)
        for rho in RHO_GRID:
            seed = repro.derive_seed(f"t23_spike_{key}_{rho}")
            rng = np.random.default_rng(seed)
            reps = [one_replicate(pl, cov, rho, rng, n_perm, col=col)
                    for _ in range(N_REP)]
            d = pd.DataFrame(reps)
            analytical = X.power_at_r(rho, pl.n, m, ALPHA, 3) if rho > 0 else ALPHA
            rows.append(dict(
                layer=key, m_features=m, n=pl.n, rho_injected=rho,
                spike_feature=feat_name, spike_feature_zero_rate=zero_rate,
                n_rep=N_REP, n_perm=n_perm,
                detection_rate_perm=d.detected_perm.mean(),
                detection_rate_param=d.detected_param.mean(),
                power_analytic=analytical,
                mean_r_estimated=d.r_feature0.mean(),
                median_r_estimated=d.r_feature0.median(),
                sd_r_estimated=d.r_feature0.std(ddof=1),
                family_wise_any_q_perm=d.any_q_perm.mean(),
                family_wise_any_q_param=d.any_q_param.mean(),
                mean_n_p_below_05=d.n_p_below_05.mean(),
                expected_n_p_below_05_null=ALPHA * m,
                seed=seed,
                note=("detection_rate_perm = fraction of replicates where the "
                      "spiked feature reaches BH q<0.05 through the permutation "
                      "path; power_analytic is the noncentral-t prediction for "
                      "comparison"),
            ))
            print(f"  [spike {key:9s}] rho={rho:.1f}  "
                  f"perm={d.detected_perm.mean():.3f} "
                  f"param={d.detected_param.mean():.3f} "
                  f"analytic={analytical:.3f}  "
                  f"mean r_hat={d.r_feature0.mean():+.3f}")
    return pd.DataFrame(rows)


def fpr_check(md: pd.DataFrame, layers: dict) -> pd.DataFrame:
    cov = md.loc[:, list(X.COVARIATES)].to_numpy(dtype=float)
    rows = []
    for key in DIAG_LAYERS:
        pl = layers[key]
        m = len(pl.features)
        n_perm = n_perm_for(m)
        seed = repro.derive_seed(f"t23_fpr_{key}")
        rng = np.random.default_rng(seed)
        reps = [one_replicate(pl, cov, 0.0, rng, n_perm)
                for _ in range(N_REP)]
        d = pd.DataFrame(reps)
        rows.append(dict(
            layer=key, m_features=m, n=pl.n, n_rep=N_REP, n_perm=n_perm,
            per_test_fpr=d.n_p_below_05.mean() / m,
            per_test_fpr_expected=0.05,
            family_wise_fpr=d.any_q_perm.mean(),
            family_wise_fpr_expected=0.05,
            mean_min_q=np.nan, seed=seed,
            calibration=("ok" if abs(d.any_q_perm.mean() - 0.05) < 0.04
                         and abs(d.n_p_below_05.mean() / m - 0.05) < 0.02
                         else "CHECK"),
        ))
        print(f"  [fpr   {key:9s}] per-test={rows[-1]['per_test_fpr']:.4f} "
              f"family-wise={rows[-1]['family_wise_fpr']:.4f} "
              f"-> {rows[-1]['calibration']}")
    return pd.DataFrame(rows)


def zero_inflation_diagnostic(md: pd.DataFrame, pairs: pd.DataFrame,
                              top_n: int = 40) -> pd.DataFrame:
    """For the leading hits, separate 'abundance' from 'presence' signal."""
    rows = []
    raw = {k: X.load_raw_layer(k) for k in ("species", "pathways",
                                            "metab_POS", "metab_NEG")}
    cand = pairs[pairs["q_perm"] < ALPHA].nsmallest(top_n, "q_perm")
    for _, row in cand.iterrows():
        layer, feat, cli = row["layer"], row["feature"], row["clinical"]
        if feat not in raw[layer].columns or cli not in md.columns:
            continue
        x = raw[layer][feat].to_numpy(dtype=float)
        y = md[cli].to_numpy(dtype=float)
        ok = np.isfinite(y)
        x, y = x[ok], y[ok]
        nz = x > 0
        zero_rate = float((~nz).mean())

        r_all, p_all = sps.spearmanr(x, y) if len(np.unique(x)) > 2 else (np.nan,) * 2
        r_abund = p_abund = np.nan
        if nz.sum() >= 10 and (~nz).sum() >= 5:
            r_abund, p_abund = sps.spearmanr(x[nz], y[nz])
        p_pres = np.nan
        if nz.sum() >= 5 and (~nz).sum() >= 5:
            p_pres = float(sps.mannwhitneyu(y[nz], y[~nz]).pvalue)

        # verdict logic, stated once here and quoted in the summary
        if zero_rate < 0.02:
            verdict = "abundance (no zero-inflation)"
        elif np.isfinite(p_pres) and p_pres < 0.05 and not (
                np.isfinite(p_abund) and p_abund < 0.05):
            verdict = "PRESENCE/ABSENCE artifact"
        elif np.isfinite(p_abund) and p_abund < 0.05:
            verdict = "abundance (robust to zeros)"
        else:
            verdict = "undetermined (low power after dropping zeros)"
        rows.append(dict(
            layer=layer, clinical=cli, feature=feat,
            q_perm=row["q_perm"], r_scan=row["r"], n=len(y),
            n_nonzero=int(nz.sum()), zero_rate=zero_rate,
            r_all_samples=r_all, p_all=p_all,
            r_nonzero_only=r_abund, p_nonzero_only=p_abund,
            p_presence_absence=p_pres,
            presence_median=float(np.median(y[nz])) if nz.any() else np.nan,
            absence_median=float(np.median(y[~nz])) if (~nz).any() else np.nan,
            verdict=verdict,
        ))
    return pd.DataFrame(rows)


def main() -> None:
    rec = repro.start_run(
        script="04_integration/43_selfcheck.py",
        output_dir=paths.out(layer="integration", subdir="selfcheck"),
        seeds={"spike": "derive_seed('t23_spike_<layer>_<rho>')",
               "fpr": "derive_seed('t23_fpr_<layer>')"},
        note=(f"{N_REP} injection replicates per rho on real layer structure; "
              f"n_perm = ceil(m/alpha) per layer so q<0.05 is reachable; plus a "
              f"zero-inflation diagnostic for leading hits"))

    md = io.read_metadata()
    layers = {}
    for key in DIAG_LAYERS:
        layers[key] = X.prepare_layer(X.load_layer(key), md)
        print(f"[t23] prepared {key}: n={layers[key].n} "
              f"F={len(layers[key].features)}")

    print("\n[1] spike recovery")
    spike = spike_recovery(md, layers)
    repro.save_table(spike, "selfcheck_spike_recovery.tsv", layer="integration",
                     subdir="selfcheck", rec=rec,
                     note="known rho injected into real layer structure; "
                          "detection rate through the full permutation+BH path")

    print("\n[2] false-positive calibration")
    fpr = fpr_check(md, layers)
    repro.save_table(fpr, "selfcheck_fpr.tsv", layer="integration",
                     subdir="selfcheck", rec=rec,
                     note="pure-noise injection: per-test and family-wise FPR")

    print("\n[3] zero-inflation diagnostic on leading hits")
    pairs_path = paths.out("xlayer_pairs.tsv", layer="integration", subdir="scan")
    if pairs_path.is_file():
        pairs = pd.read_csv(pairs_path, sep="\t")
        zi = zero_inflation_diagnostic(md, pairs)
        repro.save_table(zi, "selfcheck_zero_inflation.tsv", layer="integration",
                         subdir="selfcheck", rec=rec,
                         note="abundance vs presence/absence decomposition of "
                              "the leading hits; PRESENCE/ABSENCE artifact = the "
                              "scan association does not survive among non-zero "
                              "samples")
        print(zi["verdict"].value_counts().to_string())
        print()
        print(zi[zi.verdict.str.contains("artifact", na=False)][
            ["layer", "clinical", "feature", "zero_rate", "r_scan",
             "r_nonzero_only", "p_nonzero_only", "p_presence_absence"]
        ].to_string(index=False))
    else:
        print("  xlayer_pairs.tsv absent -> run 42_xlayer_scan.py first")

    repro.finish_run(rec, status="ok")


if __name__ == "__main__":
    main()
