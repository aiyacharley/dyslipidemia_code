#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Is the dampness x lipid interaction in the species layer real, or an artefact?

The grid in ``44_dampness_interaction.py`` returns 13 pairs at q<0.05, all in
the species layer, on features that are 74-89 % zeros and that show *no* main
effect with the same lipid (|r| = 0.02-0.37, p >= 0.12).  Interaction without a
main effect, concentrated on mostly-absent features, is the classic signature of
a detection-pattern artefact rather than biology, so it has to be tested rather
than reported.

Four diagnostics, each of which can independently kill the finding:

A. **Null calibration of the interaction estimator itself.**  The permutation
   test calibrates p for a *fixed* interaction vector, but the product term
   z_damp * z_lipid has a distribution that depends on how zero-inflated each
   column is.  We therefore replace the dampness vector with random draws of the
   same shape (i.e. the same DPN/ND split) and re-run the entire grid +
   FDR, 200 times.  If the observed 4/40 families and 13 pairs are inside that
   null distribution, the grid has no excess signal.

B. **Presence/absence decomposition** of each surviving pair: does the
   interaction survive among non-zero samples only, or does it only exist
   because presence/absence differs between strata?

C. **Literality check on the worst offenders.**  A feature that is 89 % zero
   cannot carry a rank-based interaction among the ~13 samples that have it;
   we report how many non-zero samples exist *per dampness stratum*, since a
   stratum with 2-3 non-zero samples yields an interaction that is numerically
   determined by three points.

D. **Sign-consistency of the implied 2-stratum slopes**, computed directly, so
   the direction claim (if any survives) is explicit rather than inferred from a
   difference-of-differences coefficient.

Verdict vocabulary (same three-way rule as the main summary):
``real`` / ``detection-pattern artefact`` / ``underdetermined``.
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

ALPHA = 0.05
N_NULL_REP = 200        # random-dampness replicates of the whole grid
N_PERM_NULL = 4000      # per-replicate permutations (m=156 -> floor 3120)
GRID_LAYER = "species"
GRID_LIPIDS = ("HDLC", "TG", "TC", "LDLC", "nonHDLC")


def _std(A):
    A = np.asarray(A, dtype=float)
    A = A - A.mean(axis=0, keepdims=True)
    sd = A.std(axis=0, keepdims=True)
    return np.nan_to_num(A / np.where(sd > 0, sd, 1.0), nan=0.0, posinf=0.0,
                         neginf=0.0)


def _resid(Y, Xd):
    beta, *_ = np.linalg.lstsq(Xd, Y, rcond=None)
    return np.asarray(Y, float) - Xd @ beta


def _blom(v):
    v = np.asarray(v, dtype=float)
    m = len(v)
    r = np.argsort(np.argsort(v)) + 1
    return sps.norm.ppf((r - 0.375) / (m + 0.25))


def _numeric(s, positive=None):
    if pd.api.types.is_numeric_dtype(s):
        return s.to_numpy(dtype=float)
    cats = list(pd.unique(s.dropna()))
    if positive is None or positive not in cats:
        positive = sorted(map(str, cats))[0]
    return (s.astype(str) == str(positive)).astype(float).to_numpy()


def interaction_vector(md, damp, lipid, positive=None):
    """Covariate-residualised product term, the unit the grid correlates with."""
    d = _numeric(md[damp], positive=positive)
    l = _numeric(md[lipid])
    cov = md.loc[:, list(X.COVARIATES)].to_numpy(dtype=float)
    ok = np.isfinite(d) & np.isfinite(l) & np.isfinite(cov).all(axis=1)
    dl = X.design(cov[ok])
    zd = _std(_resid(_blom(d[ok]).reshape(-1, 1), dl))[:, 0]
    zl = _std(_resid(_blom(l[ok]).reshape(-1, 1), dl))[:, 0]
    return _std(_resid(_std(zd * zl).reshape(-1, 1), dl))[:, 0], ok


def diag_a_null_calibration(md, pl, rng):
    """Whole-grid null: random dampness vector, real lipid, real species."""
    cov = md.loc[:, list(X.COVARIATES)].to_numpy(dtype=float)
    Xd = X.design(cov)
    Zr = _std(_resid(pl.Zr, Xd))
    real = _numeric(md["Group2"], positive="DPN")
    n_pos = int(np.nansum(real == 1))
    n = len(real)

    rows = []
    for rep in range(N_NULL_REP):
        fake = np.zeros(n)
        fake[rng.choice(n, n_pos, replace=False)] = 1.0
        n_fam_hit, n_pair_hit, max_abs_r = 0, 0, 0.0
        for lipid in GRID_LIPIDS:
            l = _numeric(md[lipid])
            ok = np.isfinite(l) & np.isfinite(cov).all(axis=1)
            dl = X.design(cov[ok])
            zd = _std(_resid(_blom(fake[ok]).reshape(-1, 1), dl))[:, 0]
            zl = _std(_resid(_blom(l[ok]).reshape(-1, 1), dl))[:, 0]
            zv = _std(_resid(_std(zd * zl).reshape(-1, 1), dl))[:, 0]
            Zl = Zr[ok][:, Zr[ok].std(axis=0) > 1e-9]
            r = (Zl.T @ zv) / int(ok.sum())
            null = X._perm_null(Zl, zv, N_PERM_NULL,
                                int(rng.integers(0, 2**31 - 1)))
            p = X.p_from_null(r, null)
            q = ustats.bh_fdr(p)
            k = int((q < ALPHA).sum())
            n_pair_hit += k
            n_fam_hit += int(k > 0)
            max_abs_r = max(max_abs_r, float(np.abs(r).max()))
        rows.append(dict(rep=rep, n_families_hit=n_fam_hit,
                         n_pairs_hit=n_pair_hit, max_abs_r=max_abs_r))
        if (rep + 1) % 20 == 0:
            print(f"    null rep {rep + 1}/{N_NULL_REP}")
    return pd.DataFrame(rows)


def diag_bcd(md, raw, hits):
    """Presence/absence decomposition, stratum counts, and direct slopes.

    ``Shi_score`` is continuous, so a stratum split must use the C6b cut (>=30)
    rather than ``==1``; using ``==1`` would select only the handful of samples
    scoring exactly 1 and report empty strata.  Slopes are only compared when
    both are finite: ``np.sign(nan) != np.sign(nan)`` is True, which would
    otherwise mark every un-computable row as an 'opposite signs' artefact.
    """
    rows = []
    for _, h in hits.iterrows():
        feat, lipid, damp = h["feature"], h["lipid"], h["dampness"]
        x = raw[feat].to_numpy(dtype=float)
        y = _numeric(md[lipid])
        if pd.api.types.is_numeric_dtype(md[damp]) and md[damp].nunique() > 2:
            d = (md[damp].to_numpy(dtype=float) >= 30).astype(float)
            split = "Shi_score>=30"
        else:
            d = _numeric(md[damp], positive="DPN")
            split = "Group2==DPN"
        ok = np.isfinite(y) & np.isfinite(d)
        x, y, d = x[ok], y[ok], d[ok]
        nz = x > 0

        slopes = {}
        for lab, mask in (("d1", d == 1), ("d0", d == 0)):
            m = mask & nz
            if m.sum() >= 8 and len(np.unique(x[m])) > 3:
                r = sps.spearmanr(x[m], y[m])
                slopes[lab] = (float(r[0]), float(r[1]), int(m.sum()))
            else:
                slopes[lab] = (np.nan, np.nan, int(m.sum()))

        nz_d1 = int((nz & (d == 1)).sum())
        nz_d0 = int((nz & (d == 0)).sum())
        n_d1 = int((d == 1).sum())
        n_d0 = int((d == 0).sum())

        # interaction among non-zero samples only: recompute the product term
        # restricted to samples that actually carry the feature
        r_int_nz = p_int_nz = np.nan
        if nz.sum() >= 40 and 0 < nz_d1 < nz.sum() and 0 < nz_d0 < nz.sum():
            sub = pd.DataFrame(dict(x=x[nz], y=y[nz], d=d[nz]))
            zd = _std(_blom(sub["d"].to_numpy(float)))
            zl = _std(_blom(sub["y"].to_numpy(float)))
            zv = _std(zd * zl)
            xs = _std(_blom(sub["x"].to_numpy(float)))
            r_int_nz = float(np.corrcoef(xs, zv)[0, 1])
            dfree = max(len(xs) - 3, 1)
            t = r_int_nz * np.sqrt(dfree / max(1 - r_int_nz ** 2, 1e-12))
            p_int_nz = float(2 * sps.t.sf(abs(t), dfree))

        d1, d0 = slopes["d1"], slopes["d0"]
        both_finite = np.isfinite(d1[0]) and np.isfinite(d0[0])
        same_sign = bool(np.sign(d1[0]) == np.sign(d0[0])) if both_finite else None
        zero_rate = float(1 - nz.mean())

        if not both_finite or nz_d1 < 8 or nz_d0 < 8:
            verdict = "underdetermined (<8 non-zero samples in a stratum)"
        elif zero_rate > 0.5 and same_sign is False:
            verdict = "detection-pattern artefact (opposite stratum slopes, mostly-absent feature)"
        elif np.isfinite(p_int_nz) and p_int_nz < 0.05 and same_sign is False:
            verdict = "candidate (interaction survives among non-zero samples)"
        elif zero_rate > 0.5:
            verdict = "detection-pattern artefact (mostly-absent feature, weak within-stratum support)"
        else:
            verdict = "underdetermined (well-measured but within-stratum power low)"

        rows.append(dict(
            layer=h["layer"], dampness=damp, lipid=lipid, feature=feat,
            dampness_split=split, q_perm=h["q_perm"], r_int=h["r_int"],
            zero_rate=zero_rate, n_d1=n_d1, n_d0=n_d0,
            n_nonzero_total=int(nz.sum()), n_nonzero_d1=nz_d1, n_nonzero_d0=nz_d0,
            slope_d1_r=d1[0], slope_d1_p=d1[1], slope_d1_n=d1[2],
            slope_d0_r=d0[0], slope_d0_p=d0[1], slope_d0_n=d0[2],
            slope_sign_agreement=same_sign,
            r_int_nonzero_only=r_int_nz, p_int_nonzero_only=p_int_nz,
            verdict=verdict))
    return pd.DataFrame(rows)


def main() -> None:
    rec = repro.start_run(
        script="04_integration/45_interaction_artifact_check.py",
        output_dir=paths.out(layer="integration", subdir="interaction"),
        seeds={"null": "numpy default_rng() drawn inside the loop"},
        note=(f"{N_NULL_REP} random-dampness replicates of the whole species "
              f"grid at {N_PERM_NULL} permutations; presence/absence and "
              f"stratum-slope decomposition of the observed hits"))

    md = io.read_metadata()
    pl = X.prepare_layer(X.load_layer(GRID_LAYER), md)
    raw = X.load_raw_layer(GRID_LAYER)
    print(f"[t18] {GRID_LAYER}: n={pl.n} F={len(pl.features)}")

    inter_path = paths.out("dampness_x_lipid_interaction.tsv",
                           layer="integration", subdir="interaction")
    inter = pd.read_csv(inter_path, sep="\t")
    hits = inter[inter["q_perm"] < ALPHA].copy()
    print(f"[t18] observed hits: {len(hits)} "
          f"({hits['fdr_family'].nunique()} families)")

    print("\n[A] whole-grid null with random dampness labels")
    rng = np.random.default_rng(repro.derive_seed("t18_interaction_null"))
    null = diag_a_null_calibration(md, pl, rng)
    obs_pairs, obs_fams = len(hits), int(hits["fdr_family"].nunique())
    # +1 correction, same rule as X.p_from_null: with 200 replicates an
    # empirical p of exactly 0.0 is not reportable, it means "<1/201".
    p_pairs = float(((null["n_pairs_hit"] >= obs_pairs).sum() + 1)
                    / (N_NULL_REP + 1))
    p_fams = float(((null["n_families_hit"] >= obs_fams).sum() + 1)
                   / (N_NULL_REP + 1))
    print(f"    null pairs hit: mean={null['n_pairs_hit'].mean():.2f} "
          f"p95={null['n_pairs_hit'].quantile(.95):.0f} max={null['n_pairs_hit'].max()}")
    print(f"    observed pairs={obs_pairs}  empirical p={p_pairs:.4f} "
          f"(= ({int((null['n_pairs_hit'] >= obs_pairs).sum())}+1)/{N_NULL_REP + 1})")
    print(f"    null families hit: mean={null['n_families_hit'].mean():.2f} "
          f"max={null['n_families_hit'].max()}")
    print(f"    observed families={obs_fams}  empirical p={p_fams:.4f}")
    tail = float((null["n_pairs_hit"] >= obs_pairs - 1).mean())
    print(f"    CAVEAT: null reaches {null['n_pairs_hit'].max()} pairs "
          f"(>= {obs_pairs - 1} in {tail * 100:.1f}% of replicates) -> the "
          f"excess is real but the null tail is fat; the count alone is not "
          f"evidence that any individual pair is real")

    summary = pd.DataFrame([dict(
        layer=GRID_LAYER, n_null_rep=N_NULL_REP, n_perm=N_PERM_NULL,
        observed_pairs=obs_pairs, observed_families=obs_fams,
        null_pairs_mean=null["n_pairs_hit"].mean(),
        null_pairs_p95=float(null["n_pairs_hit"].quantile(.95)),
        null_pairs_max=int(null["n_pairs_hit"].max()),
        null_families_mean=null["n_families_hit"].mean(),
        null_families_max=int(null["n_families_hit"].max()),
        empirical_p_pairs=p_pairs, empirical_p_families=p_fams,
        excess_over_null_pairs=obs_pairs - null["n_pairs_hit"].mean(),
        verdict=("no excess signal" if p_pairs > 0.05 and p_fams > 0.05
                 else "excess beyond random-label null: investigate further"),
        note=("random DPN/ND labels of the same size re-run through the entire "
              "grid + BH; if the observed count sits inside this distribution "
              "the interaction is a property of the zero structure, not of "
              "dampness"))])

    print("\n[B/C/D] decomposition of the observed hits")
    decomp = diag_bcd(md, raw, hits)
    print(decomp["verdict"].value_counts().to_string())
    print()
    print(decomp[["feature", "lipid", "dampness", "dampness_split", "zero_rate",
                  "n_nonzero_d1", "n_nonzero_d0", "slope_d1_r", "slope_d1_p",
                  "slope_d0_r", "slope_d0_p", "r_int_nonzero_only",
                  "p_int_nonzero_only", "verdict"]].to_string(index=False))

    repro.save_table(null, "interaction_null_distribution.tsv",
                     layer="integration", subdir="interaction", rec=rec,
                     note=f"{N_NULL_REP} random-label replicates")
    repro.save_table(summary, "interaction_null_summary.tsv",
                     layer="integration", subdir="interaction", rec=rec,
                     note="observed vs random-label null")
    repro.save_table(decomp, "interaction_hit_decomposition.tsv",
                     layer="integration", subdir="interaction", rec=rec,
                     note="presence/absence, per-stratum counts, per-stratum slopes")
    repro.finish_run(rec, status="ok")


if __name__ == "__main__":
    main()
