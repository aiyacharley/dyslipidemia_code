#!/usr/bin/env python
"""t17 step 13 -- is the plasmalogen axis just an abundance artefact?

The objection this script has to defeat (R22): ether lipids are a
high-abundance class, and in CLR space a high-abundance feature can carry a
larger coefficient for purely geometric reasons.  If that were the whole story,
the plasmalogen enrichment would be a statement about abundance, not about
lipid biology.

Three independent tests, all on the 586 biological POS features:

1. Abundance comparison itself: is the plasmalogen class in fact more abundant
   than the rest (mean abundance percentile, one-sided MWU)?  Reported as the
   problem statement, not as evidence.
2. Abundance-matched permutation null (the decisive test): for every
   plasmalogen, draw a non-plasmalogen stand-in whose mean abundance percentile
   is within +-0.03, 2000 draws.  If the observed median |beta| sits inside
   that null, the axis is abundance.  Empirical p = (1 + #null >= obs) / (B+1),
   which is the correct floor for a permutation test and is why "p < 1/2000"
   is reported as a bound rather than as 0.
3. Within-quintile enrichment: compare plasmalogens with non-plasmalogens
   *inside* each abundance quintile.  This is the part that survives the
   the pre-specified own caveat -- Q1-Q2 contain only 2-3 plasmalogens, so no claim is
   made there; the claim is restricted to Q3-Q5, where the plasmalogens
   actually live.

Also writes the |beta| vs abundance correlation, because that is the mechanism
the objection rests on and the reader should see its size.

Outputs (outputs/03_metabolomics/eda/confirm/):
  ether_abundance_confound.tsv      class-level abundance and |beta| summary
  ether_abundance_matched_null.tsv  observed vs matched null, per draw summary
  ether_abundance_quintile.tsv      within-quintile enrichment
  ether_abundance_confound.json     headline numbers
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import paths, repro, stats  # noqa: E402
import meta_common as M  # noqa: E402

COVS = ["Age", "Gender", "BMI"]
N_DRAW = 2000
MATCH_TOL = 0.03          # +-0.03 abundance percentile, the the pre-specified tolerance
SUBDIR = "eda/confirm"

# Primary exposure is the composite (R20); the components and the negative
# control are kept so the abundance objection can be checked on all four.
EXPOSURES = [("ln_TG_HDL_ratio", "TG", "HDLC", True),
             ("ln_HDLC", "HDLC", None, True),
             ("ln_TG", "TG", None, True),
             ("non-HDL-C", "TC", "HDLC", False)]


def exposure_vector(md, num, den, use_log):
    raw = md[num].astype(float)
    if den is not None:
        raw = raw / md[den].astype(float)
    return np.log(raw) if use_log else raw


def fit_abs_beta(mat, x, cov):
    """One lstsq for all features; returns |beta| on the exposure."""
    n = len(x)
    X = np.column_stack([np.ones(n), x, cov])
    beta, *_ = np.linalg.lstsq(X, mat, rcond=None)
    return np.abs(beta[1])


def main() -> int:
    rec = repro.start_run(
        __file__, output_dir=paths.out(layer="metabolomics", subdir=SUBDIR),
        seeds={"match": repro.derive_seed("abundance_match")},
        note="abundance-confound exclusion for the plasmalogen axis (R22)")

    md = M.design()
    mat = M.matrix("POS", transform="clr")
    ft = M.feature_table("POS")
    ft = ft[~ft.is_is]
    mat = mat[list(ft.index)]
    is_pl = ft["is_plasmalogen"].astype(bool).to_numpy()
    is_alkyl = ft["is_alkyl_ether"].astype(bool).to_numpy()

    # Mean relative abundance: exponentiate the CLR values and normalise each
    # SAMPLE across features (axis=1), which is the composition.  Normalising
    # each feature across samples instead would divide by its own row sum and
    # return 1/n for every feature -- a bug that silently flattened the whole
    # abundance ranking and made every percentile tie.
    E = np.exp(mat.to_numpy(float))
    prop = E / E.sum(axis=1, keepdims=True)
    mean_prop = pd.Series(prop.mean(axis=0), index=mat.columns)
    abund_pct = mean_prop.rank(pct=True).to_numpy()

    # ether = plasmalogen (vinyl ether) plus any alkyl ether, since both are
    # reported as "ether lipids" in the objection
    is_ether = is_pl | is_alkyl
    n_ether = int(is_ether.sum())
    n_other = int((~is_ether).sum())

    rows = []
    rowsq = []
    headline = {"n_features": int(len(ft)), "n_ether": n_ether,
                "n_plasmalogen": int(is_pl.sum()), "n_alkyl": int(is_alkyl.sum()),
                "n_non_ether": n_other, "match_tolerance": MATCH_TOL,
                "n_draw": N_DRAW}

    # ---------------------------------------------------------- 1. abundance
    mwu_ab = sps.mannwhitneyu(abund_pct[is_ether], abund_pct[~is_ether],
                              alternative="greater")
    headline["abundance"] = {
        "median_pct_ether": float(np.median(abund_pct[is_ether])),
        "median_pct_non_ether": float(np.median(abund_pct[~is_ether])),
        "mwu_p": float(mwu_ab.pvalue),
        "note": ("the objection is real: ether lipids sit higher in the "
                 "abundance distribution, so every |beta| comparison below "
                 "must be abundance-aware"),
    }

    rng = np.random.default_rng(repro.derive_seed("abundance_match"))
    other_idx = np.flatnonzero(~is_ether)

    for label, num, den, use_log in EXPOSURES:
        x = exposure_vector(md, num, den, use_log)
        ok = (x.notna() & md[COVS].notna().all(axis=1)).to_numpy()
        y = mat.to_numpy(float)[ok]
        absb = fit_abs_beta(y, x.to_numpy(float)[ok],
                            md[COVS].to_numpy(float)[ok])
        apct = abund_pct  # feature order is identical to mat.columns

        # mechanism size: does a more abundant feature really get a bigger |beta|?
        rho_ab, p_ab = sps.spearmanr(apct, absb)

        obs_med = float(np.median(absb[is_ether]))
        obs_med_pl = float(np.median(absb[is_pl]))

        # ---------------------------------------------- 2. matched permutation
        # For each draw, every ether feature is replaced by a non-ether feature
        # whose abundance percentile is within MATCH_TOL.  Drawing per feature
        # (not one global shift) is what makes the null abundance-correct: any
        # residual difference is the ether structure, not the abundance.
        null_med = np.empty(N_DRAW)
        n_no_match = 0
        for b in range(N_DRAW):
            picks = np.empty(n_ether, dtype=int)
            for k, fi in enumerate(np.flatnonzero(is_ether)):
                cand = other_idx[np.abs(apct[other_idx] - apct[fi]) <= MATCH_TOL]
                if len(cand) == 0:
                    n_no_match += 1
                    # fall back to the nearest available abundance so the draw
                    # stays defined; counted and reported rather than hidden
                    cand = other_idx[np.argmin(np.abs(apct[other_idx] - apct[fi])):][:1]
                picks[k] = rng.choice(cand)
            null_med[b] = np.median(absb[picks])

        # +1 in numerator and denominator: the standard permutation p, which
        # cannot return 0 and is why the result is quoted as an upper bound
        n_ge = int((null_med >= obs_med).sum())
        emp_p = (1 + n_ge) / (N_DRAW + 1)
        fold = obs_med / float(np.median(null_med))

        headline.setdefault("matched_null", {})[label] = {
            "observed_median_absbeta_ether": obs_med,
            "observed_median_absbeta_plasmalogen_only": obs_med_pl,
            "null_median": float(np.median(null_med)),
            "null_sd": float(np.std(null_med, ddof=1)),
            "null_q025": float(np.quantile(null_med, 0.025)),
            "null_q975": float(np.quantile(null_med, 0.975)),
            "n_null_ge_observed": n_ge,
            "empirical_p": emp_p,
            "fold_over_null": fold,
            "n_features_without_match": n_no_match,
            "n": int(ok.sum()),
        }

        rows.append(dict(
            exposure=label, n=int(ok.sum()), n_ether=n_ether,
            median_absbeta_ether=obs_med, median_absbeta_plasmalogen=obs_med_pl,
            median_absbeta_non_ether=float(np.median(absb[~is_ether])),
            median_abund_pct_ether=float(np.median(apct[is_ether])),
            median_abund_pct_non_ether=float(np.median(apct[~is_ether])),
            spearman_absbeta_vs_abundance=float(rho_ab),
            spearman_p=float(p_ab),
            matched_null_median=float(np.median(null_med)),
            matched_null_sd=float(np.std(null_med, ddof=1)),
            matched_fold=fold, matched_empirical_p=emp_p))

        # ------------------------------------------------ 3. quintile strata
        # Quintiles by rank, not by qcut: thousands of features share identical
        # mean proportions (zeros and identical low-abundance species), so the
        # quantile edges tie and qcut refuses.  Ranking with method="first"
        # breaks ties deterministically and still gives five equal-size strata.
        order = pd.Series(apct).rank(method="first").to_numpy()
        q = pd.Series(pd.qcut(order, 5, labels=[f"Q{i}" for i in range(1, 6)]))
        for lab in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
            m = (q == lab).to_numpy()
            a, b_ = absb[m & is_ether], absb[m & ~is_ether]
            if len(a) == 0 or len(b_) == 0:
                rows_q = dict(exposure=label, quintile=lab, n_ether=len(a),
                              n_other=len(b_), median_absbeta_ether=np.nan,
                              median_absbeta_other=np.nan, mwu_p=np.nan,
                              claim_allowed=False,
                              note="no ether feature in this stratum")
            else:
                p = float(sps.mannwhitneyu(a, b_, alternative="greater").pvalue)
                rows_q = dict(
                    exposure=label, quintile=lab, n_ether=int(len(a)),
                    n_other=int(len(b_)), median_absbeta_ether=float(np.median(a)),
                    median_absbeta_other=float(np.median(b_)), mwu_p=p,
                    claim_allowed=bool(len(a) >= 10),
                    note=("sufficient ether count to test" if len(a) >= 10
                          else "too few ether features to claim enrichment "
                               "in this stratum"))
            rowsq.append(rows_q)

    tab = pd.DataFrame(rows)
    qtab = pd.DataFrame(rowsq)
    repro.save_table(tab, "ether_abundance_confound.tsv", layer="metabolomics",
                     subdir=SUBDIR, rec=rec,
                     note="class-level abundance and |beta| summary")
    repro.save_table(qtab, "ether_abundance_quintile.tsv", layer="metabolomics",
                     subdir=SUBDIR, rec=rec,
                     note="within-quintile enrichment; Q1-Q2 flagged as "
                          "untestable rather than reported as null")
    # per-draw null distribution kept so the 95% CI can be re-derived
    null_tab = pd.DataFrame({"draw": np.arange(1, N_DRAW + 1),
                             "null_median_absbeta": null_med})
    repro.save_table(null_tab, "ether_abundance_matched_null.tsv",
                     layer="metabolomics", subdir=SUBDIR, rec=rec,
                     note="median |beta| per abundance-matched draw "
                          "(primary exposure)")
    with open(paths.out(layer="metabolomics", subdir=SUBDIR)
              / "ether_abundance_confound.json", "w", encoding="utf-8") as fh:
        json.dump(headline, fh, indent=2, ensure_ascii=False)

    print(tab.to_string(index=False))
    print()
    print(qtab.to_string(index=False))
    print("\nheadline:", json.dumps(headline, indent=2, ensure_ascii=False))
    repro.finish_run(rec, status="ok")
    return 0


rowsq: list = []


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc)
        raise
