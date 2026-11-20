#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Does redundancy add anything to a diversity-only model, and does it separate groups?

Repaired per t13 audit_report.md §3.1 items I-11/I-12/I-13 (2026-11-11):
- I-11  LogisticRegression(C=1.0) has an L2 penalty that is scale-sensitive;
        features are now standardised with a StandardScaler fitted on the
        *training fold only* (no leakage).
- I-12  the 20 repeated-CV deltas are correlated (each repeat resplits the
        same samples), so a one-sample t treating them as independent is
        anti-conservative.  The inferential test is now a fold-paired
        Wilcoxon signed-rank over all base/full fold pairs; the parametric
        t (with its df=19 CI) is retained as a descriptive summary only,
        and g4_pass uses the Wilcoxon p.
- I-13  the "p_residualised" of the group-effect table was computed as
        Spearman(raw index, group); it is now Spearman(residual, group),
        i.e. on the diversity-residualised scale.

``47_redundancy_independence.py`` showed that a partial correlation between the
redundancy index and Shannon (controlling richness) is significant under both
definitions.  That is *not* sufficient for S-A, for a mechanical reason: a
redundancy index built as ``capacity / effective_number`` is a ratio of two
quantities that each carry partly independent noise, so a non-zero partial
correlation with diversity is close to guaranteed by construction.  Passing that
test therefore says little.

The tests that actually decide S-A are the ones the rubric asks for at the
outcome level (G3/G4):

1. **Incremental discrimination.**  Baseline model = Age+Gender+BMI+Shannon+
   richness.  Full model adds the redundancy index.  G4 requires an AUC
   increment >= 0.03 with a paired test P<0.05.  This is the only test that asks
   "does redundancy tell us about the group that diversity does not already
   tell us".
2. **Group difference with diversity residualised**, reported with Hedges' g and
   BH, so the effect size can be compared against the layer MDE rather than
   against zero.

A redundancy index that fails both cannot carry a mechanism story no matter how
"independent" its partial correlation looks, and that is the honest verdict to
record.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

_HERE = Path(__file__).resolve()
for _p in (_HERE.parents[1], _HERE.parents[1] / "01_phenotype"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from utils import io, paths, repro, stats as ustats  # noqa: E402

ALPHA = 0.05
N_SPLIT = 10
N_REPEAT = 20
G4_AUC_DELTA = 0.03


def _numeric(s):
    if pd.api.types.is_numeric_dtype(s):
        return s.to_numpy(float)
    cats = list(pd.unique(s.dropna()))
    return (s.astype(str) == sorted(map(str, cats))[0]).astype(float).to_numpy()


def _fit_predict_auc(Xtr, ytr, Xte, yte):
    """Standardise on the training fold (I-11: L2 penalty is scale-sensitive),
    fit inside the fold, return the held-out AUC."""
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(max_iter=2000, C=1.0)
    m.fit(sc.transform(Xtr), ytr)
    return roc_auc_score(yte, m.predict_proba(sc.transform(Xte))[:, 1])


def cv_auc(X, y, seed):
    """Repeated stratified CV AUC; the same folds are used for both models."""
    skf = StratifiedKFold(n_splits=N_SPLIT, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in skf.split(X, y):
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        aucs.append(_fit_predict_auc(X[tr], y[tr], X[te], y[te]))
    return float(np.mean(aucs)) if aucs else np.nan


def main() -> None:
    rec = repro.start_run(
        script="04_integration/48_redundancy_incremental_auc.py",
        output_dir=paths.out(layer="integration", subdir="redundancy"),
        note=("S-A: incremental AUC of redundancy over a diversity-only model, "
              "plus diversity-residualised group effects"))

    md = io.read_metadata()
    # reuse the per-sample table computed by 47 so both scripts cannot drift
    d = pd.read_csv(paths.out("redundancy_definitions.tsv", layer="integration",
                              subdir="redundancy"), sep="\t", index_col=0)
    d = d.loc[d.index.intersection(md.index)]
    md = md.loc[d.index]
    print(f"[S-A] n={len(d)}")

    groups = {
        "DL_vs_NL": ("Group1", "DL"),
        "DPN_vs_ND": ("Group2", "DPN"),
    }
    base_cols = ["Age", "Gender", "BMI", "shannon", "richness"]
    rows = []
    for gname, (gcol, pos) in groups.items():
        y = (md[gcol].astype(str) == pos).astype(int).to_numpy()
        for red in ("sum_ratio", "mean_ratio"):
            Xb = d[base_cols].to_numpy(float)
            Xf = np.column_stack([Xb, d[red].to_numpy(float)])
            seed = repro.derive_seed(f"sa_auc_{gname}_{red}")
            auc_b = cv_auc(Xb, y, seed)
            auc_f = cv_auc(Xf, y, seed)
            # paired test over repeated CV splits (I-12: the 20 repeat deltas are
            # NOT independent -- each repeat resplits the same 122 samples -- so
            # a one-sample t treating them as independent overstates the df.
            # Primary inferential p = fold-paired Wilcoxon signed-rank across all
            # base/full fold pairs within each repeat; the parametric t is kept
            # as a descriptive summary only, with its parametric CI (df = 19).
            deltas = []
            fold_pairs_b, fold_pairs_f = [], []
            for r in range(N_REPEAT):
                s = repro.derive_seed(f"sa_auc_rep_{gname}_{red}", r)
                skf = StratifiedKFold(n_splits=N_SPLIT, shuffle=True,
                                      random_state=s)
                ab, af = [], []
                for tr, te in skf.split(Xb, y):
                    if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                        continue
                    ab.append(_fit_predict_auc(Xb[tr], y[tr], Xb[te], y[te]))
                    af.append(_fit_predict_auc(Xf[tr], y[tr], Xf[te], y[te]))
                if ab:
                    fold_pairs_b.extend(ab)
                    fold_pairs_f.extend(af)
                    deltas.append(np.mean(af) - np.mean(ab))
            deltas = np.array(deltas)
            fb = np.asarray(fold_pairs_b)
            ff = np.asarray(fold_pairs_f)
            n_pairs = len(fb)
            # Wilcoxon signed-rank on the fold-paired differences (base vs full
            # on the same fold).  Requires enough non-zero pairs to be defined.
            fdiff = ff - fb
            nz = fdiff[fdiff != 0]
            if len(nz) >= 10:
                wil = sps.wilcoxon(ff, fb, alternative="two-sided",
                                   zero_method="wilcox")
                paired_p_wilcoxon = float(wil.pvalue)
            else:
                paired_p_wilcoxon = float("nan")
            # descriptive parametric summary (NOT the inferential test)
            t = sps.ttest_1samp(deltas, 0.0)
            t_crit = sps.t.ppf(0.975, df=len(deltas) - 1)
            se = float(deltas.std(ddof=1) / np.sqrt(len(deltas)))
            ci_lo = float(deltas.mean() - t_crit * se)
            ci_hi = float(deltas.mean() + t_crit * se)
            rows.append(dict(
                comparison=gname, redundancy_definition=red,
                auc_base=auc_b, auc_full=auc_f, auc_delta=auc_f - auc_b,
                delta_mean_repeated=float(deltas.mean()),
                delta_sd_repeated=float(deltas.std(ddof=1)),
                delta_ci95_low=ci_lo, delta_ci95_high=ci_hi,
                paired_t_descriptive=float(t.statistic),
                paired_p_t_descriptive=float(t.pvalue),
                paired_p=paired_p_wilcoxon,
                paired_test="wilcoxon_signedrank_fold_paired",
                n_fold_pairs=n_pairs, n_repeat=N_REPEAT,
                g4_pass=bool((auc_f - auc_b) >= G4_AUC_DELTA
                             and paired_p_wilcoxon == paired_p_wilcoxon
                             and paired_p_wilcoxon < ALPHA)))

    inc = pd.DataFrame(rows)
    inc["q"] = ustats.bh_fdr(inc["paired_p"].to_numpy(float))
    print("\n[S-A] incremental discrimination over Age+Gender+BMI+Shannon+richness")
    print(inc[["comparison", "redundancy_definition", "auc_base", "auc_full",
               "auc_delta", "paired_p", "q", "g4_pass"]].to_string(index=False))
    # group effect with diversity residualised, effect size reported
    rows2 = []
    for gname, (gcol, pos) in groups.items():
        y = (md[gcol].astype(str) == pos).astype(float).to_numpy()
        cov = d[["Age", "Gender", "BMI", "shannon", "richness"]].to_numpy(float)
        Z = np.column_stack([np.ones(len(cov)), cov])
        for red in ("sum_ratio", "mean_ratio"):
            v = d[red].to_numpy(float)
            res = v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
            a, b = res[y == 1], res[y == 0]
            g = ustats.hedges_g(a, b)
            # I-13: the p-value must come from the residualised variable, not
            # the raw index (the raw Spearman mixes the diversity covariates
            # back in).  Spearman(res, group) on the residualised scale.
            r = sps.spearmanr(res, y)
            rows2.append(dict(
                comparison=gname, redundancy_definition=red,
                n_case=int((y == 1).sum()), n_control=int((y == 0).sum()),
                hedges_g=float(g) if np.isscalar(g) else float(np.asarray(g).ravel()[0]),
                p_residualised=float(r[1]),
                note=("residualised on Age+Gender+BMI+Shannon+richness; "
                      "p_residualised is Spearman(res, group) on the "
                      "residualised scale; effect size is what G4 must clear "
                      "(|g|>=0.5)")))
    eff = pd.DataFrame(rows2)
    eff["q"] = ustats.bh_fdr(eff["p_residualised"].to_numpy(float))
    eff["clears_g4_effect"] = eff["hedges_g"].abs() >= 0.50
    print("\n[S-A] group difference after residualising on diversity, with effect size")
    print(eff[["comparison", "redundancy_definition", "n_case", "n_control",
               "hedges_g", "p_residualised", "q", "clears_g4_effect"]].to_string(index=False))

    verdict = pd.DataFrame([dict(
        n=len(d),
        any_g4_auc_pass=bool(inc["g4_pass"].any()),
        max_auc_delta=float(inc["auc_delta"].max()),
        max_abs_g=float(eff["hedges_g"].abs().max()),
        min_q_group=float(eff["q"].min()),
        verdict=("S-A not eligible: redundancy does not add discriminative "
                 "information beyond diversity and shows no group difference "
                 "of reportable size"
                 if not inc["g4_pass"].any() and
                 float(eff["hedges_g"].abs().max()) < 0.5
                 else "S-A requires closer inspection"),
        note=("a significant partial correlation between redundancy and "
              "diversity is expected by construction for any capacity/effective-"
              "number ratio, so it cannot by itself qualify S-A; the AUC "
              "increment and the residualised effect size are the deciding tests"))])

    repro.save_table(inc, "redundancy_incremental_auc.tsv", layer="integration",
                     subdir="redundancy", rec=rec,
                     note=("AUC increment over Age+Gender+BMI+Shannon+richness; "
                           "fold-wise scaler (I-11), fold-paired Wilcoxon is the "
                           "inferential test (I-12), t is descriptive (I-12); "
                           "repaired per t13 audit I-11/I-12/I-13"))
    repro.save_table(eff, "redundancy_group_effect.tsv", layer="integration",
                     subdir="redundancy", rec=rec,
                     note=("diversity-residualised group effect, Hedges g; "
                           "p_residualised computed on the residualised scale "
                           "(I-13); repaired per t13 audit I-11/I-12/I-13"))
    repro.save_table(verdict, "redundancy_sA_verdict.tsv", layer="integration",
                     subdir="redundancy", rec=rec, note="final S-A adjudication")
    repro.finish_run(rec, status="ok")


if __name__ == "__main__":
    main()
