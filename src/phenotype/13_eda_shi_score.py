# -*- coding: utf-8 -*-
"""t15 step 3/5 -- the dampness score on its own terms.

Three questions, deliberately separated:

1. **What is the score, as data?**  Full value frequency, the empirical gap, the
   implied binary split, and what the score is *not* (we have one integrated
   number per subject, no items, no repeat measurement -- so internal
   consistency and inter-rater agreement are not estimable from these files and
   are not reported as if they were).
2. **Does the cutpoint matter?**  Rather than defend 30 rhetorically, the
   cutpoint is swept over every value in the observed support: for each
   candidate threshold we record the cell sizes, whether the induced partition
   is identical to the t=30 partition, and whether the headline dampness
   contrast changes.  If the result is flat across 19-30 that is a measurable
   property of the data, not an assumption.
3. **Does the score relate to the lipid or inflammatory axis?**  Continuous and
   binary, raw and Age/Gender/BMI-adjusted, with bootstrap CIs, and with the
   score treated both as predictor (of each phenotype) and as outcome (of lipid
   status).  Direction is stated explicitly in every row.

Outputs
-------
shi_distribution.tsv        value-level frequency table + gap annotations
shi_bands.tsv               counts under the canonical band definitions
shi_cutpoint_sweep.tsv      every candidate threshold: n, partition identity,
                            Cohen's kappa vs the t=30 partition, and the
                            DPN-vs-ND effect on three anchor outcomes
shi_cutpoint_invariance.tsv summary of the sweep (which thresholds are
                            equivalent to 30 and why)
shi_association.tsv         score vs each lipid/inflammation variable
shi_binary_association.tsv  binary dampness vs each lipid/inflammation variable,
                            raw and adjusted
shi_measurement_limits.tsv  what can and cannot be estimated, per property
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

from utils import io, paths, repro                 # noqa: E402
from utils import stats as pstats                  # noqa: E402
import eda_vars as E                               # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

N_BOOT = 2000
#: Variables the dampness hypothesis is actually about.
FOCUS = ["TC", "TG", "LDLC", "HDLC", "nonHDLC", "CRP", "IL27", "RF",
         "NA_IgA", "VCA_IgA", "BMI", "WHR", "UA", "GLU"]


def rank_residual(x: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Residual of the rank-transformed variable after linear covariate fit.

    Used for the *partial* Spearman coefficient: partialling on ranks rather
    than on raw values keeps the estimator rank-based (consistent with the rest
    of the scan) while still removing the Age/Gender/BMI linear component.
    """
    r = sps.rankdata(x)
    A = np.column_stack([np.ones(len(r)), Z])
    beta, *_ = np.linalg.lstsq(A, r, rcond=None)
    return r - A @ beta


def partial_spearman(x, y, Z, n_boot: int = N_BOOT, seed: int = 42) -> dict:
    """Partial Spearman rho with a bootstrap CI (covariates in ``Z``)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    Z = np.asarray(Z, float)
    ok = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(Z), axis=1)
    x, y, Z = x[ok], y[ok], Z[ok]
    n = len(x)
    if n < 12:
        return dict(n=n, rho=np.nan, p=np.nan, ci_low=np.nan, ci_high=np.nan)
    rx, ry = rank_residual(x, Z), rank_residual(y, Z)
    res = sps.spearmanr(rx, ry)
    rho, p = float(res.statistic), float(res.pvalue)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[i] = sps.spearmanr(rx[idx], ry[idx]).statistic
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return dict(n=n, rho=rho, p=p, ci_low=float(lo), ci_high=float(hi))


def kappa_binary(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa between two binary partitions (agreement, not validity)."""
    a = np.asarray(a, int)
    b = np.asarray(b, int)
    po = float((a == b).mean())
    pa1, pb1 = a.mean(), b.mean()
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main() -> int:
    rec = repro.start_run(__file__, output_dir=paths.out("01_phenotype", "eda"),
                          seeds={"base": repro.BASE_SEED, "n_boot": N_BOOT},
                          note="t15 phenotype EDA: dampness score")
    try:
        md = io.read_metadata()
        s = md["Shi_score"].astype(float)

        # ---------------- 1. distribution -------------------------------- #
        vc = s.value_counts().sort_index()
        freq = pd.DataFrame({"Shi_score": vc.index.astype(int),
                             "n": vc.to_numpy(),
                             "pct": (100 * vc / len(s)).round(2).to_numpy()})
        freq["cum_n"] = freq.n.cumsum()
        freq["band"] = np.where(freq.Shi_score < 30, "<30 (ND)", ">=30 (DPN)")
        # Mark the empirical gap explicitly: every integer strictly between the
        # largest value below the cutpoint and the cutpoint itself.
        lo_obs = int(s[s < 30].max())
        gaps = [v for v in range(lo_obs + 1, 30) if v not in set(vc.index)]
        freq["in_gap"] = freq.Shi_score.isin(gaps)
        repro.save_table(freq, "shi_distribution.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note=f"{len(freq)} distinct values; gap values {gaps}")

        bands = pd.DataFrame([
            dict(band="ND (<30)", rule="Shi_score < 30",
                 n=int((s < 30).sum()), pct=round(100 * (s < 30).mean(), 2)),
            dict(band="DPN (>=30)", rule="Shi_score >= 30",
                 n=int((s >= 30).sum()), pct=round(100 * (s >= 30).mean(), 2)),
            dict(band="exactly 30", rule="Shi_score == 30",
                 n=int((s == 30).sum()), pct=round(100 * (s == 30).mean(), 2)),
            dict(band="max below cut", rule=f"Shi_score == {lo_obs}",
                 n=int((s == lo_obs).sum()),
                 pct=round(100 * (s == lo_obs).mean(), 2)),
            dict(band="gap 20-29", rule="20 <= Shi_score <= 29",
                 n=int(((s >= 20) & (s <= 29)).sum()),
                 pct=round(100 * ((s >= 20) & (s <= 29)).mean(), 2)),
        ])
        repro.save_table(bands, "shi_bands.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="canonical bands and the gap")

        # ---------------- 2. cutpoint sweep ------------------------------- #
        # The sweep is over *every* integer threshold in the observed support.
        # "Equivalent to 30" means: identical partition of the 122 subjects.
        ref = (s >= 30).to_numpy().astype(int)
        anchors = {"Shi_score": s,
                   "TG": md["TG"], "HDLC": md["HDLC"],
                   "IL27": md["IL27"], "CRP": md["CRP"],
                   "BMI": md["BMI"], "UA": md["UA"]}
        sweep = []
        for t in range(int(np.floor(s.min())), int(np.ceil(s.max())) + 1):
            part = (s >= t).to_numpy().astype(int)
            n_dpn = int(part.sum())
            row = dict(threshold=t, n_DPN=n_dpn, n_ND=len(s) - n_dpn,
                       pct_DPN=round(100 * n_dpn / len(s), 2),
                       identical_to_30=bool(np.array_equal(part, ref)),
                       kappa_vs_30=round(kappa_binary(part, ref), 4),
                       n_reclassified=int((part != ref).sum()))
            # Anchor effects: does flipping the cutpoint change the dampness
            # contrast for the variables the hypothesis is about?
            for name, series in anchors.items():
                d = pd.DataFrame({"y": series, "g": part}).dropna()
                if d.g.nunique() == 2 and d.g.value_counts().min() >= 5:
                    a = d.loc[d.g == 1, "y"].to_numpy()
                    b = d.loc[d.g == 0, "y"].to_numpy()
                    row[f"delta_{name}"] = round(
                        float(E.cliffs_delta(a, b, n_boot=200, seed=1)["delta"]), 4)
                else:
                    row[f"delta_{name}"] = np.nan
            sweep.append(row)
        sw = pd.DataFrame(sweep)
        repro.save_table(sw, "shi_cutpoint_sweep.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="every integer threshold; kappa and anchor effects")

        equiv = sw.loc[sw.identical_to_30, "threshold"].tolist()
        inv = pd.DataFrame([
            dict(property="thresholds giving an identical 122-subject partition",
                 value=f"{min(equiv)}-{max(equiv)} inclusive ({len(equiv)} values)",
                 detail="every threshold in this range splits the sample the same way"),
            dict(property="observed values strictly between lowest-ND and 30",
                 value=str(gaps) if gaps else "none",
                 detail=f"largest value below 30 is {lo_obs}"),
            dict(property="cells that could change if the gap were populated",
                 value=f"{len(s):d} of {len(s):d} subjects unaffected",
                 detail="no subject lies in the gap, so no subject can move"),
            dict(property="minimum kappa vs t=30 within 19-30",
                 value=f"{sw.loc[(sw.threshold >= 19) & (sw.threshold <= 30), 'kappa_vs_30'].min():.3f}",
                 detail="1.000 means literally identical assignment"),
            dict(property="anchor-effect range inside 19-30",
                 value=", ".join(f"{c.replace('delta_', '')}: "
                                 f"{sw.loc[(sw.threshold >= 19) & (sw.threshold <= 30), c].min():.3f}"
                                 f"..{sw.loc[(sw.threshold >= 19) & (sw.threshold <= 30), c].max():.3f}"
                                 for c in sw.columns if c.startswith("delta_")),
                 detail="Cliff's delta for the dampness contrast; constant = cutpoint-invariant"),
        ])
        repro.save_table(inv, "shi_cutpoint_invariance.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="why the cutpoint is not a free parameter")

        # ---------------- 3a. score as predictor -------------------------- #
        Z = md[E.COVARIATES].to_numpy(dtype=float)
        assoc = []
        for var in E.ALL_NUMERIC:
            if var == "Shi_score" or var not in md.columns:
                continue
            x = s.to_numpy(dtype=float)
            y = md[var].to_numpy(dtype=float)
            ok = np.isfinite(y) & np.isfinite(x)
            if ok.sum() < 15:
                row = dict(variable=var, n=int(ok.sum()), rho_raw=np.nan)
            else:
                r = pstats.corr_with_ci(x[ok], y[ok], method="spearman",
                                        n_boot=N_BOOT,
                                        seed=repro.derive_seed(f"shi::{var}"))
                pr = partial_spearman(x, y, Z, seed=repro.derive_seed(f"ship::{var}"))
                row = dict(variable=var, label=E.LABEL[var],
                           domain=E.DOMAIN[var], role=E.ROLE[var],
                           n=int(r["n"]), rho_raw=r["r"], p_raw=r["p_value"],
                           rho_ci_low=r["ci_low"], rho_ci_high=r["ci_high"],
                           n_partial=pr["n"], rho_partial=pr["rho"],
                           p_partial=pr["p"], partial_ci_low=pr["ci_low"],
                           partial_ci_high=pr["ci_high"])
            assoc.append(row)
        at = pd.DataFrame(assoc)
        at["q_raw"] = pstats.bh_fdr(at.p_raw.to_numpy(dtype=float))
        at["q_partial"] = pstats.bh_fdr(at.p_partial.to_numpy(dtype=float))
        at["direction"] = np.select(
            [at.rho_raw > 0, at.rho_raw < 0], ["higher score -> higher value",
                                               "higher score -> lower value"],
            default="")
        num = at.select_dtypes(include=[np.number]).columns
        at = E.round_numeric_except_pq(at)
        repro.save_table(at, "shi_association.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="score vs every phenotype, raw and Age/Gender/BMI-partial")

        # ---------------- 3b. binary dampness ----------------------------- #
        # Two independent encodings must agree: the score-defined split and the
        # clinically recorded Group2.  Disagreement would be a data-integrity
        # finding, so it is tabulated rather than assumed away.
        dpn = (md["Group2"].astype(str) == "DPN").to_numpy()
        cross = pd.crosstab(pd.Series(ref, name="score>=30"),
                            pd.Series(dpn.astype(int), name="Group2==DPN"))
        cross.to_csv(paths.out("01_phenotype", "eda", "shi_vs_group2_crosstab.tsv"),
                     sep="\t")
        rec.add_output(paths.out("01_phenotype", "eda",
                                 "shi_vs_group2_crosstab.tsv"),
                       note="score-derived vs recorded dampness split")

        binrows = []
        for var in E.ALL_NUMERIC:
            if var in ("Shi_score",) or var not in md.columns:
                continue
            r = two_group_binary(md, var, dpn, Z,
                                 seed=repro.derive_seed(f"bin::{var}"))
            r.update(variable=var, label=E.LABEL[var], domain=E.DOMAIN[var],
                     role=E.ROLE[var],
                     by_construction=var in {"TC", "TG", "LDLC", "HDLC"})
            binrows.append(r)
        bt = pd.DataFrame(binrows)
        for c in ("p_unadj", "p_adj"):
            bt[f"q_{c[2:]}"] = pstats.bh_fdr(bt[c].to_numpy(dtype=float))
        bt = E.round_numeric_except_pq(bt)
        repro.save_table(bt, "shi_binary_association.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="binary dampness (score>=30) vs every phenotype")

        # ---------------- 4. measurement limits --------------------------- #
        lim = pd.DataFrame([
            dict(property="source", estimable="no",
                 note="one integrated score per subject; item-level responses absent"),
            dict(property="internal consistency (Cronbach alpha)",
                 estimable="no",
                 note="requires item scores; computing alpha from a single total is impossible"),
            dict(property="inter-rater / test-retest agreement (kappa, ICC)",
                 estimable="no",
                 note="requires repeat or multi-rater measurement; not in the dataset"),
            dict(property="content validity",
                 estimable="no", note="no item mapping to the dampness construct"),
            dict(property="distributional shape",
                 estimable="yes",
                 note=f"{s.nunique()} distinct values, range {s.min():.0f}-{s.max():.0f}, "
                      f"median {s.median():.1f}, gap ({lo_obs},30)"),
            dict(property="cutpoint robustness",
                 estimable="yes",
                 note=f"any threshold in {min(equiv)}-{max(equiv)} gives an identical partition"),
            dict(property="association with measured phenotypes",
                 estimable="yes",
                 note="reported in shi_association.tsv; this is the only empirical handle"),
            dict(property="ceiling / floor",
                 estimable="yes",
                 note=f"{int((s == s.max()).sum())} at max ({s.max():.0f}), "
                      f"{int((s == s.min()).sum())} at min ({s.min():.0f})"),
        ])
        repro.save_table(lim, "shi_measurement_limits.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="what the data can and cannot support")

        repro.finish_run(rec, status="ok")
        print(f"[13] {len(freq)} score values; equivalent thresholds "
              f"{min(equiv)}-{max(equiv)}; "
              f"score vs Group2 agreement "
              f"{(ref == dpn.astype(int)).mean() * 100:.1f}%")
        print(f"     |rho|max raw = {at.rho_raw.abs().max():.3f} "
              f"({at.loc[at.rho_raw.abs().idxmax(), 'variable']})")
        return 0
    except Exception as exc:                      # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


def two_group_binary(md: pd.DataFrame, var: str, dpn: np.ndarray,
                     Z: np.ndarray, seed: int) -> dict:
    """Unadjusted + adjusted effect of the binary dampness split on ``var``."""
    y = md[var].to_numpy(dtype=float)
    ok = np.isfinite(y)
    a = y[ok & dpn]
    b = y[ok & ~dpn]
    out = dict(n=int(len(a) + len(b)), n_DPN=int(len(a)), n_ND=int(len(b)),
               median_DPN=float(np.median(a)) if len(a) else np.nan,
               median_ND=float(np.median(b)) if len(b) else np.nan)
    if len(a) >= 2 and len(b) >= 2:
        we = pstats.wilcoxon_effects(a, b, n_boot=N_BOOT, seed=seed)
        cd = E.cliffs_delta(a, b, n_boot=N_BOOT, seed=seed)
        out.update(p_unadj=we["p_value"], hl_shift=we["hl_shift"],
                   hl_ci_low=we["ci_low"], hl_ci_high=we["ci_high"],
                   cliffs_delta=cd["delta"], delta_ci_low=cd["ci_low"],
                   delta_ci_high=cd["ci_high"], hedges_g=pstats.hedges_g(a, b))
    else:
        out.update(p_unadj=np.nan, hl_shift=np.nan, hl_ci_low=np.nan,
                   hl_ci_high=np.nan, cliffs_delta=np.nan, delta_ci_low=np.nan,
                   delta_ci_high=np.nan, hedges_g=np.nan)
    cov_names = [c for c in E.COVARIATES if c != var]
    d = md[[var, *cov_names]].copy()
    d["_g"] = dpn.astype(float)
    d = d.dropna()
    if len(d) >= 20 and d._g.nunique() == 2 and d._g.sum() >= 3:
        yy = E.int_transform(d[var].to_numpy(dtype=float))
        cov = d[cov_names].to_numpy(dtype=float)
        fl = E.freedman_lane_p(yy, d._g.to_numpy(dtype=float), cov,
                               n_perm=2000, seed=seed + 11)
        out.update(n_adj=fl["n"], beta_adj=fl["beta"], ci_low_adj=fl["ci_low"],
                   ci_high_adj=fl["ci_high"], p_adj=fl["p_perm"],
                   partial_r2_adj=fl["partial_r2"])
    else:
        out.update(n_adj=len(d), beta_adj=np.nan, ci_low_adj=np.nan,
                   ci_high_adj=np.nan, p_adj=np.nan, partial_r2_adj=np.nan)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
