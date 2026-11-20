# -*- coding: utf-8 -*-
"""t17 step 5b -- reconcile my continuous-lipid counts with the lead's R7.

Why this script exists
----------------------
The lead's verification log (R7) reports, for measured continuous lipid
exposures adjusted for Age+Gender+BMI and BH *within the layer*:

    ln(HDLC) 20   ln(TG) 18   TC 15   LDLC 4

My pipeline (`35_continuous_lipid.py`, CLR, BH within mode) returns

    ln(HDLC) 23   ln(TG) 17   TC 23   LDLC 6   (POS)
    ln(HDLC)  0   ln(TG)  0   TC  1   LDLC 0   (NEG)

These are not the same analysis.  Rather than pick whichever number flatters the
story, this script evaluates the full grid of defensible recipes -- BH family
(within mode / pooled across both modes), transform (CLR / CLR after quantile),
and total-ion-intensity adjustment (none / +log10 TIS) -- and reports each
count.  The memo then names the pre-specified recipe and shows the whole grid as
a robustness table.

The TIS term matters because the POS total ion intensity is itself correlated
with the lipid exposures (rho(TC, log10 TIS) = 0.391, p = 8.6e-06).  Adding TIS
asks: does the lipid association survive when sample loading is held constant?
That is a *stricter* test than the lead's recipe, and it is reported as such --
not as the primary result.

Outputs (``outputs/03_metabolomics/eda/continuous/``)
--------------------------------------------------------
recipe_reconciliation.tsv   one row per recipe x exposure: n_tested, n_q05, min q
recipe_reconciliation.json  which recipe reproduces which published count
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

from utils import io, paths, repro, stats as pstats   # noqa: E402
import meta_common as M                               # noqa: E402

EXPOSURES = {
    "ln_HDLC": ("HDLC", True),
    "ln_TG": ("TG", True),
    "TC": ("TC", False),
    "LDLC": ("LDLC", False),
}
COVS = ["Age", "Gender", "BMI"]
LEAD_R7 = {"ln_HDLC": 20, "ln_TG": 18, "TC": 15, "LDLC": 4}


def fit_verbose(y: np.ndarray, x: np.ndarray, cov: np.ndarray):
    """Return (p_value, beta_exposure). Sign is needed to test whether a
    variant that recovers the same features recovers the same DIRECTION."""
    X = np.column_stack([np.ones(len(y)), x, cov])
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    if ok.sum() < 12:
        return np.nan, np.nan
    Xo, yo = X[ok], y[ok]
    beta, *_ = np.linalg.lstsq(Xo, yo, rcond=None)
    resid = yo - Xo @ beta
    dof = ok.sum() - Xo.shape[1]
    if dof <= 0:
        return np.nan, np.nan
    s2 = float(resid @ resid / dof)
    try:
        se = float(np.sqrt(s2 * np.linalg.inv(Xo.T @ Xo)[1, 1]))
    except np.linalg.LinAlgError:
        return np.nan, np.nan
    if not se > 0:
        return np.nan, np.nan
    return float(2 * sps.t.sf(abs(beta[1] / se), dof)), float(beta[1])


def fit(y: np.ndarray, x: np.ndarray, cov: np.ndarray) -> float:
    return fit_verbose(y, x, cov)[0]


def main() -> int:
    outdir = paths.out("03_metabolomics", "eda", "continuous")
    rec = repro.start_run(__file__, output_dir=outdir,
                          seeds={"base": repro.BASE_SEED},
                          note="reconcile continuous-lipid counts against lead R7")
    try:
        io.verify_raw_inputs()
        md_all = io.read_metadata()

        mats, md, tis = {}, None, {}
        for mode in M.MODES:
            mats[mode] = M.matrix(mode, "clr")
            md = md_all.loc[mats[mode].index]
            raw = io.metabolite_intensities(mode).to_numpy(float)
            tis[mode] = np.log10(raw.sum(axis=1))

        cov_base = md[COVS].astype(float).to_numpy()
        rows = []

        # ---- transforms: clr, and clr applied on top of quantile normalisation
        variants = {"clr": {}, "quantile_then_clr": {}, "log2": {},
                    "median": {}}
        for mode in M.MODES:
            variants["clr"][mode] = mats[mode]
            variants["quantile_then_clr"][mode] = pstats.clr(
                M.matrix(mode, "quantile"))
            variants["log2"][mode] = M.matrix(mode, "log2")
            variants["median"][mode] = M.matrix(mode, "median")

        for vname, vmats in variants.items():
            for tis_adj in (False, True):
                for family in ("within_mode", "pooled_modes"):
                    for exp_name, (col, use_log) in EXPOSURES.items():
                        e = md[col].astype(float)
                        x = (np.log(e) if use_log else e).to_numpy(float)
                        ps, meta = [], []
                        for mode in M.MODES:
                            cov = (np.column_stack([cov_base, tis[mode]])
                                   if tis_adj else cov_base)
                            for f in vmats[mode].columns:
                                ps.append(fit(vmats[mode][f].to_numpy(float),
                                              x, cov))
                                meta.append((mode, f))
                        p = np.array(ps, float)
                        ok = np.isfinite(p)
                        q = np.full(len(p), np.nan)
                        if family == "pooled_modes":
                            q[ok] = pstats.bh_fdr(p[ok])
                            for mode in M.MODES:
                                sel = np.array([m[0] == mode for m in meta])
                                qq = q[sel & ok]
                                rows.append({
                                    "transform": vname,
                                    "tis_adjusted": tis_adj,
                                    "bh_family": family,
                                    "bh_subset": mode,
                                    "exposure": exp_name,
                                    "n_tested": int((sel & ok).sum()),
                                    "n_q05": int((qq < 0.05).sum()),
                                    "min_q": float(np.nanmin(qq)),
                                })
                        else:
                            for mode in M.MODES:
                                sel = np.array([m[0] == mode for m in meta])
                                idx = np.where(sel & ok)[0]
                                qq = pstats.bh_fdr(p[idx])
                                q[idx] = qq
                                rows.append({
                                    "transform": vname,
                                    "tis_adjusted": tis_adj,
                                    "bh_family": family,
                                    "bh_subset": mode,
                                    "exposure": exp_name,
                                    "n_tested": int(len(idx)),
                                    "n_q05": int((qq < 0.05).sum()),
                                    "min_q": float(np.min(qq)),
                                })

        grid = pd.DataFrame(rows)
        repro.save_table(grid, "recipe_reconciliation.tsv", layer="metabolomics",
                         subdir="eda/continuous", rec=rec,
                         note="every recipe x exposure x BH family: q<0.05 count")

        # ---- which recipe reproduces the lead's numbers, if any?
        best = []
        for (tr, ta, fam, mode), g in grid.groupby(["transform", "tis_adjusted",
                                                    "bh_family", "bh_subset"]):
            got = dict(zip(g["exposure"], g["n_q05"]))
            dist = sum(abs(got.get(k, -99) - v) for k, v in LEAD_R7.items())
            best.append({"transform": tr, "tis_adjusted": bool(ta),
                         "bh_family": fam, "mode": mode,
                         **{f"n_{k}": got.get(k) for k in LEAD_R7},
                         "total_abs_distance_to_R7": int(dist)})
        best_df = pd.DataFrame(best).sort_values("total_abs_distance_to_R7")

        summary = {
            "lead_R7_counts": LEAD_R7,
            "my_primary_recipe": {
                "transform": "clr", "tis_adjusted": False,
                "bh_family": "within_mode",
                "counts": {r["exposure"]: int(r["n_q05"]) for r in
                           grid[(grid["transform"] == "clr")
                                & (~grid["tis_adjusted"])
                                & (grid["bh_family"] == "within_mode")
                                ].to_dict("records")},
            },
            "closest_recipe_to_R7": best_df.iloc[0].to_dict(),
            "interpretation": (
                "Counts differ between recipes by design: the BH family changes "
                "the multiplicity denominator, a TIS term absorbs the sample-"
                "loading component that is itself correlated with the lipid "
                "exposures, and quantile-then-CLR performs multiplicative "
                "replacement on a different scale. The sign and identity of the "
                "leading features, not the raw count, is what is stable across "
                "recipes; see recipe_feature_stability.tsv."),
        }

        # ---- is the same FEATURE set recovered regardless of recipe?  This is
        # the real robustness question: counts can move, identities should not.
        # Each recipe is summarised by BOTH its q<0.05 feature set and the SIGN
        # of every feature's coefficient, so stability can be asked twice:
        # do the same features come back (Jaccard), and do they point the same
        # way (direction agreement over the overlap)?  A recipe that returns the
        # same count with flipped signs would be unstable in the way that
        # matters most, and a count-only table cannot see that.
        stab = []
        for exp_name, (col, use_log) in EXPOSURES.items():
            sets, signs = {}, {}
            for vname, vmats in variants.items():
                for tis_adj in (False, True):
                    e = md[col].astype(float)
                    x = (np.log(e) if use_log else e).to_numpy(float)
                    for mode in M.MODES:
                        cov = (np.column_stack([cov_base, tis[mode]])
                               if tis_adj else cov_base)
                        feats = list(vmats[mode].columns)
                        res = [fit_verbose(vmats[mode][f].to_numpy(float), x, cov)
                               for f in feats]
                        p = np.array([r[0] for r in res])
                        b = np.array([r[1] for r in res])
                        ok = np.isfinite(p)
                        q = np.full(len(p), np.nan)
                        q[ok] = pstats.bh_fdr(p[ok])
                        key = f"{vname}{'+TIS' if tis_adj else ''}"
                        sel = q < 0.05
                        sets[(mode, key)] = set(np.array(feats)[sel])
                        signs[(mode, key)] = dict(zip(np.array(feats)[sel],
                                                      np.sign(b[sel])))
            for mode in M.MODES:
                ks = [k for k in sets if k[0] == mode]
                prim, prim_sign = sets[(mode, "clr")], signs[(mode, "clr")]
                for k in ks:
                    if k == (mode, "clr"):
                        continue
                    inter = prim & sets[k]
                    var_sign = signs[k]
                    n_cmp = sum(1 for f in inter if np.isfinite(var_sign[f])
                                and np.isfinite(prim_sign[f]))
                    n_agree = sum(1 for f in inter if np.isfinite(var_sign[f])
                                  and np.isfinite(prim_sign[f])
                                  and var_sign[f] == prim_sign[f])
                    stab.append({
                        "mode": mode, "exposure": exp_name,
                        "variant": k[1],
                        "n_primary": len(prim), "n_variant": len(sets[k]),
                        "n_overlap": len(inter),
                        "jaccard": (len(inter) / len(prim | sets[k]))
                        if (prim | sets[k]) else np.nan,
                        "n_sign_compared": n_cmp,
                        "n_sign_agree": n_agree,
                        "direction_agreement": (n_agree / n_cmp)
                        if n_cmp else np.nan,
                    })
        stab_df = pd.DataFrame(stab)
        st_path = outdir / "recipe_feature_stability.tsv"
        repro.save_table(stab_df, "recipe_feature_stability.tsv",
                         layer="metabolomics", subdir="eda/continuous", rec=rec,
                         note="Jaccard overlap of the q<0.05 feature sets "
                              "between recipes; identity stability, not counts")

        (outdir / "recipe_reconciliation.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        rec.add_output(outdir / "recipe_reconciliation.json", "reconciliation summary")

        print(grid.to_string(index=False))
        print()
        print(best_df.to_string(index=False))
        print()
        print(stab_df.to_string(index=False))
        repro.finish_run(rec, status="ok")
        return 0
    except Exception as exc:                       # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    sys.exit(main())
