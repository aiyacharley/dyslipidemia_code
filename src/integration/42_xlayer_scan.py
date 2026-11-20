#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""t23 step 2 / t18 core: the symmetric cross-layer association scan.

What this script does
---------------------
For every *eligible* clinical variable in the registry (``outcome_ok`` +
``exposure_only``, i.e. everything except the three forced covariates and the
one refused derived variable) it scans all four omics layers and reports, per
(outcome, feature) pair:

    r            partial Spearman on Blom ranks, Age+Gender+BMI residualised
    p_perm       permutation p, >= 1000 permutations, seed from repro.derive_seed
    p_analytic   noncentral-t approximation, printed only as a cross-check
    q            BH within the declared family (see ``fdr_families.tsv``)
    ci_low/high  percentile bootstrap of the residual correlation
    sign_agrmt   fraction of bootstrap replicates keeping the sign (G5 proxy)
    g4_pass      q<0.05 AND |r| >= 0.25 (the rubric's effect-size floor)

Why a "family" is (outcome x layer) and not (layer)
---------------------------------------------------
BH answers one question: "given that I asked this many questions, is the
smallest p still surprising?"  The question a reader actually asks of this table
is "does *this clinical variable* associate with *any* feature of *this layer*",
so the honest m is features-in-layer, and the family is the outcome x layer
cell.  The coarser `domain x layer` scheme is also computed and written out, so
no reviewer can claim the family choice manufactured a result; if a hit
survives both, the multiplicity objection is dead.

Deliberate omissions
--------------------
* `Group1` / `Group2` are exposures, never outcomes: C6/C6b.  They are simply
  not in the scan column list (see ``xlayer_engine.scan_columns``).
* The 2x2 interaction grid (dampness x lipid on omics) is **not** here; it is a
  separate estimator with its own family accounting and belongs to t18.
* No story, no mechanism, no direction-of-causality language: t23 is method only.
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
from utils import io, paths, repro                  # noqa: E402

N_PERM = 20000         # permutation replicates per (outcome, layer) cell
N_BOOT = 1000          # bootstrap replicates for the CI
MIN_N = 40             # below this an outcome is reported as "not scanned"
ALPHA = 0.05

#: Why 20000 and not 999.
#: A permutation p can never be smaller than 1/(n_perm+1).  For BH to call even
#: the single smallest p significant, that p must be <= alpha/m, so n_perm must
#: satisfy n_perm >= m/alpha.  With the layer sizes used here that means 3120
#: (species), 8040 (pathways), 11780 (metab_POS) and 4800 (metab_NEG) -- a
#: 1000-permutation run literally *cannot* return q<0.05 for the 589-feature
#: POS family unless >= 8 tests happen to sit on the 1/1001 floor, and the
#: apparent significance it does report is an artefact of those ties.  This was
#: observed and fixed rather than shipped; `resolution_ok` in the output says,
#: per cell, whether the floor actually cleared alpha/m.


# --------------------------------------------------------------------------- #
# Scanning
# --------------------------------------------------------------------------- #
def _resid(Y: np.ndarray, Xd: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(Xd, Y, rcond=None)
    return Y - Xd @ beta


def _std(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    A = A - A.mean(axis=0, keepdims=True)
    sd = A.std(axis=0, keepdims=True)
    return np.nan_to_num(A / np.where(sd > 0, sd, 1.0), nan=0.0,
                         posinf=0.0, neginf=0.0)


def scan_cell(pl: X.PreparedLayer, y: np.ndarray, cov: np.ndarray,
              n_perm: int, seed: int) -> dict:
    """One (outcome, layer) cell -> per-feature statistics.

    ``pl.Zr`` is already Blom+residualised+scaled on the full covariate-complete
    set.  Rows are subset to the outcome's complete cases and re-projected on
    the covariate space of that subset: ``Zr`` lives in the orthogonal
    complement, so for complete-covariate samples this is a no-op, and for the
    outcome-missing samples it is the correct thing to do rather than silently
    keeping rows whose outcome is imputed.
    """
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(y) & np.isfinite(cov).all(axis=1)
    n = int(keep.sum())
    if n < MIN_N:
        return dict(ok=False, n=n, reason=f"n={n} < MIN_N={MIN_N}")

    cov_k = cov[keep]
    Xd = X.design(cov_k)
    yr = _std(_resid(_std(X.blom(y[keep].reshape(-1, 1))), Xd))[:, 0]
    Zr = _std(_resid(pl.Zr[keep], Xd))
    # a feature that is constant within the analysed subset carries no
    # information; drop it rather than divide by ~0
    live = Zr.std(axis=0) > 1e-9
    Zr = Zr[:, live]

    r = (Zr.T @ yr) / n
    null = X._perm_null(Zr, yr, n_perm, seed)
    p_perm = X.p_from_null(r, null)
    p_an = X.analytic_p(r, n, n_cov=cov.shape[1])

    boot = X.bootstrap_r_ci(Zr.T, np.tile(yr, (Zr.shape[1], 1)), N_BOOT,
                            seed=seed + 7919)
    return dict(ok=True, n=n, r=r, p_perm=p_perm, p_analytic=p_an,
                ci_low=boot["ci_low"], ci_high=boot["ci_high"],
                sign_agreement=boot["sign_agreement"],
                live=live, features=np.asarray(pl.features)[live],
                max_abs_null=float(np.nanmax(np.abs(null))) if null.size else np.nan)


def run_scan(md: pd.DataFrame, layers: dict, reg: pd.DataFrame) -> tuple:
    cols = X.scan_columns(reg)
    cov_all = md.loc[:, list(X.COVARIATES)].to_numpy(dtype=float)
    rows, skipped = [], []

    for key, pl in layers.items():
        n_feat = len(pl.features)
        for var in cols:
            if var not in md.columns:
                skipped.append(dict(layer=key, clinical=var, n=0,
                                    reason="column absent from metadata"))
                continue
            seed = repro.derive_seed(f"t23_scan_{key}_{var}")
            out = scan_cell(pl, md[var].to_numpy(dtype=float), cov_all,
                            N_PERM, seed)
            if not out["ok"]:
                skipped.append(dict(layer=key, clinical=var, n=out["n"],
                                    reason=out["reason"]))
                continue
            rows.append(pd.DataFrame(dict(
                layer=key, clinical=var, feature=out["features"],
                n=out["n"], r=out["r"], p_perm=out["p_perm"],
                p_analytic=out["p_analytic"],
                ci_low=out["ci_low"], ci_high=out["ci_high"],
                sign_agreement=out["sign_agreement"],
                n_features_layer=n_feat, n_features_live=int(out["live"].sum()),
                n_perm=N_PERM,
                p_floor=1.0 / (N_PERM + 1),
                # can this family's smallest achievable p even reach alpha/m?
                resolution_ok=bool(1.0 / (N_PERM + 1) <= ALPHA / n_feat),
                seed=seed)))
            print(f"  [{key:10s}] {var:9s} n={out['n']:3d} "
                  f"F={int(out['live'].sum()):4d} minp={np.nanmin(out['p_perm']):.2e} "
                  f"max|r|={np.nanmax(np.abs(out['r'])):.3f}")
    scan = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return scan, pd.DataFrame(skipped)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    rec = repro.start_run(
        script="04_integration/42_xlayer_scan.py",
        output_dir=paths.out(layer="integration", subdir="scan"),
        seeds={"perm": "derive_seed('t23_scan_<layer>_<outcome>')",
               "boot": "seed + 7919"},
        note=(f"symmetric cross-layer scan: {N_PERM} permutations, "
              f"{N_BOOT} bootstrap, BH within outcome x layer"))

    md = io.read_metadata()
    reg = X.clinical_registry()
    print(f"[t23] registry: {len(reg)} variables, "
          f"{len(X.scan_columns(reg))} scanned as clinical axis")

    layers = {}
    for key in X.LAYER_SPECS:
        lay = X.load_layer(key)
        layers[key] = X.prepare_layer(lay, md)
        m = layers[key].meta
        print(f"[t23] {key:10s} F={len(layers[key].features):4d} "
              f"delta={m['zero_delta']:.3e} rule={m['zero_delta_rule']} "
              f"closed={m['closed']}")

    scan, skipped = run_scan(md, layers, reg)
    print(f"[t23] pairs scanned: {len(scan)}; outcomes skipped: {len(skipped)}")

    # ---- primary multiplicity scheme: outcome x layer --------------------- #
    prim = X.assign_families(scan, reg, "outcome_x_layer")
    prim = X.bh_by_family(prim, "p_perm", "q_perm")
    prim["g4_pass"] = (prim["q_perm"] < ALPHA) & (prim["r"].abs() >= X.G4_ABS_R)

    # ---- sensitivity scheme: clinical domain x layer ---------------------- #
    sens = X.assign_families(scan, reg, "domain_x_layer")
    sens = X.bh_by_family(sens, "p_perm", "q_perm")
    q_sens = sens.set_index(["layer", "clinical", "feature"])["q_perm"]
    prim["q_perm_domain"] = prim.set_index(
        ["layer", "clinical", "feature"]).index.map(q_sens)

    fam = pd.concat([
        X.family_table(prim, "p_perm", "q_perm"),
        X.family_table(sens, "p_perm", "q_perm").assign(
            fdr_family=lambda d: "DOMAIN:: " + d["fdr_family"].astype(str)),
    ], ignore_index=True)

    # one-line rationale per family, written for t19 to quote verbatim.
    # Keyed by family name, not appended as a list: ``fam`` is sorted by
    # ``min_p`` while ``groupby`` iterates in name order, so a positional
    # assignment silently misaligns the two (it did, before this was a dict).
    rationale = {}
    for fam_name, g in prim.groupby("fdr_family", observed=True):
        o, l = g["clinical"].iloc[0], g["layer"].iloc[0]
        rationale[fam_name] = (
            f"{o} x {l}: m={int(g['n_features_layer'].iloc[0])} features of this "
            f"layer; question = 'does {o} associate with any {l} feature?' "
            f"(BH corrects exactly that question; n={int(g['n'].iloc[0])}, "
            f"ties handled by permutation)")
    prim_fams = fam[fam.fdr_scheme == "outcome_x_layer"].reset_index(drop=True)
    prim_fams["rationale"] = prim_fams["fdr_family"].map(rationale)
    missing = int(prim_fams["rationale"].isna().sum())
    if missing:
        raise RuntimeError(f"{missing} families have no rationale; the family "
                           f"keys in the scan and in the rationale dict differ")
    fam = pd.concat([prim_fams, fam[fam.fdr_scheme == "domain_x_layer"]],
                    ignore_index=True, sort=False)

    ordered = ["fdr_scheme", "fdr_family", "n_outcomes", "n_features_layer",
               "m_declared", "m_tested", "n_p_below_05",
               "expected_p_below_05_under_null", "excess_over_null", "min_p",
               "min_q", "n_q_below_05", "max_abs_r", "n_g4_pass", "note",
               "rationale"]
    fam = fam.reindex(columns=[c for c in ordered if c in fam.columns])

    repro.save_table(prim, "xlayer_pairs.tsv", layer="integration",
                     subdir="scan", rec=rec,
                     note=f"{N_PERM} permutations, BH within outcome x layer")
    # fdr_families.tsv sits at the integration root because the t23 contract and
    # t19 both reference outputs/04_integration/fdr_families.tsv literally.
    repro.save_table(fam, "fdr_families.tsv", layer="integration", rec=rec,
                     note="per-family m, tests actually run, and the reason for "
                          "that family definition")
    repro.save_table(skipped, "xlayer_skipped.tsv", layer="integration",
                     subdir="scan", rec=rec,
                     note=f"outcome x layer cells not scanned (n<{MIN_N} or absent)")

    n_hits = int(prim["g4_pass"].sum())
    n_q = int((prim["q_perm"] < ALPHA).sum())
    print(f"[t23] q<0.05 pairs: {n_q};  q<0.05 AND |r|>=0.25 (G4): {n_hits}")
    if n_q:
        top = prim.nsmallest(min(15, n_q), "q_perm")[
            ["layer", "clinical", "feature", "n", "r", "ci_low", "ci_high",
             "p_perm", "q_perm", "g4_pass"]]
        print(top.to_string(index=False))
    repro.finish_run(rec, status="ok")


if __name__ == "__main__":
    main()
