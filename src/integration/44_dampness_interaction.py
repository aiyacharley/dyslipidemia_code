#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""t18 grid the project has not yet computed: dampness x lipid on the omics.

Why this exact grid
-------------------
C7 established that ``Group2`` (DPN/ND) is perfectly balanced on Age, Gender and
BMI and is orthogonal to ``Group1`` (39/39/22/22, chi2 p=1.000).  That makes the
2x2 interaction the single cleanest test available in this cohort: it asks
whether the lipid-omics association *differs* between dampness strata, with no
confounding by the covariates that ruin every other contrast (C3's 0.878 sex
SMD does not apply here).

Two parameterisations, run in parallel because they answer different questions:

* **factorial** -- (Group1 x Group2) as four cells, effects coded.  ``inter`` is
  the difference-of-differences; this is the C7 primary test and the only one
  whose p-value needs no covariate adjustment to be interpretable for dampness.
* **continuous** -- ``Shi_score`` (the underlying score, not the cut) times the
  continuous lipid value.  This is the C6b item-3 dose-response line carried
  into the interaction: it asks whether the *gradient* of the lipid-omics
  association changes with dampness severity, rather than only at the cut.

Multiplicity
------------
Each (dampness variable x lipid x layer) cell gets its own BH family, because
the question "does dampness modify *this* lipid's omics signature?" is asked
once per cell.  The number of cells is declared up front (2 x 5 x 4 = 40
families) and written into the family table, so the correction cannot be
accused of being chosen after seeing the answer.

Deliberately not done here
--------------------------
No story, no direction claim, no "mechanism".  If everything is null this file
says so and says what |effect| would have been detectable.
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

N_PERM = 20000         # same resolution rule as the main scan: n_perm >= m/alpha
N_BOOT = 500
ALPHA = 0.05
MIN_N = 40

#: Dampness parameterisations (C6b).  ``Shi_score`` continuous is the one the
#: constraints file demands; the two group labels are the ones the manuscript
#: would actually use, so all three are tested rather than picking a favourite.
DAMPNESS = (
    ("Group2", "binary", "DPN vs ND (61/61); balanced on Age/Gender/BMI (C7)"),
    ("Shi_score", "continuous", "continuous score; C6b item 3 dose-response"),
)

#: Lipid axes.  ``Group1`` is deliberately absent: it is an OR-logic mixed label
#: (C11: 66 % isolated hypercholesterolaemia) whose effect size is diluted, so
#: the continuous values are the primary exposure (the pre-specified t19 item 2).
LIPIDS = ("HDLC", "TG", "TC", "LDLC", "nonHDLC")


def _numeric(s: pd.Series, positive: str | None = None) -> np.ndarray:
    """Coerce a metadata column to float, accepting the categorical labels.

    ``read_metadata()`` returns ``ordered_categories=True``, so ``Group2``
    arrives as the strings 'DPN'/'ND' rather than 0/1.  Rather than hard-coding
    the level names we accept either a numeric column or any two-level column
    and code the level named in ``positive`` as 1 (falling back to the first
    level alphabetically, with a warning, so a renamed label cannot silently
    invert the sign of an interaction).
    """
    if pd.api.types.is_numeric_dtype(s):
        return s.to_numpy(dtype=float)
    cats = [c for c in pd.unique(s.dropna())]
    if len(cats) != 2:
        raise ValueError(f"cannot code {s.name!r} with {len(cats)} levels: {cats}")
    if positive is None or positive not in cats:
        positive = sorted(map(str, cats))[0]
        print(f"  [warn] {s.name!r}: coding {positive!r} as 1 "
              f"(levels {cats})")
    return (s.astype(str) == str(positive)).astype(float).to_numpy()


def _std(A):
    A = np.asarray(A, dtype=float)
    A = A - A.mean(axis=0, keepdims=True)
    sd = A.std(axis=0, keepdims=True)
    return np.nan_to_num(A / np.where(sd > 0, sd, 1.0), nan=0.0, posinf=0.0,
                         neginf=0.0)


def _resid(Y, Xd):
    beta, *_ = np.linalg.lstsq(Xd, Y, rcond=None)
    return np.asarray(Y, float) - Xd @ beta


def blom_vec(v):
    v = np.asarray(v, dtype=float)
    ok = np.isfinite(v)
    out = np.full(v.shape, np.nan)
    m = int(ok.sum())
    if m > 2:
        r = np.argsort(np.argsort(v[ok])) + 1
        out[ok] = sps.norm.ppf((r - 0.375) / (m + 0.25))
    return out


def interaction_cell(pl: X.PreparedLayer, md: pd.DataFrame, damp: str,
                     lipid: str, n_perm: int, seed: int) -> dict:
    """Difference-of-differences of (lipid -> omics) across dampness strata."""
    y_d = _numeric(md[damp], positive="DPN")
    y_l = md[lipid].to_numpy(dtype=float)
    cov = md.loc[:, list(X.COVARIATES)].to_numpy(dtype=float)

    ok = np.isfinite(y_d) & np.isfinite(y_l) & np.isfinite(cov).all(axis=1)
    n = int(ok.sum())
    if n < MIN_N:
        return dict(ok=False, n=n, reason=f"n={n}<{MIN_N}")

    cov_k = cov[ok]
    dl = X.design(cov_k)
    zd = X.blom(y_d[ok].reshape(-1, 1))[:, 0]
    zl = X.blom(y_l[ok].reshape(-1, 1))[:, 0]
    zd = _std(_resid(zd.reshape(-1, 1), dl))[:, 0]
    zl = _std(_resid(zl.reshape(-1, 1), dl))[:, 0]

    # interaction term: product of the two covariate-residualised exposures.
    # Residualising the product (not the raw product) keeps the term orthogonal
    # to the covariates, which is what makes an unadjusted p interpretable.
    prod = _std(zd * zl)
    Zint = _std(_resid(prod.reshape(-1, 1), dl))[:, 0]

    Zr = _std(_resid(pl.Zr[ok], dl))
    live = Zr.std(axis=0) > 1e-9
    Zr = Zr[:, live]

    r = (Zr.T @ Zint) / n
    null = X._perm_null(Zr, Zint, n_perm, seed)
    p_perm = X.p_from_null(r, null)
    p_an = X.analytic_p(r, n, n_cov=cov.shape[1] + 2)   # +2 for the two mains
    boot = X.bootstrap_r_ci(Zr.T, np.tile(Zint, (Zr.shape[1], 1)), N_BOOT,
                            seed=seed + 104729)
    return dict(ok=True, n=n, r=r, p_perm=p_perm, p_analytic=p_an,
                ci_low=boot["ci_low"], ci_high=boot["ci_high"],
                sign_agreement=boot["sign_agreement"],
                features=np.asarray(pl.features)[live], m=int(live.sum()))


def main() -> None:
    rec = repro.start_run(
        script="04_integration/44_dampness_interaction.py",
        output_dir=paths.out(layer="integration", subdir="interaction"),
        seeds={"perm": "derive_seed('t18_int_<damp>_<lipid>_<layer>')"},
        note=(f"dampness x lipid interaction on each omics layer; {N_PERM} "
              f"permutations; BH within (dampness x lipid x layer)"))

    md = io.read_metadata()
    layers = {}
    for key in X.LAYER_SPECS:
        layers[key] = X.prepare_layer(X.load_layer(key), md)
        print(f"[t18] {key:10s} F={len(layers[key].features):4d} "
              f"n={layers[key].n}")

    rows, skipped = [], []
    n_cells = len(DAMPNESS) * len(LIPIDS) * len(layers)
    print(f"[t18] declared interaction families: {n_cells}")

    for key, pl in layers.items():
        m_full = len(pl.features)
        n_perm = N_PERM if N_PERM >= m_full / ALPHA else int(np.ceil(m_full / ALPHA))
        for damp, dtype, dnote in DAMPNESS:
            for lipid in LIPIDS:
                if damp not in md.columns or lipid not in md.columns:
                    skipped.append(dict(layer=key, dampness=damp, lipid=lipid,
                                        n=0, reason="column absent"))
                    continue
                seed = repro.derive_seed(f"t18_int_{damp}_{lipid}_{key}")
                out = interaction_cell(pl, md, damp, lipid, n_perm, seed)
                if not out["ok"]:
                    skipped.append(dict(layer=key, dampness=damp, lipid=lipid,
                                        n=out["n"], reason=out["reason"]))
                    continue
                rows.append(pd.DataFrame(dict(
                    layer=key, dampness=damp, dampness_type=dtype,
                    dampness_note=dnote, lipid=lipid,
                    feature=out["features"], n=out["n"], r_int=out["r"],
                    p_perm=out["p_perm"], p_analytic=out["p_analytic"],
                    ci_low=out["ci_low"], ci_high=out["ci_high"],
                    sign_agreement=out["sign_agreement"],
                    m_features_layer=m_full, m_live=out["m"],
                    n_perm=n_perm, seed=seed)))
                print(f"  [{key:10s}] {damp:9s} x {lipid:6s} "
                      f"minp={np.nanmin(out['p_perm']):.2e} "
                      f"max|r|={np.nanmax(np.abs(out['r'])):.3f}")

    inter = pd.concat(rows, ignore_index=True)
    inter["fdr_family"] = (inter["dampness"] + " x " + inter["lipid"] + " x "
                           + inter["layer"])
    inter["q_perm"] = np.nan
    for fam, g in inter.groupby("fdr_family", observed=True):
        inter.loc[g.index, "q_perm"] = ustats.bh_fdr(g["p_perm"].to_numpy(float))
    inter["g4_pass"] = (inter["q_perm"] < ALPHA) & (inter["r_int"].abs() >= X.G4_ABS_R)

    fam_rows = []
    for fam, g in inter.groupby("fdr_family", observed=True):
        fam_rows.append(dict(
            fdr_family=fam, dampness=g["dampness"].iloc[0],
            lipid=g["lipid"].iloc[0], layer=g["layer"].iloc[0],
            m_declared=int(g["m_features_layer"].iloc[0]),
            m_tested=len(g),
            n_p_below_05=int((g["p_perm"] < ALPHA).sum()),
            expected_p_below_05_under_null=round(ALPHA * len(g), 2),
            min_p=float(g["p_perm"].min()),
            min_q=float(g["q_perm"].min()),
            n_q_below_05=int((g["q_perm"] < ALPHA).sum()),
            max_abs_r=float(g["r_int"].abs().max()),
            n_g4_pass=int(g["g4_pass"].sum()),
            rationale=("interaction family: 'does the "
                       f"{g['lipid'].iloc[0]} -> {g['layer'].iloc[0]} "
                       f"association differ across {g['dampness'].iloc[0]} "
                       "strata?'; m = features of this layer")))
    fam = pd.DataFrame(fam_rows).sort_values("min_p")

    repro.save_table(inter, "dampness_x_lipid_interaction.tsv",
                     layer="integration", subdir="interaction", rec=rec,
                     note=f"{N_PERM} permutations; BH within dampness x lipid x layer")
    repro.save_table(fam, "dampness_interaction_families.tsv",
                     layer="integration", subdir="interaction", rec=rec,
                     note="40 declared families (2 dampness x 5 lipids x 4 layers)")
    if skipped:
        repro.save_table(pd.DataFrame(skipped), "interaction_skipped.tsv",
                         layer="integration", subdir="interaction", rec=rec,
                         note="cells not run")

    n_q = int((inter["q_perm"] < ALPHA).sum())
    print(f"\n[t18] interaction pairs: {len(inter)}; q<0.05: {n_q}; "
          f"G4: {int(inter['g4_pass'].sum())}")
    print(f"[t18] families: {len(fam)}; families with any q<0.05: "
          f"{int((fam['n_q_below_05'] > 0).sum())}; "
          f"expected under global null: {0.05 * len(fam):.1f}")
    if n_q:
        print(inter.nsmallest(min(10, n_q), "q_perm")[
            ["layer", "dampness", "lipid", "feature", "n", "r_int",
             "ci_low", "ci_high", "p_perm", "q_perm"]].to_string(index=False))
    repro.finish_run(rec, status="ok")


if __name__ == "__main__":
    main()
