#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""S-A adjudication: is the redundancy index anything more than diversity?

The rubric is explicit (``03_t19_decision_rubric.md``, S-A): a redundancy index
that is merely alpha diversity in disguise cannot carry the story.  The test is
therefore *not* "does redundancy differ between groups" but "does redundancy
carry variance that Shannon/richness do not, after adjustment".

Two redundancy definitions exist in this project and they are **not** the same
estimand:

* ``sum_ratio``  = sum(n_contrib) / sum(n_eff)   -- ratio of totals, used by
  ``99_lead_check_redundancy.py``; range 2.0-4.3.
* ``mean_ratio`` = weighted mean of (n_contrib/n_eff) over pathways -- used by
  ``02_microbiome/eda_05_redundancy.py``; range 0.0005-0.40.

They cannot both be reported as "the" redundancy index, and a reader who sees
one number in the Results and the other in the supplement would rightly object.
This script computes both from the same per-pathway table, shows how far they
diverge, and then runs the decisive test on **each**: partial correlation of
redundancy with Shannon controlling richness (and vice versa), plus the same
controlling Age+Gender+BMI, because the rubric's G3 demands covariate
adjustment.  Whichever definition is chosen, the conclusion must survive it; if
the two definitions disagree about whether independent signal exists, then S-A
is not ready to be a main story and that is itself the adjudication.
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

from utils import io, paths, repro, stats as ustats  # noqa: E402

ALPHA = 0.05


def _partial(x, y, Z):
    """Pearson partial correlation of x,y controlling the columns of Z."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    Z = np.asarray(Z, float)
    Z = np.column_stack([np.ones(len(Z)), Z])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    r, p = sps.pearsonr(rx, ry)
    return float(r), float(p)


def build_redundancy(md: pd.DataFrame) -> pd.DataFrame:
    """Per-sample redundancy under both definitions, from one pathway table."""
    pw = io.pathways_unstratified()
    samp = md.index.intersection(pw.index)
    pw = pw.loc[samp]
    md = md.loc[samp]

    # per-sample: for each pathway, how many species contribute, and how
    # effective that contribution is.  Defined exactly as the two existing
    # scripts do, so the numbers are comparable with what has been reported.
    strata = io.pathways_stratified()
    strata = strata.loc[samp]

    rows = []
    for pid in pw.columns:
        # stratified rows for this pathway carry the contributing species
        pref = str(pid).split(":")[0] + ":"
        cols = [c for c in strata.columns if str(c).startswith(pref)]
        if not cols:
            continue
        block = strata[cols].to_numpy(float)          # samples x contributors
        tot = block.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            prop = np.where(tot[:, None] > 0, block / tot[:, None], 0.0)
            # effective number of contributors (inverse Simpson) and count
            neff = 1.0 / np.where((prop ** 2).sum(axis=1) > 0,
                                  (prop ** 2).sum(axis=1), np.nan)
        ncont = (block > 0).sum(axis=1).astype(float)
        rows.append(pd.DataFrame(dict(
            pathway=str(pid), SampleID=samp, abund=pw[pid].to_numpy(float),
            n_eff=neff, n_contrib=ncont)))

    per = pd.concat(rows, ignore_index=True)
    per = per[per["abund"] > 0]

    def _sums(g):
        return pd.Series(dict(
            cap=g["n_contrib"].sum(),
            eff=g.loc[g["n_eff"].notna(), "n_eff"].sum(),
            n_eff_weighted=float(np.average(
                g.loc[g["n_eff"].notna(), "n_eff"],
                weights=g.loc[g["n_eff"].notna(), "abund"]))
            if g["n_eff"].notna().any() else np.nan))

    agg = per.groupby("SampleID").apply(_sums).reindex(samp)
    agg["sum_ratio"] = agg["cap"] / agg["eff"]

    def _mean_ratio(g):
        ok = g["n_eff"].notna() & (g["n_eff"] > 0)
        if not ok.any():
            return np.nan
        return float(np.average(g.loc[ok, "n_contrib"] / g.loc[ok, "n_eff"],
                                weights=g.loc[ok, "abund"]))
    agg["mean_ratio"] = per.groupby("SampleID").apply(_mean_ratio).reindex(samp)

    sp = io.read_species(min_prevalence=0.10).loc[samp]
    prop = sp.div(sp.sum(axis=1), axis=0)
    agg["shannon"] = -(prop * np.log(prop.where(prop > 0))).sum(axis=1)
    agg["richness"] = (sp > 0).sum(axis=1).astype(float)
    agg["log_richness"] = np.log(agg["richness"])
    for c in ("Age", "Gender", "BMI"):
        agg[c] = md[c].to_numpy(float)
    return agg


def main() -> None:
    rec = repro.start_run(
        script="04_integration/47_redundancy_independence.py",
        output_dir=paths.out(layer="integration", subdir="redundancy"),
        note=("S-A adjudication: both redundancy definitions, partial "
              "correlations vs diversity, covariate-adjusted"))

    md = io.read_metadata()
    d = build_redundancy(md)
    print(f"[S-A] samples={len(d)}")
    for c in ("sum_ratio", "mean_ratio"):
        print(f"  {c:11s} min={d[c].min():.4f} median={d[c].median():.4f} "
              f"max={d[c].max():.4f}")
    # how much do the two definitions agree?
    rho_defs = sps.spearmanr(d["sum_ratio"], d["mean_ratio"])
    print(f"  Spearman(sum_ratio, mean_ratio) = {rho_defs[0]:+.3f} "
          f"(p={rho_defs[1]:.2e})")

    cov3 = d[["Age", "Gender", "BMI"]].to_numpy(float)
    rows = []
    for red in ("sum_ratio", "mean_ratio"):
        for tgt, ctrl, ctrl_label in (
                ("shannon", "richness", "richness"),
                ("richness", "shannon", "shannon"),
                ("shannon", "richness", "+Age+Gender+BMI"),
                ("richness", "shannon", "+Age+Gender+BMI")):
            Z = d[[ctrl]].to_numpy(float)
            if ctrl_label.startswith("+"):
                Z = np.column_stack([Z, cov3])
            r, p = _partial(d[red], d[tgt], Z)
            # bootstrap CI, subject-level resampling (G5-style stability)
            rng = np.random.default_rng(repro.derive_seed(f"sa_{red}_{tgt}_{ctrl_label}"))
            boot = []
            n = len(d)
            for _ in range(1000):
                idx = rng.integers(0, n, n)
                dd = d.iloc[idx]
                Zb = dd[[ctrl]].to_numpy(float)
                if ctrl_label.startswith("+"):
                    Zb = np.column_stack(
                        [Zb, dd[["Age", "Gender", "BMI"]].to_numpy(float)])
                rb, _ = _partial(dd[red], dd[tgt], Zb)
                boot.append(rb)
            boot = np.array(boot)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append(dict(
                redundancy_definition=red, target=tgt,
                controls=ctrl_label, n=n, r_partial=r, p=p,
                ci_low=float(lo), ci_high=float(hi),
                boot_sign_agreement=float(
                    np.mean(np.sign(boot) == np.sign(r))),
                independent_signal=bool(p < ALPHA and lo * hi > 0)))

    out = pd.DataFrame(rows)
    out["q"] = np.nan
    out.loc[:, "q"] = ustats.bh_fdr(out["p"].to_numpy(float))
    out["q"] = ustats.bh_fdr(out["p"].to_numpy(float))

    print("\n[S-A] partial correlations (does redundancy carry anything beyond diversity?)")
    print(out[["redundancy_definition", "target", "controls", "r_partial",
               "ci_low", "ci_high", "p", "q", "boot_sign_agreement",
               "independent_signal"]].to_string(index=False))

    # the decisive question, stated as the rubric asks it: redundancy vs
    # diversity controlling diversity, adjusted
    decisive = out[(out.target == "shannon") & (out.controls == "+Age+Gender+BMI")]
    verdict_rows = []
    for _, r in decisive.iterrows():
        verdict_rows.append(dict(
            redundancy_definition=r["redundancy_definition"],
            r_partial=r["r_partial"], ci_low=r["ci_low"], ci_high=r["ci_high"],
            p=r["p"], q=r["q"], boot_sign_agreement=r["boot_sign_agreement"],
            verdict=("independent of diversity" if r["independent_signal"]
                     else "collinear with diversity -> S-A not eligible")))
    verdict = pd.DataFrame(verdict_rows)
    print("\n[S-A] VERDICT")
    print(verdict.to_string(index=False))
    agree = len(set(verdict["verdict"])) == 1
    print(f"\n[S-A] the two definitions agree: {agree}")
    if not agree:
        print("[S-A] DISAGREEMENT -> the project must pick one definition and "
              "state it; until then S-A cannot pass D1 because its central "
              "quantity is not uniquely defined.")

    ds = pd.DataFrame([dict(
        n_samples=len(d),
        spearman_between_definitions=float(rho_defs[0]),
        definitions_agree=bool(agree),
        verdict_sum_ratio=verdict.loc[
            verdict.redundancy_definition == "sum_ratio", "verdict"].iloc[0],
        verdict_mean_ratio=verdict.loc[
            verdict.redundancy_definition == "mean_ratio", "verdict"].iloc[0],
        note=("S-A requires redundancy to be separable from alpha diversity "
              "after covariate adjustment; this table is the test"))])
    repro.save_table(d, "redundancy_definitions.tsv", layer="integration",
                     subdir="redundancy", rec=rec, index=True,
                     note="per-sample redundancy under both definitions")
    repro.save_table(out, "redundancy_vs_diversity_adjudication.tsv",
                     layer="integration", subdir="redundancy", rec=rec,
                     note="partial correlations, bootstrap CI, BH")
    repro.save_table(ds, "redundancy_verdict.tsv", layer="integration",
                     subdir="redundancy", rec=rec,
                     note="S-A eligibility verdict")
    repro.finish_run(rec, status="ok")


if __name__ == "__main__":
    main()
