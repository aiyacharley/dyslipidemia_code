#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Are the HDL-C and TG plasmalogen axes one axis or two?

R19 established that the two lipid axes are not equally robust (HDLC 10/10
across robustness configurations, TG 9/10).  Before writing "two findings" into
the Results -- or drawing two arrows in Figure 3B -- we have to know whether they
are the same axis seen twice.  They very plausibly are: HDL-C and TG are
strongly inversely related in this cohort (Spearman rho = -0.495, Pearson on the
log scale -0.523), and the significant feature sets overlap.

The question is therefore a partial-correlation question, not a
"does each associate with phospholipids" question:

* ``r(TG, feature | HDLC)``  and  ``r(HDLC, feature | TG)``
* and the same pair of partials for the *plasmalogen subset*, which is where
  the story lives.

If both partials stay strong, the two axes are separable and the paper can
report two findings.  If one collapses when the other is held, they are the same
axis and the honest phrasing is "HDL-C and TG couple to the plasmalogen pool
from opposite ends of one axis" -- one finding, not two.  The decision changes
the Results structure, so it is made here with numbers rather than prose.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve()
for _p in (_HERE.parents[1], _HERE.parents[1] / "01_phenotype"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import xlayer_engine as X                            # noqa: E402
from utils import io, paths, repro, stats as ustats  # noqa: E402

ALPHA = 0.05
N_PERM = 20000
PLAS_RE = re.compile(r"P-\d")


def _blom(v):
    from scipy import stats as sps
    v = np.asarray(v, float)
    m = len(v)
    r = np.argsort(np.argsort(v)) + 1
    return sps.norm.ppf((r - 0.375) / (m + 0.25))


def _resid(M, Z):
    M = np.asarray(M, float)
    return M - Z @ np.linalg.lstsq(Z, M, rcond=None)[0]


def _std(A):
    A = np.asarray(A, float)
    A = A - A.mean(axis=0, keepdims=True)
    sd = A.std(axis=0, keepdims=True)
    return np.nan_to_num(A / np.where(sd > 0, sd, 1.0))


def partial_scan(md, pl, raw_feats, control, target):
    """Correlate ``target`` with every feature while holding ``control``.

    Both the target and the control enter as Blom ranks, both are residualised
    on Age+Gender+BMI *and* on each other's rank, so the resulting coefficient
    is a rank partial correlation with the same estimator the main scan uses.
    """
    cov = md.loc[:, list(X.COVARIATES)].to_numpy(float)
    y_t = _blom(md[target].to_numpy(float))
    y_c = _blom(md[control].to_numpy(float))
    ok = (np.isfinite(md[target].to_numpy(float))
          & np.isfinite(md[control].to_numpy(float)))
    Z = np.column_stack([X.design(cov), y_c])[ok]
    # residualise the target on covariates + control rank
    t_r = _std(_resid(y_t[ok].reshape(-1, 1), Z))[:, 0]
    F = _std(_resid(pl.Zr[ok], Z))
    live = F.std(axis=0) > 1e-9
    r = (F[:, live].T @ t_r) / int(ok.sum())
    null = X._perm_null(F[:, live], t_r, N_PERM,
                        repro.derive_seed(f"partial_{target}_{control}"))
    p = X.p_from_null(r, null)
    return pd.DataFrame(dict(feature=np.array(pl.features)[live], r=r,
                             p_perm=p, n=int(ok.sum())))


def main() -> None:
    rec = repro.start_run(
        script="04_integration/50_axis_independence.py",
        output_dir=paths.out(layer="integration", subdir="axes"),
        note=("HDLC vs TG plasmalogen axes: partial correlations holding the "
              "other lipid, to decide one axis or two"))

    md = io.read_metadata()
    pl = X.prepare_layer(X.load_layer("metab_POS"), md)

    out = {}
    for target, control in (("TG", "HDLC"), ("HDLC", "TG")):
        d = partial_scan(md, pl, pl.features, control, target)
        d["target"], d["control"] = target, control
        d["q_perm"] = ustats.bh_fdr(d["p_perm"].to_numpy(float))
        d["plasmalogen"] = d["feature"].str.contains(PLAS_RE, regex=True)
        out[f"{target}|{control}"] = d
        sig = d[d["q_perm"] < ALPHA]
        print(f"\n[{target} | {control}] n={d['n'].iloc[0]} "
              f"q<0.05: {len(sig)}  plasmalogen in sig: {int(sig['plasmalogen'].sum())}")
        if len(sig):
            print(sig.nsmallest(5, "q_perm")[
                ["feature", "r", "p_perm", "q_perm"]].to_string(index=False))

    both = pd.concat(out.values(), ignore_index=True)

    # direct comparison of the two axes on the shared feature set
    wide = both.pivot_table(index="feature", columns="target", values="r")
    wide = wide.dropna()
    corr_axes = np.corrcoef(wide["TG"], wide["HDLC"])[0, 1]
    print(f"\n[axes] correlation between the two partial-r profiles over "
          f"{len(wide)} features: r={corr_axes:+.3f}")

    # overlap of the significant sets
    ph = set(pd.concat([out["HDLC|TG"]]).query("q_perm < @ALPHA")["feature"])
    pt = set(pd.concat([out["TG|HDLC"]]).query("q_perm < @ALPHA")["feature"])
    print(f"[axes] significant after holding the other lipid: "
          f"HDLC-only={len(ph)}, TG-only={len(pt)}, shared={len(ph & pt)}")

    # region-level summary: plasmalogen vs diacyl, by layer
    rows = []
    for key, d in out.items():
        for is_p, lab in ((True, "plasmalogen"), (False, "diacyl_other")):
            sub = d[d["plasmalogen"] == is_p]
            if sub.empty:
                continue
            rows.append(dict(
                target=d["target"].iloc[0], control=d["control"].iloc[0],
                feature_class=lab, n_features=len(sub),
                n_q_below_05=int((sub["q_perm"] < ALPHA).sum()),
                median_r=float(sub["r"].median()),
                max_abs_r=float(sub["r"].abs().max()),
                min_q=float(sub["q_perm"].min())))
    summ = pd.DataFrame(rows)
    print("\n[axes] region-level summary")
    print(summ.to_string(index=False))

    # the decision
    hdlc_only_strong = int((summ.query("target=='HDLC' and feature_class=='plasmalogen'")
                            ["n_q_below_05"].iloc[0]) if len(summ.query(
        "target=='HDLC' and feature_class=='plasmalogen'")) else 0)
    tg_only_strong = int((summ.query("target=='TG' and feature_class=='plasmalogen'")
                          ["n_q_below_05"].iloc[0]) if len(summ.query(
        "target=='TG' and feature_class=='plasmalogen'")) else 0)
    if hdlc_only_strong >= 5 and tg_only_strong >= 5:
        verdict = "two separable axes"
        guidance = ("report both directions as independent associations, but "
                    "state that they are coupled through the strong HDL-C/TG "
                    "inverse relationship (rho=-0.50)")
    elif hdlc_only_strong >= 5 or tg_only_strong >= 5:
        verdict = "one axis, reported from the stronger end"
        guidance = ("report a single plasmalogen axis anchored on whichever "
                    "lipid survives holding the other; do not double-count")
    else:
        verdict = "neither axis survives holding the other"
        guidance = ("report the plasmalogen association as a joint effect of "
                    "the HDL-C/TG axis and drop the two-finding framing")

    decision = pd.DataFrame([dict(
        n=122, corr_between_partial_profiles=float(corr_axes),
        sig_HDLC_holding_TG=len(ph), sig_TG_holding_HDLC=len(pt),
        shared_significant=len(ph & pt),
        plasmalogen_sig_HDLC_holding_TG=hdlc_only_strong,
        plasmalogen_sig_TG_holding_HDLC=tg_only_strong,
        hdlc_tg_zero_order_spearman=-0.4948,
        verdict=verdict, guidance=guidance)])
    print(f"\n[axes] VERDICT: {verdict}")
    print(f"[axes] {guidance}")

    repro.save_table(both, "axis_partial_correlations.tsv", layer="integration",
                     subdir="axes", rec=rec,
                     note="r(feature ~ target | other lipid, Age+Gender+BMI)")
    repro.save_table(summ, "axis_region_summary.tsv", layer="integration",
                     subdir="axes", rec=rec,
                     note="plasmalogen vs diacyl, per axis")
    repro.save_table(decision, "axis_decision.tsv", layer="integration",
                     subdir="axes", rec=rec,
                     note="one axis or two -- drives Results/Figure 3B structure")
    repro.finish_run(rec, status="ok")


if __name__ == "__main__":
    main()
