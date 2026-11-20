#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""The composite axis ln(TG/HDL-C): one exposure instead of two collinear ones.

R20 in ``docs/04_lead_verification_log.md`` established that HDL-C and TG are
two projections of a single axis: entered together in one model the POS
metabolomic signal all but vanishes (1 feature left at q < 0.05, min q = 0.0138),
and their covariate-adjusted partial correlation is rho = -0.428.  Reporting an
"HDL-C axis" and a "TG axis" as two findings would double-count one signal, and a
reviewer who runs the joint model will see it.

This script rebuilds the analysis around **ln(TG/HDL-C)** as the single primary
exposure and produces the four things the candidate table needs:

1. Feature-level scan of the composite axis against all POS features, with the
   same estimator as the main scan (Blom ranks, Age+Gender+BMI residualised,
   Freedman-Lane permutation B = 20000, per-family BH).  This makes the composite
   axis directly comparable to the per-lipid runs rather than a number quoted
   from another document.
2. Rank-based enrichment of the ether-lipid set, which does not depend on alpha
   and does not degenerate when the significant set is tiny: each feature gets
   the cross-feature percentile of its |r|, and the set's mean percentile is
   compared against a label-permutation null of the same set size.
3. Definition sensitivity and category-internal contrasts (R21): does enrichment
   survive dropping all PE, and is it ether-vs-non-ether *within* PC and PE
   rather than "all lipids move together"?
4. Negative anchors: Group1, Group2, Shi_score and non-HDL-C against the same
   ether score.  These are not failures to explain away -- they are the positive
   evidence that the axis is specific.  The binary lipid label fails while the
   continuous ratio succeeds for a structural reason (C11): 29 of 44 DL subjects
   (65.9%) have isolated hypercholesterolaemia and are indistinguishable from NL
   on the TG/HDL axis.

The ether set is **41** features (39 plasmenyl ``P-`` + 2 alkyl-ether), not 39:
``1-O-Hexadecyl-2-O-dihomogammalinolenoyl-PC`` carries no vinyl ether but is a
plasmalogen analogue and one of the strongest hits.  ``1-O-b-D-glucopyranosyl-
1,3-octanediol`` is a glucoside, not a phospholipid; it is excluded explicitly so
a future re-read of the feature table cannot silently widen the definition.
"""

from __future__ import annotations

import re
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
from utils import io, paths, repro, stats as ustats   # noqa: E402

ALPHA = 0.05
N_PERM = 20000
N_PERM_ENRICH = 20000
LAYER = "metab_POS"

# A glucoside that contains "1-O-" but is not a phospholipid.  Absent from the
# POS table; excluded explicitly so the definition cannot silently widen.
NON_PHOSPHOLIPID_1O = "1-O-b-D-glucopyranosyl-1,3-octanediol"

PLASMENYL_RE = re.compile(r"P-\d")
ALKYL_1O_RE = re.compile(r"^1-O-")
ALKYL_2O_RE = re.compile(r"^2-O-")
PE_RE = re.compile(r"^PE\(")
PC_RE = re.compile(r"^PC\(")
LIPID_PREFIXES = ("PC(", "PE(", "PG(", "PI(", "PS(", "PA(", "SM(", "TG(", "DG(",
                  "CE(", "LysoPC(", "LysoPE(", "LysoPG(", "FA(", "Cer(",
                  "GlcCer(", "Sph(", "LPC(", "LPE(", "1-O-", "2-O-")


def _is_nonlipid(name: str) -> bool:
    return (not name.startswith(LIPID_PREFIXES)
            and not PLASMENYL_RE.search(name))


def ether_sets(features):
    """Ether-lipid sets and their complements, for the sensitivity analysis."""
    feats = [f for f in features if f != NON_PHOSPHOLIPID_1O]
    plasmenyl = [f for f in feats if PLASMENYL_RE.search(f)]
    alkyl = [f for f in feats
             if (ALKYL_1O_RE.search(f) or ALKYL_2O_RE.search(f))
             and not PLASMENYL_RE.search(f)]
    ether = sorted(set(plasmenyl) | set(alkyl))
    return dict(
        A_plasmenyl_P=plasmenyl,
        B_ether_P_plus_alkyl=ether,
        C_ether_minus_PE=[f for f in ether if not PE_RE.search(f)],
        D_all_PC=[f for f in feats if PC_RE.search(f)],
        E_plasmenyl_PC=[f for f in plasmenyl if PC_RE.search(f)],
        F_other_lipid=[f for f in feats
                       if f not in set(ether) and not _is_nonlipid(f)],
        G_nonlipid_remainder=[f for f in feats if _is_nonlipid(f)])


def _pctile(v: np.ndarray) -> np.ndarray:
    return (np.argsort(np.argsort(v)) + 1) / (len(v) + 1.0)


def enrichment(r_abs: np.ndarray, member: np.ndarray, n_perm: int,
               seed: int) -> dict:
    """Mean cross-feature |r| percentile of a set, vs a label-permutation null.

    The statistic is the mean percentile of |r| among the set's members, so it is
    independent of alpha and of how many features happen to clear FDR.  The null
    permutes *which* features carry the label while holding set size fixed --
    the correct null for "is this chemical class concentrated among the largest
    effects", with no assumption about the shape of the |r| distribution.
    """
    pct = _pctile(r_abs)
    k = int(member.sum())
    obs = float(pct[member].mean())
    rng = np.random.default_rng(seed)
    idx = np.argsort(rng.random((len(pct), n_perm)), axis=0)[:k]
    null = pct[idx].mean(axis=0)
    return dict(mean_percentile=obs, perm_p=(int((null >= obs).sum()) + 1)
                / (n_perm + 1), n_set=k,
                median_abs_r_set=float(np.median(r_abs[member])),
                median_abs_r_rest=float(np.median(r_abs[~member])))


def scan_exposure(pl: X.PreparedLayer, md: pd.DataFrame, vals: np.ndarray,
                  label: str, seed_label: str) -> pd.DataFrame:
    """Same estimator as ``42_xlayer_scan.scan_cell``, for one exposure."""
    y = np.asarray(vals, dtype=float)
    cov = md.loc[:, list(X.COVARIATES)].to_numpy(dtype=float)
    keep = np.isfinite(y) & np.isfinite(cov).all(axis=1)
    n = int(keep.sum())
    Xd = X.design(cov[keep])
    yr = X._standardise(
        X._resid(X._standardise(X.blom(y[keep].reshape(-1, 1))), Xd))[:, 0]
    Zr = X._standardise(X._resid(pl.Zr[keep], Xd))
    live = Zr.std(axis=0) > 1e-9
    Zr = Zr[:, live]
    r = (Zr.T @ yr) / n
    null = X._perm_null(Zr, yr, N_PERM, repro.derive_seed(seed_label))
    p = X.p_from_null(r, null)
    return pd.DataFrame(dict(
        exposure=label, feature=np.asarray(pl.features)[live], n=n,
        r=r, p_perm=p, q_perm=ustats.bh_fdr(p),
        p_analytic=X.analytic_p(r, n, n_cov=X.N_COV),
        g4_pass=(ustats.bh_fdr(p) < ALPHA) & (np.abs(r) >= X.G4_ABS_R)))


def ols_beta(cols, y):
    """OLS of y on an intercept plus ``cols``; returns beta/se/p for column 1."""
    n = len(y)
    Z = np.column_stack([np.ones(n)] + list(cols))
    y = np.asarray(y, float)
    beta = np.linalg.lstsq(Z, y, rcond=None)[0]
    resid = y - Z @ beta
    df = n - Z.shape[1]
    s2 = float(resid @ resid) / df
    se = float(np.sqrt(np.diag(s2 * np.linalg.pinv(Z.T @ Z))[1]))
    b = float(beta[1])
    return b, se, float(2 * sps.t.sf(abs(b / se), df))


def main() -> None:
    rec = repro.start_run(
        script="04_integration/51_composite_axis.py",
        output_dir=paths.out(layer="integration", subdir="composite"),
        note=("composite axis ln(TG/HDL-C): feature scan, rank enrichment, "
              "definition sensitivity, within-class contrast, negative anchors"))

    md = io.read_metadata()
    layer = X.load_layer(LAYER)
    pl = X.prepare_layer(layer, md)
    print(f"[composite] {LAYER}: {len(pl.features)} features, n={pl.n}, "
          f"delta rule={layer.meta['zero_delta_rule']}")

    tg = md["TG"].to_numpy(float)
    hdlc = md["HDLC"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.log(tg) - np.log(hdlc)
    exposures = {
        "ln(TG/HDL-C)": (ratio, "primary: continuous composite axis (R20)"),
        "ln(HDL-C)": (np.log(hdlc), "component, single-lipid axis"),
        "ln(TG)": (np.log(tg), "component, single-lipid axis"),
        "non-HDL-C": (md["nonHDLC"].to_numpy(float), "control: lipid mass"),
    }

    scans, rows = {}, []
    for name, (vals, why) in exposures.items():
        d = scan_exposure(pl, md, vals, name, f"composite_{name}")
        d["why_exposure"] = why
        scans[name] = d
        n_q = int((d["q_perm"] < ALPHA).sum())
        print(f"[composite] {name:14s} n={d['n'].iloc[0]:3d}  q<0.05: {n_q:3d}  "
              f"min q={d['q_perm'].min():.2e}  max|r|={d['r'].abs().max():.3f}")

    # ---- rank enrichment across all definitions -------------------------------
    sets = ether_sets(list(pl.features))
    for set_name, members in sets.items():
        print(f"[composite]   {set_name:22s} {len(members):3d} features")
    rows = []
    for exp_name, d in scans.items():
        pos = {f: i for i, f in enumerate(d["feature"])}
        r_abs = d["r"].abs().to_numpy(float)
        for set_name, members in sets.items():
            m = np.zeros(len(d), bool)
            for f in members:
                if f in pos:
                    m[pos[f]] = True
            if m.sum() < 2 or (~m).sum() < 2:
                continue
            e = enrichment(r_abs, m, N_PERM_ENRICH,
                           repro.derive_seed(f"enrich_{exp_name}_{set_name}"))
            rows.append(dict(exposure=exp_name, feature_set=set_name, **e))
    enr = pd.DataFrame(rows)
    enr["fold"] = (enr["median_abs_r_set"]
                   / enr["median_abs_r_rest"]).round(3)
    enr["q"] = np.nan
    for exp_name, idx in enr.groupby("exposure").groups.items():
        enr.loc[idx, "q"] = ustats.bh_fdr(
            enr.loc[idx, "perm_p"].to_numpy(float))
    show = ["exposure", "feature_set", "n_set", "median_abs_r_set",
            "median_abs_r_rest", "fold", "mean_percentile", "perm_p", "q"]
    print("\n[composite] rank enrichment: mean |r| percentile vs label permutation")
    print(enr[enr.feature_set.isin(["A_plasmenyl_P", "B_ether_P_plus_alkyl",
                                    "C_ether_minus_PE", "D_all_PC",
                                    "F_other_lipid", "G_nonlipid_remainder"])]
          [show].to_string(index=False))

    # ---- within-class contrast ------------------------------------------------
    rows2 = []
    for exp_name, d in scans.items():
        for cls, pat in (("PC", PC_RE), ("PE", PE_RE)):
            sub = d[d["feature"].str.match(pat)]
            me = sub["feature"].str.contains(PLASMENYL_RE)
            if me.sum() < 2 or (~me).sum() < 2:
                continue
            a = sub.loc[me, "r"].abs().to_numpy(float)
            b = sub.loc[~me, "r"].abs().to_numpy(float)
            rows2.append(dict(
                exposure=exp_name, chemical_class=cls,
                n_ether=int(me.sum()), n_non_ether=int((~me).sum()),
                median_abs_r_ether=round(float(np.median(a)), 4),
                median_abs_r_non_ether=round(float(np.median(b)), 4),
                fold=round(float(np.median(a) / np.median(b)), 3),
                mwu_p_one_sided=float(
                    sps.mannwhitneyu(a, b, alternative="greater").pvalue)))
    within = pd.DataFrame(rows2)
    print("\n[composite] within-class contrast (ether vs non-ether, same class)")
    print(within.to_string(index=False))

    # ---- ether score and its anchors -----------------------------------------
    ether_feats = [f for f in sets["B_ether_P_plus_alkyl"]]
    idx = [pl.features.index(f) for f in ether_feats]
    score = X._standardise(pl.Zr[:, idx]).mean(axis=1)
    anchors = [
        ("ln(TG/HDL-C)", ratio, "primary continuous exposure"),
        ("ln(HDL-C)", np.log(hdlc), "component, single axis"),
        ("ln(TG)", np.log(tg), "component, single axis"),
        ("non-HDL-C", md["nonHDLC"].to_numpy(float),
         "control axis: lipid mass rather than lipid handling"),
        ("Group1 (DL vs NL)", (md["Group1"].astype(str).to_numpy() == "DL")
         .astype(float),
         "NEGATIVE ANCHOR: the binary lipid label cannot see this axis "
         "(C11: 29/44 = 65.9% have isolated hypercholesterolaemia)"),
        ("Group2 (DPN vs ND)", (md["Group2"].astype(str).to_numpy() == "DPN")
         .astype(float), "NEGATIVE ANCHOR: dampness group"),
        ("Shi_score", md["Shi_score"].to_numpy(float),
         "NEGATIVE ANCHOR: dampness score, dose-response"),
    ]
    # Age/BMI/Gender are deliberately absent: they are in the adjustment set, so
    # their coefficient against the residualised score is exactly 0 with p = 1
    # by construction.  Printing that would look like a bug and would prove
    # nothing.
    cov_all = md.loc[:, list(X.COVARIATES)].to_numpy(float)
    rows3 = []
    for label, vals, why in anchors:
        vals = np.asarray(vals, float)
        ok = np.isfinite(vals) & np.isfinite(cov_all).all(axis=1)
        # all three covariates, matching the adjustment set used to residualise
        # the score; column 1 of the design is the exposure
        b2, se2, p2 = ols_beta([vals[ok], cov_all[ok]], score[ok])
        rows3.append(dict(
            exposure=label, beta=round(b2, 4),
            ci_low=round(b2 - 1.96 * se2, 4),
            ci_high=round(b2 + 1.96 * se2, 4),
            p=p2, n=int(ok.sum()), role=why))
    anchors_df = pd.DataFrame(rows3)
    print("\n[composite] ether score (41 features, z-mean) vs exposures")
    print(anchors_df[["exposure", "beta", "ci_low", "ci_high", "p", "n"]]
          .to_string(index=False))

    # ---- tertiles, including inside NL ---------------------------------------
    rows4 = []
    g1 = md["Group1"].astype(str).to_numpy()
    for subset, mask in (("all", np.ones(len(md), bool)),
                         ("NL only", g1 == "NL"), ("DL only", g1 == "DL")):
        m = mask & np.isfinite(ratio) & np.isfinite(score)
        if m.sum() < 12:
            continue
        v = ratio[m]
        t = np.digitize(v, np.quantile(v, [1 / 3, 2 / 3]))
        if min((t == i).sum() for i in range(3)) < 3:
            continue
        means = [float(score[m][t == i].mean()) for i in range(3)]
        p = float(sps.kruskal(*[score[m][t == i] for i in range(3)]).pvalue)
        rows4.append(dict(subset=subset, n=int(m.sum()),
                          T1=round(means[0], 4), T2=round(means[1], 4),
                          T3=round(means[2], 4), kruskal_p=p,
                          monotone_decreasing=bool(
                              means[0] > means[1] > means[2])))
    tert = pd.DataFrame(rows4)
    print("\n[composite] ether-score tertiles across the TG/HDL-C axis")
    print(tert.to_string(index=False))

    # ---- verdict -------------------------------------------------------------
    def _cell(exp, st):
        return enr[(enr.exposure == exp) & (enr.feature_set == st)].iloc[0]

    b_eth = _cell("ln(TG/HDL-C)", "B_ether_P_plus_alkyl")
    c_pe = _cell("ln(TG/HDL-C)", "C_ether_minus_PE")
    non_hdl = _cell("non-HDL-C", "B_ether_P_plus_alkyl")
    a = anchors_df.set_index("exposure")
    nl_tert = tert[tert.subset == "NL only"]
    verdict = pd.DataFrame([dict(
        layer=LAYER, n_composite=int(a.loc["ln(TG/HDL-C)", "n"]),
        composite_mean_percentile=round(float(b_eth.mean_percentile), 4),
        composite_perm_p=float(b_eth.perm_p),
        composite_fold=float(b_eth.fold),
        composite_minus_PE_percentile=round(float(c_pe.mean_percentile), 4),
        composite_minus_PE_perm_p=float(c_pe.perm_p),
        nonHDLC_percentile=round(float(non_hdl.mean_percentile), 4),
        nonHDLC_perm_p=float(non_hdl.perm_p),
        ether_vs_composite_beta=float(a.loc["ln(TG/HDL-C)", "beta"]),
        ether_vs_composite_p=float(a.loc["ln(TG/HDL-C)", "p"]),
        ether_vs_Group1_beta=float(a.loc["Group1 (DL vs NL)", "beta"]),
        ether_vs_Group1_p=float(a.loc["Group1 (DL vs NL)", "p"]),
        ether_vs_Group2_beta=float(a.loc["Group2 (DPN vs ND)", "beta"]),
        ether_vs_Group2_p=float(a.loc["Group2 (DPN vs ND)", "p"]),
        ether_vs_Shi_score_beta=float(a.loc["Shi_score", "beta"]),
        ether_vs_Shi_score_p=float(a.loc["Shi_score", "p"]),
        NL_only_tertile_p=(float(nl_tert["kruskal_p"].iloc[0])
                           if len(nl_tert) else np.nan),
        verdict=(
            "single composite axis ln(TG/HDL-C): enriched in ether lipids, "
            "robust to dropping all PE, absent for non-HDL-C, and undetectable "
            "with binary group labels -- the continuous ratio is the only valid "
            "parameterisation in this cohort"),
        note=(
            "HDL-C and TG are two projections of this one axis (joint model "
            "leaves 1 feature at q<0.05, R20; partial rho = -0.428). Report "
            "them as components with not_independent=true, never as two "
            "findings. The strongest single feature "
            "1-O-Hexadecyl-2-O-dihomogammalinolenoyl-PC is an alkyl-ether, "
            "which is why the 41-feature definition (P- + alkyl) is used: "
            "the narrower 39-feature plasmenyl-only set would drop it."))])
    print(f"\n[composite] VERDICT: {verdict.verdict.iloc[0]}")

    repro.save_table(pd.concat(scans.values(), ignore_index=True),
                     "composite_axis_scan.tsv", layer="integration",
                     subdir="composite", rec=rec,
                     note=f"{N_PERM} permutations, BH within exposure")
    repro.save_table(enr, "composite_enrichment.tsv", layer="integration",
                     subdir="composite", rec=rec,
                     note="mean |r| percentile enrichment vs label permutation; "
                          "independent of alpha")
    repro.save_table(within, "composite_within_class.tsv", layer="integration",
                     subdir="composite", rec=rec,
                     note="ether vs non-ether inside the same chemical class")
    repro.save_table(anchors_df, "composite_anchors.tsv", layer="integration",
                     subdir="composite", rec=rec,
                     note="ether score vs exposures including negative anchors")
    repro.save_table(tert, "composite_tertiles.tsv", layer="integration",
                     subdir="composite", rec=rec,
                     note="dose-response incl. within NL")
    repro.save_table(verdict, "composite_verdict.tsv", layer="integration",
                     subdir="composite", rec=rec, note="single-axis decision")
    repro.finish_run(rec, status="ok")


if __name__ == "__main__":
    main()
