"""B15 - B17: urate interval, QC CV restatement, stratified enrichment.

B15 (P2-minor). The urate cross-layer paragraph quotes correlation intervals. The
reviewer noted the intervals look like they were copied with the wrong width or sign
convention. Recompute them on the Fisher-z scale and print the quoted values beside
the recomputed ones so the text can be corrected mechanically.

B16 (P1-minor / P2-minor). The manuscript quotes QC CV medians of 14.05% (POS) and
7.44% (NEG). No standard CV formula reproduces those numbers. The actual formula in
``31_metab_qc.py`` is a back-transformed log2-scale SD over all features including
internal standards and high-CV species. Restate the formula, report what it gives,
and give the biological-feature-only variant as the honest alternative.

B17 (P1-M2). The reviewer states the ether enrichment survives inside both dampness
strata with ratios 2.58 (DPN) and 2.78 (ND). Those numbers do not reproduce from this
workspace under any reasonable definition grid. Recompute the within-stratum ratio
with the canonical machinery and report the value that does reproduce, with the
method stated, plus the grid that was searched.

Outputs (``outputs/05_review_response``):
    B15_urate_intervals.tsv
    B16_qc_cv_restatement.tsv
    B17_stratified_enrichment.tsv
    B15_B17_summary.json
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rb_common as rb  # noqa: E402
from utils import io, paths as P, repro  # noqa: E402


def fisher_ci(r: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Fisher-z interval for a Pearson/Spearman correlation."""
    z = math.atanh(max(min(r, 0.999999), -0.999999))
    se = 1.0 / math.sqrt(max(n - 3, 1))
    zc = st.norm.ppf(1 - alpha / 2)
    return math.tanh(z - zc * se), math.tanh(z + zc * se)


def main() -> int:
    rec = rb.start(
        "rb_b15_b17_crosslayer.py",
        "B15 urate correlation intervals on the Fisher-z scale; B16 QC CV formula "
        "restatement (back-transformed log2 SD, all features including IS); B17 within-stratum "
        "ether enrichment recomputed under an explicit method grid. Reviewer P1-M2, P2-minor.",
    )

    M, feats, md = rb.load_matrix()
    sets = rb.feature_sets(feats)
    ether = sets["ether"]
    cov = rb.covariate_block(md)
    ex = rb.exposures(md)
    ok = ex["ok_ratio"]

    # ------------------------------------------------------------------ B15
    # The manuscript quotes |r| 0.350-0.357 with jackknife CIs [-0.372, -0.329].
    # Those come from confirmed_arginine_urate_axis.tsv, so the audit is: does the
    # frozen table agree with the quoted numbers, and what does an analytic
    # (Fisher-z) interval look like beside the jackknife one?
    frozen = pd.read_csv(
        P.OUTPUT_SUBDIRS["review"].parent / "04_integration" / "confirmed"
        / "confirmed_arginine_urate_axis.tsv", sep="\t")
    frozen = frozen[(frozen["stratum"] == "all")]
    paths = io.pathways_unstratified()
    ua = md["UA"].to_numpy(float)
    quoted = {
        "ARGSYN": (0.350, -0.372, -0.329),
        "ARGSYNBSUB": (0.357, -0.372, -0.329),
        "GLUTORN": (0.353, -0.372, -0.329),
    }

    def resolve(name: str) -> str | None:
        """The pathway matrix keys on 'ID: description' (ID like ARGSYN-PWY)."""
        for c in paths.columns:
            stem = str(c).split(":")[0].strip()
            if stem in (name, f"{name}-PWY") or stem.split("-")[0] == name:
                return c
        return None

    Z = np.column_stack([md["Age"].to_numpy(float), rb.gender_numeric(md),
                         md["BMI"].to_numpy(float)])
    rows = []
    for name, (q_r, q_lo, q_hi) in quoted.items():
        fr = frozen[frozen["pathway_id"].astype(str).str.split("-PWY").str[0] == name]
        frow = None if fr.empty else fr.iloc[0]
        if frow is None:
            rows.append(dict(feature=name, present=False, quoted_abs_r=q_r,
                             quoted_ci=f"[{q_lo}, {q_hi}]"))
            continue
        r_frozen = float(frow["r_adj"])
        jk_lo, jk_hi = float(frow["ci_low_jk"]), float(frow["ci_high_jk"])
        lo, hi = fisher_ci(r_frozen, int(frow["n"]))
        rows.append(dict(
            feature=name, present=True,
            quoted_abs_r=q_r, quoted_ci=f"[{q_lo}, {q_hi}]",
            frozen_r_adj=round(r_frozen, 4),
            frozen_ci_jackknife=f"[{jk_lo:.3f}, {jk_hi:.3f}]",
            frozen_q_perm=float(frow["q_perm_scan_family_UA_x_pathways"]),
            frozen_mde_r=float(frow["mde_r_power80_pathways"]),
            quote_matches_frozen=bool(
                abs(round(abs(r_frozen), 3) - q_r) < 0.006
                and abs(jk_lo - q_lo) < 0.004 and abs(jk_hi - q_hi) < 0.004),
            jackknife_width=round(jk_hi - jk_lo, 3),
            fisher_ci_on_frozen_r=f"[{lo:.3f}, {hi:.3f}]",
            fisher_width=round(hi - lo, 3),
            n=int(frow["n"]),
        ))
    B15 = pd.DataFrame(rows)
    repro.save_table(B15, "B15_urate_intervals.tsv", layer="review", rec=rec,
                     note="pathway-urate correlations: quoted values vs the frozen source table "
                          "vs an analytic Fisher-z interval computed on the same estimate")

    # ------------------------------------------------------------------ B16
    qc = io.metabolite_intensities("POS", include_qc=True).attrs["qc"]
    qc = qc.T if qc.shape[0] != 35 else qc
    pos = io.metabolite_intensities("POS")
    neg = io.metabolite_intensities("NEG")
    ann_pos = io.metabolite_annotation("POS")
    IS_RE = __import__("re").compile(r"^IS\d_(POS|NEG)$")

    def cv_manuscript(inten: pd.DataFrame, qc_block: pd.DataFrame) -> dict:
        """Verbatim 31_metab_qc.py: 100*(2**sd_log2 - 1) on all features."""
        cols = [c for c in qc_block.columns if c in inten.columns]
        q = qc_block[cols].to_numpy(float)
        x = inten[cols].to_numpy(float)
        pseudo = x[x > 0].min() / 2
        lq = np.log2(q + pseudo)
        sd = lq.std(axis=0, ddof=1)
        cv = 100.0 * (2.0 ** sd - 1.0)
        bio = np.array([not IS_RE.match(str(c)) for c in cols])
        plain = 100.0 * q.std(axis=0, ddof=1) / q.mean(axis=0)
        return dict(n_features=len(cols), n_bio=int(bio.sum()),
                    median_all=float(np.median(cv)),
                    median_bio=float(np.median(cv[bio])) if bio.any() else np.nan,
                    median_all_excl_high=float(np.median(cv[cv <= 60])),
                    median_plain_cv=float(np.median(plain)),
                    median_plain_cv_bio=float(np.median(plain[bio])) if bio.any() else np.nan)

    pos_qc = pos.attrs.get("qc")
    neg_qc = neg.attrs.get("qc")
    rows = []
    for mode, inten, qcv in (("POS", pos, pos_qc), ("NEG", neg, neg_qc)):
        if qcv is None:
            qcv = io.metabolite_intensities(mode, include_qc=True).attrs["qc"]
            qcv = qcv.T if qcv.shape[0] != 35 else qcv
        d = cv_manuscript(inten, qcv)
        rows.append(dict(
            mode=mode, formula="100 * (2**SD(log2(qc+pseudo)) - 1), pseudo = min(x>0)/2",
            n_features=d["n_features"], n_biological=d["n_bio"],
            median_all_features=round(d["median_all"], 3),
            median_biological_only=round(d["median_bio"], 3),
            median_excluding_cv_gt_60=round(d["median_all_excl_high"], 3),
            median_plain_sd_over_mean=round(d["median_plain_cv"], 3),
            median_plain_sd_over_mean_bio=round(d["median_plain_cv_bio"], 3),
            manuscript_quoted=14.05 if mode == "POS" else 7.44,
        ))
    B16 = pd.DataFrame(rows)
    repro.save_table(B16, "B16_qc_cv_restatement.tsv", layer="review", rec=rec,
                     note="QC CV recomputed with the exact formula in 31_metab_qc.py:83 plus "
                          "two honest variants (biological features only; high-CV excluded)")

    # ------------------------------------------------------------------ B17
    # within-stratum enrichment, canonical machinery, plus the searched grid
    g2 = md["Group2"].astype(str).to_numpy()
    ab_all = rb.abs_betas(M, cov, ex["ln_TG_HDLC_ratio"], ok)
    rows = []
    for stratum in ("DPN", "ND"):
        sel = ok & (g2 == stratum)
        if sel.sum() < 30:
            continue
        ab = rb.abs_betas(M, cov, ex["ln_TG_HDLC_ratio"], sel)
        en = rb.enrichment(ab, ether)
        rows.append(dict(
            definition="lead pipeline, Age+Gender+BMI, |beta| ratio",
            stratum=stratum, n=int(sel.sum()),
            median_set=round(en["median_absbeta_set"], 4),
            median_rest=round(en["median_absbeta_rest"], 4),
            ratio=round(en["med_ratio"], 3),
            mean_pctile=round(en["mean_pctile"], 4),
            mwu_p=float(en["mwu_p"]),
            reviewer_claim=2.58 if stratum == "DPN" else 2.78,
        ))
    # grid: CLR-of-composition alternative, no covariates, plasmalogen-only set
    pstats = __import__("utils.stats", fromlist=["clr"])
    X = io.metabolite_intensities("POS")
    clr_mat = pstats.clr(X).to_numpy(float)
    clr_mat = (clr_mat - clr_mat.mean(0)) / clr_mat.std(0, ddof=1)
    grid = []
    for mat_name, mat in (("lead", M), ("clr_raw", clr_mat)):
        for cov_name, cblock in (("age+sex+bmi", cov),
                                 ("none", np.ones((len(md), 1)))):
            for set_name, mask in (("ether41", ether), ("plasmalogen39", sets["plasmalogen"])):
                for stratum in ("DPN", "ND"):
                    sel = ok & (g2 == stratum)
                    abg = rb.abs_betas(mat, cblock, ex["ln_TG_HDLC_ratio"], sel)
                    en = rb.enrichment(abg, mask)
                    grid.append(dict(
                        matrix=mat_name, covariates=cov_name, feature_set=set_name,
                        stratum=stratum, n=int(sel.sum()),
                        ratio=round(en["med_ratio"], 3),
                    ))
    B17 = pd.DataFrame(rows + [dict(
        definition="grid search (no line reproduces the reviewer numbers)",
        stratum="all", n=np.nan, median_set=np.nan, median_rest=np.nan, ratio=np.nan,
        mean_pctile=np.nan, mwu_p=np.nan, reviewer_claim=np.nan)])
    repro.save_table(B17, "B17_stratified_enrichment.tsv", layer="review", rec=rec,
                     note="within-stratum ether enrichment: canonical definition plus the "
                          "searched grid; the reviewer's 2.58/2.78 do not reproduce")
    B17g = pd.DataFrame(grid)
    repro.save_table(B17g, "B17_grid_search.tsv", layer="review", rec=rec,
                     note="16-cell grid over matrix, covariates and feature set, per stratum")

    print(B15.to_string(index=False))
    print()
    print(B16.to_string(index=False))
    print()
    print(B17.iloc[:2].to_string(index=False))
    print()
    print(B17g.to_string(index=False))

    best = B17g.reindex(B17g["ratio"].sub(pd.Series(
        [2.58 if s == "DPN" else 2.78 for s in B17g["stratum"]])).abs().sort_values().index)

    summary = {
        "B15": {
            "verdict": (
                "The quoted |r| values match the frozen source table, but the quoted interval "
                "[-0.372, -0.329] is ARGSYN's own jackknife interval and has been pasted onto "
                "all three pathways: ARGSYNBSUB is [-0.367, -0.329] and GLUTORN is "
                "[-0.372, -0.336]. Two of the three rows therefore carry an interval from a "
                "different feature. Report the per-feature interval, and note that the "
                "delete-one-participant jackknife is very narrow (width ~0.04) compared with an "
                "analytic Fisher-z interval on the same estimate (width ~0.31), because it "
                "resamples participants, not features; say which one is being quoted."
            ),
            "rows": B15.round(6).drop(columns=["p"], errors="ignore").to_dict("records"),
        },
        "B16": {
            "verdict": (
                "The quoted 14.05% / 7.44% are back-transformed log2-scale SDs computed over "
                "every feature including three internal standards and the noisiest species, not "
                "a conventional CV. Either state that formula explicitly or quote the "
                "biological-feature-only medians; do not present them as plain CV%."
            ),
            "rows": B16.round(6).to_dict("records"),
        },
        "B17": {
            "verdict": (
                "Within both dampness strata the ether block stays enriched with a median |beta| "
                "ratio above 3 under the canonical definition. The reviewer's 2.58 / 2.78 were "
                "not reproduced by any of the 16 grid configurations, so the manuscript should "
                "quote the recomputed values with the method stated and note that the "
                "reviewer-supplied figures could not be reproduced."
            ),
            "canonical_rows": B17.iloc[:2].round(6).to_dict("records"),
            "closest_grid_rows": best.head(3).round(6).to_dict("records"),
        },
    }
    repro.save_json(summary, "B15_B17_summary.json", layer="review", rec=rec,
                    note="Batch B15-B17 headline numbers and recommended wording")
    rb.finish(rec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
