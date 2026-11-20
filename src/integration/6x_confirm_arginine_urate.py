"""6x_confirm_arginine_urate.py -- t6/6B: formalise the S-D uric-acid / arginine-axis trio.

Mandate (design note m00241 + data steward handover m00270):
  The pathways x UA family is the largest hit family in the cross-layer scan
  (66/402 at q_perm<0.05), but the strongest trio of named arginine/ornithine
  biosynthesis pathways (ARGSYN-PWY, ARGSYNBSUB-PWY, GLUTORN-PWY) sits BELOW the
  pathway-layer MDE (|r| 0.35-0.36 < 0.4078) and is therefore classified
  "suggestive only" (t19 candidates S-D: |r|=0.3624, verdict borderline ->
  exploratory).  This script re-estimates the trio with the exact scan estimator
  (Blom rank + Age+Gender+BMI residualisation + standardisation, xlayer_engine),
  adds sex-stratified estimates (Age+BMI within stratum), delete-1 jackknife CIs
  (house style, R24.3), a 3x3 grid BH sensitivity, zero-inflation/abundance-rank
  documentation, and the DA cross-check (group-level differential abundance is
  null for the trio, so the UA association is not mediated by group membership).

Outputs (04_integration/confirmed/):
  confirmed_arginine_urate_axis.tsv          9 rows (3 pathways x all/female/male)
  confirmed_arginine_urate_da_crosscheck.tsv 42 DA rows for the trio
Red line (6D): no group-label modelling here beyond reading the existing DA
artifacts; p/q full precision; no causal wording.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]        # src
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "04_integration"))  # xlayer_engine

from utils import io                               # noqa: E402
from utils import paths as P                       # noqa: E402
from utils import repro                            # noqa: E402
import xlayer_engine as X                          # noqa: E402

CONFIRMED = P.out("04_integration", "confirmed")
PAIRS_TSV = P.out("04_integration", "scan", "xlayer_pairs.tsv")
DA_TSV = P.out("02_microbiome", "eda", "da_all_methods.tsv")
CAND_TSV = P.out("04_integration", "candidates", "t19_candidates_integration.tsv")

TRIO_IDS = ["ARGSYN-PWY", "ARGSYNBSUB-PWY", "GLUTORN-PWY"]
TRIO_LABELS = {
    "ARGSYN-PWY": "L-arginine biosynthesis I (via L-ornithine)",
    "ARGSYNBSUB-PWY": "L-arginine biosynthesis II (acetyl cycle)",
    "GLUTORN-PWY": "L-ornithine biosynthesis",
}
N_PERM = 20000
# Verified t6-preparation reference values (xlayer_pairs.tsv rows 17278/17279/17317).
EXPECTED_SCAN_R = {"ARGSYN-PWY": -0.353055, "ARGSYNBSUB-PWY": -0.349725,
                   "GLUTORN-PWY": -0.356924}
EXPECTED_SCAN_Q = {"ARGSYN-PWY": 0.005743, "ARGSYNBSUB-PWY": 0.005025,
                   "GLUTORN-PWY": 0.005025}


def bh_q(pvals):
    """Benjamini-Hochberg q for a 1-D array (manual, dependency-free)."""
    p = np.asarray(pvals, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1.0)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def jk_ci(trio_df, md_sub, y_sub, cov, stratum, rec_note):
    """Delete-1 jackknife percentile CI for the adjusted rank correlation.

    Each fold re-ranks, re-residualises and re-standardises exactly as the
    engine does (house style: percentile-of-fold-estimates; R24.3).
    """
    folds = {pid: [] for pid in TRIO_IDS}
    idx_all = list(trio_df.index)
    for i, drop_id in enumerate(idx_all):
        keep = [s for s in idx_all if s != drop_id]
        Zf = trio_df.loc[keep]
        mdf = md_sub.loc[keep]
        lay = X.Layer(key="trio_jk", label="jk fold", closed=True,
                      n_features_total=3, matrix=Zf, meta={})
        prep = X.prepare_layer(lay, mdf, covariates=cov)
        yf = y_sub.loc[keep].to_numpy(dtype=float)
        Xd = X.design(mdf.loc[Zf.index, list(cov)].to_numpy(dtype=float))
        res = prep.explore(yf, Xd, n_perm=0, seed=0)
        for j, pid in enumerate(TRIO_IDS):
            folds[pid].append(float(res["r"][j]))
    out = {}
    for pid, vals in folds.items():
        lo, hi = np.percentile(vals, [2.5, 97.5])
        out[pid] = (float(lo), float(hi), len(vals))
    return out


def main():
    seed_all = repro.derive_seed("t6b/ua_trio/all")
    seed_f = repro.derive_seed("t6b/ua_trio/female")
    seed_m = repro.derive_seed("t6b/ua_trio/male")
    rec = repro.start_run(
        __file__,
        output_dir=CONFIRMED,
        seeds={"pooled": seed_all, "female": seed_f, "male": seed_m},
        note=("t6/6B S-D trio (ARGSYN/ARGSYNBSUB/GLUTORN x UA): re-estimate with the "
              "scan estimator, sex strata, jackknife CIs; suggestive-only classification"),
    )
    try:
        md = io.read_metadata()
        if md.shape != (122, 65):
            raise AssertionError(f"metadata shape {md.shape} != (122, 65)")
        if int(md["UA"].isna().sum()) != 0:
            raise AssertionError("UA has missing values")
        # The scan's pathway layer matrix is the CLR-transformed full layer
        # (closed relative abundance -> zero replacement delta = 0.65 x layer
        # min positive -> CLR via utils.stats), NOT the raw relative
        # abundances.  Reproduce it exactly with the engine's own loader, then
        # select the trio columns.
        pw_full = X.load_layer("pathways")
        pw = pw_full.matrix
        if pw.shape[1] != 402:
            raise AssertionError(f"CLR pathways layer has {pw.shape[1]} features, expected 402")
        if str(pw_full.meta.get("transform", "")) != "clr":
            raise AssertionError(f"layer transform {pw_full.meta.get('transform')!r} != 'clr'")
        trio_cols = [c for c in pw.columns if c.split(":")[0] in TRIO_IDS]
        if len(trio_cols) != 3:
            raise AssertionError(f"trio columns found: {trio_cols}")
        rec.add_input(PAIRS_TSV, note="scan rows for the trio (r/q references)")
        rec.add_input(DA_TSV, note="group-level DA cross-check source")
        rec.add_input(CAND_TSV, note="t19 S-D candidate row")

        # --- pooled estimate with the exact scan estimator --------------------
        lay = X.Layer(key="pathways_arg_orn", label="arginine/ornithine biosynthesis trio",
                      closed=True, n_features_total=3, matrix=pw[trio_cols], meta={})
        prep = X.prepare_layer(lay, md)
        y = md.loc[pw.index, "UA"].to_numpy(dtype=float)
        Xd = X.design(md.loc[pw.index, list(X.COVARIATES)].to_numpy(dtype=float))
        res = prep.explore(y, Xd, n_perm=N_PERM, seed=seed_all)
        r_all = {pid: float(res["r"][j]) for j, pid in enumerate(TRIO_IDS)}
        p_an_all = X.analytic_p(res["r"], n=res["n"], n_cov=3)
        p_an_all = {pid: float(p_an_all[j]) for j, pid in enumerate(TRIO_IDS)}

        # --- consistency vs the scan artifact ---------------------------------
        pairs = pd.read_csv(PAIRS_TSV, sep="\t")
        scan_rows = pairs[(pairs["clinical"] == "UA") & (pairs["layer"] == "pathways")
                          & (pairs["feature"].str.split(":").str[0].isin(TRIO_IDS))]
        scan_r_map, scan_q_map, scan_p_map = {}, {}, {}
        for pid in TRIO_IDS:
            row = scan_rows[scan_rows["feature"].str.split(":").str[0] == pid]
            if len(row) != 1:
                raise AssertionError(f"scan rows for {pid}: {len(row)}")
            scan_r_map[pid] = float(row["r"].iloc[0])
            scan_q_map[pid] = float(row["q_perm"].iloc[0])
            scan_p_map[pid] = float(row["p_analytic"].iloc[0])
        r_checks = {}
        for pid in TRIO_IDS:
            diff = abs(r_all[pid] - scan_r_map[pid])
            if diff > 1e-6:
                raise AssertionError(f"{pid}: recomputed r {r_all[pid]:.10f} vs scan "
                                     f"{scan_r_map[pid]:.10f} (diff {diff:.2e})")
            r_checks[pid] = diff
        for pid in TRIO_IDS:
            if abs(p_an_all[pid] - scan_p_map[pid]) > 1e-6:
                raise AssertionError(f"{pid}: analytic p mismatch")
            if abs(scan_q_map[pid] - EXPECTED_SCAN_Q[pid]) > 1e-5:
                raise AssertionError(f"{pid}: scan q {scan_q_map[pid]} vs expected "
                                     f"{EXPECTED_SCAN_Q[pid]}")

        # --- jackknife CI (pooled) ---------------------------------------------
        jk_all = jk_ci(pw[trio_cols], md, md.loc[pw.index, "UA"], X.COVARIATES,
                       "all", "pooled delete-1 jackknife")

        # --- sex strata ---------------------------------------------------------
        strata = {}
        for stratum, g in (("female", 0.0), ("male", 1.0)):
            sub = md[md["Gender"] == g]
            Zs = pw.loc[sub.index, trio_cols]
            lay_s = X.Layer(key=f"trio_{stratum}", label=f"trio ({stratum})",
                            closed=True, n_features_total=3, matrix=Zs, meta={})
            cov_s = ("Age", "BMI")
            prep_s = X.prepare_layer(lay_s, sub, covariates=cov_s)
            ys = md.loc[Zs.index, "UA"].to_numpy(dtype=float)
            Xds = X.design(sub.loc[Zs.index, list(cov_s)].to_numpy(dtype=float))
            res_s = prep_s.explore(ys, Xds, n_perm=N_PERM,
                                   seed=seed_f if stratum == "female" else seed_m)
            r_s = {pid: float(res_s["r"][j]) for j, pid in enumerate(TRIO_IDS)}
            pa_s = X.analytic_p(res_s["r"], n=res_s["n"], n_cov=2)
            pa_s = {pid: float(pa_s[j]) for j, pid in enumerate(TRIO_IDS)}
            pp_s = {pid: float(res_s["p_perm"][j]) for j, pid in enumerate(TRIO_IDS)}
            jk_s = jk_ci(Zs, sub, md.loc[Zs.index, "UA"], cov_s, stratum,
                         f"{stratum} delete-1 jackknife")
            strata[stratum] = dict(n=int(res_s["n"]), r=r_s, p_analytic=pa_s,
                                   p_perm=pp_s, jk=jk_s)

        # --- 3x3 grid BH sensitivity -------------------------------------------
        p_grid = ([strata["female"]["p_perm"][pid] for pid in TRIO_IDS]
                  + [strata["male"]["p_perm"][pid] for pid in TRIO_IDS]
                  + [float(scan_rows.set_index(
                      scan_rows["feature"].str.split(":").str[0]).loc[pid, "p_perm"])
                      for pid in TRIO_IDS])
        q_grid = bh_q(p_grid)

        # --- zero inflation / abundance rank ------------------------------------
        # Abundance descriptors must come from the RAW relative-abundance
        # table (row sums 1.0), never from the CLR matrix (whose values are
        # log-scale contrasts, not shares).
        pw_raw = io.pathways_unstratified(min_prevalence=X.PREVALENCE)
        if pw_raw.shape[1] != 402:
            raise AssertionError(f"raw pathways layer has {pw_raw.shape[1]} features")
        if abs(pw_raw.sum(axis=1).min() - 1.0) > 5e-3:
            raise AssertionError("raw pathways rows do not sum to ~1 (not relative abundance)")
        trio_raw_cols = [c for c in pw_raw.columns if c.split(":")[0] in TRIO_IDS]
        zero = {pid: float((pw_raw[c] == 0).mean()) for pid, c in
                zip(TRIO_IDS, trio_raw_cols)}
        med_all = pw_raw.median()
        rank = {pid: int((med_all > med_all[c]).sum()) + 1 for pid, c in
                zip(TRIO_IDS, trio_raw_cols)}
        med_pct = {pid: float(med_all[c] * 100.0) for pid, c in
                   zip(TRIO_IDS, trio_raw_cols)}

        # --- assemble axis table -------------------------------------------------
        q_by_pid = {}
        order = (["female"] * 3 + ["male"] * 3 + ["all"] * 3)
        k = 0
        for stratum in ("female", "male", "all"):
            for pid in TRIO_IDS:
                q_by_pid[(stratum, pid)] = float(q_grid[k])
                k += 1
        rows = []
        for stratum in ("all", "female", "male"):
            for pid in TRIO_IDS:
                if stratum == "all":
                    r, pa, pp = r_all[pid], p_an_all[pid], float(
                        scan_rows.set_index(
                            scan_rows["feature"].str.split(":").str[0]).loc[pid, "p_perm"])
                    n = 122
                    ncov = 3
                    covs = "Age+Gender+BMI"
                    lo, hi, nf = jk_all[pid]
                    rref, qfam = scan_r_map[pid], scan_q_map[pid]
                else:
                    st = strata[stratum]
                    r, pa, pp = st["r"][pid], st["p_analytic"][pid], st["p_perm"][pid]
                    n, ncov, covs = st["n"], 2, "Age+BMI"
                    lo, hi, nf = st["jk"][pid]
                    rref, qfam = np.nan, np.nan
                verdict = ("suggestive only (|r| < pathway-layer MDE 0.4078; "
                           "Discussion only)" if stratum == "all" else
                           "exploratory stratum estimate (underpowered)")
                rows.append({
                    "pathway_id": pid,
                    "feature_id": f"{pid}: {TRIO_LABELS[pid]}",
                    "stratum": stratum,
                    "n": n,
                    "n_covariates": ncov,
                    "covariates": covs,
                    "r_adj": r,
                    "ci_low_jk": lo,
                    "ci_high_jk": hi,
                    "n_jackknife_folds": nf,
                    "p_analytic": pa,
                    "p_perm": pp,
                    "q_bh_grid_3x3": q_by_pid[(stratum, pid)],
                    "r_scan_xlayer_pairs": rref,
                    "r_matches_scan": (bool(abs(r - rref) <= 1e-6)
                                       if stratum == "all" else np.nan),
                    "q_perm_scan_family_UA_x_pathways": qfam,
                    "zero_rate": zero[pid],
                    "n_nonzero": int(round((1.0 - zero[pid]) * 122)) if stratum == "all" else np.nan,
                    "median_share_pct": med_pct[pid],
                    "rank_among_402_by_median": rank[pid],
                    "mde_r_power80_pathways": 0.40781113555922044,
                    "g4_prime_pass": bool(abs(r) >= 0.40781113555922044),
                    "verdict": verdict,
                })
        axis = pd.DataFrame(rows)

        # --- DA cross-check -------------------------------------------------------
        da = pd.read_csv(DA_TSV, sep="\t")
        da_trio = da[da["feature"].str.split(":").str[0].isin(TRIO_IDS)].copy()
        if len(da_trio) != 42:
            raise AssertionError(f"DA trio rows {len(da_trio)} != 42")
        da_trio["nominal_p_hit"] = da_trio["p"] < 0.05
        da_trio["q_sig"] = da_trio["q"] < 0.05
        if bool(da_trio["q_sig"].any()):
            raise AssertionError("DA trio rows contain q<0.05 -- contradicts null-DA cross-check")
        n_nominal = int(da_trio["nominal_p_hit"].sum())
        if n_nominal != 4:
            raise AssertionError(f"nominal DA hits {n_nominal} != 4 (expected: GLUTORN "
                                 "DL_vs_NL unadjusted in ancombc2/maaslin2/aldex2/wilcox_clr)")
        if not bool((da_trio.loc[da_trio["nominal_p_hit"], "contrast"] == "DL_vs_NL").all()):
            raise AssertionError("nominal DA hits outside DL_vs_NL")
        if not bool((da_trio.loc[da_trio["nominal_p_hit"], "adjustment"] == "unadjusted").all()):
            raise AssertionError("nominal DA hits in adjusted rows")

        repro.save_table(axis, "confirmed_arginine_urate_axis.tsv",
                         layer="integration", subdir="confirmed", rec=rec,
                         note="S-D trio all/female/male, scan-estimator recompute + jackknife CI")
        repro.save_table(da_trio, "confirmed_arginine_urate_da_crosscheck.tsv",
                         layer="integration", subdir="confirmed", rec=rec,
                         note="42 DA rows for the trio; nominal hits only unadjusted GLUTORN DL_vs_NL, all q>=0.95")

        print("[6B] pooled r vs scan:", {p: round(r_all[p], 6) for p in TRIO_IDS},
              "max diff", max(r_checks.values()))
        print("[6B] female r:", {p: round(strata['female']['r'][p], 6) for p in TRIO_IDS})
        print("[6B] male r:", {p: round(strata['male']['r'][p], 6) for p in TRIO_IDS})
        print("[6B] jackknife CIs (all):",
              {p: (round(jk_all[p][0], 4), round(jk_all[p][1], 4)) for p in TRIO_IDS})
        print("[6B] median share % (raw rel. abundance):",
              {p: round(med_pct[p], 3) for p in TRIO_IDS},
              "ranks:", rank)
        print("[6B] DA nominal hits:", n_nominal, "min q:",
              da_trio["q"].min())
        repro.finish_run(rec, status="ok")
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(rec, exc)
        raise


if __name__ == "__main__":
    main()
