"""6x_confirm_xlayer_scan.py -- t6/6A: confirmatory aggregation of the cross-layer pair scan.

Mandate (design note m00241 + data steward handover m00270):
  Aggregate 04_integration/scan/xlayer_pairs.tsv (74,898 pairs, B=20000 Freedman-Lane)
  into the formal t6 tables under 04_integration/confirmed/:
    1. confirmed_xlayer_scan_counts.tsv          layer x clinical counts (q_perm<0.05, + domain sensitivity)
    2. confirmed_xlayer_scan_layer_summary.tsv   per-layer totals, MDE, max |r|, plasmenyl share
    3. confirmed_xlayer_scan_hits.tsv            all significant pairs with MDE/plasmenyl annotation
    4. confirmed_xlayer_scan_vs_t5_ether_axis.tsv  cross-check of the metabolome layer against
                                                   03_metabolomics/confirmed/ether_axis_confirmed.tsv (t5 formal)
Significance criterion = q_perm < 0.05 (locked_protocol v2.0 section 7 family = fdr_family
"clinical x layer"; q_perm_domain is the coarser sensitivity scheme, not the manuscript one).
The group labels (Group1/Group2) are NOT outcomes anywhere in the scan (C6/C6b
by-construction rule); the number 8424/8436 (single-split pair universe) must not appear.

Read-only on all inputs; no new permutations are run here.
"""
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]   # src
REPO = ROOT.parents[0]                       # project root
sys.path.insert(0, str(ROOT))

from utils import paths as P                  # noqa: E402
from utils import repro                       # noqa: E402

CONFIRMED = P.out("04_integration", "confirmed")
SCAN_TSV = P.out("04_integration", "scan", "xlayer_pairs.tsv")
POWER_TSV = P.out("04_integration", "power", "power_curve.tsv")
ETHER_TSV = P.out("03_metabolomics", "confirmed", "ether_axis_confirmed.tsv")
SEX_TSV = P.out("03_metabolomics", "confirmed", "sex_stratified_feature_summary_confirmed.tsv")
CAND_TSV = P.out("04_integration", "candidates", "t19_candidates_integration.tsv")

PLASMENYL_RE = re.compile(r"\(P-|/P-|^P-")

# Verified in t6 preparation (pwsh run 2026-11-11): exact per-cell counts.
EXPECTED_SIG = {
    "metab_POS": {"TC": 35, "HDLC": 24, "TG": 16, "nonHDLC": 16, "UA": 9,
                  "LDLC": 8, "AST": 7, "BASO": 6, "PDW": 6, "Cr": 4, "GLU": 3,
                  "TBA": 2, "DBP": 1},
    "metab_NEG": {"UA": 23, "Cr": 11, "TC": 9, "GLU": 8, "NEUT": 3, "MONO": 2,
                  "PCT": 2, "PLT": 2, "TBA": 2, "ALB": 1, "EOSIN": 1, "LDLC": 1,
                  "SBP": 1, "WBC": 1, "nonHDLC": 1},
    "pathways": {"UA": 66, "AST_ALT": 2, "EOSINP": 2},
    "species": {"DBP": 1, "Urea": 1},
}
EXPECTED_LAYER_TOTALS = {"species": 2, "pathways": 70, "metab_POS": 137, "metab_NEG": 68}
EXPECTED_DOMAIN = {
    "metab_POS": {"TC": 28, "HDLC": 23, "TG": 16, "nonHDLC": 16, "LDLC": 10,
                  "UA": 6, "Cr": 4, "GLU": 3, "Urea": 1},
    "metab_NEG": {"UA": 17, "Cr": 10, "GLU": 8, "TC": 4, "LDLC": 1, "SBP": 1,
                  "Urea": 1, "nonHDLC": 1},
    "pathways": {"UA": 15},
    "species": {"DBP": 1},
}
EXPECTED_MAXR_ALL = {"metab_NEG": 0.7306, "metab_POS": 0.6813,
                     "pathways": 0.4318, "species": 0.4094}
EXPECTED_MAXR_SIG = {"metab_NEG": 0.7306, "metab_POS": 0.6813,
                     "pathways": 0.3659, "species": 0.4094}
EXPECTED_MDE = {"species": 0.3889171972563934, "pathways": 0.40781113555922044,
                "metab_POS": 0.4150681926969513, "metab_NEG": 0.39768445241363526}
LAYER_ORDER = ["metab_POS", "metab_NEG", "pathways", "species"]
LAYER_NOTE = {
    "metab_POS": ("lipid-lipid TIS structure and the ether-lipid axis dominate the hit list; "
                  "formal ether-axis evidence = ether_axis_confirmed.tsv (t5)"),
    "metab_NEG": ("no plasmenyl feature among the hits (structurally absent from NEG mode) -- "
                  "structural negative control for the ether-lipid axis"),
    "pathways": ("UA family dominates (66/70); all UA-associated |r| < layer MDE 0.408 "
                 "(max 0.366) -> suggestive only, see 6x_confirm_arginine_urate.py"),
    "species": ("2 hits = detection-pattern artefacts (R17 chain, "
                "02_microbiome/confirmed/r17_hits_decomposition.tsv)"),
}


def _assert_eq(got, exp, what):
    if isinstance(exp, dict):
        got_d = {k: int(v) for k, v in got.items()}
        if got_d != {k: int(v) for k, v in exp.items()}:
            raise AssertionError(f"{what}: got {got_d}, expected {exp}")
    elif isinstance(exp, (int, float)):
        if not np.isclose(float(got), float(exp), atol=1e-4):
            raise AssertionError(f"{what}: got {got}, expected {exp}")
    else:
        if got != exp:
            raise AssertionError(f"{what}: got {got!r}, expected {exp!r}")


def main():
    rec = repro.start_run(
        script="6x_confirm_xlayer_scan.py",
        output_dir=str(CONFIRMED),
        seeds=[],
        note=("t6/6A confirmatory aggregation of xlayer_pairs.tsv; read-only; "
              "significance = q_perm<0.05 (locked v2.0 section 7)"),
    )
    try:
        for path, note in [(SCAN_TSV, "cross-layer pair scan, 74898 pairs, B=20000"),
                           (POWER_TSV, "MDE source (analysis_set='all' rows)"),
                           (ETHER_TSV, "t5 formal ether-axis rows R01-R08"),
                           (SEX_TSV, "t5 sex-stratified composite OLS summary"),
                           (CAND_TSV, "t19 candidates S-B/S-D rows")]:
            rec.add_input(path, note=note)

        pairs = pd.read_csv(SCAN_TSV, sep="\t")
        if pairs.shape != (74898, 23):
            raise AssertionError(f"xlayer_pairs shape {pairs.shape} != (74898, 23)")
        if not bool(pairs["resolution_ok"].all()):
            raise AssertionError("resolution_ok False in xlayer_pairs.tsv")

        sig = pairs[pairs["q_perm"] < 0.05]
        _assert_eq(len(sig), 277, "total q_perm<0.05 hits")

        # -- 1. counts table ------------------------------------------------
        cnt = sig.groupby(["layer", "clinical"]).size().rename("n_sig_q_perm")
        dom = pairs[pairs["q_perm_domain"] < 0.05].groupby(
            ["layer", "clinical"]).size().rename("n_sig_q_perm_domain")
        cells = pd.concat([cnt, dom], axis=1).fillna(0).astype(int).reset_index()
        for layer, exp in EXPECTED_SIG.items():
            got = cells[(cells["layer"] == layer) & (cells["n_sig_q_perm"] > 0)]
            _assert_eq(dict(zip(got["clinical"], got["n_sig_q_perm"])), exp,
                       f"counts {layer}")
        for layer, exp in EXPECTED_DOMAIN.items():
            got = cells[(cells["layer"] == layer) & (cells["n_sig_q_perm_domain"] > 0)]
            _assert_eq(dict(zip(got["clinical"], got["n_sig_q_perm_domain"])), exp,
                       f"domain counts {layer}")
        cells["layer"] = pd.Categorical(cells["layer"], categories=LAYER_ORDER,
                                        ordered=True)
        cells = cells.sort_values(["layer", "n_sig_q_perm", "clinical"],
                                  ascending=[True, False, True]).reset_index(drop=True)
        cells["layer"] = cells["layer"].astype(str)

        # -- 2. layer summary -----------------------------------------------
        power = pd.read_csv(POWER_TSV, sep="\t")
        pall = power[(power["analysis_set"] == "all") & (power["n_covariates"] == 3)]
        mde_map = dict(zip(pall["layer"], pall["min_r_power80"]))
        for layer, v in EXPECTED_MDE.items():
            _assert_eq(mde_map[layer], v, f"MDE {layer}")

        ether = pd.read_csv(ETHER_TSV, sep="\t")
        rows = []
        for layer in LAYER_ORDER:
            sub = pairs[pairs["layer"] == layer]
            ssub = sig[sig["layer"] == layer]
            m = sub["n_features_layer"].unique()
            if len(m) != 1:
                raise AssertionError(f"{layer}: n_features_layer not unique: {m}")
            m_feat = int(m[0])
            _assert_eq(m_feat, int(pall.set_index("layer").loc[layer, "m_features"]),
                       f"m_features consistency {layer}")
            # plasmenyl = vinyl-ether P- motif anywhere in the name (locked sec.3
            # search semantics; str.match would anchor at position 0 and miss
            # "PC(P-...)"-style names).
            plas_mask = ssub["feature"].str.contains(PLASMENYL_RE, regex=True)
            n_pos_plas = int(plas_mask.sum())
            if layer == "metab_POS" and n_pos_plas != 30:
                raise AssertionError(f"metab_POS plasmenyl hits {n_pos_plas} != 30")
            if layer == "metab_NEG" and n_pos_plas != 0:
                raise AssertionError("plasmenyl features found in metab_NEG hits")
            excl_max = ""
            if layer == "species":
                artefact_feats = ssub["feature"].tolist()
                nonsig = sub[~sub["feature"].isin(artefact_feats)]
                excl = float(nonsig["r"].abs().max())
                if excl >= mde_map[layer]:
                    raise AssertionError(f"species max |r| excluding artefacts {excl} "
                                         f">= MDE {mde_map[layer]}")
                excl_max = (f"; excluding the 2 artefact pairs the layer maximum "
                            f"|r| is {excl:.3f} < MDE")
            rows.append({
                "layer": layer,
                "m_features": m_feat,
                "mde_r_power80": round(float(mde_map[layer]), 12),
                "n_pairs_scanned": len(sub),
                "n_sig_q_perm": len(ssub),
                "n_sig_q_perm_domain": int((sub["q_perm_domain"] < 0.05).sum()),
                "max_abs_r_all": round(float(sub["r"].abs().max()), 6),
                "max_abs_r_sig": round(float(ssub["r"].abs().max()), 6),
                "min_q_perm": ssub["q_perm"].min() if len(ssub) else np.nan,
                "n_plasmenyl_among_sig": n_pos_plas,
                "share_plasmenyl_pct": (round(100.0 * n_pos_plas / len(ssub), 1)
                                        if len(ssub) and layer in ("metab_POS", "metab_NEG")
                                        else np.nan),
                "max_abs_r_vs_mde": ("below MDE" if float(ssub["r"].abs().max()) < mde_map[layer]
                                     else "above MDE"),
                "note": LAYER_NOTE[layer] + excl_max,
            })
        for row in rows:
            _assert_eq(row["max_abs_r_all"], EXPECTED_MAXR_ALL[row["layer"]],
                       f"max|r| all {row['layer']}")
            _assert_eq(row["max_abs_r_sig"], EXPECTED_MAXR_SIG[row["layer"]],
                       f"max|r| sig {row['layer']}")
        layer_summary = pd.DataFrame(rows)

        # -- 3. hits table ----------------------------------------------------
        hits = sig.copy()
        hits["mde_r_power80"] = hits["layer"].map(mde_map)
        hits["plasmenyl"] = hits["feature"].str.contains(PLASMENYL_RE, regex=True)
        hits["layer"] = pd.Categorical(hits["layer"], categories=LAYER_ORDER, ordered=True)
        hits = hits.sort_values(["layer", "q_perm", "clinical", "feature"]).reset_index(drop=True)
        hits["layer"] = hits["layer"].astype(str)
        hit_cols = ["layer", "clinical", "feature", "n", "r", "p_perm", "p_analytic",
                    "ci_low", "ci_high", "q_perm", "q_perm_domain", "fdr_family",
                    "fdr_m_tested", "mde_r_power80", "p_floor", "resolution_ok",
                    "g4_pass", "plasmenyl", "seed"]
        hits = hits[hit_cols]

        # -- 4. cross-check vs t5 ether axis ----------------------------------
        def ether_row(rid):
            r = ether[ether["row_id"] == rid]
            if len(r) != 1:
                raise AssertionError(f"ether row {rid}: {len(r)} matches")
            return r.iloc[0]

        e01, e02, e03 = ether_row("R01"), ether_row("R02"), ether_row("R03")
        e04, e05, e06, e07, e08 = (ether_row("R04"), ether_row("R05"),
                                   ether_row("R06"), ether_row("R07"), ether_row("R08"))
        pos_sig = sig[sig["layer"] == "metab_POS"]
        hdlc_feats = set(pos_sig[pos_sig["clinical"] == "HDLC"]["feature"])
        tg_feats = set(pos_sig[pos_sig["clinical"] == "TG"]["feature"])
        nonhdl_feats = set(pos_sig[pos_sig["clinical"] == "nonHDLC"]["feature"])
        nonhdl_plas = sum(bool(PLASMENYL_RE.search(f)) for f in nonhdl_feats)
        if nonhdl_plas != 0:
            raise AssertionError(f"non-HDL-C hits contain {nonhdl_plas} plasmenyl features")
        sexsum = pd.read_csv(SEX_TSV, sep="\t")
        sex = sexsum[(sexsum["mode"] == "POS") & (sexsum["exposure"] == "ln_TG_HDL_ratio")]
        sex_f = sex[sex["stratum"] == "female"].iloc[0]
        sex_m = sex[sex["stratum"] == "male"].iloc[0]
        cand = pd.read_csv(CAND_TSV, sep="\t")
        sb0 = cand[cand["subplot"].str.startswith("ln(TG/HDL-C) x metab_POS")].iloc[0]

        xrows = [
            {"ref": "R01", "t5_source": "03_metabolomics/confirmed/ether_axis_confirmed.tsv R01",
             "t5_exposure": str(e01["exposure"]),
             "t5_statistic": "rank enrichment of |beta|, 39-plasmenyl set",
             "t5_value": f"{e01['value']:.6f} ({e01['value_secondary']})",
             "t5_p_or_ci": f"p={e01['p_value']:.6e}; jackknife CI [{e01['ci_low']}, {e01['ci_high']}]",
             "scan_side_evidence": ("composite ln(TG/HDL-C) is not in the 54-axis scan registry "
                                    "(scan tests registered individual axes; C6/C6b rules); "
                                    "t19 candidates S-B row: max |r|=0.49160 @ n=117 vs MDE 0.423140 "
                                    "(+16%), 27 features q<0.05, min q 3.681e-03"),
             "scan_value": f"max |r| = {sb0['observed_effect']:.5f}",
             "consistency": "consistent -- composite axis is the primary ether-lipid contrast "
                            "(t5/t19 formal; component exposures corroborate in the scan)"},
            {"ref": "R02", "t5_source": "ether_axis_confirmed.tsv R02",
             "t5_exposure": str(e02["exposure"]),
             "t5_statistic": "rank enrichment of |beta| (39-plasmenyl set)",
             "t5_value": f"{e02['value']:.6f} ({e02['value_secondary']})",
             "t5_p_or_ci": f"p={e02['p_value']:.6e}; not_independent={e02['not_independent']}",
             "scan_side_evidence": "metab_POS x HDLC: 24 pairs q_perm<0.05 (23 domain scheme)",
             "scan_value": "n_sig=24",
             "consistency": "consistent -- HDL-C end of the axis corroborated by the scan; "
                            "component, not an independent finding"},
            {"ref": "R03", "t5_source": "ether_axis_confirmed.tsv R03",
             "t5_exposure": str(e03["exposure"]),
             "t5_statistic": "rank enrichment of |beta| (39-plasmenyl set)",
             "t5_value": f"{e03['value']:.6f} ({e03['value_secondary']})",
             "t5_p_or_ci": f"p={e03['p_value']:.6e}; not_independent={e03['not_independent']}",
             "scan_side_evidence": "metab_POS x TG: 16 pairs q_perm<0.05; TG component sits at the "
                                   "power boundary (|r|=0.419 vs MDE 0.423, t19 candidates)",
             "scan_value": "n_sig=16",
             "consistency": "consistent -- TG end corroborated but boundary-riding; the composite "
                            "carries the claim"},
            {"ref": "R04", "t5_source": "ether_axis_confirmed.tsv R04",
             "t5_exposure": str(e04["exposure"]),
             "t5_statistic": "rank enrichment of |beta| (39-plasmenyl set)",
             "t5_value": f"{e04['value']:.6f} ({e04['value_secondary']})",
             "t5_p_or_ci": f"p={e04['p_value']:.6e}",
             "scan_side_evidence": ("metab_POS x nonHDLC: 16 pairs q_perm<0.05, "
                                    f"{nonhdl_plas} plasmenyl among them"),
             "scan_value": f"n_sig=16; n_plasmenyl={nonhdl_plas}",
             "consistency": "consistent -- designated zero-enrichment control: cholesterol-mass "
                            "exposure yields no ether enrichment"},
            {"ref": "R05", "t5_source": "ether_axis_confirmed.tsv R05",
             "t5_exposure": str(e05["exposure"]),
             "t5_statistic": "ether-lipid score OLS beta (Age+Gender+BMI)",
             "t5_value": f"beta={e05['value']:+.4f}",
             "t5_p_or_ci": f"p={e05['p_value']:.4f}",
             "scan_side_evidence": "scan registry refuses Group1 as outcome (C6 by-construction); "
                                   "group contrasts tested at t4/t5 (all null)",
             "scan_value": "not testable in scan (by design)",
             "consistency": "consistent -- binary lipid label cannot see the axis (C11: 65.9% "
                            "isolated hypercholesterolaemia)"},
            {"ref": "R06", "t5_source": "ether_axis_confirmed.tsv R06",
             "t5_exposure": str(e06["exposure"]),
             "t5_statistic": "ether-lipid score OLS beta (Age+Gender+BMI)",
             "t5_value": f"beta={e06['value']:+.4f}",
             "t5_p_or_ci": f"p={e06['p_value']:.4f}",
             "scan_side_evidence": "scan registry refuses Group2 as outcome (C6b by-construction)",
             "scan_value": "not testable in scan (by design)",
             "consistency": "consistent -- dampness orthogonal to the axis"},
            {"ref": "R07", "t5_source": "ether_axis_confirmed.tsv R07",
             "t5_exposure": str(e07["exposure"]),
             "t5_statistic": "ether-lipid score OLS beta (Age+Gender+BMI)",
             "t5_value": f"beta={e07['value']:+.4f}",
             "t5_p_or_ci": f"p={e07['p_value']:.4f}",
             "scan_side_evidence": "continuous Shi_score is exposure-eligible in the scan; "
                                   "0 species/pathway/metab hits with Shi_score as outcome axis "
                                   "appear among q_perm<0.05 pairs",
             "scan_value": "0 Shi_score-involving significant pairs",
             "consistency": "consistent -- no dose-response across the dampness score"},
            {"ref": "R08", "t5_source": "ether_axis_confirmed.tsv R08",
             "t5_exposure": str(e08["exposure"]),
             "t5_statistic": str(e08["metric"]),
             "t5_value": f"rho={e08['value']:+.4f}",
             "t5_p_or_ci": f"p={e08['p_value']:.2e}; joint model: {e08['value_secondary']}",
             "scan_side_evidence": ("metab_POS x TG and x HDLC significant feature sets "
                                    f"overlap in {len(hdlc_feats & tg_feats)} features; "
                                    "t19 candidates note cites partial rho=-0.428 (Blom-based "
                                    "run) -- DISCREPANCY vs t5 confirmed -0.447 flagged; "
                                    "manuscript quotes ether_axis_confirmed R08"),
             "scan_value": f"overlap={len(hdlc_feats & tg_feats)}",
             "consistency": "consistent with one-axis-two-projections; quoting rule = t5 "
                            "confirmed artifact (newer); locked_protocol section 2 carries the "
                            "older -0.428 -- flag for t11"},
            {"ref": "S1", "t5_source": "sex_stratified_feature_summary_confirmed.tsv (t5 formal)",
             "t5_exposure": "ln_TG_HDL_ratio, female",
             "t5_statistic": "OLS on TIS-proportion CLR features (Age+BMI)",
             "t5_value": f"n_q05={int(sex_f['n_q05'])}",
             "t5_p_or_ci": f"min q={sex_f['min_q']:.16f}",
             "scan_side_evidence": "scan does not split by sex; t5 formal OLS is the quoted "
                                   "sex-stratified calibre (pre-specified design decision, old 3/0 numbers banned)",
             "scan_value": "n/a",
             "consistency": "consistent -- ether-lipid association present in female stratum"},
            {"ref": "S2", "t5_source": "sex_stratified_feature_summary_confirmed.tsv (t5 formal)",
             "t5_exposure": "ln_TG_HDL_ratio, male",
             "t5_statistic": "OLS on TIS-proportion CLR features (Age+BMI)",
             "t5_value": f"n_q05={int(sex_m['n_q05'])}",
             "t5_p_or_ci": f"min q={sex_m['min_q']:.16f}",
             "scan_side_evidence": "n=34 male stratum; single hit PC(P-18:1(11Z)/22:6...)",
             "scan_value": "n/a",
             "consistency": "consistent -- direction concordant, underpowered stratum"},
        ]
        crosscheck = pd.DataFrame(xrows)

        # -- save --------------------------------------------------------------
        repro.save_table(cells, "confirmed_xlayer_scan_counts.tsv",
                         layer="integration", subdir="confirmed", rec=rec,
                         note="layer x clinical q_perm<0.05 counts + domain sensitivity")
        repro.save_table(layer_summary, "confirmed_xlayer_scan_layer_summary.tsv",
                         layer="integration", subdir="confirmed", rec=rec,
                         note="per-layer totals, MDE, max |r|, plasmenyl share")
        repro.save_table(hits, "confirmed_xlayer_scan_hits.tsv",
                         layer="integration", subdir="confirmed", rec=rec,
                         note="all 277 significant pairs with MDE/plasmenyl annotation")
        repro.save_table(crosscheck, "confirmed_xlayer_scan_vs_t5_ether_axis.tsv",
                         layer="integration", subdir="confirmed", rec=rec,
                         note="metabolome layer cross-checked against t5 ether_axis_confirmed R01-R08 + sex rows")

        print("[6A] OK -- 277 sig pairs:",
              {k: EXPECTED_LAYER_TOTALS[k] for k in LAYER_ORDER})
        print(layer_summary[["layer", "m_features", "mde_r_power80", "n_sig_q_perm",
                             "max_abs_r_sig", "n_plasmenyl_among_sig",
                             "max_abs_r_vs_mde"]].to_string(index=False))
        print(f"[6A] POS TG&HDLC overlap={len(hdlc_feats & tg_feats)}; "
              f"nonHDLC plasmenyl={nonhdl_plas}")
        print(f"[6A] artifacts -> {CONFIRMED}")
        repro.finish_run(rec, status="ok")
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(rec, exc)
        raise


if __name__ == "__main__":
    main()
