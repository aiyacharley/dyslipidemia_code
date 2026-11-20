#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""t3-C / 32_conf_psm_iptw.py -- propensity-score sensitivity analyses (C1: the ONLY
permitted use; these are never the main analysis).

Contents
--------
PS model       : DL ~ Age + BMI + male  (deterministic IRLS logistic regression;
                 no random component).  Reports original-scale log-odds/OR.
PSM            : 1:1 no-replacement greedy nearest-neighbour matching on logit(PS),
                 treated order = descending PS, caliper = 0.2 x SD(logit PS) over
                 all 122 subjects (Austin 2011 convention).  Reports matched balance
                 (SMD before/after for all registry variables), matched effects for
                 AST/ALT/AST_ALT (paired mean ln-difference, paired t + Wilcoxon),
                 unmatched DL subjects with nearest-control distances, and common
                 support diagnostics.
IPTW           : stabilized IPW (sw_DL = p/ps, sw_NL = (1-p)/(1-ps), p = 44/122);
                 weighted mean ln-difference with survey-style robust SE
                 (ESS per group reported); weighted SMD balance table.

Outputs (outputs/01_phenotype/confirmed/)
--------------------------------------------
ps_model_summary.tsv       PS logistic coefficients (original scale)
ps_diagnostics.json        caliper, common support, PS ranges, weight extremes
psm_smd_before_after.tsv   SMD full sample vs matched sample (all registry vars)
psm_matched_effects.tsv    matched paired effects vs the frozen main ln caliber
psm_unmatched.tsv          unmatched DL subjects (transparency)
iptw_effects.tsv           IPTW effects vs the frozen main ln caliber
iptw_balance.tsv           weighted SMD balance (smd_balance_table)

Notes: matching on Gender is mandated (C3/C12 -- Gender is the dominant
confounder), so DL males can only be retained up to the 11 available NL males;
unmatched DL subjects are reported, never silently dropped.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "utils"))

from utils import io, paths, repro  # noqa: E402
from utils import stats as S  # noqa: E402
import eda_vars as E  # noqa: E402

EDA = paths.out("01_phenotype", "eda")
OUT = paths.out("01_phenotype", "confirmed")
OUT.mkdir(parents=True, exist_ok=True)

SEED = repro.BASE_SEED  # deterministic analyses; no stochastic component

SENSITIVITY_NOTE = ("PSM/IPTW is a SENSITIVITY analysis only (constraint C1) -- it can never be "
                    "the main analysis; the main analysis is covariate adjustment "
                    "(Age+Gender+BMI). Matching on Gender is mandatory (C3/C12), so DL males are "
                    "retained at most up to the 11 NL males available; unmatched DL subjects are "
                    "reported explicitly.")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def irls_logistic(X: np.ndarray, y: np.ndarray, max_iter: int = 200, tol: float = 1e-10):
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = X @ beta
        p = _sigmoid(eta)
        w = np.clip(p * (1.0 - p), 1e-12, None)
        z = eta + (y - p) / w
        XtW = X.T * w
        beta_new = np.linalg.solve(XtW @ X, XtW @ z)
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new
    eta = X @ beta
    p = _sigmoid(eta)
    w = np.clip(p * (1.0 - p), 1e-12, None)
    cov = np.linalg.inv((X.T * w) @ X)
    se = np.sqrt(np.diag(cov))
    return beta, se, p, int(_)


def match_1to1(treated_idx: pd.Index, control_idx: pd.Index, logit_ps: pd.Series,
               caliper: float):
    """Greedy nearest-neighbour, treated sorted by DESCENDING logit PS, ties by id."""
    treated_order = sorted(treated_idx, key=lambda i: (-logit_ps[i], str(i)))
    available = set(control_idx)
    pairs, unmatched = [], []
    for t in treated_order:
        cands = sorted(available, key=lambda i: (abs(logit_ps[i] - logit_ps[t]), str(i)))
        if not cands:
            unmatched.append((t, None, None))
            continue
        c = cands[0]
        d = abs(logit_ps[c] - logit_ps[t])
        if d <= caliper:
            pairs.append((t, c, d))
            available.discard(c)
        else:
            unmatched.append((t, c, d))
    return pairs, unmatched


def main() -> None:
    rec = repro.start_run(
        script=__file__,
        output_dir=OUT,
        seeds={"base": SEED, "note": "deterministic: IRLS logistic + greedy matching, no RNG"},
        note="t3 deliverable C: PSM (1:1 greedy, caliper 0.2 SD logit PS) + stabilized IPTW "
             "sensitivity analyses for the hepatic-axis outcomes; C1 sensitivity-only.",
    )
    try:
        rec.add_input(str(paths.RAW_FILES["metadata"]), "raw clinical metadata")
        rec.add_input(str(EDA / "hepatic_pooled.tsv"), "frozen main ln caliber (reference)")
        for f in ("baseline_smd_dl_vs_nl.tsv",):
            rec.add_input(str(paths.out("01_phenotype", "confirmed") / f),
                          "this attempt's baseline table (SMD convention reference)")

        md = io.read_metadata().copy()
        md["is_male"] = (md["Gender"] == 1).astype(float)
        y_dl = (md["Group1"] == "DL").astype(float).values
        assert y_dl.sum() == 44, "expected 44 DL subjects"

        # ---------------- PS model: DL ~ Age + BMI + male ----------------
        cov = md[["Age", "BMI", "is_male"]].astype(float)
        mu, sd = cov.mean(), cov.std(ddof=1)
        Z = (cov - mu) / sd
        X = np.column_stack([np.ones(len(Z)), Z.values])
        beta_std, se_std, ps, n_iter = irls_logistic(X, y_dl)
        # back to original scale
        beta_orig = np.array([beta_std[0] - float((beta_std[1:] / sd.values) @ mu.values),
                              *(beta_std[1:] / sd.values)])
        # delta-method SEs on original scale: J = d(beta_orig)/d(beta_std)
        J = np.eye(4)
        for j in range(1, 4):
            J[j, j] = 1.0 / sd.values[j - 1]
            J[0, j] = -mu.values[j - 1] / sd.values[j - 1]
        se_orig = np.sqrt(np.diag(J @ np.diag(se_std**2) @ J.T))
        terms = ["intercept", "Age", "BMI", "is_male"]
        ps_model = pd.DataFrame({
            "term": terms,
            "log_odds": beta_orig,
            "se_log_odds": se_orig,
            "OR": np.exp(beta_orig),
            "or_ci_low": np.exp(beta_orig - 1.959963985 * se_orig),
            "or_ci_high": np.exp(beta_orig + 1.959963985 * se_orig),
            "log_odds_standardized": beta_std,
            "se_standardized": se_std,
            "note": ["", "per year", "per kg/m2", "male vs female"],
        })
        for t in ("Age", "BMI", "is_male"):
            ps_model.loc[ps_model["term"] == t, "z"] = float(
                beta_std[terms.index(t)] / se_std[terms.index(t)])

        # ---------------- diagnostics ----------------
        md["ps"] = ps
        md["logit_ps"] = np.log(ps / (1.0 - ps))
        logit_sd = float(md["logit_ps"].std(ddof=1))
        caliper = 0.2 * logit_sd
        dl, nl = md[md["Group1"] == "DL"], md[md["Group1"] == "NL"]
        cs_low = float(max(dl["logit_ps"].min(), nl["logit_ps"].min()))
        cs_high = float(min(dl["logit_ps"].max(), nl["logit_ps"].max()))
        n_outside_cs = int(((md["logit_ps"] < cs_low) | (md["logit_ps"] > cs_high)).sum())
        diag = {
            "ps_model": "DL ~ Age + BMI + male (IRLS logistic, standardized covariates, "
                        "original-scale coefficients reported)",
            "n_iter": int(n_iter),
            "ps_min": float(ps.min()), "ps_max": float(ps.max()),
            "ps_range_DL": [float(dl["ps"].min()), float(dl["ps"].max())],
            "ps_range_NL": [float(nl["ps"].min()), float(nl["ps"].max())],
            "logit_ps_sd": logit_sd,
            "caliper": caliper,
            "caliper_rule": "0.2 x SD(logit PS) over all 122 subjects (Austin 2011)",
            "common_support_logit": [cs_low, cs_high],
            "n_outside_common_support": n_outside_cs,
            "max_stabilized_weight": None,  # filled below
            "ess_DL": None, "ess_NL": None,
            "sensitivity_note": SENSITIVITY_NOTE,
        }

        # ---------------- PSM ----------------
        treated_idx = dl.index
        control_idx = nl.index
        pairs, unmatched = match_1to1(treated_idx, control_idx, md["logit_ps"], caliper)
        t_ids = [t for t, _, _ in pairs]
        c_ids = [c for _, c, _ in pairs]
        n_pairs = len(pairs)

        matched_rows = []
        for reg in E.VARIABLES.itertuples(index=False):
            var = reg.variable
            if var not in md.columns:
                continue
            v = md["is_male"] if var == "Gender" else pd.to_numeric(md[var], errors="coerce")
            a_full = v[md["Group1"] == "DL"].dropna().values
            b_full = v[md["Group1"] == "NL"].dropna().values
            a_m = v.loc[t_ids].dropna().values
            b_m = v.loc[c_ids].dropna().values
            smd_full = S.smd(a_full, b_full) if len(a_full) > 1 and len(b_full) > 1 else np.nan
            smd_m = S.smd(a_m, b_m) if len(a_m) > 1 and len(b_m) > 1 else np.nan
            red = (abs(smd_full) - abs(smd_m)) / abs(smd_full) if np.isfinite(smd_full) and np.isfinite(smd_m) and smd_full != 0 else np.nan
            matched_rows.append({
                "variable": var,
                "label": "Male sex" if var == "Gender" else E.LABEL[var],
                "by_construction": bool(E.is_definitional(var, "DL_vs_NL")),
                "design_bias": bool(E.is_design_bias(var)),
                "n_matched_DL": int(len(a_m)), "n_matched_NL": int(len(b_m)),
                "smd_full": round(smd_full, 6) if np.isfinite(smd_full) else np.nan,
                "smd_matched": round(smd_m, 6) if np.isfinite(smd_m) else np.nan,
                "abs_reduction_pct": round(100 * red, 2) if np.isfinite(red) else np.nan,
                "note": E.NOTE.get(var, ""),
            })
        psm_smd = pd.DataFrame(matched_rows)

        frozen_pooled = pd.read_csv(EDA / "hepatic_pooled.tsv", sep="\t").set_index("variable")
        matched_effects = []
        for var in ("AST", "ALT", "AST_ALT"):
            valid = [(t, c) for t, c in zip(t_ids, c_ids)
                     if pd.notna(md.loc[t, var]) and pd.notna(md.loc[c, var])]
            vt = [t for t, _ in valid]
            vc = [c for _, c in valid]
            dt = np.log(md.loc[vt, var].astype(float).values)
            dc = np.log(md.loc[vc, var].astype(float).values)
            d = dt - dc
            n = len(d)
            mean_d = float(d.mean())
            sd_d = float(d.std(ddof=1))
            se_d = sd_d / np.sqrt(n)
            tcrit = sps.t.ppf(0.975, n - 1)
            p_t = float(sps.ttest_1samp(d, 0.0).pvalue)
            try:
                p_w = float(sps.wilcoxon(d).pvalue)
            except ValueError:
                p_w = np.nan
            main_beta = float(frozen_pooled.loc[var, "beta_adj"])
            matched_effects.append({
                "outcome": var,
                "n_pairs": n,
                "mean_ln_diff": round(mean_d, 6),
                "se": round(se_d, 6),
                "ci_low": round(mean_d - tcrit * se_d, 6),
                "ci_high": round(mean_d + tcrit * se_d, 6),
                "p_paired_t": p_t,
                "p_wilcoxon": p_w,
                "main_beta_ln_frozen": main_beta,
                "main_source": "eda/hepatic_pooled.tsv beta_adj (DL + Age + BMI, ln scale)",
                "pct_of_main": round(100.0 * mean_d / main_beta, 1),
                "note": ("paired ln difference (DL - NL) within matched pairs; matched on "
                         "Age/BMI/male via PS, caliper 0.2 SD; sensitivity only (C1)"),
            })
        psm_eff = pd.DataFrame(matched_effects)

        unmatched_rows = []
        for t, c, d in unmatched:
            unmatched_rows.append({
                "sample_id": t,
                "group": md.loc[t, "Group1"],
                "logit_ps": float(md.loc[t, "logit_ps"]),
                "reason": "no unmatched NL control within caliper"
                          if c is not None else "no controls left",
                "nearest_control_id": c if c is not None else "",
                "nearest_logit_distance": round(d, 6) if d is not None else np.nan,
            })
        psm_unmatched = pd.DataFrame(unmatched_rows)

        # ---------------- IPTW ----------------
        p_treat = float(y_dl.mean())
        w_raw = np.where(y_dl == 1, 1.0 / ps, 1.0 / (1.0 - ps))
        sw = np.where(y_dl == 1, p_treat / ps, (1.0 - p_treat) / (1.0 - ps))
        md["sw"] = sw
        ess_dl = float(sw[y_dl == 1].sum() ** 2 / (sw[y_dl == 1] ** 2).sum())
        ess_nl = float(sw[y_dl == 0].sum() ** 2 / (sw[y_dl == 0] ** 2).sum())
        diag["max_stabilized_weight"] = float(sw.max())
        diag["ess_DL"], diag["ess_NL"] = ess_dl, ess_nl

        iptw_rows = []
        for var in ("AST", "ALT", "AST_ALT"):
            sub = md[md[var].notna()]
            g = (sub["Group1"] == "DL").values.astype(float)
            ly = np.log(sub[var].astype(float).values)
            w = sub["sw"].values
            w1, w0, y1, y0 = w[g == 1], w[g == 0], ly[g == 1], ly[g == 0]
            m1 = float((w1 * y1).sum() / w1.sum())
            m0 = float((w0 * y0).sum() / w0.sum())
            beta = m1 - m0
            # survey-style robust SE with reliability weights
            def _wvar(vals, ws):
                mu_w = (ws * vals).sum() / ws.sum()
                return float((ws * (vals - mu_w) ** 2).sum() / ws.sum())
            n1e = float(w1.sum() ** 2 / (w1 ** 2).sum())
            n0e = float(w0.sum() ** 2 / (w0 ** 2).sum())
            se = float(np.sqrt(_wvar(y1, w1) / n1e + _wvar(y0, w0) / n0e))
            z = beta / se
            p = float(2.0 * sps.norm.sf(abs(z)))
            tcrit = 1.959963985
            main_beta = float(frozen_pooled.loc[var, "beta_adj"])
            iptw_rows.append({
                "outcome": var,
                "n_complete": int(len(sub)),
                "ess_DL": round(n1e, 1),
                "ess_NL": round(n0e, 1),
                "beta_ipw_ln": round(beta, 6),
                "se": round(se, 6),
                "ci_low": round(beta - tcrit * se, 6),
                "ci_high": round(beta + tcrit * se, 6),
                "p_normal": p,
                "main_beta_ln_frozen": main_beta,
                "main_source": "eda/hepatic_pooled.tsv beta_adj (DL + Age + BMI, ln scale)",
                "pct_of_main": round(100.0 * beta / main_beta, 1),
                "note": ("stabilized IPW weighted mean ln difference (survey-style robust SE); "
                         "sensitivity only (C1); weights from PS model Age+BMI+male"),
            })
        iptw_eff = pd.DataFrame(iptw_rows)

        # IPTW balance via utils helper (Gender replaced by is_male values)
        mdw = md.copy()
        mdw["Gender"] = mdw["is_male"]
        bal_vars = [v for v in E.VARIABLES["variable"] if v in mdw.columns]
        bal = S.smd_balance_table(mdw, bal_vars, weights=mdw["sw"], treat_col="Group1",
                                  treated="DL")
        iptw_bal = bal.rename(columns={"smd_unweighted": "smd_full",
                                       "smd_weighted": "smd_weighted"})
        iptw_bal["note"] = iptw_bal["variable"].map(lambda v: E.NOTE.get(v, ""))
        for flag_col, fn in (("by_construction", lambda v: E.is_definitional(v, "DL_vs_NL")),
                             ("design_bias", E.is_design_bias)):
            iptw_bal[flag_col] = iptw_bal["variable"].map(fn)

        # ---------------- save ----------------
        repro.save_table(ps_model, "ps_model_summary.tsv", layer="phenotype",
                         subdir="confirmed", rec=rec, index=False,
                         note="PS logistic model DL ~ Age+BMI+male; original-scale and "
                              "standardized coefficients; sensitivity-only (C1).")
        repro.save_table(psm_smd, "psm_smd_before_after.tsv", layer="phenotype",
                         subdir="confirmed", rec=rec, index=False,
                         note=f"SMD before (full sample) vs after (matched) matching, "
                              f"n_pairs={n_pairs}; convention utils.stats.smd.")
        repro.save_table(psm_eff, "psm_matched_effects.tsv", layer="phenotype",
                         subdir="confirmed", rec=rec, index=False,
                         note=SENSITIVITY_NOTE)
        repro.save_table(psm_unmatched, "psm_unmatched.tsv", layer="phenotype",
                         subdir="confirmed", rec=rec, index=False,
                         note="DL subjects left unmatched by the caliper (transparency); "
                              "never silently dropped.")
        repro.save_table(iptw_eff, "iptw_effects.tsv", layer="phenotype",
                         subdir="confirmed", rec=rec, index=False,
                         note=SENSITIVITY_NOTE)
        repro.save_table(iptw_bal, "iptw_balance.tsv", layer="phenotype",
                         subdir="confirmed", rec=rec, index=False,
                         note="Weighted SMD (stabilized IPW) vs unweighted full-sample SMD; "
                              "utils.stats.smd_balance_table.")
        repro.save_json(diag, "ps_diagnostics.json", layer="phenotype",
                        subdir="confirmed", rec=rec,
                        note="PS model + matching + weighting diagnostics")

        print(f"n_pairs={n_pairs}, unmatched DL={len(unmatched_rows)}")
        print(psm_eff.to_string(index=False))
        print(iptw_eff.to_string(index=False))
        print(f"ESS DL={ess_dl:.1f} NL={ess_nl:.1f}; max sw={sw.max():.2f}; caliper={caliper:.4f}")
        print("matched |SMD|>0.1 (non-definitional):")
        print(psm_smd[(psm_smd["smd_matched"].abs() > 0.1)
                      & (~psm_smd["by_construction"])][["variable", "smd_full", "smd_matched"]].to_string(index=False))
        repro.finish_run(rec, status="ok")
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    main()
