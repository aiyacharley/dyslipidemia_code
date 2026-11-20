"""Lead check 3: does the plasmalogen pool track the TG/HDL-C ratio rather than
any absolute lipid fraction?

Rationale. Individual HDL-C and TG each explain part of the plasmalogen signal,
but they are mutually correlated (partial rho = -0.43). A single composite that
captures both -- the TG/HDL-C ratio, a clinical surrogate for HDL dysfunction and
insulin resistance -- may track the plasmalogen pool more completely, while the
atherogenic cholesterol burden (non-HDL-C, LDL-C) dissociates from it.

Everything is computed from scratch: no analyst script or intermediate file is
read.

Output
------
outputs/99_repro/lead_check/plasmalogen_composite_grid.tsv
outputs/99_repro/lead_check/plasmalogen_composite_summary.tsv
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from utils import io  # noqa: E402

OUT = ROOT / "outputs" / "99_repro" / "lead_check"
OUT.mkdir(parents=True, exist_ok=True)

COVS = ["Age", "Gender", "BMI"]
PL_RE = re.compile(r"\(P-|/P-|^P-")


def bh(p):
    p = np.asarray(p, float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1.0)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    return out


def zscore(m):
    mu = m.mean(0, keepdims=True)
    sd = m.std(0, ddof=1, keepdims=True)
    sd[sd == 0] = 1.0
    return (m - mu) / sd


def pipelines(raw):
    tiny = raw[raw > 0].min() * 0.5
    lg = np.log10(raw + tiny)
    tis = raw.sum(1, keepdims=True)
    prop = raw / tis
    prop_lg = np.log10(prop + tiny / tis.mean())
    log_clr = np.log(raw + tiny)
    log_clr = log_clr - log_clr.mean(1, keepdims=True)
    prop_clr = np.log(prop + tiny / tis.mean())
    prop_clr = prop_clr - prop_clr.mean(1, keepdims=True)
    q = stats.rankdata(lg, axis=0) / (lg.shape[0] + 1.0)
    zq = stats.norm.ppf(q)
    return {
        "log_z": zscore(lg),
        "tisprop_log_z": zscore(prop_lg),
        "log_clr": zscore(log_clr),
        "tisprop_log_clr": zscore(prop_clr),
        "quantile_centre": zscore(zq - zq.mean(1, keepdims=True)),
    }


def exposures(meta):
    tg = meta["TG"].to_numpy(float)
    hd = meta["HDLC"].to_numpy(float)
    tc = meta["TC"].to_numpy(float)
    ld = meta["LDLC"].to_numpy(float)
    return {
        # absolute fractions
        "ln_HDLC": np.log(hd),
        "ln_TG": np.log(tg),
        "TC": tc,
        "LDLC": ld,
        # atherogenic cholesterol burden
        "nonHDLC": tc - hd,
        "LDL_HDL_ratio": ld / hd,
        # combined axes
        "ln_TG_HDLC_ratio": np.log(tg / hd),
        "TG_HDLC_ratio": tg / hd,
    }


def ols_scan(mat, y, cov):
    keep = np.isfinite(y)
    A = np.column_stack([cov[keep], y[keep]])
    M = mat[keep]
    beta, *_ = np.linalg.lstsq(A, M, rcond=None)
    resid = M - A @ beta
    dof = A.shape[0] - A.shape[1]
    s2 = (resid ** 2).sum(0) / dof
    XtX = np.linalg.pinv(A.T @ A)
    t = beta[-1] / np.sqrt(s2 * XtX[-1, -1])
    p = 2 * stats.t.sf(np.abs(t), dof)
    return beta[-1], p, bh(p), int(keep.sum())


def main() -> int:
    raw_df = io.metabolite_intensities("POS")
    raw = raw_df.to_numpy(float)
    feats = list(raw_df.columns)
    meta = io.read_metadata().loc[raw_df.index]
    meta = meta.assign(Gender=meta["Gender"].astype(float))

    is_pl = np.array([bool(PL_RE.search(f)) for f in feats])
    n_pl = int(is_pl.sum())
    cov = np.column_stack([np.ones(len(meta))] +
                          [meta[c].to_numpy(float) for c in COVS])

    expo = exposures(meta)
    rows = []
    for pname, mat in pipelines(raw).items():
        for ename, y in expo.items():
            beta, p, q, n_used = ols_scan(mat, np.asarray(y, float), cov)
            sig = q < 0.05
            n_sig = int(sig.sum())
            n_sig_pl = int((sig & is_pl).sum())
            if 0 < n_sig < len(feats):
                a, b = n_sig_pl, n_sig - n_sig_pl
                c = n_pl - n_sig_pl
                d = len(feats) - n_sig - c
                orr, pf = stats.fisher_exact([[a, b], [c, d]])
            else:
                orr, pf = np.nan, np.nan
            rows.append(dict(
                pipeline=pname, exposure=ename, n=n_used, m=len(feats),
                n_plasmalogen=n_pl, n_sig=n_sig, n_sig_plasmalogen=n_sig_pl,
                frac_plasmalogen=(n_sig_pl / n_sig) if n_sig else np.nan,
                recall_plasmalogen=(n_sig_pl / n_pl),
                fisher_or=orr, fisher_p=pf, min_q=float(q.min()),
                top_feature=feats[int(np.argmin(q))],
            ))

    df = pd.DataFrame(rows)
    df["enriched"] = (df["fisher_p"] < 0.05) & (df["frac_plasmalogen"] > 0.30)
    df.to_csv(OUT / "plasmalogen_composite_grid.tsv", sep="\t", index=False)

    summary = (df.groupby("exposure")
                 .agg(cells=("enriched", "size"),
                      enriched_cells=("enriched", "sum"),
                      median_or=("fisher_or", "median"),
                      median_recall=("recall_plasmalogen", "median"),
                      best_recall=("recall_plasmalogen", "max"),
                      min_fisher_p=("fisher_p", "min"),
                      median_n_sig=("n_sig", "median"))
                 .reset_index()
                 .sort_values("enriched_cells", ascending=False))
    summary.to_csv(OUT / "plasmalogen_composite_summary.tsv",
                   sep="\t", index=False)

    pd.set_option("display.width", 250)
    print(df[["pipeline", "exposure", "n", "n_sig", "n_sig_plasmalogen",
              "frac_plasmalogen", "recall_plasmalogen", "fisher_or",
              "fisher_p", "enriched"]].to_string(index=False))
    print("\n--- by exposure (enriched cells out of 5 pipelines) ---")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
