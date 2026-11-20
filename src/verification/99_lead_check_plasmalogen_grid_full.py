"""Lead check 2: full robustness grid for the lipid <-> plasmalogen association.

5 preprocessing pipelines x 2 exposure transforms (ln, linear) x 4 lipid
exposures, all adjusted for Age + Gender + BMI, BH within the 589 POS features.

Purpose: decide which lipid fraction can be the manuscript's primary exposure.
Written from scratch; no analyst code or intermediate output is reused.

Output: outputs/99_repro/lead_check/plasmalogen_grid_full.tsv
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

LIPIDS = ["HDLC", "TG", "TC", "LDLC"]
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


def clr(m):
    lg = np.log(m)
    return lg - lg.mean(1, keepdims=True)


def build_pipelines(raw):
    tiny = raw[raw > 0].min() * 0.5
    lg = np.log10(raw + tiny)
    tis = raw.sum(1, keepdims=True)
    prop = raw / tis
    prop_lg = np.log10(prop + (tiny / tis.mean()))
    out = {
        "log_z": zscore(lg),
        "tisprop_log_z": zscore(prop_lg),
        "log_clr": zscore(clr(raw + tiny)),
        "tisprop_log_clr": zscore(clr(prop + (tiny / tis.mean()))),
    }
    q = stats.rankdata(lg, axis=0) / (lg.shape[0] + 1.0)
    zq = stats.norm.ppf(q)
    out["quantile_centre"] = zscore(zq - zq.mean(1, keepdims=True))
    return out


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


def main():
    raw_df = io.metabolite_intensities("POS")
    raw = raw_df.to_numpy(float)
    feats = list(raw_df.columns)
    meta = io.read_metadata().loc[raw_df.index]
    meta = meta.assign(Gender=meta["Gender"].astype(float),
                       Gender_f=meta["Gender"].astype(float))

    is_pl = np.array([bool(PL_RE.search(f)) for f in feats])
    n_pl = int(is_pl.sum())

    cov = np.column_stack([np.ones(len(meta))] + [meta[c].to_numpy(float) for c in COVS])
    mats = build_pipelines(raw)

    rows = []
    for pname, mat in mats.items():
        for lipid in LIPIDS:
            raw_vals = meta[lipid].to_numpy(float)
            for tf, y in (("ln", np.log(raw_vals)),
                          ("linear", raw_vals)):
                beta, p, q, n_used = ols_scan(mat, y, cov)
                sig = q < 0.05
                n_sig = int(sig.sum())
                n_sig_pl = int((sig & is_pl).sum())
                if 0 < n_sig < len(feats):
                    a = n_sig_pl
                    b = n_sig - n_sig_pl
                    c = n_pl - n_sig_pl
                    d = len(feats) - n_sig - c
                    orr, pf = stats.fisher_exact([[a, b], [c, d]])
                else:
                    orr, pf = np.nan, np.nan
                rows.append(dict(
                    pipeline=pname, lipid=lipid, exposure_transform=tf,
                    n=n_used, m=len(feats), n_plasmalogen=n_pl,
                    n_sig=n_sig, n_sig_plasmalogen=n_sig_pl,
                    frac_plasmalogen=(n_sig_pl / n_sig) if n_sig else np.nan,
                    fisher_or=orr, fisher_p=pf, min_q=float(q.min()),
                    top_feature=feats[int(np.argmin(q))],
                ))

    df = pd.DataFrame(rows)
    df["enriched"] = (df["fisher_p"] < 0.05) & (df["frac_plasmalogen"] > 0.30)
    df.to_csv(OUT / "plasmalogen_grid_full.tsv", sep="\t", index=False)

    summary = (df.groupby("lipid")
                 .agg(cells=("enriched", "size"),
                      enriched_cells=("enriched", "sum"),
                      median_or=("fisher_or", "median"),
                      min_fisher_p=("fisher_p", "min"))
                 .reset_index()
                 .sort_values("enriched_cells", ascending=False))
    summary.to_csv(OUT / "plasmalogen_grid_summary.tsv", sep="\t", index=False)

    pd.set_option("display.width", 240)
    print(df[["pipeline", "lipid", "exposure_transform", "n", "n_sig",
              "n_sig_plasmalogen", "frac_plasmalogen", "fisher_or",
              "fisher_p", "enriched"]].to_string(index=False))
    print("\n--- by lipid ---")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
