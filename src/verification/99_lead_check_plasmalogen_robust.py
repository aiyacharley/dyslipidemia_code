"""Lead independent check: is the HDL-C/TG <-> plasmalogen enrichment robust?

Deliberately implemented from scratch (no reuse of any analyst script or output)
so that a positive result here is not a shared bug.

Four preprocessing pipelines x four lipid exposures, POS layer.
BH within the 589 POS features for each (pipeline, exposure) cell.

Output: outputs/99_repro/lead_check/plasmalogen_robust_grid.tsv
"""
from __future__ import annotations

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

EXPOSURES = ["ln_HDLC", "ln_TG", "TC", "LDLC"]
COVS = ["Age", "Gender", "BMI"]


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1.0)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    return out


def clr(mat: np.ndarray) -> np.ndarray:
    """Centred log-ratio across features within each sample."""
    lg = np.log(mat)
    return lg - lg.mean(axis=1, keepdims=True)


def zscore(mat: np.ndarray) -> np.ndarray:
    mu = mat.mean(axis=0, keepdims=True)
    sd = mat.std(axis=0, ddof=1, keepdims=True)
    sd[sd == 0] = 1.0
    return (mat - mu) / sd


def pipelines(raw: np.ndarray) -> dict[str, np.ndarray]:
    """raw: samples x features, strictly positive intensities."""
    out: dict[str, np.ndarray] = {}
    tiny = raw[raw > 0].min() * 0.5

    # 1. plain log then z-score (no compositional handling)
    out["log_z"] = zscore(np.log10(raw + tiny))

    # 2. TIS-normalise (sum to 1) then log then z-score
    tis = raw.sum(axis=1, keepdims=True)
    prop = raw / tis
    out["tisprop_log_z"] = zscore(np.log10(prop + tiny / tis.mean()))

    # 3. log then CLR
    out["log_clr"] = zscore(clr(raw + tiny))

    # 4. TIS-normalise then log then CLR (the analysts' pipeline)
    out["tisprop_log_clr"] = zscore(clr(prop + tiny / tis.mean()))

    # 5. quantile-to-normal on log intensities, then centre across features
    #    (a rank-based CLR stand-in; no second log, since ppf scores are signed)
    lg = np.log10(raw + tiny)
    q = stats.rankdata(lg, axis=0) / (lg.shape[0] + 1.0)
    zq = stats.norm.ppf(q)
    out["quantile_centre"] = zscore(zq - zq.mean(axis=1, keepdims=True))
    return out


def main() -> int:
    raw = io.metabolite_intensities("POS")           # 122 x 589, raw MS1
    meta = io.read_metadata().loc[raw.index]
    feats = list(raw.columns)

    # A plasmalogen / alkyl-ether lipid names its sn-1 moiety either as the
    # leading group "P-18:1" or as a trailing "P-18:0" after a slash. A naive
    # "P-" in name test over-counts (e.g. "ADP-forming" in a coenzyme-A entry).
    import re

    pat = re.compile(r"\(P-|/P-|^P-")
    is_pl = np.array([bool(pat.search(f)) for f in feats])
    n_pl = int(is_pl.sum())

    meta = meta.assign(
        ln_HDLC=np.log(meta["HDLC"]),
        ln_TG=np.log(meta["TG"]),
        Gender=meta["Gender"].astype(float),
    )
    cov_all = np.column_stack([np.ones(len(meta))] + [meta[c].to_numpy(float) for c in COVS])

    rows = []
    mats = pipelines(raw.to_numpy(float))
    for name, mat in mats.items():
        for expo in EXPOSURES:
            y_all = meta[expo].to_numpy(float)
            keep = np.isfinite(y_all)
            cov = cov_all[keep]
            y = y_all[keep]
            mm = mat[keep]
            X = np.column_stack([cov, y])
            beta, *_ = np.linalg.lstsq(X, mm, rcond=None)
            resid = mm - X @ beta
            dof = X.shape[0] - X.shape[1]
            sigma2 = (resid ** 2).sum(axis=0) / dof
            XtX_inv = np.linalg.pinv(X.T @ X)
            se = np.sqrt(sigma2 * XtX_inv[-1, -1])
            t = beta[-1] / se
            p = 2 * stats.t.sf(np.abs(t), dof)
            q = bh(p)
            sig = q < 0.05
            n_sig = int(sig.sum())
            n_sig_pl = int((sig & is_pl).sum())
            # Fisher enrichment among the significant set
            if 0 < n_sig < len(feats):
                tab = [[n_sig_pl, n_sig - n_sig_pl],
                       [n_pl - n_sig_pl, len(feats) - n_sig - (n_pl - n_sig_pl)]]
                orr, pf = stats.fisher_exact(tab)
            else:
                orr, pf = np.nan, np.nan
            rows.append(dict(
                pipeline=name, exposure=expo, n=len(y), m=len(feats),
                n_plasmalogen=n_pl, n_sig=n_sig, n_sig_plasmalogen=n_sig_pl,
                frac_plasmalogen_in_sig=(n_sig_pl / n_sig) if n_sig else np.nan,
                fisher_or=orr, fisher_p=pf,
                min_q=float(q.min()),
                max_abs_beta=float(np.abs(beta[-1]).max()),
                top_feature=feats[int(np.argmin(q))],
            ))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "plasmalogen_robust_grid.tsv", sep="\t", index=False)
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


