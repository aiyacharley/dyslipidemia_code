"""Shared machinery for the expert-review response layer (Batch B, 2026-11-12).

Every recomputation in this package reuses the *canonical* lead pipeline
definition so that the numbers can be compared line-by-line with the frozen
lead outputs in ``outputs/99_repro/lead_check`` and with the confirmatory
layer in ``outputs/03_metabolomics``:

* intensities       : ``utils.io.metabolite_intensities("POS")`` (122 x 589)
* normalisation     : proportional + pseudo, row-centred, column-standardised
                      (identical to ``5x_3_ether_axis_confirmed.py``)
* feature sets      : plasmalogen 39 / ether 41 by the pre-declared regexes
* covariates        : Age + Gender + BMI (never Group)
* exposure          : ln(TG) - ln(HDL-C); n = 117 (five TG-missing are all DL)

The point of the response layer is that *no confirmatory output is overwritten*
and every reviewer-facing number keeps its own run ledger, so this module only
provides helpers -- it is never run as a standalone script.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

SCRIPTS = Path(__file__).resolve().parents[1]          # src
sys.path.insert(0, str(SCRIPTS))

from utils import io, repro  # noqa: E402
from utils import stats as pstats  # noqa: E402

PLASMENYL_RE = re.compile(r"\(P-|/P-|^P-")
SPELLED_RE = re.compile(r"1-O-[A-Za-z0-9]")
NONLIPID_SPELLED = "glucopyranosyl"
IS_RE = re.compile(r"^IS\d_(POS|NEG)$")   # same pattern as meta_common.py:40

COVS = ["Age", "Gender", "BMI"]


# --------------------------------------------------------------- the pipeline
def load_matrix() -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Canonical analysis matrix ``M`` (122 x 589), feature names, design."""
    X = io.metabolite_intensities("POS")
    md = io.read_metadata().loc[X.index]
    feats = [str(c) for c in X.columns]
    raw = X.to_numpy(float)
    tiny = raw[raw > 0].min() * 0.5
    tis = raw.sum(axis=1)
    prop = raw / tis[:, None]
    lg = np.log10(prop + tiny / tis.mean())
    M = lg - lg.mean(axis=1, keepdims=True)
    M = (M - M.mean(axis=0)) / M.std(axis=0, ddof=1)
    return M, feats, md


def feature_sets(feats: list[str]) -> dict[str, np.ndarray]:
    """The pre-declared plasmalogen (39) and ether (41) masks."""
    pl = np.array([bool(PLASMENYL_RE.search(f)) for f in feats])
    sp = np.array([bool(SPELLED_RE.search(f)) for f in feats])
    non = np.array([NONLIPID_SPELLED in f for f in feats])
    ether = pl | (sp & ~non & ~pl)
    assert int(pl.sum()) == 39, f"plasmalogen set = {int(pl.sum())}"
    assert int(ether.sum()) == 41, f"ether set = {int(ether.sum())}"
    is_pc = np.array([f.startswith("PC(") for f in feats])
    return dict(plasmalogen=pl, ether=ether, is_pc=is_pc)


def gender_numeric(md: pd.DataFrame) -> np.ndarray:
    g = md["Gender"]
    if not pd.api.types.is_numeric_dtype(g):
        g = g.map(lambda v: 1 if str(v).strip().upper().startswith("M") else 0)
    return g.to_numpy(float)


def exposures(md: pd.DataFrame) -> dict[str, np.ndarray]:
    """The four pre-specified exposure vectors (+ ln(TG/HDL-C) validity mask)."""
    tg = md["TG"].to_numpy(float)
    hdl = md["HDLC"].to_numpy(float)
    tc = md["TC"].to_numpy(float)
    ln_ratio = np.log(tg) - np.log(hdl)
    ok = np.isfinite(ln_ratio)
    miss = md.loc[~ok]
    assert len(miss) == 5 and (miss["Group1"] == "DL").all(), \
        "the five TG-missing samples must all be Group1 = DL (n = 117 calibre)"
    return dict(
        ln_TG_HDLC_ratio=ln_ratio,
        ln_HDLC=np.log(hdl),
        ln_TG=np.log(tg),
        non_HDL_C=tc - hdl,
        ok_ratio=ok,
    )


def covariate_block(md: pd.DataFrame) -> np.ndarray:
    """Intercept + Age + Gender + BMI (identical column order to the lead)."""
    return np.column_stack([
        np.ones(len(md)),
        md["Age"].to_numpy(float),
        gender_numeric(md),
        md["BMI"].to_numpy(float),
    ])


def abs_betas(M: np.ndarray, cov: np.ndarray, y: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """|beta| of every feature for exposure ``y`` (exposure column last)."""
    a = np.column_stack([cov[sel], y[sel]])
    b, *_ = np.linalg.lstsq(a, M[sel], rcond=None)
    return np.abs(b[-1])


def betas_with_se(M, cov, y, sel):
    """|beta| and its standard error, as in ``5x_5``."""
    a = np.column_stack([cov[sel], y[sel]])
    b, *_ = np.linalg.lstsq(a, M[sel], rcond=None)
    resid = M[sel] - a @ b
    dof = max(a.shape[0] - a.shape[1], 1)
    sigma2 = (resid ** 2).sum(axis=0) / dof
    se = np.sqrt(sigma2 * np.linalg.inv(a.T @ a)[a.shape[1] - 1, a.shape[1] - 1])
    return np.abs(b[-1]), se


def internal_standard_mask(feats: list[str]) -> np.ndarray:
    """The three spiked internal standards are named ``IS1_POS`` .. ``IS3_POS``.

    Kept for diagnostics only: the frozen lead outputs (``5x_3``, ``5x_5``) use
    ``rest = ~mask`` over the full 589-feature complement, so every enrichment
    statistic here does the same and the numbers stay comparable line-by-line.
    """
    mask = np.array([bool(IS_RE.match(str(f))) for f in feats])
    assert int(mask.sum()) == 3, f"expected 3 internal standards, found {int(mask.sum())}"
    return mask


def enrichment(ab: np.ndarray, mask: np.ndarray) -> dict:
    """Rank percentile, median-|beta| ratio and one-sided MWU for a feature set.

    Two distinct quantities live in the manuscript and must not be conflated:

    * ``med_ratio``  = median|beta| in the set / median|beta| in the remaining
      features (all 589-feature complement, as in ``5x_3``) -> 4.59 for the
      ether block;
    * the abundance-matched **null fold** (observed median / matched-null median)
      -> 4.50, computed in ``rb_b1_matched_null.py``.

    Both are correct; the manuscript wording has to say which is which.
    """
    rest = ~mask
    pct = st.rankdata(ab) / len(ab)
    return dict(
        n_set=int(mask.sum()), n_rest=int(rest.sum()),
        median_absbeta_set=float(np.median(ab[mask])),
        median_absbeta_rest=float(np.median(ab[rest])),
        med_ratio=float(np.median(ab[mask]) / np.median(ab[rest])),
        mean_pctile=float(pct[mask].mean()),
        mwu_p=float(st.mannwhitneyu(ab[mask], ab[rest], alternative="greater").pvalue),
    )


def partial_spearman(x, y, Z) -> tuple[float, float, int]:
    """Spearman rho of ``x`` and ``y`` after residualising both on ``Z``."""
    Z = np.atleast_2d(Z.T).T if Z.ndim == 1 else Z
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(Z).all(axis=1)
    Zc = np.column_stack([np.ones(int(ok.sum())), Z[ok]])
    bx, *_ = np.linalg.lstsq(Zc, x[ok], rcond=None)
    by, *_ = np.linalg.lstsq(Zc, y[ok], rcond=None)
    r = st.spearmanr(x[ok] - Zc @ bx, y[ok] - Zc @ by)
    return float(r.statistic), float(r.pvalue), int(ok.sum())


def start(script: str, note: str):
    """Open a run ledger in the review-response layer.

    ``script`` is the calling file name (not this module) so that the ledger
    names the analysis that actually ran.
    """
    from utils import paths as P
    return repro.start_run(
        SCRIPTS / "99_review_response" / script,
        output_dir=P.out(layer="review"),
        note=note,
    )


def finish(rec, status: str = "ok"):
    repro.finish_run(rec, status=status)
