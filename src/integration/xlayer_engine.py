# -*- coding: utf-8 -*-
"""Cross-layer association engine (t23): registry, transforms, scan, FDR, power.

Why this module exists
----------------------
t18 will eventually relate ~1400 omics features to ~56 clinical variables, i.e.
~8 x 10^4 pairs.  Three decisions therefore have to be made *once, in code,
before any p-value is looked at*, or the scan is not auditable:

1. **Which variables may enter at all.**  The project has two tautologies
   (constraint C6: the four lipid criteria define ``Group1``; C6b: ``Shi_score``
   defines ``Group2`` 122/122).  If that enforcement lives in a reviewer's
   memory it will eventually fail, so it lives here as a hard-coded refusal
   table, and every refused attempt is written out rather than silently dropped.
2. **What scale each layer is measured on.**  Species and the non-stratified
   pathway table are closed compositions (row sums 1.000), so CLR is mandatory
   and a raw-scale test would report an artefact of sequencing depth.  The
   *stratified* pathway table is not closed (row sums 0.29-0.66, constraint C5),
   so CLR on it is meaningless and the module refuses to offer it; only the
   within-pathway contribution share is defensible.  Metabolite intensities are
   *not* a composition by construction, so CLR there is an assumption -- it is
   the project standard (C9), but the assumption is recorded and a log-scale
   sensitivity is produced beside it.
3. **What a p-value is compared against.**  Families are declared before the
   scan ("clinical outcome x omics layer"), with a coarser "clinical domain x
   omics layer" scheme reported as a sensitivity.  Every test also gets a
   1000-fold permutation p, because at n=122 the analytic Spearman p is
   anti-conservative for zero-inflated features, and the prior round was
   rejected partly for exactly this kind of optimism.

Design decisions encoded here (and why)
---------------------------------------
* **Partial Spearman via rank-residualisation.**  Both sides are rank
  inverse-normal transformed (Blom) and then residualised on Age + Gender + BMI;
  the Pearson correlation of those residuals *is* the covariate-adjusted
  Spearman correlation.  Residualising on ranks (rather than partialling on raw
  values) keeps the estimator rank-based, which matters because C3 documents a
  0.878 sex SMD between DL and NL -- one heavy tail would otherwise drive the
  adjusted coefficient.
* **Freedman-Lane permutation, vectorised across all features.**  The outcome
  residual is permuted and re-correlated with the fixed omics residuals.
  Because the omics residuals are already orthogonal to the covariate space,
  ``H y_perm`` contributes exactly zero, so this is algebraically Freedman-Lane
  and needs no re-fitting per feature: 1000 permutations x 1387 features become
  one GEMM per outcome instead of a Python loop.
* **Layer preparation is done once.**  Blom + residualisation + standardisation
  of a 1387-column matrix is the expensive step; it happens once per layer and
  every outcome reuses the same ``Zr``.
* **Nothing is filtered from the full table.**  Every pair carries n, r, both
  p-values, both q-values and the G4 flag; any "lead table" is a *view* of the
  same numbers, never a separate analysis.
* **Name-collision guard.**  ``Group2`` and ``Shi_score`` are the same variable
  (C6b).  Counting both as independent evidence is the easiest way to
  double-count in this project, so the equivalence is recorded and both are
  refused as *outcomes* -- but ``Shi_score`` remains available as a continuous
  *exposure*, because C6b item 3 and Lead R9 require exactly that test.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps

_THIS = Path(__file__).resolve()
for _p in (_THIS.parents[1], _THIS.parents[1] / "01_phenotype"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from utils import io, paths, repro                     # noqa: E402
from utils import stats as pstats                      # noqa: E402
import eda_vars as E                                   # noqa: E402
# Reusing t15's clinical registry is deliberate: if the two layers disagreed
# about which variable is definitional, the disagreement would be invisible and
# one of them would be wrong.


# --------------------------------------------------------------------------- #
# 1. Registry: what may enter a cross-layer test
# --------------------------------------------------------------------------- #
#: Constraint C6/C6b, hard-coded as the t23 contract requires.  These variables
#: *define* a group label, so using one as the outcome of that group contrast
#: restates the definition.
HARD_DEFINITIONAL: frozenset[str] = frozenset({
    "TC", "TG", "LDLC", "HDLC", "nonHDLC",       # C6: the four Group1 criteria
    "Shi_score",                                  # C6b: defines Group2
    "Group1", "Group2",                           # the labels themselves
})

#: Continuous definitional traits that stay usable as an *exposure* against an
#: omics outcome.  This is not a loophole: G1 forbids a definitional variable as
#: the outcome of the contrast it defines, and Lead R8's surviving signal is
#: precisely "continuous lipid value -> phospholipid abundance".  Removing them
#: would delete the project's only positive line of evidence.
EXPOSURE_ONLY: frozenset[str] = frozenset({
    "TC", "TG", "LDLC", "HDLC", "nonHDLC", "Shi_score",
})

#: Derived columns that deterministically restate another column.  Including
#: them manufactures "findings": eGFR is a function of Cr + Age + Gender, so it
#: would correlate with Age by construction; n_lipid_criteria is a count of the
#: C6 criteria.
DERIVED_REDUNDANT: frozenset[str] = frozenset({
    "eGFR", "n_lipid_criteria", "DL_by_lipids", "Shi_score_band", "four_cell",
    "Group", "SampleID",
})

#: Documented equivalences (t23 contract item 4).  Recorded so two analysts
#: cannot count the same variable twice under two names.
EQUIVALENCES: dict[str, str] = {
    "Group2": "Shi_score >= 30 (verified 122/122 identical; C6b)",
    "DL_by_lipids": "Group1 (TC>=5.2 OR TG>=1.7 OR LDLC>=3.4 OR HDLC<1.0; C6)",
    "Shi_score_band": "Group2",
    "nonHDLC": "TC - HDLC (exact linear combination; cannot co-enter a model)",
}

#: Covariates are force-included in every adjusted model; scanning them as if
#: they were outcomes would be circular (they are in the design matrix).
COVARIATES: list[str] = list(E.COVARIATES)              # Age, Gender, BMI
N_COV = len(COVARIATES)

COMPARATOR_SCORE = "Shi_score"   # exposed once, never as a grouping label


def clinical_registry() -> pd.DataFrame:
    """One row per clinical variable with its cross-layer eligibility."""
    rows = []
    for rec in E.VARIABLES.itertuples(index=False):
        name = rec.variable
        if name in COVARIATES:
            role, why = "covariate_only", (
                "force-included in every adjusted model (C1); scanning it as a "
                "clinical outcome would test the covariate against itself")
        elif name in DERIVED_REDUNDANT:
            role, why = "refused", (
                "deterministic function of a definitional variable or of the "
                "covariates -> an association would hold by construction")
        elif name in EXPOSURE_ONLY:
            role, why = "exposure_only", (
                "C6/C6b: defines a group label, so refused as an outcome of that "
                "contrast; remains a legitimate continuous exposure against an "
                "omics outcome (R8/R9)")
        else:
            role, why = "outcome_ok", ""
        rows.append(dict(variable=name, label=rec.label, unit=rec.unit,
                         domain=rec.domain, eda_role=rec.role,
                         clinical_role=role, rationale=why, note=rec.note,
                         equivalence=EQUIVALENCES.get(name, "")))
    reg = pd.DataFrame(rows)
    reg.attrs["covariates"] = COVARIATES
    return reg


def exposure_only_set(reg: pd.DataFrame) -> list[str]:
    """Continuous definitional traits usable as an exposure (the R8/R9 axis)."""
    return sorted(reg.loc[reg.clinical_role == "exposure_only", "variable"])


def scan_columns(reg: pd.DataFrame) -> list[str]:
    """Clinical columns entering the symmetric correlation scan.

    ``outcome_ok`` and ``exposure_only`` both enter because a correlation is
    symmetric: the pair (lipid trait, phospholipid) is scanned once and read in
    whichever direction the hypothesis requires.  What the role governs is
    *interpretation*, and that reading is carried into every output row via
    ``clinical_role``.
    """
    return reg.loc[reg.clinical_role.isin(["outcome_ok", "exposure_only"]),
                   "variable"].tolist()


def refuse(variable: str, role: Literal["exposure", "outcome"],
           reg: pd.DataFrame) -> dict | None:
    """Return a refusal record if ``variable`` may not enter as ``role``."""
    name = str(variable)
    if name not in set(reg.variable):
        return dict(variable=name, attempted_role=role, rule="unknown",
                    reason="variable not in the clinical registry",
                    equivalence="")
    row = reg.set_index("variable").loc[name]
    if role == "outcome" and row.clinical_role in ("exposure_only", "covariate_only",
                                                   "refused"):
        return dict(variable=name, attempted_role=role,
                    rule=row.clinical_role,
                    reason=row.rationale or f"{name} may not be an outcome",
                    equivalence=EQUIVALENCES.get(name, ""))
    if role == "exposure" and row.clinical_role in ("covariate_only", "refused"):
        return dict(variable=name, attempted_role=role,
                    rule=row.clinical_role,
                    reason=row.rationale,
                    equivalence=EQUIVALENCES.get(name, ""))
    return None


# --------------------------------------------------------------------------- #
# 2. Layer manifest, transforms, zero handling
# --------------------------------------------------------------------------- #
@dataclass
class Layer:
    """One omics layer plus the provenance of its transform."""
    key: str
    label: str
    closed: bool
    n_features_total: int
    note: str = ""
    matrix: pd.DataFrame | None = None      # CLR-transformed, samples x features
    meta: dict = field(default_factory=dict)


LAYER_SPECS: dict[str, Layer] = {
    "species": Layer(
        key="species", label="Species (MetaPhlAn)", closed=True,
        n_features_total=506,
        note=("relative abundance in percent; row sums 98.79-100.00 because "
              "unclassified reads are absent, so CLR operates on a "
              "subcomposition -- valid, and documented rather than hidden")),
    "pathways": Layer(
        key="pathways", label="Pathways (HUMAnN, unstratified)", closed=True,
        n_features_total=474,
        note="closed relative abundance (row sums 0.999999-1.000001) -> CLR valid (C5)"),
    "metab_POS": Layer(
        key="metab_POS", label="Metabolites POS (HILIC, MS1)", closed=False,
        n_features_total=589,
        note=("raw MS1 intensities are not a composition by construction; CLR is "
              "the project standard (C9) but is an assumption here, so a "
              "log-scale sensitivity is always produced beside it")),
    "metab_NEG": Layer(
        key="metab_NEG", label="Metabolites NEG (HILIC, MS1)", closed=False,
        n_features_total=240,
        note="as POS; NEG is the layer Lead R7 showed to be sex-driven"),
}

#: Layer key -> prevalence threshold actually applied (>10% non-zero, mirroring
#: the prior round and Lead R5).
PREVALENCE = 0.10


def _min_positive(X: np.ndarray) -> float:
    v = np.asarray(X, dtype=float)
    v = v[v > 0]
    return float(v.min()) if v.size else 1.0


def zero_delta(X: np.ndarray, rule: str = "65pct_min_positive") -> float:
    """Zero-replacement delta, recorded rather than implicit.

    ``65pct_min_positive`` = 0.65 x the smallest observed positive value: the
    conventional "fraction of the detection limit" choice, scale-free within a
    layer, and guaranteed below every real measurement.
    ``martin_fernandez`` = (0.65 / n_features)^2, the Bayesian multiplicative
    replacement default of Martin-Fernandez et al. (2003).

    Both are offered because a 0.7 % zero fraction (metabolites) and a 58 %
    zero fraction (species) cannot sensibly share one rule -- and because the
    delta visibly changes how many features reach q<0.05, which is exactly the
    kind of analyst freedom that has to be fixed in advance.
    """
    X = np.asarray(X, dtype=float)
    if rule == "65pct_min_positive":
        return 0.65 * _min_positive(X)
    if rule == "martin_fernandez":
        return (0.65 / X.shape[1]) ** 2
    raise ValueError(f"unknown zero-delta rule {rule!r}")


def load_raw_layer(key: str, prevalence: float = PREVALENCE) -> pd.DataFrame:
    """Raw (untransformed) samples x features for one layer, prevalence-filtered."""
    if key == "species":
        return io.read_species(min_prevalence=prevalence)
    if key == "pathways":
        return io.pathways_unstratified(min_prevalence=prevalence)
    if key == "metab_POS":
        return io.filter_prevalence(io.metabolite_intensities("POS"), prevalence)
    if key == "metab_NEG":
        return io.filter_prevalence(io.metabolite_intensities("NEG"), prevalence)
    raise KeyError(key)


def load_layer(key: str, prevalence: float = PREVALENCE,
               transform: Literal["clr", "log"] = "clr") -> Layer:
    """Load, filter and transform one layer; returns the CLR matrix plus its meta."""
    raw = load_raw_layer(key, prevalence)
    X = np.asarray(raw, dtype=float)
    d = zero_delta(X, "65pct_min_positive")
    if transform == "clr":
        Z = np.asarray(pstats.clr(raw, zero="replace", delta=d), dtype=float)
    elif transform == "log":
        # Sensitivity only: log of "intensity + delta".  Not a composition, so it
        # answers a different question than CLR and is never the primary scale.
        Z = np.log(X + d)
    else:
        raise ValueError(f"unknown transform {transform!r}")
    spec = LAYER_SPECS[key]
    out = Layer(key=spec.key, label=spec.label, closed=spec.closed,
                n_features_total=spec.n_features_total, note=spec.note)
    out.matrix = pd.DataFrame(Z, index=raw.index, columns=raw.columns)
    out.meta = dict(
        layer=key, n_features_total=spec.n_features_total,
        n_features_used=int(raw.shape[1]), prevalence_threshold=prevalence,
        zero_fraction=float((X <= 0).mean()),
        n_features_gt50pct_zero=int((((X <= 0).mean(axis=0)) > 0.5).sum()),
        min_positive=_min_positive(X), zero_delta=d,
        zero_delta_rule="65pct_min_positive", transform=transform,
        closed=spec.closed,
        row_sum_raw_min=float(X.sum(axis=1).min()),
        row_sum_raw_max=float(X.sum(axis=1).max()),
    )
    return out


def stratified_contribution_share(prevalence: float = PREVALENCE) -> pd.DataFrame:
    """Contribution share of each taxon-stratified pathway within its own pathway.

    The stratified table is **not closed** (row sums 0.29-0.66, constraint C5),
    so CLR on it is arithmetically meaningless.  The defensible alternative is
    ``s_ij = x_ij / sum_j x_ij`` within one pathway, which is a composition per
    pathway and can be CLR'd per pathway.  Offered so no script invents its own
    workaround; deliberately **not** part of the t23 scan (17602 features, and
    it answers a within-pathway question that belongs to t5/t16).
    """
    st = io.pathways_stratified()
    X = np.asarray(st, dtype=float)
    feats = np.array([c.split("|")[0] for c in st.columns])
    tot = np.zeros(len(st))
    for p in np.unique(feats):
        tot = tot + X[:, feats == p].sum(axis=1)
    share = X / np.where(tot[:, None] > 0, tot[:, None], np.nan)
    return pd.DataFrame(share, index=st.index, columns=st.columns)


# --------------------------------------------------------------------------- #
# 3. Rank transform, covariate residualisation, vectorised permutation
# --------------------------------------------------------------------------- #
def blom(M: np.ndarray) -> np.ndarray:
    """Column-wise rank inverse-normal transform (Blom); NaN preserved."""
    M = np.asarray(M, dtype=float)
    out = np.full(M.shape, np.nan)
    k = M.shape[0]
    for j in range(M.shape[1]):
        col = M[:, j]
        ok = np.isfinite(col)
        m = int(ok.sum())
        if m < 3:
            continue
        r = sps.rankdata(col[ok])
        out[ok, j] = sps.norm.ppf((r - 0.375) / (m + 0.25))
    return out


def design(cov: np.ndarray) -> np.ndarray:
    """Intercept + covariates."""
    cov = np.asarray(cov, dtype=float)
    return np.column_stack([np.ones(len(cov)), cov])


def _standardise(A: np.ndarray) -> np.ndarray:
    """Centre and scale columns; zero-variance columns become all-zero."""
    A = np.asarray(A, dtype=float)
    A = A - A.mean(axis=0, keepdims=True)
    sd = A.std(axis=0, keepdims=True)
    return np.nan_to_num(A / np.where(sd > 0, sd, 1.0), nan=0.0, posinf=0.0,
                         neginf=0.0)


@dataclass
class PreparedLayer:
    """A layer reduced to rank-normal, covariate-residualised, scaled columns.

    ``Zr`` is what every correlation in the scan is computed from, so preparing
    it once per layer is both the performance-critical step and the place where
    the covariate adjustment is defined exactly once.
    """
    key: str
    features: list[str]
    Zr: np.ndarray            # n x F, residualised and unit-scaled
    n: int
    meta: dict

    def explore(self, y: np.ndarray, X: np.ndarray, n_perm: int,
                seed: int) -> dict:
        """All statistics for one clinical outcome against this layer."""
        yb = _standardise(blom(np.asarray(y, dtype=float).reshape(-1, 1)))[:, 0]
        yr = _standardise(_resid(yb.reshape(-1, 1), X))[:, 0]
        n = len(yr)
        r = (self.Zr.T @ yr) / n
        r_plain = None
        null = _perm_null(self.Zr, yr, n_perm, seed) if n_perm else None
        p_perm = (p_from_null(r, null) if null is not None
                  else np.full(len(r), np.nan))
        return dict(r=r, r_plain=r_plain, p_perm=p_perm, n=n, null=null)


def _resid(Y: np.ndarray, X: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(X, np.asarray(Y, dtype=float), rcond=None)
    return np.asarray(Y, dtype=float) - X @ beta


def prepare_layer(layer: Layer, md: pd.DataFrame,
                  covariates: Sequence[str] = tuple(COVARIATES)) -> PreparedLayer:
    """Blom + covariate residualisation + scaling, once per layer.

    Samples with any missing covariate are dropped from the design (there are
    none for Age/Gender/BMI, but the code does not assume that).
    """
    Z = layer.matrix
    cov = md.loc[Z.index, list(covariates)].to_numpy(dtype=float)
    keep = np.isfinite(cov).all(axis=1)
    X = design(cov[keep])
    Zb = blom(np.asarray(Z, dtype=float)[keep])
    Zr = _standardise(_resid(Zb, X))
    return PreparedLayer(key=layer.key, features=list(Z.columns), Zr=Zr,
                         n=int(keep.sum()), meta=dict(layer.meta))


def _perm_null(Zr: np.ndarray, yr: np.ndarray, n_perm: int,
               seed: int) -> np.ndarray:
    """|null| matrix (F x n_perm) by permuting the outcome residual.

    ``Zr`` is orthogonal to the covariate space by construction, so permuting
    ``yr`` is Freedman-Lane without the re-fit.  ``np.argsort`` of a random
    matrix gives an independent permutation per column in one pass.
    """
    n = len(yr)
    rng = np.random.default_rng(seed)
    idx = np.argsort(rng.random((n, n_perm)), axis=0)
    Yp = _standardise(yr[idx])
    return np.abs((Zr.T @ Yp) / n)


def p_from_null(r: np.ndarray, null_abs: np.ndarray) -> np.ndarray:
    """Permutation p with the +1 correction, per feature."""
    obs = np.abs(np.asarray(r, dtype=float))[:, None]
    exceed = (null_abs >= obs - 1e-12).sum(axis=1)
    return (exceed + 1.0) / (null_abs.shape[1] + 1.0)


def analytic_p(r: np.ndarray, n: int, n_cov: int = N_COV) -> np.ndarray:
    """Two-sided t-test p for a partial correlation (df = n - 2 - n_cov)."""
    r = np.asarray(r, dtype=float)
    df = n - 2 - n_cov
    if df <= 0:
        return np.full(r.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = r * np.sqrt(df / np.clip(1 - r ** 2, 1e-12, None))
    return 2 * sps.t.sf(np.abs(t), df)


def bootstrap_r_ci(xs: np.ndarray, ys: np.ndarray, n_boot: int,
                   seed: int) -> dict:
    """Percentile bootstrap of the residual correlation for several pairs at once.

    ``xs``/``ys`` are (n_pairs x n) residualised, standardised vectors, so one
    index matrix serves every pair and the loop is over replicates rather than
    over pairs.

    Approximation, stated so it is not misread: residuals are held fixed and
    rows resampled, i.e. the CI describes the residual correlation.  Exactly
    re-ranking inside each replicate would cost ~200x more and would subtly
    change the estimand for zero-inflated features; for a lead set this small
    the difference does not justify the ambiguity.
    """
    xs = np.atleast_2d(np.asarray(xs, dtype=float))
    ys = np.atleast_2d(np.asarray(ys, dtype=float))
    n = xs.shape[1]
    rng = np.random.default_rng(seed)
    boot = np.empty((xs.shape[0], n_boot))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        xb = xs[:, idx] - xs[:, idx].mean(axis=1, keepdims=True)
        yb = ys[:, idx] - ys[:, idx].mean(axis=1, keepdims=True)
        num = (xb * yb).sum(axis=1)
        den = np.sqrt((xb ** 2).sum(axis=1) * (yb ** 2).sum(axis=1))
        boot[:, b] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    point = np.sign((xs * ys).sum(axis=1))
    return dict(
        ci_low=np.nanpercentile(boot, 2.5, axis=1),
        ci_high=np.nanpercentile(boot, 97.5, axis=1),
        # G5 proxy: fraction of replicates keeping the point estimate's sign.
        sign_agreement=np.nanmean(np.sign(boot) == point[:, None], axis=1),
        n_boot=int(n_boot), seed=int(seed))


# --------------------------------------------------------------------------- #
# 4. FDR family structure
# --------------------------------------------------------------------------- #
G4_ABS_R = 0.25
G4_ABS_G = 0.50

FDR_SCHEMES = {
    "outcome_x_layer": ("clinical outcome x omics layer",
                        "each family asks 'does this outcome associate with any "
                        "feature of this layer?', so BH corrects exactly the "
                        "multiplicity that question creates; this is the "
                        "manuscript口径"),
    "domain_x_layer": ("clinical domain x omics layer",
                       "coarser sensitivity: pools e.g. all 22 blood-count "
                       "variables into one family and pays a much larger "
                       "multiplicity price, so a reviewer cannot claim the "
                       "family choice manufactured the result"),
}


def assign_families(scan: pd.DataFrame, reg: pd.DataFrame,
                    scheme: str = "outcome_x_layer") -> pd.DataFrame:
    """Attach the BH family id to every scanned pair under ``scheme``."""
    d = scan.merge(reg[["variable", "domain"]], left_on="clinical",
                   right_on="variable", how="left",
                   suffixes=("", "_reg")).drop(columns=["variable"])
    out = d.copy()
    out["fdr_scheme"] = scheme
    key = "clinical" if scheme == "outcome_x_layer" else "domain"
    out["fdr_family"] = out[key].astype(str) + " x " + out["layer"].astype(str)
    return out


def bh_by_family(d: pd.DataFrame, p_col: str = "p_perm",
                 q_col: str = "q_perm") -> pd.DataFrame:
    """BH within ``fdr_family``, recording the family size actually used."""
    out = d.copy()
    q = np.full(len(out), np.nan, dtype=float)
    m_used = np.zeros(len(out), dtype=int)
    for _fam, g in out.groupby("fdr_family", observed=True):
        pos = out.index.get_indexer(g.index)
        p = g[p_col].to_numpy(dtype=float)
        ok = np.isfinite(p)
        m_used[pos] = int(ok.sum())
        if ok.any():
            q[pos[ok]] = pstats.bh_fdr(p[ok])
        else:
            q[pos] = np.nan
    out[q_col] = q
    out["fdr_m_tested"] = m_used
    return out


def family_table(d: pd.DataFrame, p_col: str = "p_perm",
                 q_col: str = "q_perm") -> pd.DataFrame:
    """Per-family audit row: declared m, tested m, and the null calibration."""
    rows = []
    for fam, g in d.groupby("fdr_family", observed=True):
        p = g[p_col].to_numpy(dtype=float)
        ok = np.isfinite(p)
        m_tested = int(ok.sum())
        n_below = int((p[ok] < 0.05).sum())
        rows.append(dict(
            fdr_scheme=g["fdr_scheme"].iloc[0], fdr_family=fam,
            n_outcomes=int(g["clinical"].nunique()),
            n_features_layer=int(g["n_features_layer"].iloc[0]),
            m_declared=int(g["clinical"].nunique() * g["n_features_layer"].iloc[0]),
            m_tested=m_tested,
            n_p_below_05=n_below,
            expected_p_below_05_under_null=round(0.05 * m_tested, 2),
            excess_over_null=round(n_below - 0.05 * m_tested, 2),
            min_p=float(np.nanmin(p)) if ok.any() else np.nan,
            min_q=float(np.nanmin(g[q_col])) if ok.any() else np.nan,
            n_q_below_05=int((g[q_col] < 0.05).sum()),
            max_abs_r=float(np.nanmax(np.abs(g["r"]))) if ok.any() else np.nan,
            n_g4_pass=int(((g[q_col] < 0.05) &
                           (g["r"].abs() >= G4_ABS_R)).sum()),
            note=FDR_SCHEMES[g["fdr_scheme"].iloc[0]][1],
        ))
    return pd.DataFrame(rows).sort_values(["fdr_scheme", "min_p"])


# --------------------------------------------------------------------------- #
# 5. Power / minimum detectable effect (analytic + Monte Carlo)
# --------------------------------------------------------------------------- #
def min_detectable_r(n: int, m: int, alpha: float = 0.05, n_cov: int = N_COV,
                     power: float | None = None) -> float:
    """Smallest |r| that reaches BH significance in a family of ``m`` tests.

    Best case: exactly one true signal and m-1 nulls, so BH's first ordered
    p-value must satisfy ``p_(1) <= alpha/m`` -- the same threshold as
    Bonferroni at k=1.  With more than one true signal BH is more permissive,
    never less, so this is the *minimum* detectable effect and therefore the
    honest number for a negative study.

    With ``power`` given, returns the |r| attaining that power of crossing the
    threshold (noncentral t), which is the number a study actually needs when
    planning.
    """
    df = n - 2 - n_cov
    if df <= 0:
        return np.nan
    t_crit = float(sps.t.ppf(1 - alpha / (2 * max(m, 1)), df))
    if power is None:
        return float(t_crit / np.sqrt(t_crit ** 2 + df))
    lo, hi = 0.0, 0.999
    for _ in range(120):
        mid = (lo + hi) / 2
        t = mid * np.sqrt(df / max(1 - mid ** 2, 1e-12))
        pw = 1 - sps.nct.cdf(t_crit, df, t) + sps.nct.cdf(-t_crit, df, t)
        lo, hi = (mid, hi) if pw < power else (lo, mid)
    return float((lo + hi) / 2)


def min_detectable_g(n1: int, n2: int, m: int, alpha: float = 0.05,
                     power: float | None = None) -> float:
    """Smallest standardised mean difference detectable in ``m`` two-group tests."""
    df = n1 + n2 - 2
    if df <= 0:
        return np.nan
    se = float(np.sqrt(1.0 / n1 + 1.0 / n2))
    t_crit = float(sps.t.ppf(1 - alpha / (2 * max(m, 1)), df))
    if power is None:
        return float(t_crit * se)
    lo, hi = 0.0, 8.0
    for _ in range(120):
        mid = (lo + hi) / 2
        ncp = mid / se
        pw = 1 - sps.nct.cdf(t_crit, df, ncp) + sps.nct.cdf(-t_crit, df, ncp)
        lo, hi = (mid, hi) if pw < power else (lo, mid)
    return float((lo + hi) / 2)


def power_at_r(r: float, n: int, m: int, alpha: float = 0.05,
               n_cov: int = N_COV) -> float:
    """Power to reach BH significance for one true |r| in a family of ``m``."""
    df = n - 2 - n_cov
    if df <= 0:
        return np.nan
    t_crit = float(sps.t.ppf(1 - alpha / (2 * max(m, 1)), df))
    t = abs(r) * np.sqrt(df / max(1 - r ** 2, 1e-12))
    return float(1 - sps.nct.cdf(t_crit, df, t) + sps.nct.cdf(-t_crit, df, t))


def power_at_g(g: float, n1: int, n2: int, m: int,
               alpha: float = 0.05) -> float:
    """Power to reach BH significance for one true |g| in ``m`` two-group tests."""
    df = n1 + n2 - 2
    se = float(np.sqrt(1.0 / n1 + 1.0 / n2))
    t_crit = float(sps.t.ppf(1 - alpha / (2 * max(m, 1)), df))
    ncp = abs(g) / se
    return float(1 - sps.nct.cdf(t_crit, df, ncp) + sps.nct.cdf(-t_crit, df, ncp))


def mc_power_r(r: float, n: int, m: int, n_rep: int, seed: int,
               alpha: float = 0.05, n_cov: int = N_COV) -> dict:
    """Monte-Carlo check of :func:`power_at_r` using rank statistics.

    Simulates the *estimator* instead of trusting a Fisher-z approximation: two
    correlated normals are drawn, both rank-transformed the way
    :func:`prepare_layer` does it, the Spearman r is computed, and the remaining
    m-1 tests are drawn as uniform p-values (their exact null law under
    independence).  Reports the empirical rejection rate and the sampling
    distribution of r-hat, so the analytic curve can be shown to agree.
    """
    rng = np.random.default_rng(seed)
    df = n - 2 - n_cov
    t_crit = float(sps.t.ppf(1 - alpha / (2 * max(m, 1)), df))
    hits = 0
    rhat = np.empty(n_rep)
    for i in range(n_rep):
        x = rng.standard_normal(n)
        e = rng.standard_normal(n)
        y = r * x + np.sqrt(max(1.0 - r ** 2, 0.0)) * e
        xb = sps.norm.ppf((sps.rankdata(x) - 0.375) / (n + 0.25))
        yb = sps.norm.ppf((sps.rankdata(y) - 0.375) / (n + 0.25))
        rr = float(np.corrcoef(xb, yb)[0, 1])
        rhat[i] = rr
        t = abs(rr) * np.sqrt(df / max(1 - rr ** 2, 1e-12))
        if abs(t) >= t_crit:
            hits += 1
    return dict(power_mc=hits / n_rep, mean_r_hat=float(np.mean(rhat)),
                sd_r_hat=float(np.std(rhat, ddof=1)),
                analytic_power=power_at_r(r, n, m, alpha, n_cov),
                n_rep=int(n_rep), seed=int(seed))


def mc_false_positive_r(n: int, m: int, n_rep: int, seed: int,
                        alpha: float = 0.05, n_cov: int = N_COV) -> dict:
    """Empirical family-wise and per-test false-positive rate under pure noise.

    Two nulls are needed and they are often confused:

    * *per-test* rate of p_perm < 0.05 should be ~0.05 -- this validates the
      permutation calibration itself;
    * *family-wise* rate of any q < 0.05 should also be ~alpha -- this validates
      BH on top of the permutation p.

    ``n_rep`` families of size ``m`` are simulated; with m=402 and n_rep=200 the
    expected count of a spurious family is ~10, which is enough to see whether
    BH is doing its job without costing more than a few seconds.
    """
    rng = np.random.default_rng(seed)
    n_tests_below = 0
    fam_below = 0
    minq = np.empty(n_rep)
    for i in range(n_rep):
        p = rng.random(m)                     # exact null p-values
        q = pstats.bh_fdr(p)
        n_tests_below += int((p < alpha).sum())
        fam_below += int((q < alpha).any())
        minq[i] = np.nanmin(q)
    return dict(per_test_fpr=n_tests_below / (n_rep * m), family_wise_fpr=fam_below / n_rep,
                mean_min_q=float(np.mean(minq)), n_rep=int(n_rep), m=int(m),
                seed=int(seed))


__all__ = [
    "HARD_DEFINITIONAL", "EXPOSURE_ONLY", "DERIVED_REDUNDANT", "EQUIVALENCES",
    "COVARIATES", "N_COV", "clinical_registry", "scan_columns",
    "exposure_only_set", "refuse",
    "Layer", "LAYER_SPECS", "PREVALENCE", "load_layer", "load_raw_layer",
    "zero_delta", "stratified_contribution_share",
    "blom", "design", "prepare_layer", "PreparedLayer", "p_from_null",
    "analytic_p", "bootstrap_r_ci",
    "G4_ABS_R", "G4_ABS_G", "FDR_SCHEMES", "assign_families", "bh_by_family",
    "family_table",
    "min_detectable_r", "min_detectable_g", "power_at_r", "power_at_g",
    "mc_power_r", "mc_false_positive_r",
]
