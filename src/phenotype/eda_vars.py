# -*- coding: utf-8 -*-
"""Variable registry and shared estimators for the phenotype exploratory scan (t15).

Why this module exists
----------------------
t15 is a *hypothesis-free* sweep of the clinical phenotype layer, so the list of
variables and the rules that classify them must live in exactly one place:
every downstream table (distributions, VIF, univariate tests, candidate grading)
reads the same registry, so a variable can never be "in scope" in one table and
silently absent from another.

Design decisions encoded here (and why)
---------------------------------------
1.  ``role`` separates *analytic* variables from variables that may only be
    described.  ``covariate`` = the three variables the analysis constraints
    (docs/02_analysis_constraints.md, C1/C3) allow into a model; ``primary``
    = a real candidate exposure/outcome; ``sensitivity`` = measured too poorly
    or too sparsely to carry a main claim (CRP 45.1 % missing + floor effect,
    WHR 43.4 % missing with 6 distinct values); ``descriptive`` = derived or
    ratio variables that are reported but never modelled; ``definitional`` =
    variables that *define* Group1 and therefore cannot be evidence (C6);
    ``design_bias`` = a variable whose group difference is produced by the
    sampling design rather than by biology (C13; Gender, 52.3 % male in DL vs
    14.1 % in NL).  The last two are different failure modes of the same
    sentence -- "this contrast is real but says nothing about the phenotype" --
    so they are tagged separately and both excluded from any finding list.
2.  Every between-group estimate is produced twice from the same function pair:
    an unadjusted rank estimate (Hodges-Lehmann shift + Cliff's delta) and a
    covariate-adjusted estimate on the inverse-normal transformed outcome
    (Age + Gender + BMI forced in, never step-selected), with a
    Freedman-Lane permutation p-value so the adjusted p does not depend on
    normality of the raw scale.  C3 makes the side-by-side presentation
    mandatory, not optional.
3.  Direction convention, used identically in every table: **positive = higher
    in the first-named group** (DL for DL-vs-NL, DPN for DPN-vs-ND).  The
    sign is therefore comparable across tables without re-reading the legend.
4.  No p-value is filtered out anywhere.  Complete tables are written; the
    grading script (14_eda_candidate_grading.py) is the only place a threshold
    is applied, and it records which rule fired for every grade.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from utils import stats as pstats

# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
#: Domain labels used to group variables in every table and figure.
DOMAINS = {
    "demography": "Demography / anthropometry",
    "lipid": "Lipid panel",
    "inflammation": "Inflammation / humoral immunity",
    "liver": "Liver function",
    "kidney": "Kidney function / metabolites",
    "thyroid": "Thyroid",
    "blood": "Blood count",
    "tumour": "Tumour markers",
    "haemodynamics": "Blood pressure",
    "score": "Dampness score",
}

#: (variable, label, unit, domain, role, note)
#: role in {covariate, primary, sensitivity, descriptive, definitional}
_SPEC = [
    # ---- demography -------------------------------------------------------
    ("Age", "Age", "years", "demography", "covariate", ""),
    # Gender is a forced covariate AND, in the lipid contrast, the single largest
    # "difference" in the whole scan -- which is why its role is not ``covariate``
    # but ``design_bias`` (C13): the imbalance is a property of how the groups
    # were assembled, so a significant Gender row must never be read as a
    # phenotype finding.
    ("Gender", "Male sex", "1=male", "demography", "design_bias",
     "0=female, 1=male; 23/44 (52.3%) male in DL vs 11/78 (14.1%) in NL, "
     "SMD 0.88 -> exposure-covariate collinearity, not a finding (C13)"),
    ("BMI", "Body mass index", "kg/m2", "demography", "covariate", ""),
    ("WHR", "Waist-to-hip ratio", "ratio", "demography", "sensitivity",
     "43.4% missing, only 6 distinct values (0.6-1.2) -> description only"),
    # ---- lipid panel (C6: defines Group1) --------------------------------
    ("TC", "Total cholesterol", "mmol/L", "lipid", "definitional",
     "Group1 criterion TC>=5.2"),
    ("TG", "Triglycerides", "mmol/L", "lipid", "definitional",
     "Group1 criterion TG>=1.7; 5 missing treated as criterion not met"),
    ("LDLC", "LDL cholesterol", "mmol/L", "lipid", "definitional",
     "Group1 criterion LDLC>=3.4"),
    ("HDLC", "HDL cholesterol", "mmol/L", "lipid", "definitional",
     "Group1 criterion HDLC<1.0"),
    ("nonHDLC", "Non-HDL cholesterol", "mmol/L", "lipid", "descriptive",
     "identically TC-HDLC; cannot co-enter a model with TC and HDLC"),
    # ---- inflammation / humoral immunity ---------------------------------
    ("CRP", "C-reactive protein", "mg/L", "inflammation", "sensitivity",
     "45.1% missing, floor effect (7/67 at 0, 13 distinct values)"),
    ("IL27", "Interleukin-27", "pg/mL", "inflammation", "primary",
     "right-skewed (skew 2.31), 22.1% missing"),
    ("RF", "Rheumatoid factor", "IU/mL", "inflammation", "primary",
     "semi-quantitative, 9 distinct values"),
    ("NA_IgA", "Nasopharyngeal IgA", "index", "inflammation", "primary",
     "semi-quantitative, 16 distinct values, 18.0% missing"),
    ("VCA_IgA", "VCA-IgA", "index", "inflammation", "primary",
     "semi-quantitative, 21 distinct values, 23.8% missing"),
    # ---- liver ------------------------------------------------------------
    ("ALB", "Albumin", "g/L", "liver", "primary", ""),
    ("GLB", "Globulin", "g/L", "liver", "primary",
     "significant only with Age+BMI; both sex strata n.s. -> sex-driven, "
     "demote (C13)"),
    ("TP", "Total protein", "g/L", "liver", "primary", ""),
    ("ALB_GLB", "Albumin/globulin ratio", "ratio", "liver", "descriptive",
     "reported to 1 decimal -> rounding artefact, not a continuous covariate; "
     "sex-driven, demote (C13)"),
    ("ALT", "Alanine aminotransferase", "U/L", "liver", "primary", ""),
    ("AST", "Aspartate aminotransferase", "U/L", "liver", "primary", ""),
    ("AST_ALT", "AST/ALT ratio", "ratio", "liver", "descriptive",
     "reported to 1 decimal -> rounding artefact"),
    ("GGT", "Gamma-glutamyl transferase", "U/L", "liver", "primary",
     "q_adj=0.44 after Age+Gender+BMI; sex strata p=0.27 / 0.089 -> "
     "sex-driven, demote (C13)"),
    ("TBA", "Total bile acids", "umol/L", "liver", "primary", "12.3% missing"),
    # ---- kidney / metabolites --------------------------------------------
    ("Urea", "Urea", "mmol/L", "kidney", "primary", ""),
    ("Cr", "Creatinine", "umol/L", "kidney", "primary", "unit confirmed umol/L"),
    ("eGFR", "eGFR (CKD-EPI 2009)", "mL/min/1.73m2", "kidney", "descriptive",
     "deterministic function of Cr + Age + Gender; redundant with them"),
    ("UA", "Uric acid", "umol/L", "kidney", "primary", ""),
    ("GLU", "Fasting glucose", "mmol/L", "kidney", "primary",
     "1 missing; skew 4.04 (one value 9.9)"),
    # ---- thyroid ----------------------------------------------------------
    ("TSH", "TSH", "mIU/L", "thyroid", "primary", ""),
    ("FT3", "Free T3", "pmol/L", "thyroid", "primary", ""),
    ("FT4", "Free T4", "pmol/L", "thyroid", "primary", ""),
    # ---- blood count ------------------------------------------------------
    ("WBC", "White blood cells", "10^9/L", "blood", "primary", ""),
    ("NEUTP", "Neutrophil %", "%", "blood", "primary",
     "percentage block: NEUTP+LYMP+MONOP+EOSINP+BASOP = 100"),
    ("NEUT", "Neutrophils", "10^9/L", "blood", "primary", ""),
    ("LYMP", "Lymphocyte %", "%", "blood", "primary", "see NEUTP"),
    ("LYM", "Lymphocytes", "10^9/L", "blood", "primary", ""),
    ("MONOP", "Monocyte %", "%", "blood", "primary", "see NEUTP"),
    ("MONO", "Monocytes", "10^9/L", "blood", "primary", ""),
    ("EOSINP", "Eosinophil %", "%", "blood", "primary",
     "3 missing -> percentage block does not close for those 3 rows"),
    ("EOSIN", "Eosinophils", "10^9/L", "blood", "primary", ""),
    ("BASOP", "Basophil %", "%", "blood", "primary",
     "13 distinct values, 13 at the minimum -> floor effect"),
    ("BASO", "Basophils", "10^9/L", "blood", "primary",
     "8 distinct values, 15 at the minimum -> floor effect"),
    ("RBC", "Red blood cells", "10^12/L", "blood", "primary", ""),
    ("Hb", "Haemoglobin", "g/L", "blood", "primary", ""),
    ("HCT", "Haematocrit", "%", "blood", "primary", ""),
    ("MCV", "MCV", "fL", "blood", "primary", "left-skewed (skew -1.53)"),
    ("MCH", "MCH", "pg", "blood", "primary", "left-skewed (skew -1.50)"),
    ("MCHC", "MCHC", "g/L", "blood", "primary", ""),
    ("RDW", "RDW", "%", "blood", "primary", "10 missing"),
    ("PLT", "Platelets", "10^9/L", "blood", "primary", ""),
    ("MPV", "MPV", "fL", "blood", "primary", ""),
    ("PDW", "PDW", "%", "blood", "primary", ""),
    ("PCT", "Plateletcrit", "%", "blood", "primary", ""),
    # ---- tumour markers ---------------------------------------------------
    ("AFP", "AFP", "ng/mL", "tumour", "primary", ""),
    ("CEA", "CEA", "ng/mL", "tumour", "primary", ""),
    # ---- haemodynamics ----------------------------------------------------
    ("SBP", "Systolic BP", "mmHg", "haemodynamics", "primary", "26.2% missing"),
    ("DBP", "Diastolic BP", "mmHg", "haemodynamics", "primary",
     "23.0% missing; skew 1.87"),
    # ---- dampness score ---------------------------------------------------
    ("Shi_score", "Dampness score (Shi)", "points", "score", "primary",
     "single integrated score; empirical gap (19,30); DEFINES Group2 exactly "
     "(C6b) -> its own DPN-vs-ND contrast is definitional, but its continuous "
     "value is a legitimate exposure in the dose-response module"),
]

VARIABLES = pd.DataFrame(
    [dict(variable=v, label=l, unit=u, domain=d, role=r, note=n)
     for v, l, u, d, r, n in _SPEC]
)

#: Analysis covariates, forced into every adjusted model (constraints C1/C3).
COVARIATES = ["Age", "Gender", "BMI"]

#: Variables that may carry a main claim in this phase.
CANDIDATE_VARS = VARIABLES.loc[
    VARIABLES.role.isin(["primary", "covariate"])
    & ~VARIABLES.variable.isin(["Gender"]), "variable"].tolist()

#: Definitional variables, per contrast.  The two axes of the design each have
#: their own tautology, and they are *not* the same set:
#:
#: * DL vs NL -- TC/TG/LDLC/HDLC are the four Group1 criteria (constraint C6),
#:   so their difference is definition, not evidence.
#: * DPN vs ND -- Shi_score defines Group2 exactly (verified: min DPN = 30,
#:   max ND = 19, all 61/61 concordant), so the score's own contrast is
#:   likewise definition.  Any *other* variable's dampness contrast is genuine.
#:
#: Putting this in one dict rather than two ad-hoc sets is what stops the second
#: tautology from being reported as the strongest finding in the scan.
DEFINITIONAL_BY_CONTRAST = {
    # C6: the four Group1 criteria, plus nonHDLC which is their exact linear
    # combination (TC - HDLC) -- keeping it unlabelled would have let a
    # by-construction contrast pass as an independent lipid finding.
    "DL_vs_NL": {"TC", "TG", "LDLC", "HDLC", "nonHDLC"},
    "DPN_vs_ND": {"Shi_score"},
    "four_cell": {"TC", "TG", "LDLC", "HDLC", "nonHDLC", "Shi_score"},
}

#: Union, for tables that need a single boolean.
BY_CONSTRUCTION = set().union(*DEFINITIONAL_BY_CONTRAST.values())

#: Variables whose group difference comes from how the groups were assembled
#: rather than from the biology of interest (C13).
#: Gender is the archetype: 52.3% male in DL vs 14.1% in NL (SMD 0.88). It is at
#: once a forced covariate and the largest raw contrast in the lipid scan, so
#: treating it as a finding would be circular.
DESIGN_BIAS = {"Gender"}

#: Variables whose apparent DL-vs-NL significance collapses once sex is handled
#: (Lead R10: GGT +0.266 with Age+BMI -> +0.139 adding Gender -> 0.271 in women,
#: 0.089 in men; GLB and ALB_GLB non-significant in both strata). Kept in every
#: table, but excluded from any finding list.
SEX_DRIVEN = {"GGT", "GLB", "ALB_GLB"}


def is_design_bias(variable: str) -> bool:
    """True when the variable's group difference reflects the design, not biology."""
    return variable in DESIGN_BIAS


def demote_reason(variable: str, contrast: str) -> str:
    """Short machine-readable reason a row may not be reported as a finding."""
    if is_definitional(variable, contrast):
        return "by_construction"
    if is_design_bias(variable):
        return "design_bias"
    if variable in SEX_DRIVEN:
        return "sex_driven_demote"
    return ""


def is_definitional(variable: str, contrast: str) -> bool:
    """True when ``variable``'s ``contrast`` difference is definition, not evidence."""
    if variable in DEFINITIONAL_BY_CONTRAST.get(contrast, set()):
        return True
    # four_cell is the omnibus over both axes, so it inherits either taint.
    if contrast == "four_cell":
        return any(variable in s for c, s in DEFINITIONAL_BY_CONTRAST.items()
                   if c != "four_cell")
    return False

#: Everything numeric that is scanned in the distribution tables.
ALL_NUMERIC = VARIABLES.variable.tolist()

#: Ordered variable-name -> display label (used by every figure).
LABEL = dict(zip(VARIABLES.variable, VARIABLES.label))
UNIT = dict(zip(VARIABLES.variable, VARIABLES.unit))
DOMAIN = dict(zip(VARIABLES.variable, VARIABLES.domain))
ROLE = dict(zip(VARIABLES.variable, VARIABLES.role))
NOTE = dict(zip(VARIABLES.variable, VARIABLES.note))


# --------------------------------------------------------------------------- #
# Transformations and effect sizes
# --------------------------------------------------------------------------- #
def int_transform(x) -> np.ndarray:
    """Rank-based inverse-normal transform (Blom), the adjusted-model outcome.

    The univariate screen is rank based, so the adjusted model must not switch
    to a raw scale that a single 9.9 mmol/L glucose or 371.9 pg/mL IL-27 value
    would dominate.  The transform makes the adjusted coefficient readable as
    "SD units of the rank" while keeping the model linear in covariates.
    """
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    out = np.full(x.shape, np.nan)
    r = sps.rankdata(x[ok])
    out[ok] = sps.norm.ppf((r - 0.375) / (ok.sum() + 0.25))
    return out


def cliffs_delta(a, b, n_boot: int = 2000, seed: int = 42) -> dict:
    """Cliff's delta (P(a>b) - P(a<b)) with a percentile bootstrap CI.

    Chosen over Cohen's d for the unadjusted column because the blood-count and
    semi-quantitative variables are ordinal-ish, heavy-tailed or floor-bounded;
    delta is a pure rank-probability effect size and stays in [-1, 1] there.
    Ties contribute 0.5 to U, so zero-inflated variables are handled honestly.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return dict(n_a=len(a), n_b=len(b), delta=np.nan,
                    ci_low=np.nan, ci_high=np.nan, n_boot=0)
    u = sps.mannwhitneyu(a, b, alternative="two-sided").statistic
    delta = 2.0 * u / (len(a) * len(b)) - 1.0
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        sa = rng.choice(a, len(a), replace=True)
        sb = rng.choice(b, len(b), replace=True)
        uu = sps.mannwhitneyu(sa, sb, alternative="two-sided").statistic
        boot[i] = 2.0 * uu / (len(sa) * len(sb)) - 1.0
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return dict(n_a=len(a), n_b=len(b), delta=float(delta),
                ci_low=float(lo), ci_high=float(hi), n_boot=int(n_boot))


def _ols(y: np.ndarray, X: np.ndarray) -> dict:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    rss = float(resid @ resid)
    sigma2 = rss / dof
    try:
        cov = sigma2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(X.shape[1], np.nan)
    t = beta / se
    p = 2 * sps.t.sf(np.abs(t), dof)
    return dict(beta=beta, se=se, t=t, p=p, rss=rss, dof=dof)


def usable_covariates(outcome: str, covariates=COVARIATES) -> list:
    """Covariates minus the outcome itself.

    Without this, asking for "the adjusted Age difference between DL and NL"
    would force Age into the model as a covariate of Age -- a perfect
    collinearity that silently produces a zero coefficient.  Gender is the same
    case.  Dropping the variable from its own covariate set is the only
    defensible choice; the dropped name is recorded in the output so the reader
    knows the model was thinner for those two rows.
    """
    return [c for c in covariates if c != outcome]


def _freedman_lane(y: np.ndarray, X: np.ndarray, j: int, n_perm: int,
                   seed: int) -> dict:
    """Freedman-Lane permutation test for coefficient ``j`` of design ``X``.

    Permuting the *outcome residuals* of the reduced model (rather than the raw
    outcome or the group label) keeps the covariates' real association with the
    outcome intact under the null (Freedman & Lane, 1983).  Permuting the group
    label instead would treat the observed Age/Gender/BMI imbalance as
    exchangeable, which is exactly the assumption C3 says is false here.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    fit_full = _ols(y, X)
    keep = [k for k in range(X.shape[1]) if k != j]
    fit_red = _ols(y, X[:, keep])
    fitted0 = X[:, keep] @ fit_red["beta"]
    resid0 = y - fitted0
    beta = float(fit_full["beta"][j])
    se = float(fit_full["se"][j])
    tcrit = sps.t.ppf(0.975, fit_full["dof"])
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        ystar = fitted0 + resid0[rng.permutation(n)]
        null[i] = _ols(ystar, X)["beta"][j]
    p_perm = (np.sum(np.abs(null) >= abs(beta) - 1e-12) + 1) / (n_perm + 1)
    partial_r2 = ((fit_red["rss"] - fit_full["rss"]) / fit_red["rss"]
                  if fit_red["rss"] > 0 else np.nan)
    return dict(n=n, beta=beta, se=se, ci_low=beta - tcrit * se,
                ci_high=beta + tcrit * se,
                p_ols=float(fit_full["p"][j]), p_perm=float(p_perm),
                partial_r2=float(partial_r2), n_perm=int(n_perm))


def freedman_lane_p(y: np.ndarray, term: np.ndarray, covariates: np.ndarray,
                    n_perm: int = 2000, seed: int = 42) -> dict:
    """Adjusted group effect on a continuous outcome (single term)."""
    covariates = np.asarray(covariates, dtype=float)
    if covariates.ndim == 1:
        covariates = covariates.reshape(-1, 1)
    X = np.column_stack([np.ones(len(y)), term, covariates])
    return _freedman_lane(np.asarray(y, dtype=float), X, 1, n_perm, seed)


def adjusted_two_group(df: pd.DataFrame, outcome: str, group_col: str,
                       level: str, covariates=COVARIATES,
                       n_perm: int = 2000, seed: int = 42) -> dict:
    """Covariate-adjusted effect of ``group_col == level`` on ``outcome``.

    Complete-case on (outcome, covariates) only; the group indicator is never
    missing.  Returns NaN-filled fields instead of raising when the cell is too
    small, so a complete table can still be written.
    """
    cov_names = usable_covariates(outcome, covariates)
    d = df[[outcome, group_col, *cov_names]].dropna()
    term = (d[group_col].astype(str) == level).to_numpy(dtype=float)
    if term.sum() < 3 or (1 - term).sum() < 3 or np.unique(term).size < 2:
        return dict(n=int(len(d)), n_level=int(term.sum()), beta=np.nan,
                    se=np.nan, ci_low=np.nan, ci_high=np.nan, p_ols=np.nan,
                    p_perm=np.nan, partial_r2=np.nan, n_perm=0,
                    adjusted_for="+".join(cov_names))
    y = int_transform(d[outcome].to_numpy(dtype=float))
    cov = d[cov_names].to_numpy(dtype=float) if cov_names else np.empty((len(d), 0))
    out = freedman_lane_p(y, term, cov, n_perm=n_perm, seed=seed)
    out["n_level"] = int(term.sum())
    out["adjusted_for"] = "+".join(cov_names) if cov_names else "(none)"
    return out


def two_by_two(df: pd.DataFrame, outcome: str,
               lipid_col: str = "Group1", damp_col: str = "Group2",
               lipid_level: str = "DL", damp_level: str = "DPN",
               covariates=COVARIATES, n_perm: int = 2000,
               seed: int = 42) -> dict:
    """Full 2x2 model: lipid + dampness + interaction, with covariates.

    Estimated on the inverse-normal outcome.  Three coefficients are reported,
    each with its own Freedman-Lane permutation p:

    ``damp``  DPN vs ND holding lipid status and Age/Gender/BMI fixed.  In this
              perfectly orthogonal design (39/39/22/22) this is also the
              marginal dampness contrast, so it answers C7 directly.
    ``lipid`` DL vs NL holding dampness fixed -- reported for completeness only
              (C6: the lipid contrast is contaminated by construction).
    ``inter`` dampness x lipid interaction, i.e. "does the dampness effect
              differ between lipid strata?".
    """
    cov_names = usable_covariates(outcome, covariates)
    cols = [outcome, lipid_col, damp_col, *cov_names]
    d = df[cols].dropna()
    lip = (d[lipid_col].astype(str) == lipid_level).to_numpy(dtype=float)
    dam = (d[damp_col].astype(str) == damp_level).to_numpy(dtype=float)
    if min(lip.sum(), (1 - lip).sum(), dam.sum(), (1 - dam).sum()) < 3:
        return {"n": int(len(d)), "n_cells": {}}
    y = int_transform(d[outcome].to_numpy(dtype=float))
    cov = d[cov_names].to_numpy(dtype=float) if cov_names else np.empty((len(d), 0))
    inter = lip * dam
    X = np.column_stack([np.ones(len(d)), dam, lip, inter, cov])
    out = {"n": int(len(d)), "n_cells": {
        "NLND": int(((lip == 0) & (dam == 0)).sum()),
        "NLDPN": int(((lip == 0) & (dam == 1)).sum()),
        "DLND": int(((lip == 1) & (dam == 0)).sum()),
        "DLDPN": int(((lip == 1) & (dam == 1)).sum())},
        "adjusted_for": "+".join(cov_names)}
    for name, j, off in (("damp", 1, 0), ("lipid", 2, 1), ("inter", 3, 2)):
        out[name] = _freedman_lane(y, X, j, n_perm, seed + off)
    return out


def kruskal_four_cell(df: pd.DataFrame, outcome: str,
                      cell_col: str = "four_cell") -> dict:
    """Kruskal-Wallis across the four cells + epsilon-squared.

    The omnibus test is reported next to the 2x2 model because it makes no
    additive assumption: if the interaction is real, the omnibus test is the
    honest place to see it before the interaction coefficient is believed.
    """
    d = df[[outcome, cell_col]].dropna()
    groups = [g[outcome].to_numpy(dtype=float)
              for _, g in d.groupby(cell_col, observed=True)]
    groups = [g for g in groups if len(g) >= 2]
    n = sum(len(g) for g in groups)
    k = len(groups)
    if k < 2 or n < 6:
        return dict(n=n, k=k, H=np.nan, p=np.nan, epsilon2=np.nan)
    h = sps.kruskal(*groups)
    eps2 = (h.statistic - k + 1) / (n - k) if n > k else np.nan
    return dict(n=n, k=k, H=float(h.statistic), p=float(h.pvalue),
                epsilon2=float(eps2))


# --------------------------------------------------------------------------- #
# Multiple testing
# --------------------------------------------------------------------------- #
def add_fdr(df: pd.DataFrame, family: str) -> pd.DataFrame:
    """BH-FDR within one outcome family (never globally across families).

    ``family`` is written into the table so the reader knows exactly which
    tests were corrected together -- the multiplicity statement is then
    auditable from the file itself.
    """
    d = df.copy()
    d["fdr_family"] = family
    if "p_unadj" in d.columns:
        d["q_unadj"] = pstats.bh_fdr(d["p_unadj"].to_numpy(dtype=float))
    if "p_adj" in d.columns:
        d["q_adj"] = pstats.bh_fdr(d["p_adj"].to_numpy(dtype=float))
    return d


def round_numeric_except_pq(df: pd.DataFrame, ndigits: int = 6) -> pd.DataFrame:
    """Round numeric columns to ``ndigits`` except p-value / q-value columns.

    p and q columns must keep full precision: downstream QC re-runs BH from
    the stored p-values and compares against the stored q at tight tolerance,
    so rounding p to 6 dp breaks exact FDR reproduction (e.g. a Wilcoxon p of
    ~1e-8 stored as 0.0).  Column names matched: a p/q token delimited by
    underscores or string edges (p_unadj, q_adj, damp_p, min_p, q_bh, ...).
    Percentile names p1/p99/q1/q3 are NOT matched.  12_eda_univariate carries
    an identical local copy (_round_numeric_except_pq) so its three tables
    round the same way.
    """
    import re as _re

    pq = df.columns[df.columns.str.contains(
        r"(?:^|_)p(?:$|_)|(?:^|_)q(?:$|_)|^p$|^q$", regex=True)]
    num = df.select_dtypes(include=[np.number]).columns.difference(pq)
    df = df.copy()
    df[num] = df[num].round(ndigits)
    return df


def describe_variable(x: pd.Series) -> dict:
    """Distribution shape summary; NaN-safe for heavily missing variables."""
    x = pd.to_numeric(x, errors="coerce").astype(float)
    v = x.dropna().to_numpy()
    n = int(v.size)
    if n == 0:
        return dict(n=0)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    lo_fence, hi_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    far_lo, far_hi = q1 - 3 * iqr, q3 + 3 * iqr
    sh_p = np.nan
    if 3 <= n <= 5000 and np.unique(v).size > 2:
        try:
            sh_p = float(sps.shapiro(v).pvalue)
        except Exception:
            sh_p = np.nan
    return dict(
        n=n, n_missing=int(x.isna().sum()),
        missing_pct=round(100.0 * x.isna().mean(), 2),
        n_distinct=int(np.unique(v).size),
        mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if n > 1 else np.nan,
        median=float(med), q1=float(q1), q3=float(q3), iqr=float(iqr),
        min=float(v.min()), max=float(v.max()),
        p1=float(np.percentile(v, 1)), p99=float(np.percentile(v, 99)),
        skew=float(sps.skew(v)), kurtosis=float(sps.kurtosis(v)),
        cv=float(np.std(v, ddof=1) / np.mean(v)) if n > 1 and np.mean(v) != 0 else np.nan,
        n_at_min=int((v == v.min()).sum()), n_at_max=int((v == v.max()).sum()),
        n_zero=int((v == 0).sum()),
        n_outlier_15iqr=int(((v < lo_fence) | (v > hi_fence)).sum()),
        n_extreme_3iqr=int(((v < far_lo) | (v > far_hi)).sum()),
        shapiro_p=sh_p,
        floor_bound=bool((v == v.min()).sum() >= max(5, 0.05 * n)),
    )


def vif_block(df: pd.DataFrame, variables, min_n: int = 30) -> pd.DataFrame:
    """VIF for one block of variables that could plausibly co-enter a model.

    Computed on the block's complete cases only, and the n is reported, because
    a single 59-variable VIF table on 122 subjects would be estimable in name
    only (n < p for most blocks once the 20+ partially missing variables are
    dropped).  Uses the standard VIF = 1/(1-R^2_j) definition.
    """
    cols = [c for c in variables if c in df.columns]
    d = df[cols].dropna()
    rows = []
    if len(d) < min_n or len(cols) < 2:
        for c in cols:
            rows.append(dict(variable=c, block_n=int(len(d)), vif=np.nan,
                             r2=np.nan, note="block not estimable (n too small)"))
        return pd.DataFrame(rows)
    X = d.to_numpy(dtype=float)
    for j, c in enumerate(cols):
        y = X[:, j]
        others = np.delete(X, j, axis=1)
        A = np.column_stack([np.ones(len(y)), others])
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ beta
        ss_res = float(resid @ resid)
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        vif = 1.0 / (1.0 - r2) if (r2 is not None and r2 < 1) else np.inf
        note = ""
        if r2 is not None and r2 >= 0.999:
            # Exact linear dependence: VIF is not "large", it is undefined.
            # Reporting inf alone would invite the reader to treat it as a
            # strong-but-tolerable correlation, so the cause is named.
            note = "singular: exact linear dependence within block"
        elif vif is not None and np.isfinite(vif) and vif >= 10:
            note = "high collinearity (VIF>=10)"
        rows.append(dict(variable=c, block_n=int(len(d)), r2=float(r2),
                         vif=float(vif), note=note))
    return pd.DataFrame(rows)


def mde_two_group(n1: float, n2: float, alpha: float = 0.05,
                  power: float = 0.80) -> dict:
    """Smallest standardised mean difference a two-group test can detect.

    Two-sample normal approximation, two-sided alpha, no covariate inflation::

        d = (z[1-alpha/2] + z[power]) * sqrt(1/n1 + 1/n2)

    Reported in the three currencies this project actually prints, because a
    reader who is told "g" and a reader who is told "delta" must both be able to
    check the claim:

    ``d``      Cohen's d (SD units)
    ``g``      Hedges g, i.e. ``d * (1 - 3/(4*(n1+n2) - 9))`` -- the small-sample
               correction used in ``candidate_signal_tiers.tsv``
    ``delta``  Cliff's delta, converted exactly for two equally variable normal
               distributions: ``delta = 2*Phi(d/sqrt2) - 1``

    A negative conclusion without this number is "absence of evidence" and a
    reviewer is entitled to say so; with it the claim becomes "an effect of this
    size would have been detected with 80% probability, and we saw that".
    """
    if not (np.isfinite(n1) and np.isfinite(n2)) or n1 < 3 or n2 < 3:
        return dict(mde_d=np.nan, mde_g=np.nan, mde_delta=np.nan,
                    n1=n1, n2=n2, alpha=alpha, power=power)
    z_a = float(sps.norm.ppf(1 - alpha / 2.0))
    z_b = float(sps.norm.ppf(power))
    d = (z_a + z_b) * float(np.sqrt(1.0 / n1 + 1.0 / n2))
    j = 1.0 - 3.0 / (4.0 * (n1 + n2) - 9.0)
    return dict(mde_d=d, mde_g=d * j,
                mde_delta=float(2.0 * sps.norm.cdf(d / np.sqrt(2.0)) - 1.0),
                n1=n1, n2=n2, alpha=alpha, power=power)


def power_two_group(n1: float, n2: float, effect_g: float,
                    alpha: float = 0.05) -> float:
    """Post-hoc power at the observed standardised effect (interpretive only)."""
    if not all(np.isfinite(v) for v in (n1, n2, effect_g)) or n1 < 3 or n2 < 3:
        return np.nan
    z_a = float(sps.norm.ppf(1 - alpha / 2.0))
    ncp = abs(effect_g) * float(np.sqrt(n1 * n2 / (n1 + n2)))
    return float(sps.norm.cdf(ncp - z_a) + sps.norm.cdf(-ncp - z_a))


def mde_slope(n: float, n_covariates: int = 0, alpha: float = 0.05,
              power: float = 0.80, sd_exposure: float = np.nan) -> dict:
    """Smallest detectable partial correlation for a continuous exposure.

    Uses the Fisher-z power formula, which is the standard for a partial
    correlation with ``q`` covariates::

        r = tanh( (z[1-alpha/2] + z[power]) / sqrt(n - 3 - q) )

    ``beta_per_u`` converts that r into the units printed in
    ``shi_doseresponse_linear.tsv`` (``beta_per10``): the outcome there is
    inverse-normal transformed, so its SD is ~1 and a standardised slope of r
    corresponds to ``r / sd(x)`` raw units of x.  The conversion is therefore
    approximate and is labelled as such wherever it is used.
    """
    if not np.isfinite(n) or n - 3 - n_covariates < 2:
        return dict(mde_r=np.nan, mde_beta_per_u=np.nan, n=n,
                    n_covariates=n_covariates)
    z_a = float(sps.norm.ppf(1 - alpha / 2.0))
    z_b = float(sps.norm.ppf(power))
    r = float(np.tanh((z_a + z_b) / np.sqrt(n - 3 - n_covariates)))
    conv = (r / sd_exposure) if (np.isfinite(sd_exposure) and sd_exposure > 0) else np.nan
    return dict(mde_r=r, mde_beta_per_u=conv, n=n, n_covariates=n_covariates)


def power_slope(n: float, r: float, n_covariates: int = 0,
                alpha: float = 0.05) -> float:
    """Post-hoc power for a partial correlation (interpretive only)."""
    if not (np.isfinite(n) and np.isfinite(r)) or n - 3 - n_covariates < 2:
        return np.nan
    if abs(r) >= 1:
        return 1.0
    z = float(np.arctanh(abs(r))) * float(np.sqrt(n - 3 - n_covariates))
    z_a = float(sps.norm.ppf(1 - alpha / 2.0))
    return float(sps.norm.cdf(z - z_a) + sps.norm.cdf(-z - z_a))


__all__ = [
    "VARIABLES", "COVARIATES", "CANDIDATE_VARS", "ALL_NUMERIC",
    "LABEL", "UNIT", "DOMAIN", "ROLE", "NOTE", "DOMAINS",
    "DEFINITIONAL_BY_CONTRAST", "BY_CONSTRUCTION", "DESIGN_BIAS",
    "SEX_DRIVEN", "is_definitional", "is_design_bias", "demote_reason",
    "int_transform", "cliffs_delta", "adjusted_two_group", "two_by_two",
    "kruskal_four_cell", "add_fdr", "describe_variable", "vif_block",
    "mde_two_group", "power_two_group", "mde_slope", "power_slope",
]
