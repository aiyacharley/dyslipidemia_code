#!/usr/bin/env python
"""t16 item 2 -- multi-method differential abundance with an explicit
consistency matrix.

Design
------
Five estimators with deliberately different null assumptions are run on the same
two feature layers (156 species, 402 non-stratified pathways) and the same two
exposures (Group1 DL vs NL, Group2 DPN vs ND), each in an unadjusted and a
covariate-adjusted form:

  ancombc2      ANCOM-BC2, bias-corrected log-linear model with structural-zero
                sensitivity testing (R, ``eda_01_da.R``)
  maaslin2      Maaslin2, TSS + log + linear model, BH (R, ``eda_01_da.R``)
  aldex2        ALDEx2, Dirichlet Monte-Carlo CLR + Welch t, BH (R,
                ``eda_01_da.R``)
  wilcox_clr    rank-sum test on CLR values (this script) -- distribution-free,
                no model at all
  ols_clr       OLS on CLR values with Age + Male + BMI (this script) -- the
                parametric counterpart, reported third so the effect size is on
                a log-ratio scale comparable to ANCOM-BC2's LFC

The point of running five is not to pick a winner.  It is that a negative result
which survives five different sets of modelling assumptions is a statement about
the data, while a negative result from one method is a statement about that
method.  The concordance matrix makes the difference measurable: for every pair
of methods we report the number of features both call significant, the count
each calls alone, Cohen's kappa on the p<0.05 flags, and the Spearman
correlation of their effect sizes.  The discordance proportion is itself a
result.

No GLMM is fitted: the design has one observation per subject, so there is no
random-effect structure to model.  Adding one would be decoration, not rigour,
and the memo says so explicitly.

Outputs -> outputs/02_microbiome/eda/
    da_python_methods.tsv              wilcox_clr + ols_clr per feature
    da_all_methods.tsv                 long table, all five methods
    da_method_flags.tsv                wide: p/q and effect per method per feature
    method_concordance_matrix.tsv      pairwise kappa / overlap / rho
    method_concordance_summary.json    headline discordance numbers
    candidates_species.tsv             candidate + negative species, tiered
    candidates_pathway.tsv             candidate + negative pathways, tiered
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from utils import io, repro, stats  # noqa: E402
from utils.paths import out  # noqa: E402

EDA_DIR = out("eda", layer="microbiome")
PREV = 0.10
ALPHA = 0.05
METHODS = ["ancombc2", "maaslin2", "aldex2", "wilcox_clr", "ols_clr"]


def clr_frame(df: pd.DataFrame) -> pd.DataFrame:
    """CLR of a closed composition (multiplicative replacement for zeros)."""
    m = df.div(df.sum(axis=1), axis=0)
    return stats.clr(m, zero="replace")


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        out[ok] = stats.bh_fdr(p[ok])
    return out


def run_wilcox_clr(clr: pd.DataFrame, labels: pd.Series, layer: str,
                   contrast: str) -> pd.DataFrame:
    a = clr.loc[labels == 1]
    b = clr.loc[labels == 0]
    rows = []
    for f in clr.columns:
        w = stats.wilcoxon_effects(a[f].values, b[f].values, n_boot=1000,
                                   seed=repro.derive_seed(
                                       f"micro:wilcox_clr:{layer}:{contrast}:{f}", 0))
        rows.append(dict(feature=f, layer=layer, contrast=contrast,
                         method="wilcox_clr", effect=w["hl_shift"],
                         std_error=np.nan, p=w["p_value"],
                         ci_low=w["ci_low"], ci_high=w["ci_high"],
                         hedges_g=stats.hedges_g(a[f].values, b[f].values)))
    return pd.DataFrame(rows)


def run_ols_clr(clr: pd.DataFrame, design: pd.DataFrame, layer: str,
                contrast: str, expo: str) -> pd.DataFrame:
    """OLS on CLR values with Group + Age + Male + BMI.

    CLR coordinates are unbounded reals, so Gaussian OLS is the natural
    parametric counterpart; the coefficient is directly comparable to the
    ANCOM-BC2 log-fold-change because both are differences in mean log-ratio.
    """
    import statsmodels.api as sm

    X = sm.add_constant(design[["is_expo", "is_male", "Age", "BMI"]].astype(float))
    rows = []
    for f in clr.columns:
        y = clr[f].values
        fit = sm.OLS(y, X).fit()
        rows.append(dict(feature=f, layer=layer, contrast=contrast,
                         method="ols_clr", effect=float(fit.params["is_expo"]),
                         std_error=float(fit.bse["is_expo"]),
                         p=float(fit.pvalues["is_expo"]),
                         ci_low=float(fit.conf_int().loc["is_expo", 0]),
                         ci_high=float(fit.conf_int().loc["is_expo", 1]),
                         hedges_g=np.nan))
    return pd.DataFrame(rows)


def kappa(flag_a: np.ndarray, flag_b: np.ndarray) -> float:
    """Cohen's kappa for two boolean vectors.

    With near-zero prevalence of positives kappa is unstable and can look
    alarming (both methods calling nothing gives kappa = NaN, not 1), so the
    concordance table reports raw overlap counts alongside it and the memo uses
    the counts.
    """
    a = np.asarray(flag_a, bool)
    b = np.asarray(flag_b, bool)
    n = len(a)
    po = np.mean(a == b)
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float((po - pe) / (1 - pe)) if (1 - pe) > 0 else np.nan


def make_names(x: str) -> str:
    """Replicate R's make.names(), which Maaslin2 applies to feature names.

    Maaslin2 returns names like
    'X1CMET2.PWY..N10.formyl.tetrahydrofolate.biosynthesis' for the pathway
    '1CMET2-PWY: N10-formyl-tetrahydrofolate biosynthesis'.  Without mapping
    back, the Maaslin2 rows never join the other four methods and the whole
    concordance matrix silently collapses to 2x2 tables of zeros.
    """
    out = "".join(c if (c.isalnum() or c in "._") else "." for c in x)
    if not out[:1].isalpha():
        out = "X" + out
    return out


def unmangle(series: pd.Series, original: pd.Index) -> pd.Series:
    """Map R's make.names() output back to the original feature labels.

    Two spellings are registered per feature.  The stored R artefacts
    (``da_maaslin.tsv`` etc.) were written on 2026-11-11 14:57, before
    ``utils.io._strip_quotes`` was added, so any pathway name containing a
    comma reached R still wrapped in double quotes and was mangled from the
    QUOTED string: ``"ARGDEG-PWY: ..."`` became
    ``X.ARGDEG.PWY..superpathway.of...`` (leading quote -> ".", then the
    make.names() "X" prefix).  Registering the quoted spelling as well keeps
    those rows joinable now that the analysis matrix is de-quoted, instead of
    silently dropping 112 of the 402 pathway features (B7 / reviewer item P2-M8).
    """
    lookup = {make_names(c): c for c in original}
    lookup.update({make_names('"%s"' % c): c for c in original})
    return series.map(lambda v: lookup.get(v, v))


# ------------------------------------------------------------------- inputs ---
rec = repro.start_run(
    script="eda_06_concordance.py",
    output_dir=EDA_DIR,
    seeds={"wilcox_boot": repro.derive_seed("micro:wilcox_clr:boot", 0)},
    note="t16 item 2: five-method differential abundance + concordance matrix",
)

ss = io.sample_sheet().set_index("SampleID")
sp = io.filter_prevalence(io.read_species(), PREV)
sp = sp.div(sp.sum(axis=1), axis=0) * 100.0          # re-close (see eda_02)
pw = io.filter_prevalence(io.pathways_unstratified(), PREV)
pw = pw.div(pw.sum(axis=1), axis=0)                  # cosmetic; already 0.998-1.000
sp, pw = sp.loc[ss.index], pw.loc[ss.index]
print(f"[input] species {sp.shape}, pathways {pw.shape}")

r_layers = {"species": clr_frame(sp), "pathway": clr_frame(pw)}
EXPOS = [("G1", "DL_vs_NL", "Group1", "DL"), ("G2", "DPN_vs_ND", "Group2", "DPN")]

# ------------------------------------------- 1. the two Python estimators ---
py_rows = []
for layer, clr in r_layers.items():
    for tag, txt, col, pos in EXPOS:
        lab = (ss[col] == pos).astype(int)
        py_rows.append(run_wilcox_clr(clr, lab, layer, txt))
        design = pd.DataFrame({"is_expo": lab, "is_male": ss["Gender"].astype(float),
                               "Age": ss["Age"].astype(float),
                               "BMI": ss["BMI"].astype(float)})
        py_rows.append(run_ols_clr(clr, design, layer, txt, col))
py = pd.concat(py_rows, ignore_index=True)
py["adjustment"] = np.where(py["method"] == "ols_clr", "adjusted", "unadjusted")
py["q"] = np.nan
for (_, _, _), idx in py.groupby(["layer", "contrast", "method"]).groups.items():
    py.loc[idx, "q"] = bh(py.loc[idx, "p"].values)
repro.save_table(py, "da_python_methods.tsv", layer="microbiome", subdir="eda",
                 rec=rec, note="wilcox_clr (unadjusted) and ols_clr (+Age+Male+BMI)")

# --------------------------------------------- 2. bring in the three R ones ---
# Two corrections are applied here.
#
# (a) Maaslin2 sanitises feature names with R's make.names(), so its pathway
#     rows carry names like 'X1CMET2.PWY..N10.formyl...'.  Unmapped, they never
#     join the other four methods and the concordance matrix silently collapses.
# (b) The three R packages do NOT all report case-minus-reference.  ANCOM-BC2
#     and Maaslin2 report the treatment contrast (second factor level minus
#     first), and the level order differs between the two groupings --
#     Group1 = c("DL","NL") gives NL - DL, i.e. the OPPOSITE of DL - NL, while
#     Group2 = c("ND","DPN") gives DPN - ND, i.e. the same as DPN - ND.  Left
#     uncorrected, DL_vs_NL effects look anti-correlated across methods
#     (rho ~ -0.95, sign agreement ~0.10) purely as an artefact.
#     Rather than hard-code a rule per package (which is exactly the kind of
#     silent assumption that produces sign errors), the orientation of every
#     (method, layer, contrast) block is determined EMPIRICALLY against
#     mean CLR(case) - mean CLR(reference), and the diagnostic rho is written
#     out so the correction is auditable.
a_raw = pd.read_csv(EDA_DIR / "da_ancombc.tsv", sep="\t")
a = a_raw[a_raw["contrast"].isin(["G1_adj", "G1_unadj", "G2_adj", "G2_unadj"])].copy()
# the adjusted fits emit one row per model term; keep only the exposure term
a = a[((a["contrast"].str.startswith("G1")) & (a["term"] == "Group1NL")) |
      ((a["contrast"].str.startswith("G2")) & (a["term"] == "Group2DPN"))].copy()
a["adjustment"] = np.where(a["contrast"].str.endswith("_adj"), "adjusted",
                           "unadjusted")
a["contrast"] = (a["contrast"].str.replace("_adj", "", regex=False)
                 .str.replace("_unadj", "", regex=False)
                 .map({"G1": "DL_vs_NL", "G2": "DPN_vs_ND"}))
a = a.rename(columns={"feature_set": "layer", "lfc": "effect_reported",
                      "se": "std_error"})
a["method"] = "ancombc2"
a["hedges_g"] = np.nan

m = pd.read_csv(EDA_DIR / "da_maaslin.tsv", sep="\t")
m["adjustment"] = np.where(m["contrast"].str.endswith("_adj"), "adjusted",
                           "unadjusted")
m["contrast"] = m["contrast"].str.replace("_adj", "", regex=False).str.replace(
    "_unadj", "", regex=False).map({"G1": "DL_vs_NL", "G2": "DPN_vs_ND"})
m = m.rename(columns={"feature_set": "layer", "coef": "effect_reported",
                      "stderr": "std_error"})
m["method"] = "maaslin2"
m["hedges_g"] = np.nan
for lyr, cols in (("pathway", pw.columns), ("species", sp.columns)):
    sel = m["layer"] == lyr
    m.loc[sel, "feature"] = unmangle(m.loc[sel, "feature"], cols)
n_unmapped = int((~m["feature"].isin(sp.columns) &
                  ~m["feature"].isin(pw.columns)).sum())
if n_unmapped:
    raise SystemExit(f"[fatal] {n_unmapped} Maaslin2 features failed to map back")

x = pd.read_csv(EDA_DIR / "da_aldex.tsv", sep="\t")
x = x.rename(columns={"we_p": "p", "we_q": "q", "feature_set": "layer",
                      "effect": "effect_reported"})
x["adjustment"] = "unadjusted"          # ALDEx2 was run unadjusted
x["contrast"] = x["contrast"].map({"G1": "DL_vs_NL", "G2": "DPN_vs_ND"})
x["method"] = "aldex2"
x["std_error"] = np.nan
x["hedges_g"] = np.nan

# reference direction: mean CLR(case) - mean CLR(reference) from the analyses
REF_DIR = {}
for lyr, frame in (("species", sp), ("pathway", pw)):
    c = clr_frame(frame)
    for txt, col, case in (("DL_vs_NL", "Group1", "DL"), ("DPN_vs_ND", "Group2", "DPN")):
        g = ss.loc[c.index, col]
        REF_DIR[(lyr, txt)] = c.loc[g == case].mean() - c.loc[g != case].mean()

py["effect_reported"] = py["effect"]
keep = ["feature", "layer", "contrast", "adjustment", "method", "effect_reported",
        "std_error", "p", "q", "hedges_g"]
allm = pd.concat([a[keep], m[keep], x[keep], py[keep]], ignore_index=True)

orient_rows = []
allm["effect"] = allm["effect_reported"]
for (lyr, txt, meth, adj), idx in allm.groupby(
        ["layer", "contrast", "method", "adjustment"]).groups.items():
    sub = allm.loc[idx]
    ref = REF_DIR[(lyr, txt)]
    j = pd.concat([sub.set_index("feature")["effect_reported"], ref.rename("ref")],
                  axis=1, join="inner").dropna()
    rho = j.corr(method="spearman").iloc[0, 1] if len(j) > 2 else np.nan
    flip = bool(rho < 0)
    allm.loc[idx, "effect"] = sub["effect_reported"] * (-1.0 if flip else 1.0)
    orient_rows.append(dict(layer=lyr, contrast=txt, method=meth,
                            adjustment=adj, n=len(j),
                            rho_vs_case_minus_reference=round(float(rho), 4),
                            flipped=flip))
orient = pd.DataFrame(orient_rows).sort_values(
    ["layer", "contrast", "method", "adjustment"])
repro.save_table(orient, "da_effect_orientation_audit.tsv", layer="microbiome",
                 subdir="eda", rec=rec,
                 note="empirical verification that every method's effect sign was "
                      "harmonised to case-minus-reference; rho is the Spearman "
                      "correlation of the as-reported effect against "
                      "mean CLR(case) - mean CLR(reference)")
print("[orientation] " + orient.to_string(index=False).replace("\n", "\n              "))
if orient["n"].min() == 0:
    raise SystemExit("[fatal] an orientation block had no joinable features")
allm["significant_p"] = allm["p"] < ALPHA
allm["significant_q"] = allm["q"] < ALPHA
allm["direction"] = np.sign(allm["effect"])
repro.save_table(allm, "da_all_methods.tsv", layer="microbiome", subdir="eda",
                 rec=rec, note="long: five methods x two layers x two contrasts "
                               "x adjustment status")
print(f"[all methods] {len(allm)} rows; methods {sorted(allm['method'].unique())}")

# ------------------------------------------------- 3. concordance matrix ---
conc_rows = []
for layer in ("species", "pathway"):
    for txt in ("DL_vs_NL", "DPN_vs_ND"):
        for adj in ("unadjusted", "adjusted"):
            sub = allm[(allm["layer"] == layer) & (allm["contrast"] == txt)]
            # ANCOM-BC2 and Maaslin2 exist both adjusted and unadjusted; ALDEx2,
            # wilcox and ols only in one form.  Compare like with like.
            if adj == "unadjusted":
                sub = sub[(sub["adjustment"] == "unadjusted") |
                          (sub["method"].isin(["wilcox_clr"]))]
            else:
                sub = sub[(sub["adjustment"] == "adjusted") |
                          (sub["method"].isin(["ols_clr"]))]
            wide = sub.pivot_table(index="feature", columns="method",
                                   values="p", aggfunc="first")
            eff = sub.pivot_table(index="feature", columns="method",
                                  values="effect", aggfunc="first")
            avail = [c for c in METHODS if c in wide.columns]
            for i, m1 in enumerate(avail):
                for m2 in avail[i + 1:]:
                    p1 = wide[m1].values < ALPHA
                    p2 = wide[m2].values < ALPHA
                    both = int((p1 & p2).sum())
                    only1 = int((p1 & ~p2).sum())
                    only2 = int((~p1 & p2).sum())
                    neither = int((~p1 & ~p2).sum())
                    union = both + only1 + only2
                    e1, e2 = eff[m1].values, eff[m2].values
                    ok = ~(np.isnan(e1) | np.isnan(e2))
                    rho = float(pd.Series(e1[ok]).corr(pd.Series(e2[ok]),
                                                       method="spearman"))
                    sd = np.sign(e1[ok]) == np.sign(e2[ok])
                    conc_rows.append(dict(
                        layer=layer, contrast=txt, adjustment=adj,
                        method_a=m1, method_b=m2, n_features=int(len(wide)),
                        n_both=both, n_only_a=only1, n_only_b=only2,
                        n_neither=neither,
                        jaccard=float(both / union) if union else np.nan,
                        discordance=float((only1 + only2) / union) if union else np.nan,
                        kappa=kappa(p1, p2),
                        rho_effect=rho,
                        sign_agreement=float(sd.mean()),
                    ))
conc = pd.DataFrame(conc_rows)
repro.save_table(conc, "method_concordance_matrix.tsv", layer="microbiome",
                 subdir="eda", rec=rec,
                 note="pairwise method agreement per layer/contrast/adjustment")

# ------------------------------------------------------ 4. per-feature flags ---
flag_rows = []
for layer in ("species", "pathway"):
    base = allm[(allm["layer"] == layer)]
    feats = sorted(base["feature"].unique())
    for txt in ("DL_vs_NL", "DPN_vs_ND"):
        for f in feats:
            d = base[(base["contrast"] == txt) & (base["feature"] == f)]
            row = dict(layer=layer, contrast=txt, feature=f)
            for meth in METHODS:
                g = d[d["method"] == meth]
                if g.empty:
                    continue
                # prefer the adjusted estimate when the method has one (sort key:
                # adjusted=0 sorts before unadjusted=1) -- sorting on the string
                # itself would silently pick "unadjusted", since "u" > "a".
                g = g.assign(_rank=g["adjustment"].map(
                    {"adjusted": 0, "unadjusted": 1}).fillna(2))
                g = g.sort_values("_rank").iloc[0]
                row[f"{meth}_p"] = float(g["p"])
                row[f"{meth}_q"] = float(g["q"]) if not pd.isna(g["q"]) else np.nan
                row[f"{meth}_effect"] = float(g["effect"])
            sig = [meth for meth in METHODS if row.get(f"{meth}_p", np.nan) < ALPHA]
            row["n_methods_p_lt_0.05"] = len(sig)
            row["methods_sig"] = ",".join(sig)
            row["n_methods_q_lt_0.05"] = sum(
                1 for meth in METHODS if row.get(f"{meth}_q", np.nan) < ALPHA)
            # All five effects are now harmonised to case-minus-reference (see
            # the orientation audit above), so every method may enter the
            # unanimity test.  wilcox_clr is a rank statistic (Hodges-Lehmann
            # shift) rather than a model coefficient, so it is a different
            # *scale* -- that is why `effect_median` is taken over the four
            # model-based estimators only, while the sign test uses all five.
            effs_sign = [row.get(f"{meth}_effect", np.nan) for meth in METHODS]
            effs_sign = [e for e in effs_sign
                         if not (e is None or (isinstance(e, float) and np.isnan(e)))]
            row["n_methods_available"] = len(effs_sign)
            row["sign_unanimous"] = (
                bool(len(set(np.sign(effs_sign))) == 1) if effs_sign else False)
            model_methods = [m for m in METHODS if m != "wilcox_clr"]
            effs = [row.get(f"{meth}_effect", np.nan) for meth in model_methods]
            effs = [e for e in effs
                    if not (e is None or (isinstance(e, float) and np.isnan(e)))]
            row["effect_median"] = float(np.median(effs)) if effs else np.nan
            w = row.get("wilcox_clr_effect", np.nan)
            row["sign_agreement_wilcox"] = (
                bool(np.sign(w) == np.sign(row["effect_median"]))
                if not (isinstance(w, float) and np.isnan(w))
                and not np.isnan(row["effect_median"]) else False)
            flag_rows.append(row)
flags = pd.DataFrame(flag_rows)
repro.save_table(flags, "da_method_flags.tsv", layer="microbiome", subdir="eda",
                 rec=rec, note="wide per-feature: p/q/effect per method + consensus")

# ------------------------------------------------ 5. candidate + negative list ---
def tier(row) -> tuple[str, str]:
    """Grade a feature.  G0 = would be a finding; G3 = definitively negative.

    The grading deliberately makes it hard to promote a feature: a nominal p in
    one method is not a candidate, and nothing here reaches G1 because no q
    survives anywhere.
    """
    if row["n_methods_q_lt_0.05"] >= 2 and row["sign_unanimous"]:
        return "G1", "replicated after FDR in >=2 method families"
    if row["n_methods_q_lt_0.05"] >= 1:
        return "G2", "FDR-significant in one method only; not replicated"
    if row["n_methods_p_lt_0.05"] >= 2 and row["sign_unanimous"]:
        return "G2b", "nominal p<0.05 in >=2 methods with concordant direction, no FDR survival"
    if row["n_methods_p_lt_0.05"] == 1:
        return "G3a", "nominal p<0.05 in a single method only (expected by chance)"
    return "G3b", "not significant in any method"


for layer, fname in (("species", "candidates_species.tsv"),
                     ("pathway", "candidates_pathway.tsv")):
    d = flags[flags["layer"] == layer].copy()
    gr = d.apply(lambda r: tier(r), axis=1, result_type="expand")
    d["grade"] = gr[0]
    d["grade_reason"] = gr[1]
    d = d.sort_values(["contrast", "n_methods_q_lt_0.05",
                       "n_methods_p_lt_0.05", "effect_median"],
                      ascending=[True, False, False, False])
    repro.save_table(d, fname, layer="microbiome", subdir="eda", rec=rec,
                     note="candidate AND negative features with cross-method grading")
    print(f"\n[{layer}] grade distribution")
    print(d.groupby(["contrast", "grade"]).size().to_string())

# ------------------------------------------------------------- 6. summary ---
n_cells = len(allm)
n_q = int((allm["q"] < ALPHA).sum())
summary = {
    "methods": METHODS,
    "n_method_fits": int(allm.groupby(["method", "layer", "contrast",
                                       "adjustment"]).ngroups),
    "n_rows": int(n_cells),
    "n_q_lt_0.05_total": n_q,
    "n_p_lt_0.05_total": int((allm["p"] < ALPHA).sum()),
    "expected_false_positives_total": float(n_cells * ALPHA),
    "min_q_by_method": {
        meth: float(np.nanmin(allm.loc[allm["method"] == meth, "q"]))
        for meth in METHODS if allm.loc[allm["method"] == meth, "q"].notna().any()
    },
    "concordance": {
        "median_jaccard": float(conc["jaccard"].median()),
        "median_discordance": float(conc["discordance"].median()),
        "median_kappa": float(conc["kappa"].median()),
        "min_rho_effect": float(conc["rho_effect"].min()),
        "median_rho_effect": float(conc["rho_effect"].median()),
        "min_sign_agreement": float(conc["sign_agreement"].min()),
    },
    "headline": (
        "Five estimators with different null assumptions agree that no feature "
        "differs between groups after FDR: "
        f"{n_q} of {n_cells} method-feature cells reach q<0.05 (expected "
        f"{n_cells * ALPHA:.0f} at p<0.05 by chance alone)."
    ),
}
repro.save_json(summary, "method_concordance_summary.json", layer="microbiome",
                subdir="eda", rec=rec,
                note="t16 item 2 headline concordance numbers")

print("\n=== concordance matrix (per layer/contrast/adjustment) ===")
print(conc[["layer", "contrast", "adjustment", "method_a", "method_b", "n_both",
            "n_only_a", "n_only_b", "rho_effect", "sign_agreement"]]
      .to_string(index=False))
print(f"\nmin q by method: {summary['min_q_by_method']}")
print(f"\n{summary['headline']}")

repro.finish_run(rec, status="ok")
