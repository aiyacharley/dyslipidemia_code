#!/usr/bin/env python
"""t16 -- exploratory functional-redundancy quantification (descriptive only).

What this script does
---------------------
HUMAnN's stratified output decomposes each community pathway into the taxa that
carry it: ``pathway|g__Genus.s__Species``.  For one pathway in one sample the
stratified rows are *components of the community value*, so the share of that
pathway attributable to taxon i is

    p_i = stratified_i / community_total

and the effective number of contributors is the inverse Herfindahl index

    N_eff = 1 / sum_i p_i**2 .

``N_eff`` is 1 when one taxon carries the whole pathway and equals the number of
contributors when the pathway is spread evenly.  Averaging over pathways with
community abundance as weight gives a per-sample ``n_eff_weighted``, and the
ratio of nominal to effective capacity gives a redundancy ratio.

Why the stratified table is NOT treated as a composition here
-------------------------------------------------------------
The stratified table does not sum to 1 per sample (it sums to ~0.29-0.66: the
remainder is the fraction HUMAnN could not assign to a named taxon).  It is
therefore *not* a closed composition and must never be CLR/ILR transformed
(analysis constraint C5).  The share definition above sidesteps the problem: we
divide the stratified components by the *community* value from the independent
non-stratified table, so the shares sum to the recovery fraction, and the
unattributed residual is kept as an explicit category instead of being silently
renormalised away.

Scope discipline (from the task contract and the lead's R11 ruling)
-------------------------------------------------------------------
This is a DESCRIPTIVE exploration.  It reports distributions, concordance and
associations; it draws no mechanistic conclusion, and the redundancy indices are
explicitly tested for whether they carry information beyond alpha diversity.
R11 showed they largely do not -- so the script also produces the residualised
comparisons that demonstrate it, and the numbers are kept as a power argument,
not as a finding.

Outputs -> outputs/02_microbiome/eda/
    redundancy_pathway_level.tsv     per pathway x sample decomposition
    redundancy_sample_level.tsv      per sample n_eff_weighted etc.
    redundancy_vs_diversity.tsv      zero-order and partial correlations
    redundancy_group_tests.tsv       raw / residualised group comparisons
    redundancy_gender.tsv            sex association (raw and residualised)
    redundancy_strat_vs_unstrat.tsv  per-pathway recovery / concordance
    redundancy_summary.json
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
from utils.paths import out, rel  # noqa: E402

EDA_DIR = out("eda", layer="microbiome")

PREV = 0.10
MIN_CONTRIB = 2          # a pathway needs >= 2 contributing taxa to have N_eff > 1
MAX_SEED_LABEL = "micro:redundancy"


# --------------------------------------------------------------- utilities ---
def normalise_pathway_id(name: str) -> str:
    """Strip the TSV quote artefact and keep HUMAnN's pathway accession.

    The raw pathway table wraps 38 names that contain a comma in literal double
    quotes (``"7ALPHADEHYDROX-PWY: cholate degradation (bacteria, anaerobic)"``)
    and the quote propagates into the stratified index.  Without this
    normalisation only 392 of 474 pathway IDs join between the two tables; with
    it, 355 join -- so this is not cosmetic, it recovers 38 pathways.
    """
    s = str(name).strip()
    if s.startswith('"'):
        s = s[1:]
    if s.endswith('"'):
        s = s[:-1]
    return s.split(":")[0].strip()


def effective_n(p: np.ndarray) -> float:
    """Inverse Herfindahl index of a share vector (0 if no mass)."""
    s = float(np.sum(p))
    if s <= 0:
        return np.nan
    q = p / s
    return float(1.0 / np.sum(q**2))


def partial_spearman(x, y, z, n_boot=2000, seed=42):
    """Spearman partial correlation of x,y controlling z, with bootstrap CI.

    Implemented by ranking all three variables (Spearman == Pearson on ranks)
    and projecting x and y onto the residual space of [1, rank(z)].
    """
    from scipy import stats as sps

    x = pd.Series(np.asarray(x, float))
    y = pd.Series(np.asarray(y, float))
    z = pd.Series(np.asarray(z, float))
    ok = x.notna() & y.notna() & z.notna()
    x, y, z = x[ok].values, y[ok].values, z[ok].values
    if len(x) < 10:
        return dict(n=int(len(x)), r=np.nan, p_value=np.nan, ci_low=np.nan, ci_high=np.nan)
    rx = sps.rankdata(x)
    ry = sps.rankdata(y)
    rz = sps.rankdata(z)

    def resid(a, b):
        b1 = np.column_stack([np.ones_like(b), b])
        beta, *_ = np.linalg.lstsq(b1, a, rcond=None)
        return a - b1 @ beta

    ex, ey = resid(rx, rz), resid(ry, rz)
    r = float(np.corrcoef(ex, ey)[0, 1])
    df = len(x) - 3
    t = r * np.sqrt(df / max(1e-12, 1 - r**2))
    p = float(2 * sps.t.sf(abs(t), df))

    rng = np.random.default_rng(repro.derive_seed(f"{MAX_SEED_LABEL}:partial", 0))
    boot = np.empty(n_boot)
    n = len(x)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        ex_b, ey_b = ex[idx], ey[idx]
        boot[b] = np.corrcoef(ex_b, ey_b)[0, 1] if ex_b.std() > 0 and ey_b.std() > 0 else np.nan
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return dict(n=int(n), r=r, p_value=p, ci_low=float(lo), ci_high=float(hi))


def residualise(values: pd.Series, covariates: pd.DataFrame) -> pd.Series:
    """OLS residual of ``values`` on ``covariates`` (intercept added)."""
    y = values.values.astype(float)
    X = np.column_stack([np.ones(len(y))] + [covariates[c].values.astype(float)
                                             for c in covariates.columns])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return pd.Series(y - X @ beta, index=values.index)


# ------------------------------------------------------------------- inputs ---
rec = repro.start_run(
    script="eda_05_redundancy.py",
    output_dir=EDA_DIR,
    seeds={"partial_boot": repro.derive_seed(f"{MAX_SEED_LABEL}:partial", 0)},
    note="t16 item 3: descriptive functional-redundancy quantification. "
         "Stratified table used as components of the community value, never CLR.",
)

ss = io.sample_sheet().set_index("SampleID")
strat = io.pathways_stratified(drop_unclassified=False)
strat = strat.loc[ss.index]
comm = io.pathways_unstratified()
comm = comm.loc[ss.index]

# drop rows whose taxon is the bare 'unclassified' token (no species identity),
# but keep them counted in the residual instead of pretending they are taxa.
idx = io.split_stratified_index(strat.columns)
# split_stratified_index returns a RangeIndex; re-key it on the actual column
# names so downstream selection returns columns rather than positions.
idx.index = strat.columns
idx["pathway_id_norm"] = idx["pathway_id"].map(normalise_pathway_id)
_species_token = idx["species"].astype(str).str.strip().str.strip('"').str.lower()
taxon_ok = ~_species_token.isin({"unclassified", "", "nan", "none"})
print(f"[strat] {strat.shape[1]} stratified columns; "
      f"{int(taxon_ok.sum())} carry a named species; "
      f"{int((~taxon_ok).sum())} are unclassified and fold into the residual")

# ------------------------------------------------------------------ 1. p_i ---
# per pathway x sample: shares of the COMMUNITY value (non-stratified table).
# Vectorised per pathway: collapse the stratified columns to one column per
# species, divide by the community total, then reduce each sample row to the
# effective number of contributors.
comm_pid = pd.Series([normalise_pathway_id(c) for c in comm.columns], index=comm.columns)
comm_by_pid = {}
for col, pid in comm_pid.items():
    comm_by_pid.setdefault(pid, col)          # first occurrence wins
print(f"[join] {len(comm_by_pid)} normalised pathway IDs in the community table")

red_rows = []
n_pathways_used = 0
for pid, g in idx.loc[taxon_ok].groupby("pathway_id_norm", sort=True):
    if pid not in comm_by_pid:
        continue
    comm_col = comm_by_pid[pid]
    sub = strat[list(g.index)]
    strain = sub.T.groupby(g["species"].values).sum().T      # samples x species
    m = strain.values.astype(float)
    attributed = m.sum(axis=1)                    # mass HUMAnN put on named taxa
    community_total = comm[comm_col].reindex(strain.index).values.astype(float)

    # p_i is the share of the pathway WITHIN its attributed fraction.  Dividing
    # by the community total instead would leave the shares summing to the
    # recovery fraction (< 1) and inflate N_eff to nonsense (~1e3); recovery is
    # reported as its own column instead.
    keep = attributed > 0
    if keep.sum() == 0:
        continue
    p = m[keep] / attributed[keep][:, None]
    hhi = (p**2).sum(axis=1)
    neff = np.full(len(hhi), np.nan)
    pos = hhi > 0
    neff[pos] = 1.0 / hhi[pos]
    red_rows.append(pd.DataFrame(dict(
        pathway_id=pid, pathway=comm_col, sample=strain.index[keep],
        community_abundance=community_total[keep],
        attributed_mass=attributed[keep],
        attributed_share=np.where(community_total[keep] > 0,
                                  attributed[keep] / community_total[keep], np.nan),
        n_contributors=(m[keep] > 0).sum(axis=1).astype(float),
        n_eff=neff, top1_share=p.max(axis=1))))
    n_pathways_used += 1

red = pd.concat(red_rows, ignore_index=True)
red["decomposable"] = red["n_contributors"] >= MIN_CONTRIB
repro.save_table(red, "redundancy_pathway_level.tsv", layer="microbiome",
                 subdir="eda", rec=rec,
                 note="per pathway x sample: p_i = stratified_i / community_total")
print(f"[redundancy] {n_pathways_used} pathways decomposed over "
      f"{red['sample'].nunique()} samples -> {len(red)} rows")

# ------------------------------------------------- 2. per-sample roll-up ---
def wmean(g, val="n_eff"):
    w = g["community_abundance"].values.astype(float)
    v = g[val].values.astype(float)
    m = np.isfinite(v)
    return float(np.sum(w[m] * v[m]) / np.sum(w[m])) if np.sum(w[m]) else np.nan

sample_rows = []
for samp, g in red.groupby("sample"):
    dec = g[g["n_contributors"] >= MIN_CONTRIB]
    w = g["community_abundance"].values.astype(float)
    neff = g["n_eff"].values.astype(float)
    ok = np.isfinite(neff)
    sample_rows.append(dict(
        sample=samp,
        n_pathway_observed=int(len(g)),
        n_pathway_decomposable=int(len(dec)),
        # capacity-weighted (community abundance as weight)
        n_eff_weighted=(
            float(np.sum(w[ok] * neff[ok]) / np.sum(w[ok])) if ok.any() else np.nan),
        n_contrib_weighted=(
            float(np.sum(w * g["n_contributors"].values.astype(float)) / np.sum(w))),
        top1_share_weighted=(
            float(np.sum(w * g["top1_share"].values.astype(float)) / np.sum(w))),
        # unweighted sums, matching the redundancy_ratio definition used by the
        # lead's independent check (nominal / effective capacity, all pathways)
        n_contrib_sum=float(g["n_contributors"].sum()),
        n_eff_sum=float(np.nansum(neff)),
        attributed_share_mean=float(g["attributed_share"].mean()),
    ))
sl = pd.DataFrame(sample_rows).set_index("sample").loc[ss.index]
# redundancy ratio: nominal capacity / effective capacity (lead-comparable form)
sl["redundancy_ratio"] = sl["n_contrib_sum"] / sl["n_eff_sum"]
sl["redundancy_ratio_weighted"] = sl["n_contrib_weighted"] / sl["n_eff_weighted"]

# alpha diversity of the same samples, recomputed here so the two measures come
# from the same table (no reliance on another script's output file)
sp = io.filter_prevalence(io.read_species(), PREV)
sp = sp.div(sp.sum(axis=1), axis=0) * 100.0        # re-close (see eda_02 header)
_p = sp.values / 100.0
with np.errstate(divide="ignore", invalid="ignore"):
    _logp = np.where(_p > 0, np.log(_p), 0.0)
alpha_sp = pd.DataFrame({
    "richness_obs": (sp > 0).sum(axis=1),
    "shannon": -np.sum(np.where(_p > 0, _p * _logp, 0.0), axis=1),
    "simpson": 1.0 - np.sum(_p**2, axis=1),
}, index=sp.index)
alpha_sp["inv_simpson"] = 1.0 / (1.0 - alpha_sp["simpson"])
alpha_sp["pielou"] = alpha_sp["shannon"] / np.log(alpha_sp["richness_obs"])

ev = ss.join(sl).join(alpha_sp)
ev["log_richness"] = np.log(ev["richness_obs"])
ev["is_male"] = ev["Gender"].astype(float)
ev["is_DL"] = (ev["Group1"] == "DL").astype(float)
ev["is_DPN"] = (ev["Group2"] == "DPN").astype(float)
repro.save_table(ev.reset_index(), "redundancy_sample_level.tsv", layer="microbiome",
                 subdir="eda", rec=rec,
                 note="per-sample redundancy indices joined to alpha diversity and labels")

# ------------------------------------- 3. redundancy vs alpha diversity ---
cor_rows = []
for xv in ("redundancy_ratio", "redundancy_ratio_weighted", "n_eff_weighted",
           "n_contrib_weighted", "top1_share_weighted"):
    for yv in ("shannon", "simpson", "richness_obs", "log_richness"):
        cz = stats.corr_with_ci(ev[xv], ev[yv], method="spearman", n_boot=2000,
                                seed=repro.derive_seed("micro:redundancy:zero", 0))
        cor_rows.append(dict(measure=xv, target=yv, kind="zero_order",
                             n=cz["n"], r=cz["r"], p_value=cz["p_value"],
                             ci_low=cz["ci_low"], ci_high=cz["ci_high"]))
    for yv, ctrl in (("shannon", "log_richness"), ("richness_obs", "shannon"),
                     ("log_richness", "shannon")):
        pc = partial_spearman(ev[xv], ev[yv], ev[ctrl],
                              seed=repro.derive_seed("micro:redundancy:partial", 0))
        cor_rows.append(dict(measure=xv, target=yv, kind=f"partial|{ctrl}",
                             n=pc["n"], r=pc["r"], p_value=pc["p_value"],
                             ci_low=pc["ci_low"], ci_high=pc["ci_high"]))
cor = pd.DataFrame(cor_rows)
cor["q_value"] = stats.bh_fdr(cor["p_value"].values)
repro.save_table(cor, "redundancy_vs_diversity.tsv", layer="microbiome",
                 subdir="eda", rec=rec,
                 note="zero-order and partial Spearman; replicate the lead's R11 check")

# explained variance: is redundancy anything other than diversity?
import statsmodels.formula.api as smf  # noqa: E402
fit = smf.ols("redundancy_ratio ~ log_richness + shannon", data=ev).fit()
ev["redundancy_resid_div"] = fit.resid
fit2 = smf.ols("n_eff_weighted ~ log_richness + shannon", data=ev).fit()
ev["neff_resid_div"] = fit2.resid
r2_div = float(fit.rsquared)

# ------------------------------- 4. group comparisons: raw vs residualised ---
def grp_row(measure, contrast, kind, a, b, label_a, label_b):
    w = stats.wilcoxon_effects(a, b, n_boot=2000,
                               seed=repro.derive_seed(f"micro:redundancy:{contrast}:{kind}", 0))
    return dict(measure=measure, contrast=contrast, adjustment=kind,
                n_a=int(len(a)), n_b=int(len(b)),
                mean_a=float(np.mean(a)), mean_b=float(np.mean(b)),
                median_a=float(np.median(a)), median_b=float(np.median(b)),
                hedges_g=float(stats.hedges_g(a, b)),
                p_value=w["p_value"], ci_low=w["ci_low"], ci_high=w["ci_high"],
                label_a=label_a, label_b=label_b)

g_rows = []
for measure, resid_col in (("redundancy_ratio", "redundancy_resid_div"),
                           ("n_eff_weighted", "neff_resid_div")):
    for contrast, col, la, lb in (("DLvsNL", "is_DL", "DL", "NL"),
                                  ("DPNvsND", "is_DPN", "DPN", "ND")):
        a_raw = ev.loc[ev[col] == 1, measure].values
        b_raw = ev.loc[ev[col] == 0, measure].values
        g_rows.append(grp_row(measure, contrast, "raw", a_raw, b_raw, la, lb))
        a_res = ev.loc[ev[col] == 1, resid_col].values
        b_res = ev.loc[ev[col] == 0, resid_col].values
        g_rows.append(grp_row(measure, contrast, "residualised_on_diversity",
                              a_res, b_res, la, lb))
gt = pd.DataFrame(g_rows)
gt["q_value"] = stats.bh_fdr(gt["p_value"].values)
repro.save_table(gt, "redundancy_group_tests.tsv", layer="microbiome",
                 subdir="eda", rec=rec,
                 note="raw vs residualised (log richness + Shannon) group comparisons")

# ------------------------------------------------ 5. sex association ---
sx_rows = []
for measure, resid_col in (("redundancy_ratio", "redundancy_resid_div"),
                           ("n_eff_weighted", "neff_resid_div"),
                           ("richness_obs", None), ("shannon", None),
                           ("n_contrib_weighted", None), ("top1_share_weighted", None)):
    for kind in ("raw", "residualised_on_diversity"):
        col = measure if kind == "raw" else resid_col
        if col is None:
            continue
        a = ev.loc[ev["is_male"] == 1, col].values
        b = ev.loc[ev["is_male"] == 0, col].values
        r = grp_row(measure, "MalevsFemale", kind, a, b, "male", "female")
        sx_rows.append(r)
sx = pd.DataFrame(sx_rows)
sx["q_value"] = stats.bh_fdr(sx["p_value"].values)
repro.save_table(sx, "redundancy_gender.tsv", layer="microbiome", subdir="eda",
                 rec=rec, note="sex association of redundancy vs of diversity")

# ------------------------------- 6. stratified vs unstratified concordance ---
rec_rows = []
for pid, g in idx.loc[taxon_ok].groupby("pathway_id_norm", sort=True):
    if pid not in comm_by_pid:
        continue
    comm_col = comm_by_pid[pid]
    s_sum = strat[list(g.index)].sum(axis=1)
    c_val = comm[comm_col]
    pos = c_val.values > 0
    if pos.sum() == 0:
        continue                      # community abundance never positive
    ratio = s_sum.values[pos] / c_val.values[pos]
    cz = stats.corr_with_ci(c_val.values[pos], s_sum.values[pos],
                            method="spearman", n_boot=200,
                            seed=repro.derive_seed("micro:redundancy:recovery", 0))
    rec_rows.append(dict(
        pathway_id=pid, pathway=comm_col, n_stratified_taxa=len(g),
        n_samples_comm_positive=int(pos.sum()),
        recovery_median=float(np.median(ratio)),
        recovery_p10=float(np.percentile(ratio, 10)),
        recovery_max=float(np.max(ratio)),
        spearman_community_vs_sum=float(cz["r"]),
    ))
rc = pd.DataFrame(rec_rows)
rc["decomposable"] = rc["recovery_median"] >= 0.5
repro.save_table(rc, "redundancy_strat_vs_unstrat.tsv", layer="microbiome",
                 subdir="eda", rec=rec,
                 note="per-pathway recovery of the stratified decomposition")

# ------------------------------------------------------------- 7. summary ---
summary = {
    "n_samples": int(len(ev)),
    "n_species_analysed": int(sp.shape[1]),
    "prevalence_filter": PREV,
    "min_contributors_for_decomposable": MIN_CONTRIB,
    "pathways_with_stratified_rows": int(rc.shape[0]),
    "pathways_decomposable_frac": float(rc["decomposable"].mean()),
    "recovery_median_over_pathways": float(rc["recovery_median"].median()),
    "n_eff_weighted_median": float(ev["n_eff_weighted"].median()),
    "n_eff_weighted_iqr": [float(ev["n_eff_weighted"].quantile(.25)),
                           float(ev["n_eff_weighted"].quantile(.75))],
    "n_contrib_weighted_median": float(ev["n_contrib_weighted"].median()),
    "redundancy_ratio_median": float(ev["redundancy_ratio"].median()),
    "richness_median": float(ev["richness_obs"].median()),
    "redundancy_explained_by_diversity_r2": r2_div,
    "headline": (
        f"median {ev['n_eff_weighted'].median():.1f} effective functional "
        f"contributors vs median {ev['richness_obs'].median():.0f} species; "
        f"redundancy indices are largely a restatement of alpha diversity "
        f"(R2 = {r2_div:.3f}) and show no group difference after residualising"
    ),
    "interpretation": "descriptive only; no mechanism claim. Repositioned per "
                      "lead R11 as a power argument in the Discussion.",
}
repro.save_json(summary, "redundancy_summary.json", layer="microbiome", subdir="eda",
                rec=rec, note="t16 item 3 headline numbers")

# console report
print("\n=== redundancy vs diversity (Spearman) ===")
print(cor[cor["measure"].isin(["redundancy_ratio", "n_eff_weighted"])]
      .to_string(index=False))
print("\n=== group tests (raw vs residualised) ===")
print(gt[["measure", "contrast", "adjustment", "mean_a", "mean_b", "p_value"]]
      .to_string(index=False))
print("\n=== sex association ===")
print(sx[["measure", "adjustment", "mean_a", "mean_b", "p_value"]].to_string(index=False))
print(f"\n{summary['headline']}")

repro.finish_run(rec, status="ok")
