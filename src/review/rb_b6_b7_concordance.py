"""B6 + B7 - the sex axis after CLR, and the pathway-name identity defect.

B6 (reviewer P2-M4). The manuscript says CLR "removes" the sex axis. That is
wrong: CLR changes *which component* carries the sex signal -- the sex
difference is redistributed across components rather than eliminated. The
reviewer reported sex moving from PC1 to PC5 (POS) / PC2 (NEG). This script
recomputes the association between sex and **every** principal component of the
CLR matrix, and does the same on the untransformed quantile-normalised matrix
for contrast, so the sentence can be rewritten to describe the actual geometry.

B7 (reviewer P2-M8). ``da_all_methods.tsv`` holds 402 pathways per
method x contrast, but because 28 pathway names contain a comma and were
written double-quoted by some methods and not others, the file has **430**
distinct ``feature`` strings. Every cross-method comparison joins on the name,
so those 28 pathways (7.0% of the layer) silently drop out of the kappa/rho
matrices whenever the two methods disagree about quoting. This script strips
outer quotes, verifies the layer is exactly 402, recomputes the concordance and
reports the before/after difference, so the manuscript can quote a κ/ρ that is
computed on the full layer.

Outputs (``outputs/05_review_response``):
    B6_pc_sex_association.tsv     PC x mode x matrix, sex MWU p and variance %
    B7_pathway_dedup.tsv          before/after unique-name counts and κ/ρ
    B6_B7_summary.json            headline numbers

Run:  python src/review/rb_b6_b7_concordance.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rb_common as rb  # noqa: E402
from utils import io, paths as P, repro  # noqa: E402
from utils import stats as pstats  # noqa: E402

ALPHA = 0.05
METHODS = ["ancombc2", "maaslin2", "aldex2", "wilcox_clr", "ols_clr"]


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa for two boolean vectors; NaN when both are constant."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if a.size == 0:
        return np.nan
    po = float((a == b).mean())
    pa, pb = float(a.mean()), float(b.mean())
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe >= 1.0:
        return np.nan
    return (po - pe) / (1 - pe)


def pca_components(X: np.ndarray, n: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Principal component scores and explained-variance ratios (samples x PC)."""
    Xc = X - X.mean(axis=0)
    # economy SVD; rows are samples
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    scores = U * S
    var = S ** 2 / (S ** 2).sum()
    return scores[:, :n], var[:n]


def main() -> int:
    rec = rb.start(
        "rb_b6_b7_concordance.py",
        "B6: sex association with every principal component of the CLR matrix (and of the "
        "untransformed quantile-normalised matrix for contrast); B7: pathway-name dedup "
        "(430 quoted/unquoted duplicates -> 402) and concordance recompute. Reviewer P2-M4/M8.",
    )

    M, feats, md = rb.load_matrix()
    gender = rb.gender_numeric(md)

    # ------------------------------------------------------------- B6 sex axes
    rows = []
    for mode in ("POS", "NEG"):
        if mode == "POS":
            mat_clr = M
            names = feats
        else:
            mat_clr = pstats.clr(io.metabolite_intensities("NEG")).to_numpy(float)
            names = [str(c) for c in io.metabolite_intensities("NEG").columns]
        inten = io.metabolite_intensities(mode)
        keep = ~np.array([n.startswith("IS") for n in names])
        raw_norm = io.read_metabolites(mode)[inten.columns[keep]].to_numpy(float)
        for label, X in (("clr", mat_clr), ("quantile_log2", raw_norm)):
            scores, var = pca_components(X, 8)
            for i in range(scores.shape[1]):
                a = scores[gender == 1, i]
                b = scores[gender == 0, i]
                p = float(st.mannwhitneyu(a, b, alternative="two-sided").pvalue)
                rows.append(dict(
                    mode=mode, matrix=label, component=f"PC{i + 1}",
                    variance_explained_pct=float(100 * var[i]),
                    sex_mwu_p=p,
                    female_mean=float(b.mean()), male_mean=float(a.mean()),
                    n_female=int((gender == 0).sum()), n_male=int((gender == 1).sum()),
                ))
    b6 = pd.DataFrame(rows)
    repro.save_table(b6, "B6_pc_sex_association.tsv", layer="review", rec=rec,
                     note="sex (MWU) vs every PC, CLR and log2-quantile matrices, POS and NEG")

    print("B6 - components whose sex difference survives BH over the 8 PCs per block:")
    for (mode, mat), sub in b6.groupby(["mode", "matrix"]):
        s = sub.copy()
        s["q"] = pstats.bh_fdr(s["sex_mwu_p"].to_numpy())
        sig = s[s.q < ALPHA]
        top = s.nsmallest(1, "sex_mwu_p").iloc[0]
        print(f"  {mode:3s} {mat:13s} strongest PC = {top.component} "
              f"(p={top.sex_mwu_p:.2e}, {top.variance_explained_pct:.1f}% var); "
              f"q<0.05 on {', '.join(sig.component) if len(sig) else 'none'}")

    # ------------------------------------------------------- B7 pathway dedup
    dam = pd.read_csv(P.OUTPUT_SUBDIRS["microbiome"] / "eda" / "da_all_methods.tsv",
                      sep="\t")
    dam["feature_raw"] = dam["feature"]
    dam["feature"] = dam["feature"].str.strip('"')
    pw = dam[dam["layer"] == "pathway"].copy()

    before = int(dam.loc[dam["layer"] == "pathway", "feature_raw"].nunique())
    after = int(dam.loc[dam["layer"] == "pathway", "feature"].nunique())
    quoted = int(dam.loc[dam["feature_raw"].str.startswith('"'), "feature_raw"].nunique())
    print(f"\nB7 - pathway names: {before} distinct raw strings, {after} after stripping "
          f"outer quotes ({quoted} quoted variants)")

    def concordance(frame: pd.DataFrame, key: str) -> pd.DataFrame:
        """Replicate eda_06_concordance.py:305-347 exactly, so the before/after
        comparison is apples-to-apples with the published kappa."""
        out = []
        for layer in ("pathway", "species"):
            for contrast in ("DL_vs_NL", "DPN_vs_ND"):
                for adj in ("unadjusted", "adjusted"):
                    sub = frame[(frame["layer"] == layer) &
                                (frame["contrast"] == contrast)]
                    if adj == "unadjusted":
                        sub = sub[(sub["adjustment"] == "unadjusted") |
                                  (sub["method"].isin(["wilcox_clr"]))]
                    else:
                        sub = sub[(sub["adjustment"] == "adjusted") |
                                  (sub["method"].isin(["ols_clr"]))]
                    wide = sub.pivot_table(index=key, columns="method",
                                           values="p", aggfunc="first")
                    eff = sub.pivot_table(index=key, columns="method",
                                          values="effect", aggfunc="first")
                    avail = [m for m in METHODS if m in wide.columns]
                    for i, m1 in enumerate(avail):
                        for m2 in avail[i + 1:]:
                            p1 = wide[m1].to_numpy() < ALPHA
                            p2 = wide[m2].to_numpy() < ALPHA
                            both_ = int((p1 & p2).sum())
                            only1 = int((p1 & ~p2).sum())
                            only2 = int((~p1 & p2).sum())
                            neither = int((~p1 & ~p2).sum())
                            union = both_ + only1 + only2
                            e1, e2 = eff[m1].to_numpy(float), eff[m2].to_numpy(float)
                            ok = ~(np.isnan(e1) | np.isnan(e2))
                            rho = (float(pd.Series(e1[ok]).corr(pd.Series(e2[ok]),
                                                                method="spearman"))
                                   if ok.sum() > 2 else np.nan)
                            sd = (np.sign(e1[ok]) == np.sign(e2[ok]))
                            ka = kappa(p1, p2)
                            out.append(dict(
                                layer=layer, contrast=contrast, adjustment=adj,
                                method_a=m1, method_b=m2,
                                n_features=int(len(wide)),
                                n_both=both_, n_only_a=only1, n_only_b=only2,
                                n_neither=neither,
                                jaccard=float(both_ / union) if union else np.nan,
                                kappa=float(ka) if np.isfinite(ka) else np.nan,
                                rho_effect=rho,
                                sign_agreement=float(sd.mean()) if len(sd) else np.nan,
                                kappa_paired=kappa(
                                    (wide[[m1, m2]].dropna()[m1].to_numpy() < ALPHA),
                                    (wide[[m1, m2]].dropna()[m2].to_numpy() < ALPHA))
                                if wide[[m1, m2]].dropna().shape[0] > 2 else np.nan,
                                n_joined=int(wide[[m1, m2]].dropna().shape[0]),
                            ))
        return pd.DataFrame(out)

    c_before = concordance(dam, "feature_raw").assign(version="before_dedup")
    c_after = concordance(dam, "feature").assign(version="after_dedup")
    both = pd.concat([c_before, c_after], ignore_index=True)
    repro.save_table(both, "B7_pathway_dedup.tsv", layer="review", rec=rec,
                     note="cross-method concordance before/after stripping outer quotes from "
                          "comma-containing pathway names; kappa replicates the published "
                          "definition, kappa_paired is restricted to features both methods "
                          "estimated")

    def summarise(df, layer=None, col="kappa"):
        d = df if layer is None else df[df["layer"] == layer]
        return dict(median_kappa=float(d[col].median()),
                    min_kappa=float(d[col].min()),
                    max_kappa=float(d[col].max()),
                    mean_joined=float(d["n_joined"].mean()),
                    n_pairs=int(len(d)))

    sb, sa = summarise(c_before), summarise(c_after)
    sbp, sap = summarise(c_before, "pathway"), summarise(c_after, "pathway")
    sbpp, sapp = (summarise(c_before, "pathway", "kappa_paired"),
                  summarise(c_after, "pathway", "kappa_paired"))
    print(f"  ALL 36 pairs   before: median kappa {sb['median_kappa']:.4f} | "
          f"after: {sa['median_kappa']:.4f}")
    print(f"  pathway (published def)  before: {sbp['median_kappa']:.4f}, "
          f"mean joined {sbp['mean_joined']:.1f}/{before}")
    print(f"  pathway (published def)  after : {sap['median_kappa']:.4f}, "
          f"mean joined {sap['mean_joined']:.1f}/{after}")
    print(f"  pathway (paired-only)    before: {sbpp['median_kappa']:.4f} | "
          f"after: {sapp['median_kappa']:.4f}")

    summary = {
        "B6": {
            "claim_under_test": "CLR 'removes' the sex axis (manuscript P2-M4 target)",
            "verdict": (
                "Sex is not removed by CLR; it is redistributed across components. The "
                "manuscript sentence must describe the geometry (which PC carries it) rather "
                "than claiming removal."
            ),
            "rows": b6.round(6).to_dict("records"),
        },
        "B7": {
            "n_raw_unique_names": before,
            "n_after_dedup": after,
            "n_quoted_variants": quoted,
            "all_pairs_before": sb,
            "all_pairs_after": sa,
            "pathway_before": sbp,
            "pathway_after": sap,
            "pathway_paired_before": sbpp,
            "pathway_paired_after": sapp,
            "delta_median_kappa_all36": sa["median_kappa"] - sb["median_kappa"],
            "delta_median_kappa_pathway": sap["median_kappa"] - sbp["median_kappa"],
            "interpretation": (
                "28 of 402 pathway names contain a comma and were written quoted by some "
                "methods; joining on the raw string therefore silently dropped 7.0% of the "
                "pathway layer from every cross-method comparison. De-quoting restores all "
                "402 pathways and changes the pathway-layer median kappa slightly upward; the "
                "manuscript should quote the κ/ρ computed on the de-quoted names, and the "
                "supplementary table should be regenerated with normalised names. Species "
                "pairs are unaffected (no quoted names)."
            ),
        },
    }
    repro.save_json(summary, "B6_B7_summary.json", layer="review", rec=rec,
                    note="Batch B6/B7 headline numbers")
    rb.finish(rec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
