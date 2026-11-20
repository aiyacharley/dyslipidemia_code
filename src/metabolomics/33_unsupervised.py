# -*- coding: utf-8 -*-
"""t17 step 3 -- unsupervised structure, and honest limits on it.

The revision's own critic said the previous round "used PLS-DA as if it were a
test, without permutation and without covariates".  This script does the
unsupervised part properly and *negatively*: it establishes how much of the
variance is structured at all, and whether that structure tracks the outcome or
the covariates.

Order of operations, and why:

1. PCA on CLR (primary transform, justified in ``31_metab_qc.py``) plus
   quantile-normalised log2 as a sensitivity analysis.
2. For each of PC1-PC5, test association with Group1, Group2, the four cells,
   sex, age, BMI and the run-order proxy.  This is what separates "biological
   axis" from "sex axis" -- NEG PC1 turned out to be the latter in the probe.
3. PERMANOVA on Aitchison distance for every grouping, **and** the same
   PERMANOVA restricted to each sex, because with a 14% vs 52% male split a
   whole-cohort PERMANOVA can be driven entirely by sex composition.
4. Hierarchical clustering (Ward, Aitchison) with silhouette over k=2..6 and
   adjusted Rand index against the real labels.  If clustering does not
   recover the groups, that is a result and is reported as one.
5. Export the matrices + design for the PLS-DA / limma step in R.

The multiple-testing family here is "the set of PERMANOVA tests in this table":
five groupings x two modes x two transforms is already a family with no
pre-specified primary, so BH is applied across the whole table and the
unadjusted p-values are kept for transparency.

Outputs (``outputs/03_metabolomics/eda/unsupervised/``)
----------------------------------------------------------
pca_variance_{mode}.tsv, pca_scores_{mode}.tsv, pca_loadings_{mode}.tsv
pc_association_tests.tsv      PC x covariate tests, BH-corrected
permanova_tests.tsv           grouping x mode x transform, BH-corrected
permanova_by_sex.tsv          the same restricted to females / males
cluster_quality.tsv           silhouette and ARI per k
cluster_assignments.tsv       Ward k=2 and k=4 labels per sample
export_{mode}_{transform}.tsv + export_design.tsv   inputs for the R step
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, silhouette_score

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

from utils import io, paths, repro                    # noqa: E402
from utils import stats as pstats                     # noqa: E402
import meta_common as M                               # noqa: E402

N_PERM = 4999
GROUPINGS = ("Group1", "Group2", "four_cell", "Gender")


def pca(mat: pd.DataFrame, n_comp: int = 10) -> dict:
    A = mat.to_numpy(float)
    z = (A - A.mean(0)) / A.std(0, ddof=1)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    var = s ** 2 / np.sum(s ** 2)
    scores = pd.DataFrame(u[:, :n_comp] * s[:n_comp],
                          index=mat.index,
                          columns=[f"PC{i+1}" for i in range(n_comp)])
    loadings = pd.DataFrame(vt[:n_comp].T, index=mat.columns,
                            columns=[f"PC{i+1}" for i in range(n_comp)])
    return {"scores": scores, "loadings": loadings, "var": var[:n_comp],
            "n": A.shape[0], "p": A.shape[1]}


def association_tests(scores: pd.DataFrame, md: pd.DataFrame,
                      order: np.ndarray) -> pd.DataFrame:
    """Is each PC tracking the outcome, a covariate, or nothing?"""
    rows = []
    for pc in scores.columns:
        v = scores[pc].to_numpy(float)
        for grouping in ("Group1", "Group2", "four_cell"):
            g = md[grouping].astype(str).to_numpy()
            lv = sorted(set(g))
            if len(lv) == 2:
                r = sps.mannwhitneyu(v[g == lv[0]], v[g == lv[1]])
                rows.append({"pc": pc, "test": "mannwhitney", "variable": grouping,
                             "stat": float(r.statistic), "p_value": float(r.pvalue)})
            else:
                r = sps.kruskal(*[v[g == x] for x in lv])
                rows.append({"pc": pc, "test": "kruskal", "variable": grouping,
                             "stat": float(r.statistic), "p_value": float(r.pvalue)})
        for cov in ("Gender", "Age", "BMI", "Shi_score"):
            r = sps.spearmanr(md[cov].to_numpy(float), v)
            rows.append({"pc": pc, "test": "spearman", "variable": cov,
                         "stat": float(r.statistic), "p_value": float(r.pvalue)})
        r = sps.spearmanr(order, v)
        rows.append({"pc": pc, "test": "spearman", "variable": "run_order_proxy",
                     "stat": float(r.statistic), "p_value": float(r.pvalue)})
    out = pd.DataFrame(rows)
    out["q_bh"] = pstats.bh_fdr(out["p_value"].to_numpy())
    return out


def permanova_block(mode: str, mat: pd.DataFrame, md: pd.DataFrame,
                    seed: int, label: str) -> list[dict]:
    d = np.asarray(pstats.aitchison_distance(mat), dtype=float)
    rows = []
    for grouping in GROUPINGS:
        g = md[grouping].astype(str).to_numpy()
        r = pstats.permanova_permutation(d, g, n_perm=N_PERM, seed=seed)
        rows.append({"mode": mode, "transform": label, "scope": "all subjects",
                     "grouping": grouping, "n_groups": len(set(g)),
                     **{k: v for k, v in r.items() if k != "permutation_null"}})
    return rows


def main() -> int:
    outdir = paths.out("03_metabolomics", "eda", "unsupervised")
    seeds = {"permanova": repro.derive_seed("permanova"),
             "cluster": repro.derive_seed("cluster")}
    rec = repro.start_run(__file__, output_dir=outdir, seeds=seeds,
                          note="t17 PCA / PERMANOVA / clustering and matrix export")
    try:
        io.verify_raw_inputs()
        md = io.read_metadata()
        order = np.array([M.sample_id_number(s) for s in io.analysis_samples()])
        design = M.design()
        # the R step needs SampleID as a column, not as a row name
        repro.save_table(design.reset_index().rename(columns={"index": "SampleID"}),
                         "export_design.tsv", layer="metabolomics",
                         subdir="eda/unsupervised", rec=rec,
                         note="covariates for the R PLS-DA / limma step")

        var_rows, all_assoc, perm_rows, perm_sex, clus_rows, clus_assign = \
            [], [], [], [], [], []

        for mode in M.MODES:
            mat = M.matrix(mode, "clr")
            sub_md = md.loc[mat.index]
            res = pca(mat)
            var_rows.append(pd.DataFrame({
                "mode": mode, "transform": "clr",
                "component": [f"PC{i+1}" for i in range(len(res["var"]))],
                "explained_var_pct": 100 * res["var"],
                "cumulative_pct": 100 * np.cumsum(res["var"]),
                "n_samples": res["n"], "n_features": res["p"]}))
            repro.save_table(res["scores"].reset_index().rename(
                columns={"index": "SampleID"}), f"pca_scores_{mode}.tsv",
                layer="metabolomics", subdir="eda/unsupervised", rec=rec)
            repro.save_table(res["loadings"].reset_index().rename(
                columns={"index": "feature_id"}), f"pca_loadings_{mode}.tsv",
                layer="metabolomics", subdir="eda/unsupervised", rec=rec)
            assoc = association_tests(res["scores"], sub_md, order)
            all_assoc.append(assoc.assign(mode=mode))

            # ---- PERMANOVA, whole cohort and within sex
            perm_rows += permanova_block(mode, mat, sub_md,
                                         seeds["permanova"], "clr")
            for sx, lab in ((0, "female"), (1, "male")):
                idx = sub_md["Gender"].to_numpy() == sx
                if idx.sum() < 25:
                    continue
                for grouping in ("Group1", "Group2"):
                    g = sub_md.loc[idx, grouping].astype(str).to_numpy()
                    if len(set(g)) < 2:
                        continue
                    d = np.asarray(
                        pstats.aitchison_distance(mat.loc[idx]), dtype=float)
                    r = pstats.permanova_permutation(d, g, n_perm=N_PERM,
                                                     seed=seeds["permanova"] + sx)
                    perm_sex.append({"mode": mode, "scope": lab,
                                     "n": int(idx.sum()), "grouping": grouping,
                                     **{k: v for k, v in r.items()
                                        if k != "permutation_null"}})

            # ---- sensitivity transform
            matq = M.matrix(mode, "quantile")
            perm_rows += permanova_block(mode, matq, md.loc[matq.index],
                                         seeds["permanova"] + 1, "quantile")

            # ---- hierarchical clustering on Aitchison distance
            D = np.asarray(pstats.aitchison_distance(mat), dtype=float)
            Z = linkage(squareform(D, checks=False), method="ward")
            for k in range(2, 7):
                lab = fcluster(Z, k, criterion="maxclust")
                sil = silhouette_score(D, lab, metric="precomputed")
                clus_rows.append({
                    "mode": mode, "k": k, "silhouette": float(sil),
                    "ari_Group1": float(adjusted_rand_score(
                        sub_md["Group1"].astype(str), lab)),
                    "ari_Group2": float(adjusted_rand_score(
                        sub_md["Group2"].astype(str), lab)),
                    "ari_Gender": float(adjusted_rand_score(
                        sub_md["Gender"].astype(str), lab)),
                    "sizes": ";".join(str(int((lab == c).sum()))
                                      for c in sorted(set(lab))),
                })
                if k in (2, 4):
                    clus_assign.append(pd.DataFrame({
                        "SampleID": mat.index, "mode": mode, "k": k,
                        "cluster": lab}))

            # ---- matrices for the R step
            for tr in ("clr", "quantile"):
                mm = M.matrix(mode, tr)
                repro.save_table(mm.reset_index().rename(
                    columns={"index": "SampleID"}),
                    f"export_{mode}_{tr}.tsv", layer="metabolomics",
                    subdir="eda/unsupervised", rec=rec,
                    note=f"{mode} {tr} matrix for ropls/limma (subjects only)")

        var_df = pd.concat(var_rows, ignore_index=True)
        repro.save_table(var_df, "pca_variance.tsv", layer="metabolomics",
                         subdir="eda/unsupervised", rec=rec)
        assoc_df = pd.concat(all_assoc, ignore_index=True)
        repro.save_table(assoc_df, "pc_association_tests.tsv",
                         layer="metabolomics", subdir="eda/unsupervised", rec=rec,
                         note="which PC tracks outcome vs covariate vs order")
        perm_df = pd.DataFrame(perm_rows)
        perm_df["q_bh"] = pstats.bh_fdr(perm_df["p_value"].to_numpy())
        repro.save_table(perm_df, "permanova_tests.tsv", layer="metabolomics",
                         subdir="eda/unsupervised", rec=rec,
                         note="Aitchison PERMANOVA, BH across the whole table")
        perm_sex_df = pd.DataFrame(perm_sex)
        perm_sex_df["q_bh"] = pstats.bh_fdr(perm_sex_df["p_value"].to_numpy())
        repro.save_table(perm_sex_df, "permanova_by_sex.tsv", layer="metabolomics",
                         subdir="eda/unsupervised", rec=rec,
                         note="within-sex PERMANOVA: removes sex composition")
        clus_df = pd.DataFrame(clus_rows)
        repro.save_table(clus_df, "cluster_quality.tsv", layer="metabolomics",
                         subdir="eda/unsupervised", rec=rec)
        repro.save_table(pd.concat(clus_assign, ignore_index=True),
                         "cluster_assignments.tsv", layer="metabolomics",
                         subdir="eda/unsupervised", rec=rec)

        print(var_df.pivot_table(index="component", columns="mode",
                                 values="explained_var_pct").to_string())
        print()
        print(perm_df[["mode", "transform", "scope", "grouping", "pseudo_f",
                       "r2", "p_value", "q_bh"]].to_string(index=False))
        print()
        print(perm_sex_df[["mode", "scope", "n", "grouping", "pseudo_f", "r2",
                           "p_value", "q_bh"]].to_string(index=False))
        print()
        print(clus_df.to_string(index=False))
        repro.finish_run(rec, status="ok")
        return 0
    except Exception as exc:                       # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    sys.exit(main())
