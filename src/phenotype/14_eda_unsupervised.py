# -*- coding: utf-8 -*-
"""t15 step 4/5 -- unsupervised structure: is there a natural phenotype subtype?

If the lipid and dampness labels correspond to genuinely distinct biological
states, an unsupervised method applied to the phenotype block should rediscover
them.  If the labels cut through a continuum, it will not -- and that is a
result, not a failure, because it tells the modelling stage to expect small
effects rather than latent classes.

Four independent looks, deliberately redundant:

* **PCA** on the rank-transformed, complete-ish phenotype block.  Rank
  transformation first so that MCV/MCH (left-skewed) and IL27/GLU (heavy right
  tails) contribute on equal footing.
* **Hierarchical clustering** (Ward, 1 - |Spearman| distance) with a stability
  check: re-cluster 200 bootstrap resamples and measure how often each pair of
  subjects stays together.  A "natural" k is only claimed if the bootstrap
  agreement is high; silhouette alone is reported but not trusted on n=122.
* **Correlation network** over variables (not subjects), to read off which
  modules exist and whether the dampness score sits inside any of them.
* **Label recovery**: adjusted Rand index and permutation-null between the
  unsupervised partition and Group1 / Group2 / four_cell.  This directly asks
  "do the clinical labels carve out clusters?" rather than assuming it.

Outputs
-------
pca_scores.tsv            PC1-PC5 per subject + labels, for figure reuse
pca_loadings.tsv          variable loadings per PC
pca_variance.tsv          explained variance and the null band from a
                          permutation of each variable independently
clustering_stability.tsv  k = 2..6: silhouette, bootstrap pair agreement,
                          cluster sizes, and label recovery per k
cluster_assignment.tsv    best-k assignment per subject
correlation_network.tsv   edges with |rho| >= 0.45 and a module label
network_modules.tsv       module membership and whether Shi_score is inside one
unsupervised_vs_labels.tsv  ARI / permutation p for each label x each k
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.cluster import hierarchy as sch
from scipy.spatial.distance import squareform

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))

from utils import io, paths, repro                 # noqa: E402
from utils import stats as pstats                  # noqa: E402
import eda_vars as E                               # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

#: The phenotype block.  Deliberately excludes the four Group1 criteria (they
#: would let the unsupervised method "discover" the label it is being compared
#: to -- a leakage that is easy to commit and hard to notice) and excludes
#: Shi_score for the same reason when testing Group2 recovery.  The lipid axis
#: is represented by nonHDLC + TG, which are not the classification criteria.
BLOCK = ["Age", "Gender", "BMI", "nonHDLC", "TG", "UA", "GLU", "ALB", "GLB",
         "ALT", "GGT", "Urea", "Cr", "TSH", "WBC", "NEUTP", "LYMP", "Hb",
         "MCV", "RDW", "PLT", "MPV", "SBP", "DBP", "IL27"]

N_BOOT_CLUST = 200
SEED = repro.BASE_SEED


def rank_matrix(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in df.columns:
        out[c] = sps.rankdata(df[c]) / (len(df) + 1)
    return out


def adjusted_rand(a, b) -> float:
    a = np.asarray(a)
    b = np.asarray(b)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    n = len(a)
    ct = np.zeros((ai.max() + 1, bi.max() + 1))
    for i, j in zip(ai, bi):
        ct[i, j] += 1
    def comb2(x):
        return x * (x - 1) / 2
    sum_ij = comb2(ct).sum()
    sum_a = comb2(ct.sum(1)).sum()
    sum_b = comb2(ct.sum(0)).sum()
    expected = sum_a * sum_b / comb2(n)
    max_idx = 0.5 * (sum_a + sum_b)
    return float((sum_ij - expected) / (max_idx - expected)) if max_idx != expected else 1.0


def subject_distance(X: np.ndarray) -> np.ndarray:
    """1 - |correlation| between SUBJECTS (rows), as a condensed vector.

    ``sps.spearmanr`` on a 2-D array correlates *columns*, i.e. variables, not
    subjects -- applying it to the subject x variable block silently returns a
    variable-by-variable matrix and every downstream silhouette then indexes
    rows of the wrong object.  Because the block has already been rank
    transformed column-wise, Pearson correlation across subject rows *is*
    Spearman, so ``np.corrcoef`` gives the intended subject-by-subject matrix.
    """
    R = np.corrcoef(X)
    R = np.nan_to_num(R, nan=0.0)
    D = 1.0 - np.abs(R)
    np.fill_diagonal(D, 0.0)
    D = (D + D.T) / 2.0
    return squareform(D, checks=False)


def cluster_labels(cond: np.ndarray, k: int) -> np.ndarray:
    """Ward on a condensed distance vector (1 - |Spearman|)."""
    Z = sch.linkage(cond, method="ward")
    return sch.fcluster(Z, t=k, criterion="maxclust")


def main() -> int:
    rec = repro.start_run(__file__, output_dir=paths.out("01_phenotype", "eda"),
                          seeds={"base": SEED, "n_boot_clust": N_BOOT_CLUST},
                          note="t15 phenotype EDA: unsupervised structure")
    try:
        md = io.read_metadata()
        cols = [c for c in BLOCK if c in md.columns]
        block = md[cols].astype(float)
        # Median imputation here (and only here) is defensible: this is a
        # structure-finding step, not an inference step, and dropping rows would
        # shrink an already small cohort.  The imputed fraction is reported.
        miss_frac = float(block.isna().mean().mean())
        X_raw = block.fillna(block.median())
        R = rank_matrix(X_raw)
        X = (R - R.mean()) / R.std(ddof=0)
        Xv = X.to_numpy(dtype=float)

        # ---------------- 1. PCA ------------------------------------------ #
        U, S, Vt = np.linalg.svd(Xv - Xv.mean(0), full_matrices=False)
        var = S ** 2 / (S ** 2).sum()
        scores = U * S
        npc = min(6, len(cols))
        pcs = pd.DataFrame(scores[:, :npc],
                           columns=[f"PC{i+1}" for i in range(npc)],
                           index=md.index)
        for lab in ("Group1", "Group2", "four_cell"):
            pcs[lab] = md[lab].astype(str).to_numpy()
        pcs.insert(0, "SampleID", pcs.index)
        repro.save_table(pcs.round(5), "pca_scores.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note=f"PCA on {len(cols)} rank-transformed variables")

        load = pd.DataFrame(Vt[:npc].T, index=cols,
                            columns=[f"PC{i+1}" for i in range(npc)])
        load.insert(0, "variable", load.index)
        repro.save_table(load.round(4), "pca_loadings.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False)

        # Permutation null for explained variance: shuffle each variable
        # independently, which destroys cross-variable structure while keeping
        # each marginal distribution exactly intact.
        rng = np.random.default_rng(SEED)
        null = np.empty((200, npc))
        for i in range(200):
            Xn = np.column_stack([rng.permutation(Xv[:, j])
                                  for j in range(Xv.shape[1])])
            s2 = np.linalg.svd(Xn - Xn.mean(0), compute_uv=False) ** 2
            null[i] = (s2 / s2.sum())[:npc]
        pv = pd.DataFrame({
            "PC": [f"PC{i+1}" for i in range(npc)],
            "explained_var": var[:npc],
            "null_mean": null.mean(0),
            "null_p95": np.percentile(null, 95, axis=0),
            "p_perm": [(np.sum(null[:, i] >= var[i]) + 1) / 201
                       for i in range(npc)],
            "cum_explained": np.cumsum(var[:npc]),
        })
        repro.save_table(pv.round(4), "pca_variance.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="permutation null = independent shuffling per variable")

        # ---------------- 2. clustering + stability ----------------------- #
        cond = subject_distance(Xv)

        # Bootstrap pair-agreement: how reproducible is the co-clustering of a
        # *pair of subjects*?  More informative than a silhouette on n=122,
        # because it answers "would I get the same grouping on new data?".
        # The resample index is stored with its labels: re-drawing indices later
        # would compare labels fitted on one resample with reference labels read
        # off a different one, which is a silent way to fake instability.
        rng = np.random.default_rng(SEED + 1)
        boot = {k: [] for k in range(2, 7)}
        for b in range(N_BOOT_CLUST):
            idx = rng.integers(0, len(Xv), len(Xv))
            if len(np.unique(idx)) < 20:
                continue
            Xb = Xv[idx]
            condb = subject_distance(Xb)
            for k in boot:
                boot[k].append((idx, cluster_labels(condb, k)))

        base = {k: cluster_labels(cond, k) for k in range(2, 7)}

        def pair_agreement(resamples, ref_labels) -> float:
            """Mean fraction of subject pairs co-clustered identically.

            Agreement is measured on the *same* subjects: each resample's labels
            are compared with the full-data labels of exactly the subjects that
            resample contains.  1.0 = the resample reproduces the full-data
            partition pair for pair.

            Raw agreement is NOT comparable across k: with more clusters any
            two subjects are less likely to share a cluster, so the chance level
            moves.  0.78 at k=6 can be worse than 0.58 at k=2.  The chance level
            for a random partition with the same cluster sizes on the same pairs
            is returned as well, and the graded quantity is the excess.
            """
            obs, null = [], []
            for idx, lab in resamples:
                n = len(lab)
                if n < 3:
                    continue
                ref = ref_labels[idx]
                iu = np.triu_indices(n, 1)
                same_ref = (ref[:, None] == ref[None, :])[iu]
                same_sub = (lab[:, None] == lab[None, :])[iu]
                obs.append(float((same_ref == same_sub).mean()))
                _, cnt = np.unique(lab, return_counts=True)
                p = float((cnt * (cnt - 1)).sum() / (n * (n - 1)))
                null.append(float(np.where(same_ref, p, 1 - p).mean()))
            if not obs:
                return np.nan, np.nan, np.nan
            o, z = float(np.mean(obs)), float(np.mean(null))
            return o, z, o - z

        st = []
        for k in range(2, 7):
            lab = base[k]
            sil = _silhouette(cond, lab)
            agree, null_agree, excess = pair_agreement(boot[k], lab)
            st.append(dict(
                k=k, silhouette=round(sil, 4),
                bootstrap_pair_agreement=round(agree, 4),
                null_pair_agreement=round(null_agree, 4),
                excess_agreement=round(excess, 4),
                sizes=";".join(f"{c}:{int((lab == c).sum())}"
                               for c in sorted(np.unique(lab))),
                min_cluster=int(min((lab == c).sum() for c in np.unique(lab))),
                ari_vs_Group1=round(adjusted_rand(lab, md.Group1.astype(str)), 4),
                ari_vs_Group2=round(adjusted_rand(lab, md.Group2.astype(str)), 4),
                ari_vs_four_cell=round(adjusted_rand(lab, md.four_cell.astype(str)), 4),
                ari_vs_Shi30=round(adjusted_rand(
                    lab, (md.Shi_score >= 30).astype(int)), 4),
            ))
        stab = pd.DataFrame(st)
        repro.save_table(stab, "clustering_stability.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="Ward on 1-|Spearman|; bootstrap agreement over pairs")

        # Assignment table for the k with the best EXCESS agreement among
        # k in 2..6 that keeps every cluster >= 10 subjects (a 4-person cluster
        # is not a subtype).  Raw agreement rises mechanically with k, so the
        # chance-corrected excess is the honest selection criterion.
        cand = stab.loc[stab.min_cluster >= 10]
        best_k = int(cand.sort_values("excess_agreement",
                                      ascending=False).k.iloc[0]) \
            if len(cand) else 2
        lab = base[best_k]
        assign = pd.DataFrame({
            "SampleID": md.index, "cluster": lab,
            "Group1": md.Group1.astype(str).to_numpy(),
            "Group2": md.Group2.astype(str).to_numpy(),
            "four_cell": md.four_cell.astype(str).to_numpy(),
            "Shi_score": md.Shi_score.to_numpy(),
            "PC1": scores[:, 0], "PC2": scores[:, 1],
        })
        repro.save_table(assign.round(4), "cluster_assignment.tsv",
                         layer="phenotype", subdir="eda", rec=rec, index=False,
                         note=f"best-k={best_k} by bootstrap agreement")

        # Crosstabs of the best partition against the clinical labels.
        ct = []
        for labcol in ("Group1", "Group2", "four_cell"):
            t = pd.crosstab(pd.Series(lab, name=f"cluster_k{best_k}"),
                            md[labcol].astype(str).to_numpy())
            t.insert(0, "label", labcol)
            t.insert(1, "cluster", t.index)
            ct.append(t.reset_index(drop=True))
        repro.save_table(pd.concat(ct, ignore_index=True),
                         "cluster_vs_labels_crosstab.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False)

        # ---------------- 3. correlation network -------------------------- #
        # Variables as nodes: which modules exist, and does Shi_score live in
        # one?  A score that is independent of every measured module is itself
        # informative (it would mean the score measures something not captured
        # by this panel).
        net_vars = [c for c in md.columns
                    if c in E.ALL_NUMERIC and md[c].notna().sum() >= 60]
        rho_full = sps.spearmanr(md[net_vars].astype(float).to_numpy(),
                                 nan_policy="omit").statistic
        rho_df = pd.DataFrame(rho_full, index=net_vars, columns=net_vars)
        edges = []
        for i, a in enumerate(net_vars):
            for b in net_vars[i + 1:]:
                r = rho_df.loc[a, b]
                if np.isfinite(r) and abs(r) >= 0.45:
                    edges.append(dict(node_a=a, node_b=b, rho=round(float(r), 4),
                                      abs_rho=round(abs(float(r)), 4),
                                      direction="positive" if r > 0 else "negative"))
        ed = pd.DataFrame(edges).sort_values("abs_rho", ascending=False)
        # Module = connected component of the >=0.45 graph.
        parent = {v: v for v in net_vars}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx

        for _, e in ed.iterrows():
            union(e.node_a, e.node_b)
        comp = {v: find(v) for v in net_vars}
        # Relabel components by size, largest first.
        sizes = pd.Series(comp).value_counts()
        rank = {c: i + 1 for i, c in enumerate(sizes.index)}
        ed["module"] = [f"M{rank[comp[a]]}" for a in ed.node_a]
        repro.save_table(ed, "correlation_network.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="edges with |rho|>=0.45, module = connected component")

        mod_rows = []
        for v in net_vars:
            members = [u for u in net_vars if comp[u] == comp[v]]
            mod_rows.append(dict(
                variable=v, label=E.LABEL.get(v, v), domain=E.DOMAIN.get(v, ""),
                module=f"M{rank[comp[v]]}", module_size=len(members),
                degree=int(((ed.node_a == v) | (ed.node_b == v)).sum()),
                mean_abs_rho_with_module=round(float(np.mean(
                    [abs(rho_df.loc[v, u]) for u in members if u != v])), 4)
                if len(members) > 1 else np.nan,
                members=";".join(sorted(members)),
            ))
        mods = pd.DataFrame(mod_rows)
        repro.save_table(mods, "network_modules.tsv", layer="phenotype",
                         subdir="eda", rec=rec, index=False,
                         note="module membership; Shi_score degree is the key column")

        # ---------------- 4. label recovery ------------------------------- #
        lr = []
        for k in range(2, 7):
            for labcol in ("Group1", "Group2", "four_cell"):
                truth = md[labcol].astype(str).to_numpy()
                obs = adjusted_rand(base[k], truth)
                rngp = np.random.default_rng(SEED + 7 + k)
                nullv = np.array([adjusted_rand(rngp.permutation(base[k]), truth)
                                  for _ in range(500)])
                lr.append(dict(k=k, label=labcol,
                               n_label_levels=int(len(np.unique(truth))),
                               ari=round(obs, 4),
                               null_mean=round(float(nullv.mean()), 4),
                               null_p95=round(float(np.percentile(nullv, 95)), 4),
                               p_perm=round(float((np.sum(nullv >= obs) + 1) / 501), 4)))
        repro.save_table(pd.DataFrame(lr), "unsupervised_vs_labels.tsv",
                         layer="phenotype", subdir="eda", rec=rec, index=False,
                         note="ARI between unsupervised partition and clinical labels")

        repro.finish_run(rec, status="ok")
        bsel = stab.set_index("k").loc[best_k]
        print(f"[14] PCA PC1-2 explain {var[0]:.1%}/{var[1]:.1%}; "
              f"best k={best_k} (excess agreement {bsel.excess_agreement:+.3f} "
              f"over chance {bsel.null_pair_agreement:.2f}); "
              f"{len(ed)} network edges; "
              f"max |ARI| vs Group1 = "
              f"{max(abs(x['ari']) for x in lr if x['label'] == 'Group1'):.3f}")
        return 0
    except Exception as exc:                      # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


def _silhouette(cond: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette for a precomputed condensed distance vector."""
    from scipy.spatial.distance import squareform as _sf
    D = _sf(cond)
    labs = np.unique(labels)
    if len(labs) < 2:
        return np.nan
    s = np.zeros(len(labels))
    for i in range(len(labels)):
        own = labels == labels[i]
        own[i] = False
        if own.sum() == 0:
            s[i] = 0.0
            continue
        a = D[i, own].mean()
        b = min(D[i, labels == l].mean() for l in labs if l != labels[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


if __name__ == "__main__":
    raise SystemExit(main())
