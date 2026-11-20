"""B4 + B5 - is the ether block special, or is it just "coherent, high-m/z, abundant"?

Reviewer P2-M3/P2-M5 ask the same question two ways. The manuscript shows that
the 41 pre-declared ether features have systematically larger |CLR beta| than
the other 548, but a block of features that are (a) chemically similar,
(b) elute near each other and (c) sit at the top of the abundance distribution
could show that without any ether-specific biology. Two different nulls are
therefore run, each holding one of those confounders fixed:

B4  *Coherence-matched module null.* Hierarchically cluster all 586 features on
    their CLR correlation, then build 41-feature non-ether blocks that match the
    ether block on internal coherence (mean |r|) and on abundance; report the
    block's median |rho| against that null.

B5  *Class-internal null.* Restrict to phosphatidylcholines only -- ether PCs
    versus diacyl PCs -- so headgroup, ionisation class and m/z range are held
    fixed by construction, and match diacyl features to each ether feature on
    abundance and m/z.

Both are reported with the draw count raised to the resolution the manuscript
needs (5,000 draws for the greedy matched null, which is the binding cost).

Outputs (``outputs/05_review_response``):
    B4_coherence_null.tsv        module table + matched null summary
    B4_null_draws.tsv            5,000 matched-null draws
    B5_class_internal_null.tsv   within-PC comparison + matched null
    B4_B5_summary.json           headline numbers

Run:  python src/review/rb_b4_b5_matched_blocks.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st
from scipy.cluster.hierarchy import fcluster, linkage

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rb_common as rb  # noqa: E402
from utils import repro  # noqa: E402

N_DRAW_MODULE = 5_000
N_DRAW_CLASS = 20_000


def main() -> int:
    rec = rb.start(
        "rb_b4_b5_matched_blocks.py",
        f"B4: coherence+abundance-matched non-ether 41-feature module null "
        f"({N_DRAW_MODULE:,} draws); B5: within-PC ether-vs-diacyl abundance+m/z-matched "
        f"null ({N_DRAW_CLASS:,} draws). Expert-review response to P2-M3/P2-M5.",
    )

    M, feats, md = rb.load_matrix()
    fs = rb.feature_sets(feats)
    cov = rb.covariate_block(md)
    ex = rb.exposures(md)
    y = ex["ln_TG_HDLC_ratio"]
    ok = ex["ok_ratio"]
    ether = fs["ether"]
    plas = fs["plasmalogen"]
    is_pc = fs["is_pc"]

    # per-feature partial Spearman vs exposure (Age+Gender+BMI adjusted)
    Z = np.column_stack([md["Age"].to_numpy(float), rb.gender_numeric(md),
                         md["BMI"].to_numpy(float)])
    rho = np.array([rb.partial_spearman(M[:, j], y, Z)[0] for j in range(M.shape[1])])
    obs = float(np.median(np.abs(rho[ether])))
    print(f"ether block n={int(ether.sum())} med|rho| = {obs:.4f}")

    C = np.corrcoef(M, rowvar=False)
    iu_all = np.triu_indices(C.shape[0], 1)
    all_pairs = np.abs(C[iu_all])
    eth_idx = np.flatnonzero(ether)
    eth_pairs = np.abs(C[np.ix_(eth_idx, eth_idx)][np.triu_indices(len(eth_idx), 1)])
    print(f"internal |r|: ether mean {eth_pairs.mean():.3f} vs all features {all_pairs.mean():.3f}")

    ab = np.log10(np.exp(M).mean(axis=0))     # mean abundance on the log scale
    target_coh, target_ab = float(eth_pairs.mean()), float(np.median(ab[ether]))

    # ------------------------------------------------------- B4 coherent modules
    D = 1.0 - C
    np.fill_diagonal(D, 0.0)
    Zlink = linkage(D[np.triu_indices_from(D, 1)], method="average")
    cl = fcluster(Zlink, t=41, criterion="maxclust")
    rng = np.random.default_rng(repro.derive_seed("b4_modules"))

    rows = []
    for cid in np.unique(cl):
        idx = np.flatnonzero(cl == cid)
        net = idx[~ether[idx]]
        if len(net) < 41:
            continue
        pick = rng.choice(net, 41, replace=False)
        rows.append(dict(
            cluster=int(cid), n_available=int(len(net)), n_picked=41,
            median_abs_rho=float(np.median(np.abs(rho[pick]))),
            internal_mean_abs_r=float(np.abs(
                C[np.ix_(pick, pick)][np.triu_indices(41, 1)]).mean()),
            median_log10_abundance=float(np.median(ab[pick])),
        ))
    modules = pd.DataFrame(rows).sort_values("median_abs_rho", ascending=False)
    rank_of_ether = int((modules.median_abs_rho >= obs).sum()) + 1
    print(f"\ncoherent non-ether 41-modules: {len(modules)} built; "
          f"best med|rho| {modules.median_abs_rho.max():.4f}; ether ranks {rank_of_ether}")

    # greedy coherence+abundance-matched null
    pool = np.flatnonzero(~ether)
    nulls = np.empty(N_DRAW_MODULE)
    for b in range(N_DRAW_MODULE):
        picks = []
        for _ in range(41):
            cand = rng.choice(pool, 120, replace=False)
            if picks:
                coh = np.abs(np.abs(C[np.ix_(cand, picks)]).mean(axis=1) - target_coh)
            else:
                coh = np.zeros(len(cand))
            score = coh + 0.5 * np.abs(ab[cand] - target_ab)
            picks.append(int(cand[int(np.argmin(score))]))
        nulls[b] = float(np.median(np.abs(rho[np.asarray(picks)])))
    emp_p4 = float((1 + int((nulls >= obs).sum())) / (1 + len(nulls)))
    print(f"B4 matched null: {nulls.mean():.4f} "
          f"(95% {np.percentile(nulls, 2.5):.4f}-{np.percentile(nulls, 97.5):.4f}) "
          f"p={emp_p4:.2e} ratio={obs / nulls.mean():.2f}")

    repro.save_table(modules, "B4_coherence_null.tsv", layer="review", rec=rec,
                     note="coherent non-ether 41-feature modules (hierarchical clustering on CLR "
                          "correlation) and the ether block's rank among them")
    repro.save_table(pd.DataFrame({"draw": np.arange(1, N_DRAW_MODULE + 1),
                                   "null_median_abs_rho": nulls}),
                     "B4_null_draws.tsv", layer="review", rec=rec,
                     note="greedy coherence+abundance-matched 41-feature null draws")

    # ---------------------------------------------------- B5 class-internal null
    tg = np.flatnonzero(is_pc & plas)
    po = np.flatnonzero(is_pc & ~plas)
    a, b_ = np.abs(rho[tg]), np.abs(rho[po])
    mwu = st.mannwhitneyu(a, b_, alternative="greater")
    print(f"\nB5 within-PC: ether-PC n={len(tg)} med {np.median(a):.4f} | "
          f"diacyl-PC n={len(po)} med {np.median(b_):.4f} | MWU p={mwu.pvalue:.2e}")

    mz = _mz_lookup(feats)
    rng5 = np.random.default_rng(repro.derive_seed("b5_class"))
    draws = np.empty(N_DRAW_CLASS)
    best_of = max(4, len(tg))
    for d in range(N_DRAW_CLASS):
        picks = np.empty(len(tg), dtype=int)
        for i, k in enumerate(tg):
            dist = np.abs(ab[po] - ab[k]) + 0.05 * np.abs(mz[po] - mz[k])
            picks[i] = po[int(rng5.choice(np.argsort(dist)[:best_of]))]
        draws[d] = float(np.median(np.abs(rho[picks])))
    obs5 = float(np.median(a))
    emp_p5 = float((1 + int((draws >= obs5).sum())) / (1 + len(draws)))

    # a third control the reviewer also asked for: is it high m/z across the board?
    hw = np.flatnonzero((mz > 600) & is_pc & ~ether)
    high_mz = dict(n=int(len(hw)), median_abs_rho=float(np.median(np.abs(rho[hw]))) if len(hw) else None)

    b5 = pd.DataFrame([dict(
        comparison="ether_PC_vs_diacyl_PC",
        n_ether_pc=len(tg), n_diacyl_pc=len(po),
        median_abs_rho_ether_pc=obs5,
        median_abs_rho_diacyl_pc=float(np.median(b_)),
        mwu_p=float(mwu.pvalue),
        null_mean=float(draws.mean()),
        null_p025=float(np.percentile(draws, 2.5)),
        null_p975=float(np.percentile(draws, 97.5)),
        n_draw=N_DRAW_CLASS,
        empirical_p=emp_p5,
        ratio=float(obs5 / draws.mean()),
        high_mz_phospholipid_n=high_mz["n"],
        high_mz_phospholipid_median_abs_rho=high_mz["median_abs_rho"],
    )])
    repro.save_table(b5, "B5_class_internal_null.tsv", layer="review", rec=rec,
                     note="within-PC ether vs diacyl, abundance+m/z-matched null")
    print(f"B5 matched null: {draws.mean():.4f} "
          f"(95% {np.percentile(draws, 2.5):.4f}-{np.percentile(draws, 97.5):.4f}) "
          f"p={emp_p5:.2e} ratio={obs5 / draws.mean():.2f}")

    summary = {
        "B4": {
            "ether_n": int(ether.sum()), "observed_median_abs_rho": obs,
            "internal_coherence_ether": float(eth_pairs.mean()),
            "internal_coherence_all": float(all_pairs.mean()),
            "n_coherent_modules": int(len(modules)),
            "best_module_median_abs_rho": float(modules.median_abs_rho.max()),
            "ether_rank_among_modules": rank_of_ether,
            "matched_null_mean": float(nulls.mean()),
            "matched_null_ci": [float(np.percentile(nulls, 2.5)),
                                float(np.percentile(nulls, 97.5))],
            "empirical_p": emp_p4, "ratio": float(obs / nulls.mean()),
            "n_draw": N_DRAW_MODULE,
        },
        "B5": {
            "ether_pc_n": len(tg), "diacyl_pc_n": len(po),
            "observed": obs5, "null_mean": float(draws.mean()),
            "empirical_p": emp_p5, "ratio": float(obs5 / draws.mean()),
            "n_draw": N_DRAW_CLASS, "high_mz_control": high_mz,
        },
        "interpretation": (
            "Both nulls hold a different confounder fixed -- B4 the internal coherence and "
            "abundance of the block, B5 the lipid class, headgroup and m/z range. If the "
            "ether block stays ahead of both, the association is not explained by 'a "
            "coherent, abundant, high-mass phospholipid block'."
        ),
    }
    repro.save_json(summary, "B4_B5_summary.json", layer="review", rec=rec,
                    note="Batch B4/B5 headline numbers")
    rb.finish(rec)
    return 0


def _mz_lookup(feats: list[str]) -> np.ndarray:
    """m/z of each analysis feature, aligned by feature id from the POS annotation."""
    ann = rb.io.metabolite_annotation("POS")
    table = {str(k): float(v) for k, v in ann["mzmed"].items()}
    out = np.array([table.get(f, np.nan) for f in feats], dtype=float)
    missing = int(np.isnan(out).sum())
    if missing:
        raise SystemExit(f"{missing} features have no m/z in the annotation table")
    return out


if __name__ == "__main__":
    raise SystemExit(main())
