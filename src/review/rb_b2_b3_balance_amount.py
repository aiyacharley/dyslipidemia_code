"""B2 + B3 - the ether block tested as a balance, and composition versus amount.

Reviewer P2-M3 (closure) and P2-M6 (composition vs quantity) make two distinct
requests:

B2  The 39/41-feature block was declared "enriched" from per-feature CLR
    coefficients, but inside a CLR the whole block shares one degree of
    freedom: a positive shift in every ether feature is algebraically the same
    statement as a negative shift in the complement. The honest test is a
    *balance* -- the single ILR coordinate that contrasts the block mean with
    the complement mean -- regressed on the exposure with the same covariates.
    A balance has one degree of freedom, so it cannot be multiplicity-inflated;
    it is reported alongside, not instead of, the per-feature rank enrichment.

B3  A CLR coefficient says a feature is high *relative to the other features*,
    which is not the same as being present in greater quantity. The reviewer
    asks for the decomposition: is the ether signal a change in the block's
    share of the phospholipid pool (a composition statement) or in its absolute
    abundance (a quantity statement)? We regress

        log(sum ether / sum phospholipid)   [share]
        log(sum ether)                      [amount]

    on the exposure, both with and without HDL-C in the model, because HDL-C is
    the strongest single determinant of plasma phospholipid content and the
    whole question is whether the share carries information beyond it.

Outputs (``outputs/05_review_response``):
    B2_ilr_balance.tsv                 balance regression, four exposures
    B3_composition_vs_amount.tsv       six log-ratio variants x three models
    B2_B3_summary.json                 headline numbers

Run:  python src/review/rb_b2_b3_balance_amount.py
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
from utils import io, repro  # noqa: E402
from utils import stats as pstats  # noqa: E402


def raw_composition() -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Raw POS intensities (no IS), feature names, design -- for log-sums."""
    inten = io.metabolite_intensities("POS")
    ann = io.read_metadata().loc[inten.index]
    feat = [str(c) for c in inten.columns]
    x = inten.to_numpy(float)
    keep = ~np.array([f.startswith("IS") for f in feat])
    return x[:, keep], [f for f, k in zip(feat, keep) if k], ann


def ols(y: np.ndarray, X: np.ndarray) -> dict:
    """Coefficient, SE, t and p for the last column of ``X``."""
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    yv, Xv = y[ok], X[ok]
    b, *_ = np.linalg.lstsq(Xv, yv, rcond=None)
    resid = yv - Xv @ b
    dof = max(len(yv) - Xv.shape[1], 1)
    sigma2 = float((resid ** 2).sum() / dof)
    cov_b = sigma2 * np.linalg.inv(Xv.T @ Xv)
    se = float(np.sqrt(cov_b[-1, -1]))
    t = float(b[-1] / se)
    p = float(2 * st.t.sf(abs(t), dof))
    return dict(beta=float(b[-1]), se=se, t=t, p=p, n=int(ok.sum()), dof=int(dof),
                ci_low=float(b[-1] - 1.96 * se), ci_high=float(b[-1] + 1.96 * se))


def main() -> int:
    rec = rb.start(
        "rb_b2_b3_balance_amount.py",
        "B2: single ILR balance (ether block vs complement) regressed on the four "
        "exposures; B3: composition (share of phospholipid pool) vs amount "
        "(log sum ether) with and without HDL-C in the model. Expert-review "
        "response to P2-M3 (closure) and P2-M6 (composition vs quantity).",
    )

    M, feats, md = rb.load_matrix()
    fs = rb.feature_sets(feats)
    cov = rb.covariate_block(md)
    ex = rb.exposures(md)
    ether = fs["ether"]
    n_eth, n_rest = int(ether.sum()), int((~ether).sum())
    print(f"balance parts: ether {n_eth} vs complement {n_rest} (total {n_eth + n_rest})")

    # ---------------------------------------------------------------- B2 balance
    x, feat_raw, ann = raw_composition()
    assert len(feat_raw) == 586, len(feat_raw)
    raw_ether = np.array([bool(rb.PLASMENYL_RE.search(f)) or
                          (bool(rb.SPELLED_RE.search(f)) and rb.NONLIPID_SPELLED not in f
                           and not bool(rb.PLASMENYL_RE.search(f)))
                          for f in feat_raw])
    assert int(raw_ether.sum()) == 41, int(raw_ether.sum())

    comp = pstats.multiplicative_replacement(x)
    lg = np.log(comp)
    # the ILR coordinate of a two-part balance has the closed form
    #   sqrt(k*l/(k+l)) * (mean log part1 - mean log part2)
    norm = np.sqrt(n_eth * n_rest / (n_eth + n_rest))
    balance = norm * (lg[:, raw_ether].mean(axis=1) - lg[:, ~raw_ether].mean(axis=1))

    rows = []
    for name, y in ((k, v) for k, v in ex.items() if k != "ok_ratio"):
        design = np.column_stack([cov, y])
        r = ols(balance, design)
        r.update(balance="ether_vs_complement_ilr", exposure=name, parts=f"{n_eth}v{n_rest}")
        rows.append(r)
        print(f"  B2 {name:18s} beta={r['beta']:+.4f} "
              f"[{r['ci_low']:+.4f},{r['ci_high']:+.4f}] p={r['p']:.3e} n={r['n']}")

    b2 = pd.DataFrame(rows)
    b2["q_over_4_exposures"] = pstats.bh_fdr(b2["p"].to_numpy())
    repro.save_table(b2, "B2_ilr_balance.tsv", layer="review", rec=rec,
                     note="single ILR balance, ether block vs complement, OLS with Age+Gender+BMI")

    # ------------------------------------------------ check the rank equivalent
    ab = rb.abs_betas(M, rb.covariate_block(md), ex["ln_TG_HDLC_ratio"], ex["ok_ratio"])
    rank_pct = st.rankdata(ab) / len(ab)
    rank_equiv = dict(
        mean_pctile_ether=float(rank_pct[ether].mean()),
        mean_pctile_rest=float(rank_pct[~ether].mean()),
        note=("the balance and the per-feature rank enrichment answer the same question "
              "about a block shift; the balance version is the one with a valid null"),
    )

    # --------------------------------------------- B3 composition vs quantity
    phospho = np.array([f.startswith(("PC(", "PE(", "PS(", "PI(", "PA(", "PG("))
                        for f in feat_raw])
    diacyl_pc = np.array([f.startswith("PC(") and not raw_ether[i] for i, f in enumerate(feat_raw)])
    ether_pc = np.array([f.startswith("PC(") and raw_ether[i] for i, f in enumerate(feat_raw)])
    pe_all = np.array([f.startswith("PE(") for f in feat_raw])
    diacyl_pe = pe_all & ~raw_ether
    eps_scale = 1e-9 * float(np.median(x[x > 0]))

    def logsum(mask):
        return np.log(x[:, mask].sum(axis=1) + eps_scale)

    variants = {
        "log_ether_over_all_phospholipid": logsum(raw_ether) - logsum(phospho),
        "log_ether_over_all_PC": logsum(raw_ether) - logsum(np.array([f.startswith("PC(") for f in feat_raw])),
        "log_etherPC_over_diacylPC": logsum(ether_pc) - logsum(diacyl_pc),
        "log_ether_over_PE": logsum(raw_ether) - logsum(pe_all),
        "log_sum_ether": logsum(raw_ether),
        "log_sum_phospholipid": logsum(phospho),
    }

    rows = []
    y_ratio = ex["ln_TG_HDLC_ratio"]
    y_hdl = ex["ln_HDLC"]
    ln_hdl = np.log(md["HDLC"].to_numpy(float))
    for vname, v in variants.items():
        for mname, ys in (("model1_exposure_only", y_ratio),
                          ("model2_exposure_plus_HDLC", y_ratio)):
            design = np.column_stack([cov, ys]) if mname.endswith("only") else \
                np.column_stack([cov, ys, ln_hdl])
            r = ols(v, design)
            r.update(variant=vname, model=mname, exposure="ln_TG_HDLC_ratio")
            rows.append(r)
        # the reverse control: does the variant still track HDL-C on its own?
        design = np.column_stack([cov, y_hdl])
        r = ols(v, design)
        r.update(variant=vname, model="model3_HDLC_only", exposure="ln_HDLC")
        rows.append(r)

    b3 = pd.DataFrame(rows)
    b3["q_within_variant"] = np.nan
    for v in b3.variant.unique():
        m = b3.variant == v
        b3.loc[m, "q_within_variant"] = pstats.bh_fdr(b3.loc[m, "p"].to_numpy())
    repro.save_table(b3, "B3_composition_vs_amount.tsv", layer="review", rec=rec,
                     note="log-ratio variants vs exposure, with and without ln(HDL-C)")

    # The reviewer quotes *partial Spearman* correlations (-0.461 / -0.425 /
    # -0.154), not OLS slopes, so the same decomposition is repeated on that
    # scale to make the comparison exact rather than approximate.
    rows = []
    Z = np.column_stack([md["Age"].to_numpy(float), rb.gender_numeric(md),
                         md["BMI"].to_numpy(float)])
    for vname, v in variants.items():
        r1, p1, n1 = rb.partial_spearman(v, y_ratio, Z)
        Zh = np.column_stack([Z, ln_hdl])
        r2, p2, n2 = rb.partial_spearman(v, y_ratio, Zh)
        r3, p3, n3 = rb.partial_spearman(v, y_hdl, Z)
        rows.append(dict(variant=vname,
                         rho_adjusted=r1, p_adjusted=p1, n=n1,
                         rho_adjusted_plus_HDLC=r2, p_adjusted_plus_HDLC=p2,
                         rho_HDLC_only=r3, p_HDLC_only=p3))
    b3s = pd.DataFrame(rows)
    repro.save_table(b3s, "B3_partial_spearman.tsv", layer="review", rec=rec,
                     note="partial Spearman scale, for direct comparison with the reviewer's "
                          "-0.461 / -0.425 / -0.154 quotes")

    print()
    show = b3[b3.variant.isin(["log_ether_over_all_phospholipid", "log_sum_ether"])]
    print(show[["variant", "model", "beta", "ci_low", "ci_high", "p", "n"]]
          .round(4).to_string(index=False))
    print()
    print(b3s.round(4).to_string(index=False))

    summary = {
        "B2_balance": {
            "parts": f"{n_eth} vs {n_rest}",
            "rows": b2[["exposure", "beta", "ci_low", "ci_high", "p"]].round(6).to_dict("records"),
            "interpretation": (
                "The balance is the one-degree-of-freedom form of the block-shift claim. "
                "It must be reported next to the per-feature enrichment, because inside a "
                "closed composition 'ether features are high' and 'non-ether features are "
                "low' are the same statement."
            ),
            "rank_equivalent": rank_equiv,
        },
        "B3_decomposition": {
            "rows": b3[["variant", "model", "beta", "ci_low", "ci_high", "p"]]
                    .round(6).to_dict("records"),
            "partial_spearman": b3s.round(6).to_dict("records"),
            "interpretation": (
                "If the share variants keep their association when ln(HDL-C) enters but the "
                "log-sum-ether variant collapses, the finding is about the composition of the "
                "phospholipid pool, not about the quantity of ether lipid in plasma."
            ),
        },
    }
    repro.save_json(summary, "B2_B3_summary.json", layer="review", rec=rec,
                    note="Batch B2/B3 headline numbers")
    rb.finish(rec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
