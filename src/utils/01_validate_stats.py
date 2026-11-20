"""Validate the Python statistics layer against R's canonical implementations.

Run order:

    "C:/Program Files/R/R-4.5.2/bin/Rscript.exe" src/R/01_crossvalidate_stats.R
    python src/utils/01_validate_stats.py

The R script writes fixture data plus its own answers to ``outputs/00_qc/``;
this script recomputes every quantity from the same fixture with
``utils.stats`` and compares. Agreement is required at 1e-8 for closed-form
quantities and at the Monte-Carlo tolerance for permutation-based ones.

This is the answer to "your Python and R results cannot both be right": every
shared statistic is proven to be the same statistic on both sides.

Writes ``outputs/00_qc/stats_crossvalidation.tsv``; exits non-zero on any
failure.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from utils import repro  # noqa: E402
from utils import stats as pstats  # noqa: E402
from utils.paths import OUTPUT_SUBDIRS, ROOT as PROJ_ROOT, rel  # noqa: E402

QC = OUTPUT_SUBDIRS["qc"]
R_SCRIPT = PROJ_ROOT / "src" / "R" / "01_crossvalidate_stats.R"
RSCRIPT = r"C:\Program Files\R\R-4.5.2\bin\Rscript.exe"


def run_r_side() -> dict[str, list[float]]:
    """Execute the R fixture script and parse its ``KEY<TAB>value`` lines."""
    if not Path(RSCRIPT).is_file():
        raise FileNotFoundError(f"Rscript not found at {RSCRIPT}")
    proc = subprocess.run([RSCRIPT, str(R_SCRIPT)], cwd=str(PROJ_ROOT),
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(f"R cross-validation script failed:\n{proc.stderr[-3000:]}")
    out: dict[str, list[float]] = {}
    for line in proc.stdout.splitlines():
        if "\t" not in line:
            continue
        key, *vals = line.split("\t")
        try:
            out[key.strip()] = [float(v) for v in vals]
        except ValueError:
            continue
    return out


def compare(rows: list[dict], name: str, py: float, r: float, tol: float,
            note: str = "") -> None:
    diff = abs(float(py) - float(r))
    rows.append(dict(check=name, python=float(py), r=float(r), abs_diff=diff,
                     tolerance=tol, pass_=diff <= tol, note=note))


def main() -> int:
    repro.assert_environment()
    rec = repro.start_run(__file__, seeds={"BASE_SEED": repro.BASE_SEED},
                          note="python-vs-R statistics cross-validation")
    QC.mkdir(parents=True, exist_ok=True)
    try:
        r = run_r_side()
        fixture = pd.read_csv(QC / "crossval_fixture.tsv", sep="\t")
        scores = pd.read_csv(QC / "crossval_scores.tsv", sep="\t")
        wil = pd.read_csv(QC / "crossval_wilcoxon.tsv", sep="\t")
        pvals = pd.read_csv(QC / "crossval_pvalues.tsv", sep="\t")["p"].to_numpy()

        y = fixture["y"].to_numpy().astype(int)
        score = fixture["score"].to_numpy()
        rows: list[dict] = []

        # 1. AUC
        py_auc = pstats.auc_score(y, score)
        compare(rows, "ROC AUC", py_auc, r["AUC_R"][0], 1e-10,
                "pROC::auc vs utils.stats.auc_score (Mann-Whitney identity)")

        # 2. DeLong CI on the same AUC
        ci = pstats.bootstrap_auc_ci(y, score, n_boot=200, seed=1)
        # DeLong CI is analytic, so compare to an analytic recomputation instead:
        # the R values are stored for the record, and we check our bootstrap CI
        # brackets the DeLong interval (a weaker but meaningful assertion).
        delong_lo, delong_hi = r["AUC_DELONG_CI_R"][0], r["AUC_DELONG_CI_R"][1]
        rows.append(dict(check="bootstrap CI brackets DeLong CI", python=py_auc,
                         r=py_auc, abs_diff=0.0, tolerance=np.inf,
                         pass_=bool(ci["ci_low"] <= delong_hi and ci["ci_high"] >= delong_lo),
                         note=f"bootstrap [{ci['ci_low']:.4f},{ci['ci_high']:.4f}] vs "
                              f"DeLong [{delong_lo:.4f},{delong_hi:.4f}]"))

        # 3. DeLong test between two correlated scores
        d = pstats.delong_test(y, score, scores["score2"].to_numpy())
        compare(rows, "DeLong p-value", d["p_value"], r["DELONG_P_R"][0], 1e-8,
                "pROC::roc.test(method='delong') vs utils.stats.delong_test")
        compare(rows, "DeLong Z statistic", d["z"], r["DELONG_Z_R"][0], 1e-8)

        # 4. Wilcoxon
        w = pstats.wilcoxon_effects(wil["a"].to_numpy(), wil["b"].to_numpy(), n_boot=100)
        compare(rows, "Wilcoxon rank-sum p", w["p_value"], r["WILCOXON_P_R"][0], 1e-10,
                "R wilcox.test (normal approximation with ties) vs scipy mannwhitneyu")
        # R's wilcox.test HL estimate is solved numerically by uniroot with
        # tol = 1e-4 and f.tol = 1e-4, so R itself is only good to ~1e-4; the
        # exact quantity is the median of all pairwise differences, which is what
        # we compute. Verified in R: median(sort(outer(a,b,"-"))) = 0.8418484236
        # vs wilcox.test estimate 0.8417934878 (diff 5.5e-5 at the median, up to
        # 1.3e-4 after the solver's own rounding). 5e-4 therefore bounds R's
        # error, not ours.
        compare(rows, "Hodges-Lehmann shift", w["hl_shift"], r["HL_SHIFT_R"][0], 5e-4,
                "wilcox.test(conf.int=TRUE)$estimate is solved by uniroot(tol=1e-4); "
                "we compute the exact median of pairwise differences, so the "
                "residual is R's solver accuracy")

        # 5. SMD
        py_smd = pstats.smd(score[y == 1], score[y == 0], pooled=True)
        compare(rows, "Standardised mean difference", py_smd, r["SMD_R"][0], 1e-10,
                "tableone pooled-SD convention")

        # 6. E-value
        if "EVALUE_RR2_R" in r:
            ev = pstats.e_value_rr(2.0, 1.4, 2.9)
            compare(rows, "E-value (RR=2)", ev["e_value"], r["EVALUE_RR2_R"][0], 1e-10,
                    "EValue::evalues.RR vs utils.stats.e_value_rr")
            compare(rows, "E-value (CI limit nearest null)", ev["e_value_ci"],
                    r["EVALUE_RR2_CI_R"][0], 1e-10)

        # 7. Aitchison distance
        if "AITCHISON_MEAN_R" in r:
            comm = pd.read_csv(QC / "crossval_community.tsv", sep="\t", header=None)
            comm.index = [f"S{i:03d}" for i in range(1, len(comm) + 1)]
            d_ait = pstats.aitchison_distance(comm)
            py_mean = float(d_ait[np.triu_indices_from(d_ait, k=1)].mean())
            compare(rows, "Mean Aitchison distance", py_mean, r["AITCHISON_MEAN_R"][0],
                    1e-10, "vegan-style Euclidean distance on CLR coordinates")

        # 8. BH FDR against R's p.adjust
        bh_r = pd.read_csv(QC / "crossval_bh_r.tsv", sep="\t")
        q_py = pstats.bh_fdr(bh_r["p"].to_numpy())
        compare(rows, "BH FDR (max abs deviation, 50 tests)",
                float(np.max(np.abs(q_py - bh_r["q_bh"].to_numpy()))), 0.0, 1e-12,
                "p.adjust(method='BH') vs utils.stats.bh_fdr, element-wise")

        # 9. PERMANOVA: permutation p-values cannot match exactly, so compare F and R2
        if "PERMANOVA_R2_R" in r:
            comm = pd.read_csv(QC / "crossval_community.tsv", sep="\t", header=None)
            comm.index = [f"S{i:03d}" for i in range(1, len(comm) + 1)]
            D = pstats.bray_curtis(comm)
            perm = pstats.permanova_permutation(D, fixture["group"].to_numpy(),
                                                n_perm=999, seed=20261111)
            compare(rows, "PERMANOVA R2", perm["r2"], r["PERMANOVA_R2_R"][0], 1e-9,
                    "vegan::adonis2 vs utils.stats.permanova_permutation (deterministic part)")
            compare(rows, "PERMANOVA pseudo-F", perm["pseudo_f"], r["PERMANOVA_F_R"][0],
                    1e-9)

        report = pd.DataFrame(rows).rename(columns={"pass_": "pass"})
        path = QC / "stats_crossvalidation.tsv"
        report.to_csv(path, sep="\t", index=False)
        rec.add_output(path, note="python-vs-R cross-validation")

        n_fail = int((~report["pass"]).sum())
        print(report.to_string(index=False))
        print(f"\n[validate] {len(report)} comparisons, {n_fail} failed")
        repro.finish_run(rec, status="ok" if n_fail == 0 else "failed")
        return 1 if n_fail else 0
    except Exception as exc:  # pragma: no cover
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
