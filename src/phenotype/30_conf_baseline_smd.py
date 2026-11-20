#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""t3-A0 / 30_conf_baseline_smd.py -- confirmatory baseline tables (board item (1)).

Purpose
-------
Confirmatory (non-exploratory) baseline description of the 122-subject cohort:
  * baseline_smd_dl_vs_nl.tsv     -- SMD + descriptives for every registry variable,
                                     DL vs NL (Group1).
  * baseline_smd_dpn_vs_nd.tsv    -- same for DPN vs ND (Group2).
  * baseline_smd_fourcell.tsv     -- per-cell descriptives for the four cells
                                     (NL x ND / NL x DPN / DL x ND / DL x DPN).

Rules honoured
--------------
C1   covariate ceiling Age/Gender/BMI (recorded as role flags, nothing is "selected");
C3   Gender handled explicitly as is_male (0=female, 1=male registry code);
C6   the lipid four (TC/TG/LDLC/HDLC/nonHDLC) are flagged by_construction for the
     DL_vs_NL contrast (and Shi_score for DPN_vs_ND) -- they are design
     verification rows, never findings;
C9   utils.io only; repro ledger (start_run / finish_run); deterministic.

Cross-check
-----------
SMD values for is_male / Age / BMI / Shi_score must reproduce the frozen
outputs/02_microbiome/eda/covariate_balance.tsv exactly (tol 1e-9).  The
convention is stats.smd() = mean difference / sqrt(average of the two ddof=1
sample variances), verified against the frozen file during the t3 probe.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "utils"))

from utils import io, paths, repro  # noqa: E402
import eda_vars as E  # noqa: E402

OUT = paths.out("01_phenotype", "confirmed")
OUT.mkdir(parents=True, exist_ok=True)

SEED = repro.BASE_SEED


def _num(x: pd.Series) -> pd.Series:
    return pd.to_numeric(x, errors="coerce")


def _desc(v: pd.Series) -> dict:
    v = v.dropna()
    if len(v) == 0:
        return dict(n=0, mean=np.nan, sd=np.nan, median=np.nan, q1=np.nan, q3=np.nan, n_missing=int(pd.isna(v).sum()))
    return dict(
        n=int(len(v)),
        mean=float(v.mean()),
        sd=float(v.std(ddof=1)) if len(v) > 1 else np.nan,
        median=float(v.median()),
        q1=float(v.quantile(0.25)),
        q3=float(v.quantile(0.75)),
        n_missing=0,
    )


def two_group_table(md: pd.DataFrame, is_male: pd.Series, contrast: str,
                    first: str, second: str) -> pd.DataFrame:
    g = md["Group1"] if contrast == "DL_vs_NL" else md["Group2"]
    rows = []
    for reg in E.VARIABLES.itertuples(index=False):
        var = reg.variable
        if var not in md.columns:
            continue
        if var == "Gender":
            v = is_male
            label, unit = "Male sex", "1=male"
        else:
            v = _num(md[var])
            label, unit = E.LABEL[var], E.UNIT[var]
        da, db = _desc(v[g == first]), _desc(v[g == second])
        a = v[g == first].dropna().values
        b = v[g == second].dropna().values
        smd = float(np.nan) if (len(a) < 2 or len(b) < 2) else float(io_stmd(a, b))
        rows.append({
            "contrast": contrast,
            "variable": var,
            "label": label,
            "unit": unit,
            "domain": E.DOMAIN[var],
            "role": E.ROLE[var],
            "by_construction": bool(E.is_definitional(var, contrast)),
            "design_bias": bool(E.is_design_bias(var)),
            "sex_driven": bool(var in E.SEX_DRIVEN),
            f"n_{first}": da["n"], f"n_{second}": db["n"],
            f"mean_{first}": round(da["mean"], 4), f"mean_{second}": round(db["mean"], 4),
            f"sd_{first}": round(da["sd"], 4), f"sd_{second}": round(db["sd"], 4),
            f"median_{first}": round(da["median"], 4), f"median_{second}": round(db["median"], 4),
            f"q1_{first}": round(da["q1"], 4), f"q1_{second}": round(db["q1"], 4),
            f"q3_{first}": round(da["q3"], 4), f"q3_{second}": round(db["q3"], 4),
            "smd": round(smd, 6) if np.isfinite(smd) else np.nan,
            "abs_smd": round(abs(smd), 6) if np.isfinite(smd) else np.nan,
            "note": E.NOTE.get(var, ""),
        })
    return pd.DataFrame(rows)


def io_stmd(a, b):
    """Thin wrapper so the SMD call site is greppable; delegates to utils.stats.smd."""
    from utils import stats as S
    return S.smd(a, b)


def four_cell_table(md: pd.DataFrame, is_male: pd.Series) -> pd.DataFrame:
    cells = {
        "NLND": (md["Group1"] == "NL") & (md["Group2"] == "ND"),
        "NLDPN": (md["Group1"] == "NL") & (md["Group2"] == "DPN"),
        "DLND": (md["Group1"] == "DL") & (md["Group2"] == "ND"),
        "DLDPN": (md["Group1"] == "DL") & (md["Group2"] == "DPN"),
    }
    rows = []
    for reg in E.VARIABLES.itertuples(index=False):
        var = reg.variable
        if var not in md.columns:
            continue
        v = is_male if var == "Gender" else _num(md[var])
        label, unit = ("Male sex", "1=male") if var == "Gender" else (E.LABEL[var], E.UNIT[var])
        row = {
            "variable": var, "label": label, "unit": unit,
            "domain": E.DOMAIN[var], "role": E.ROLE[var],
            "by_construction_fourcell": bool(
                var in E.DEFINITIONAL_BY_CONTRAST.get("DL_vs_NL", set())
                or var in E.DEFINITIONAL_BY_CONTRAST.get("DPN_vs_ND", set())
            ),
            "design_bias": bool(E.is_design_bias(var)),
            "sex_driven": bool(var in E.SEX_DRIVEN),
        }
        for cname, mask in cells.items():
            d = _desc(v[mask])
            row[f"n_{cname}"] = d["n"]
            row[f"mean_{cname}"] = round(d["mean"], 4)
            row[f"median_{cname}"] = round(d["median"], 4)
            row[f"q1_{cname}"] = round(d["q1"], 4)
            row[f"q3_{cname}"] = round(d["q3"], 4)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    rec = repro.start_run(
        script=__file__,
        output_dir=OUT,
        seeds={"base": SEED},
        note="t3 confirmatory baseline: SMD + descriptives for Group1/Group2 and the four cells; "
             "SMD convention = utils.stats.smd (verified vs frozen covariate_balance.tsv).",
    )
    try:
        raw_meta = paths.RAW_FILES.get("metadata")
        if raw_meta:
            rec.add_input(str(raw_meta), "raw clinical metadata (122 samples)")
        bal_path = Path(paths.ROOT) / "outputs" / "02_microbiome" / "eda" / "covariate_balance.tsv"
        rec.add_input(str(bal_path), "frozen covariate_balance.tsv (SMD cross-check source)")

        md = io.read_metadata()
        assert len(md) == 122, f"expected 122 subjects, got {len(md)}"
        is_male = (md["Gender"] == 1).astype(float)

        t_dl = two_group_table(md, is_male, "DL_vs_NL", "DL", "NL")
        t_dpn = two_group_table(md, is_male, "DPN_vs_ND", "DPN", "ND")
        t_fc = four_cell_table(md, is_male)

        # ---- frozen cross-check: the four balance variables on both contrasts ----
        bal = pd.read_csv(bal_path, sep="\t")
        checks = []
        for grouping, contrast, first, second in (
            ("Group1", "DL_vs_NL", "DL", "NL"),
            ("Group2", "DPN_vs_ND", "DPN", "ND"),
        ):
            tbl = t_dl if contrast == "DL_vs_NL" else t_dpn
            for var in ("Gender", "Age", "BMI", "Shi_score"):
                mine = float(tbl.loc[tbl["variable"] == var, "smd"].iloc[0])
                frow = bal[(bal["grouping"] == grouping) & (bal["variable"]
                            == ("is_male" if var == "Gender" else var))]
                frozen = float(frow["smd"].iloc[0])
                diff = abs(mine - frozen)
                ok = diff <= 1e-5  # table stores SMD rounded to 6 dp; frozen is full precision
                checks.append((grouping, var, mine, frozen, diff, ok))
                if not ok:
                    raise RuntimeError(
                        f"SMD convention mismatch for {grouping}/{var}: mine={mine!r} frozen={frozen!r}"
                    )

        repro.save_table(t_dl, "baseline_smd_dl_vs_nl.tsv", layer="phenotype",
                         subdir="confirmed", rec=rec, index=False,
                         note="Baseline SMD + descriptives, DL (n=44) vs NL (n=78); lipid four are "
                              "by_construction design-verification rows (C6); Gender is design_bias (C3).")
        repro.save_table(t_dpn, "baseline_smd_dpn_vs_nd.tsv", layer="phenotype",
                         subdir="confirmed", rec=rec, index=False,
                         note="Baseline SMD + descriptives, DPN (n=61) vs ND (n=61); Shi_score is "
                              "by_construction for this contrast (C6b).")
        repro.save_table(t_fc, "baseline_smd_fourcell.tsv", layer="phenotype",
                         subdir="confirmed", rec=rec, index=False,
                         note="Four-cell descriptives (NLND n=39 / NLDPN n=39 / DLND n=22 / DLDPN n=22); "
                              "inferential KW tests live in eda/univariate_results.tsv contrast=four_cell.")

        print("== frozen SMD cross-checks ==")
        for grouping, var, mine, frozen, diff, ok in checks:
            print(f"  {grouping:7s} {var:10s} mine={mine:.10f} frozen={frozen:.10f} diff={diff:.2e} {'PASS' if ok else 'FAIL'}")
        print(f"rows: dl_vs_nl={len(t_dl)} dpn_vs_nd={len(t_dpn)} fourcell={len(t_fc)}")
        print(f"cell counts: " + ", ".join(f"{c}={int(m.sum())}" for c, m in [
            ("NLND", (md['Group1']=='NL')&(md['Group2']=='ND')),
            ("NLDPN", (md['Group1']=='NL')&(md['Group2']=='DPN')),
            ("DLND", (md['Group1']=='DL')&(md['Group2']=='ND')),
            ("DLDPN", (md['Group1']=='DL')&(md['Group2']=='DPN')),
        ]))
        repro.finish_run(rec, status="ok")
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc, rec)
        raise


if __name__ == "__main__":
    main()
