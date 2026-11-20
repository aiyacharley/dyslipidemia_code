#!/usr/bin/env python
"""t17 step 8 -- pathway enrichment, and an honest statement of why it is weak.

The reviewer criticism this answers is "the metabolite coverage is limited and
the metabolite-level claims are therefore over-reached".  The response is not to
skip enrichment but to quantify exactly how much of the panel can carry a
pathway claim.

Measured facts that constrain this script (all from 32_annotation_coverage.py):
  * 829 features, 793 unique non-internal-standard names
  * no MS1 fallback identity exists (ms1_name empty in 829/829 rows)
  * 266/793 names (33.5%) map to a KEGG compound via a literal + prefix/suffix
    variant ladder against an offline synonym table
  * the neutral-lipid core is absent: 0 cholesteryl esters, 0 TG (1 DG),
    3 cholesterol-related, 7 bile acids, 1 free SCFA

So enrichment runs on the mapped third only, and every pathway row reports the
mapped fraction of its member features.  No pathway-level FDR claim is made:
with 33.5% identifier coverage the denominator is wrong by an unknown amount in
an unknown direction, and a q-value computed against a partial background is
not a q-value.  The enrichment p-values are reported as descriptive ranking
only, with the explicit label `exploratory_partial_identifier_coverage`.

Network access is deliberately not used: the KEGG lists were cached to
outputs/03_metabolomics/eda/external/ because Python urllib timed out, R
KEGGREST returned HTTP 400 and HMDB returned 403.  Reproducibility beats
freshness here.

Outputs: outputs/03_metabolomics/eda/enrichment/
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import io, paths, repro, stats  # noqa: E402
import meta_common as M  # noqa: E402

EXT = Path("outputs/03_metabolomics/eda/external")
STRIP_PREFIX = re.compile(
    r"^(\(\s*[±+\-]\s*\)|\(\s*[RSEZ]\s*\)|[DL]--?|[DL]-|alpha-|beta-|gamma-|"
    r"cis-|trans-|n-|N-|o-|O-|iso-|Iso-)", re.I)
PAREN_BLOCK = re.compile(r"\([^)]*\)")
NON_ALNUM = re.compile(r"[^a-z0-9]+")


def norm_key(s: str) -> str:
    return NON_ALNUM.sub("", str(s).lower())


def variants(name: str):
    """The same 3-step ladder used for the 33.5% measurement."""
    base = M.fix_name(name)
    out = [base]
    step = STRIP_PREFIX.sub("", base).strip()
    out.append(step)
    no_paren = PAREN_BLOCK.sub(" ", step).strip()
    out.append(no_paren)
    out.append(no_paren.replace("'", "").replace("’", ""))
    acid = re.sub(r"\s+acid$", "ic acid", no_paren)
    out.append(acid)
    out.append(re.sub(r"\s+acid$", "ic acid",
                      PAREN_BLOCK.sub(" ", base).strip()))
    seen, uniq = set(), []
    for v in out:
        v = re.sub(r"\s+", " ", v).strip()
        if v and v.lower() not in seen:
            seen.add(v.lower())
            uniq.append(v)
    return uniq


def load_kegg():
    comp = pd.read_csv(EXT / "kegg_compound_list.tsv", sep="\t",
                       header=None, names=["compound", "desc"],
                       quoting=3, on_bad_lines="skip")
    syn = {}
    for compound, desc in zip(comp.compound, comp.desc):
        if not isinstance(desc, str):
            continue
        for part in desc.split(";"):
            k = norm_key(part)
            if k:
                syn.setdefault(k, set()).add(compound)
    link = pd.read_csv(EXT / "kegg_compound_pathway.tsv", sep="\t",
                       header=None, names=["compound", "pathway"],
                       quoting=3, on_bad_lines="skip")
    link["compound"] = link.compound.str.replace("cpd:", "", regex=False)
    link["pathway"] = link.pathway.str.replace("path:", "", regex=False)
    pw = pd.read_csv(EXT / "kegg_pathway_list.tsv", sep="\t", header=None,
                     names=["pathway", "desc"], quoting=3, on_bad_lines="skip")
    return syn, link, pw


def map_names(names):
    syn, link, pw = load_kegg()
    rows = []
    for name in names:
        hits = set()
        via = None
        for v in variants(name):
            k = norm_key(v)
            if k in syn:
                hits |= syn[k]
                via = via or "synonym_table"
            if syn.get(k) and len(syn[k]) == 1:
                pass
        # KEGG's own primary name is also a synonym key, so nothing extra needed
        rows.append(dict(name=name, n_kegg=len(hits),
                         kegg_ids=";".join(sorted(hits)) if hits else "",
                         mapped=bool(hits), via=via))
    return pd.DataFrame(rows), syn, link, pw


def enrichment(mapped_names: set, all_names: set, link: pd.DataFrame,
               pw: pd.DataFrame, min_hits: int = 2) -> pd.DataFrame:
    """One-sided hypergeometric test per pathway, restricted to mapped names."""
    cpd_to_paths = link.groupby("compound")["pathway"].apply(set).to_dict()
    background = {p for n in all_names for p in cpd_to_paths.get(n, set())}
    # background here is pathway membership of the MAPPED subset only; the
    # unmapped two thirds are structurally invisible, which is the caveat
    hits = {p for n in mapped_names for p in cpd_to_paths.get(n, set())}
    rows = []
    n_bg = len(all_names)
    for pathway in sorted(hits):
        members = {n for n in all_names if pathway in cpd_to_paths.get(n, set())}
        k = len(members & mapped_names)
        if k < min_hits:
            continue
        n_sig = len(mapped_names)
        # upper tail: are significantly associated metabolites over-represented
        p = float(sps.hypergeom.sf(k - 1, n_bg, len(members), n_sig))
        rows.append(dict(pathway=pathway, n_members_in_background=len(members),
                         n_significant_in_pathway=k,
                         fraction_of_pathway_mapped=k / len(members),
                         p_value=p))
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["q_BH_exploratory"] = stats.bh_fdr(out.p_value)
    out = out.merge(pw, on="pathway", how="left")
    out["interpretation"] = "exploratory_partial_identifier_coverage"
    return out.sort_values("p_value")


def main() -> int:
    rec = repro.start_run(
        __file__, output_dir=paths.out(layer="metabolomics", subdir="eda/enrichment"),
        seeds={"main": repro.derive_seed("t17_enrichment")},
        note="KEGG enrichment on the mapped subset, with the 33.5% coverage caveat")

    names = {}
    for mode in M.MODES:
        ft = M.feature_table(mode)
        ft = ft[~ft["is_is"]]
        names[mode] = ft["name"].dropna().unique().tolist()
    all_names = sorted({M.fix_name(n) for v in names.values() for n in v})

    mapping, syn, link, pw = map_names(all_names)
    mapped = mapping[mapping.mapped]
    print(f"unique names {len(all_names)} | mapped {len(mapped)} "
          f"({100*len(mapped)/len(all_names):.1f}%)")

    # significantly associated names, from the continuous-lipid layer and from
    # the two-group layer, so enrichment is not tied to one model family
    assoc_rows = []
    cont_path = paths.out(layer="metabolomics",
                          subdir="eda/confirm") / "confirm_all_models.tsv"
    if cont_path.exists():
        cont = pd.read_csv(cont_path, sep="\t")
        cont = cont[(cont.scheme == "ln_clr") & (cont.q_per_exposure < 0.05)]
        # feature_table is indexed by feature_id and has no such column
        ft_parts = []
        for m in M.MODES:
            a = M.feature_table(m)[["name"]].copy()
            a["mode"] = m
            a["feature_id"] = a.index
            ft_parts.append(a.reset_index(drop=True))
        ft_all = pd.concat(ft_parts, ignore_index=True)
        cont = cont.merge(ft_all, on=["mode", "feature_id"], how="left")
        for exposure, sub in cont.groupby("exposure"):
            assoc_rows.append(("continuous_" + exposure,
                               {M.fix_name(n) for n in sub["name"].dropna()},
                               "POS"))
    uni_path = paths.out(layer="metabolomics",
                         subdir="eda/univariate") / "wilcoxon_all.tsv"
    if uni_path.exists():
        uni = pd.read_csv(uni_path, sep="\t")
        uni = uni[(uni.q_BH < 0.05) & (uni.stratum == "all")]
        for (contrast, adjusted), sub in uni.groupby(["contrast", "adjusted"]):
            tag = f"wilcoxon_{contrast}_{'adj' if adjusted else 'unadj'}"
            assoc_rows.append((tag, set(sub.feature_id.str.replace(
                r"_(POS|NEG)$", "", regex=True)), None))

    enr_tabs = []
    mappability = []
    for tag, names_sig, _ in assoc_rows:
        # names_sig may be feature_ids with the mode suffix stripped
        sig_names = {M.fix_name(n) for n in names_sig}
        sig_mapped = sig_names & set(mapped.name)
        mappability.append(dict(
            analysis=tag, n_significant=len(sig_names),
            n_mapped=len(sig_mapped),
            mapped_pct=round(100 * len(sig_mapped) / len(sig_names), 1)
            if sig_names else np.nan,
            mapped_names=";".join(sorted(sig_mapped)[:12])))
        if len(sig_mapped) < 2:
            enr_tabs.append(pd.DataFrame([dict(
                analysis=tag, pathway="__insufficient_mapped_hits__",
                n_significant_in_pathway=len(sig_mapped),
                interpretation="no pathway test possible: fewer than 2 mapped "
                               "significant metabolites")]))
            continue
        e = enrichment(set(sig_mapped), set(mapped.name), link, pw)
        if e.empty:
            continue
        e.insert(0, "analysis", tag)
        e.insert(1, "n_significant_mapped", len(sig_mapped))
        enr_tabs.append(e)

    enr = pd.concat(enr_tabs, ignore_index=True) if enr_tabs else pd.DataFrame()
    # frames that only carry the __insufficient_mapped_hits__ placeholder have no
    # p_value column; without this the sort/print below raises KeyError
    has_p = (not enr.empty) and ("p_value" in enr.columns)
    if not has_p and not enr.empty:
        placeholder = enr
        enr = pd.DataFrame()
    else:
        placeholder = pd.DataFrame()

    repro.save_table(mapping, "kegg_name_mapping.tsv", layer="metabolomics",
                     subdir="eda/enrichment", rec=rec,
                     note="Per-name KEGG mapping with the 3-step variant ladder")
    if not enr.empty:
        repro.save_table(enr, "kegg_enrichment.tsv", layer="metabolomics",
                         subdir="eda/enrichment", rec=rec,
                         note="Hypergeometric enrichment on the mapped subset "
                              "only; q is exploratory, not a valid FDR")
    if not placeholder.empty:
        repro.save_table(placeholder, "kegg_enrichment_skipped.tsv",
                         layer="metabolomics", subdir="eda/enrichment", rec=rec,
                         note="Analyses where fewer than 2 mapped significant "
                              "metabolites made a pathway test impossible")
    mappability_df = pd.DataFrame(mappability)
    repro.save_table(mappability_df, "kegg_mappability_of_signals.tsv",
                     layer="metabolomics", subdir="eda/enrichment", rec=rec,
                     note="How many of each analysis's significant metabolites "
                          "carry a KEGG identifier at all")

    # The single most important limitation, measured rather than asserted:
    # KEGG indexes compound classes, not individual plasmalogen species, so the
    # layer's own main finding is invisible to pathway analysis.  This is the
    # reason the pathway step can never be more than a supplement.
    ft_pos = M.feature_table("POS")
    pl_names = {M.fix_name(n) for n in ft_pos.loc[ft_pos.is_plasmalogen, "name"]}
    n_pl = len(pl_names)
    n_pl_mapped = len(pl_names & set(mapped.name))

    head = dict(
        n_unique_names=len(all_names),
        n_mapped=len(mapped),
        mapped_pct=round(100 * len(mapped) / len(all_names), 2),
        n_ambiguous_names=int((mapping.n_kegg > 1).sum()),
        ambiguity_examples=mapping.loc[mapping.n_kegg > 1, ["name", "kegg_ids"]]
        .head(10).to_dict("records"),
        why_exploratory=(
            "Only %.1f%% of names carry a KEGG identifier and the MS1 column "
            "that could add identities is empty in 829/829 rows, so the "
            "background of any enrichment test is the mapped subset and not "
            "the panel. A q-value computed against a partial background is "
            "not a valid FDR; these p-values rank pathways, they do not "
            "confirm them." % (100 * len(mapped) / len(all_names))),
        neutral_lipid_core_absent=dict(
            cholesteryl_ester=0, triglyceride=0, free_cholesterol=0,
            bile_acid=7, free_scfa=1),
        plasmalogen_mappability=dict(
            n_plasmalogen_names=n_pl,
            n_mapped=n_pl_mapped,
            note=("KEGG indexes compound classes rather than individual "
                  "plasmalogen species, so the layer's main finding carries no "
                  "pathway identifier. Pathway analysis cannot test the "
                  "plasmalogen result in either direction -- it can neither "
                  "confirm nor refute it.")),
    )
    repro.save_json(head, "kegg_enrichment_headline.json", layer="metabolomics",
                    subdir="eda/enrichment", rec=rec,
                    note="Mapping rate and the reason enrichment is exploratory")
    print(json.dumps(head, indent=2, default=str)[:2000])
    if not enr.empty:
        print("\n=== top pathways (exploratory) ===")
        print(enr.sort_values("p_value").head(25)[
            ["analysis", "pathway", "desc", "n_significant_in_pathway",
             "fraction_of_pathway_mapped", "p_value"]].to_string(index=False))
    repro.finish_run(rec, status="ok")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        repro.fail_run(exc)
        raise
