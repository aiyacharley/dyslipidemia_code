"""Look up PMID / PMCID / OA status for every DOI-carrying entry in references.bib.

Batch D rider (2026-11-12). NCBI E-utilities are unreachable from this workstation
(port 443 to eutils.ncbi.nlm.nih.gov times out), so the dsh-pubmed tool chain cannot be
used. Europe PMC's REST search endpoint speaks DOI queries and carries the same
authoritative identifiers, so it is used here as the substitute channel; Crossref is kept
as the metadata cross-check (it was already used when the four new entries were added).

Outputs (layer="review"):
  B18b_pmid_lookup.tsv   one row per bib key: key, doi, pmid, pmcid, oa, title, journal, year, match
  B18b_summary.json      counts + the identifiers that could not be resolved

The script is idempotent and re-runnable; it never edits references.bib.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

_SCRIPT = Path(__file__).resolve()
_SCRIPTS = _SCRIPT.parents[1]
sys.path.insert(0, str(_SCRIPTS))
sys.path.insert(0, str(_SCRIPT.parent))

from utils import paths as P  # noqa: E402
from utils import repro  # noqa: E402

import rb_b18_references as R  # noqa: E402
import rb_common as RB  # noqa: E402

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
UA = "lipid-dampness-repro/1.0 (mailto:noreply@example.org)"
PAUSE = 0.35  # be a good citizen; Europe PMC allows far more, but this keeps runs short


def epmc_doi(doi: str) -> dict | None:
    q = urllib.parse.quote(f'DOI:"{doi}"')
    url = f"{EPMC}?query={q}&format=json&resultType=lite&pageSize=5"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as fh:
            payload = json.load(fh)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None
    hits = payload.get("resultList", {}).get("result", []) or []
    if not hits:
        return None
    # Prefer a record that carries a PMID and whose DOI matches exactly.
    best = None
    for h in hits:
        if str(h.get("doi", "")).lower() == doi.lower():
            best = h
            break
    best = best or hits[0]
    return {
        "pmid": best.get("pmid", ""),
        "pmcid": best.get("pmcid", ""),
        "oa": best.get("isOpenAccess", ""),
        "title": best.get("title", ""),
        "journal": best.get("journalTitle", ""),
        "year": best.get("pubYear", ""),
        "source": best.get("source", ""),
        "in_epmc": best.get("inEPMC", ""),
        "has_pdf": best.get("hasPDF", ""),
    }


def main() -> int:
    rec = RB.start("rb_b18b_pmid_lookup.py", "Europe PMC DOI lookup for every bib entry (NCBI unreachable)")
    bib_path = P.DOCS_DIR / "references.bib"
    bib = R.parse_bib(bib_path.read_text(encoding="utf-8"))
    rows, unresolved = [], []
    for i, (key, fields) in enumerate(sorted(bib.items()), 1):
        doi = R._clean(fields.get("doi", ""))
        row = {
            "key": key,
            "doi": doi,
            "pmid": "",
            "pmcid": "",
            "is_open_access": "",
            "has_pdf": "",
            "title_bib": R._clean(fields.get("title", "")),
            "journal_bib": R._clean(fields.get("journal") or fields.get("booktitle") or ""),
            "year_bib": R._clean(fields.get("year", "")),
            "query_status": "",
        }
        if not doi:
            row["query_status"] = "no-doi"
        else:
            got = epmc_doi(doi)
            time.sleep(PAUSE)
            if got is None:
                row["query_status"] = "not-found"
                unresolved.append(key)
            else:
                row.update(
                    pmid=got["pmid"],
                    pmcid=got["pmcid"],
                    is_open_access=got["oa"],
                    has_pdf=got["has_pdf"],
                    title_epmc=got["title"],
                    journal_epmc=got["journal"],
                    year_epmc=got["year"],
                    query_status="ok",
                )
                # cheap title agreement check (case-insensitive prefix of the first 40 chars)
                a = row["title_bib"].lower()[:40]
                b = str(got["title"]).lower()[:40]
                row["title_match"] = "yes" if a and b and (a in b or b in a) else "check"
        rows.append(row)
        print(f"[{i:02d}/{len(bib)}] {key:42s} {row['query_status']:10s} pmid={row['pmid']}", flush=True)

    frame = pd.DataFrame(rows)
    repro.save_table(frame, "B18b_pmid_lookup.tsv", layer="review", rec=rec,
                     note="Europe PMC DOI lookup; NCBI E-utilities unreachable (443 blocked)")
    with_pmid = int((frame["pmid"].astype(str).str.len() > 0).sum())
    summary = {
        "n_bib_entries": len(frame),
        "n_with_doi": int((frame["doi"].astype(str).str.len() > 0).sum()),
        "n_no_doi": int((frame["query_status"] == "no-doi").sum()),
        "n_resolved_with_pmid": with_pmid,
        "n_not_found": int((frame["query_status"] == "not-found").sum()),
        "n_open_access": int((frame["is_open_access"].astype(str).str.upper() == "Y").sum()),
        "unresolved_keys": unresolved,
        "no_doi_keys": frame.loc[frame["query_status"] == "no-doi", "key"].tolist(),
        "channel": "Europe PMC REST (substitute for NCBI E-utilities, which is unreachable here)",
        "crosscheck": "Crossref REST already used for the 31 originally cited DOIs (31/31 OK) + 4 new entries",
    }
    repro.save_json(summary, "B18b_summary.json", layer="review", rec=rec)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    RB.finish(rec, status="ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
