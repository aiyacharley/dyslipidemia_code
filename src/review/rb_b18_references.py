"""B18 — render the References section from the BibTeX file and number the in-text citations.

Why this exists
---------------
The manuscript cites by *key* (`[Pirillo_2021, Wang_2011]`) so every claim is traceable to a
`.bib` entry while the author team decides on a target journal. The journal ladder and the
expert review both require the submission file to carry a *numbered* reference list, and the
review asked for three methods citations that were missing (Phipson & Smyth 2010,
Knijnenburg 2009, Benjamini & Hochberg 1995) plus the Fu 2015 metagenomic lipid study.

This script is the single source of that transformation, and it is *incremental*: it can be
re-run after new key citations are inserted into an already-numbered manuscript.

Algorithm
---------
1. read `docs/reference_numbering.tsv` (written by a previous run) to recover the
   number -> key mapping that the current body numbers refer to;
2. walk the body in document order and expand every bracket group into a key list —
   numeric tokens are mapped through the stored numbering, key tokens are taken literally;
3. assign sequential numbers by order of first appearance (Vancouver / ICMJE);
4. rewrite every bracket group with numbers, and rebuild the `## References` block from the
   bib, keeping a `<!-- key=... -->` comment per entry so provenance is never lost;
5. rewrite `docs/reference_numbering.tsv` with the new frozen order.

Usage (from the project parent directory, so `paths.py` resolves the root):
    python src/review/rb_b18_references.py [--check]

`--check` verifies only: every cited key exists in the bib, no bracket group mixes keys with
prose, and every numeric token resolves to a known key.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

from utils import paths as P  # noqa: E402

BIB = P.DOCS_DIR / "references.bib"
MANUSCRIPT = P.MANUSCRIPT_DIR / "main_manuscript.md"
NUMBERING = P.DOCS_DIR / "reference_numbering.tsv"

ENTRY_RE = re.compile(r"@(\w+)\{([^,]+),")
GROUP_RE = re.compile(r"\[([^\]\n]{1,400})\]")


# --------------------------------------------------------------------------- bib parsing
def parse_bib(text: str) -> dict[str, dict[str, str]]:
    """Return {key: {field: value}} with brace-balanced field extraction."""
    entries: dict[str, dict[str, str]] = {}
    starts = [(m.start(), m.group(1), m.group(2).strip()) for m in ENTRY_RE.finditer(text)]
    for i, (pos, etype, key) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        body = text[pos:end]
        fields: dict[str, str] = {"_type": etype}
        body = body[body.find("{") + 1:]
        body = body[body.find(",") + 1:]
        for m in re.finditer(r"(\w+)\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|[\w\-]+)", body):
            name = m.group(1).lower()
            val = m.group(2).strip()
            if val.startswith("{") and val.endswith("}"):
                val = val[1:-1]
            fields[name] = val
        entries[key] = fields
    return entries


def _clean(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", s or "")
    s = s.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    s = re.sub(r"-{2,}", "-", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.replace("{", "").replace("}", "")


def _authors(raw: str) -> str:
    """'Last, First and Last, First' -> 'Last AB, Last CD, ...' (Vancouver, 6 then et al)."""
    raw = _clean(raw)
    if not raw:
        return ""
    parts = [p.strip() for p in re.split(r"\s+and\s+", raw) if p.strip()]
    out = []
    for p in parts[:6]:
        if "," in p:
            last, given = [x.strip() for x in p.split(",", 1)]
            m = re.match(r"^(.*?)\s+(van|von|der|den|de|di|da|le|la)$", given)
            if m:
                given, particle = m.group(1).strip(), m.group(2)
                last = f"{particle} {last}"
        else:
            toks = p.split()
            last, given = toks[-1], " ".join(toks[:-1])
        initials = "".join(w[0] for w in re.split(r"[\s.\-]+", given) if w)
        out.append(f"{last} {initials}".strip())
    if len(parts) > 6:
        out.append("et al")
    return ", ".join(out)


def vancouver(key: str, f: dict[str, str]) -> str:
    au = _authors(f.get("author", ""))
    ti = _clean(f.get("title", "")).rstrip(".")
    jr = _clean(f.get("journal", "") or f.get("booktitle", ""))
    yr = _clean(f.get("year", ""))
    vol = _clean(f.get("volume", ""))
    num = _clean(f.get("number", ""))
    pg = _clean(f.get("pages", ""))
    doi = _clean(f.get("doi", ""))

    bits = []
    if au:
        bits.append(au + ".")
    if ti:
        bits.append(ti + ".")
    tail = jr
    if yr:
        tail = (tail + ". " + yr) if tail else yr
    if vol:
        tail += f";{vol}"
        if num:
            tail += f"({num})"
        if pg:
            tail += f":{pg}"
    elif pg:
        tail += f":{pg}"
    if tail:
        bits.append(tail + ".")
    if doi:
        bits.append(f"doi:{doi}.")
    return " ".join(bits) + f"  <!-- key={key} -->"


# ------------------------------------------------------------------- numbering bookkeeping
def load_numbering() -> dict[int, str]:
    if not NUMBERING.exists():
        return {}
    out: dict[int, str] = {}
    for line in NUMBERING.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0].isdigit():
            out[int(parts[0])] = parts[1]
    return out


def resolve_group(seg: str, num2key: dict[int, str], bib_keys: set[str]):
    """Return (keys, ok). ok=False when the group is prose or unresolvable."""
    toks = [t.strip() for t in seg.split(",")]
    keys = []
    for t in toks:
        if t in bib_keys:
            keys.append(t)
        elif t.isdigit() and int(t) in num2key:
            keys.append(num2key[int(t)])
        else:
            return [], False
    return keys, True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    bib = parse_bib(BIB.read_text(encoding="utf-8"))
    bib_keys = set(bib)
    text = MANUSCRIPT.read_text(encoding="utf-8")
    num2key = load_numbering()

    body_end = text.find("## References")
    body = text if body_end < 0 else text[:body_end]
    tail = "" if body_end < 0 else text[body_end:]

    # 1) collect citation groups in document order
    groups: list[tuple[int, int, list[str]]] = []
    problems: list[str] = []
    for m in GROUP_RE.finditer(body):
        keys, ok = resolve_group(m.group(1), num2key, bib_keys)
        if not ok:
            seg = m.group(1)
            looks_like_citation = bool(re.search(r"\b[A-Z][A-Za-z]+_(19|20)\d\d", seg)) or \
                bool(re.fullmatch(r"[\d,\s]+", seg))
            if looks_like_citation:
                problems.append(f"unresolved group: [{seg}]")
            continue
        groups.append((m.start(), m.end(), keys))

    order: list[str] = []
    for _, _, keys in groups:
        for k in keys:
            if k not in order:
                order.append(k)

    missing = [k for k in order if k not in bib]
    if missing:
        print(f"[fail] cited keys absent from the bib: {missing}")
        return 1
    if problems:
        print(f"[fail] {len(problems)} bracket group(s) could not be resolved:")
        for p in problems:
            print("   ", p)
        return 1

    # 2) render the reference list
    lines = ["## References", ""]
    for i, k in enumerate(order, start=1):
        lines.append(f"{i}. {vancouver(k, bib[k])}")
        lines.append("")
    rendered = "\n".join(lines)

    if args.check:
        print(f"[check] {len(bib)} bib entries; {len(order)} cited keys; "
              f"{len(groups)} citation groups in the body")
        added = [k for k in order if k not in set(num2key.values())]
        print(f"[check] would add {len(added)} new reference(s): {added if added else '-'}")
        return 0

    # 3) rewrite the body groups
    index = {k: i for i, k in enumerate(order, start=1)}
    out, cursor = [], 0
    for start, end, keys in groups:
        out.append(body[cursor:start])
        out.append("[" + ", ".join(str(index[k]) for k in keys) + "]")
        cursor = end
    out.append(body[cursor:])
    new_body = "".join(out)

    # 4) replace the references block (keep everything after it, e.g. NUMBER_TRACE comments)
    if tail:
        pat = re.compile(r"## References\s*\n.*?(?=\n---\s*\n|\Z)", re.S)
        new_tail = pat.sub(rendered.rstrip() + "\n", tail, count=1)
        new_text = new_body + new_tail
    else:
        new_text = new_body + "\n" + rendered
    MANUSCRIPT.write_text(new_text, encoding="utf-8")

    rows = ["num\tkey\tyear\tfirst_author\tjournal\tdoi"]
    for i, k in enumerate(order, start=1):
        f = bib[k]
        rows.append("\t".join([
            str(i), k, _clean(f.get("year", "")),
            _authors(f.get("author", "")).split(",")[0].strip(),
            _clean(f.get("journal", "") or f.get("booktitle", "")),
            _clean(f.get("doi", "")),
        ]))
    NUMBERING.write_text("\n".join(rows) + "\n", encoding="utf-8")

    print(f"[ok] numbered {len(order)} citations from {len(bib)} bib entries")
    print(f"[ok] wrote {NUMBERING.relative_to(P.ROOT)}")
    print(f"[ok] rewrote the References block in {MANUSCRIPT.relative_to(P.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
