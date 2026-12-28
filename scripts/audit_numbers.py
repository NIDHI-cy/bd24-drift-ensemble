"""Audit: check every number in the results documents against the saved results files.

    python scripts/audit_numbers.py            # writes docs/audit/numbers_unmatched.csv, prints a summary

Each number in a document is matched against the numbers in the results files that
document draws on (tables, CSV cells, JSON values). A number written with d decimals
matches a source value that rounds to it at d decimals, with the same sign. Numbers
inside code spans and link targets, and identifiers (step, seed, replay, k = ...,
local[n], dates, versions) and small integers under 20 are skipped. Unmatched numbers
are written out for review by hand: they may be derived (a difference, a percentage,
"about 11"), settings, or wrong. The committed results tables are themselves
regenerated from the saved runs and compared separately (see docs/AUDIT.md).
"""

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = {
    "docs/RESULTS_STEP3.md": ["final_*", "rehearsal_*", "part*", "headroom*"],
    "docs/RESULTS_STEP4.md": ["step4_*"],
    "docs/RESULTS_STEP5.md": ["step5_*", "step4_full*"],
    "docs/RESULTS_FOLLOWUP.md": ["followup_*", "step4_full*", "step5_*"],
    "docs/LIMITATIONS.md": ["*"],
    "CLAUDE.md": ["*"],
    # The final report (scripts/make_report.py): its tables are read from results/ when it is built,
    # so this checks mainly the running text. Title page and reference list are left out.
    "docs/BD24_Final_Report_Team24.docx": ["*"],
}
NUMBER = re.compile(r"(?<![\w.\-−])([-−]?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(%?)")
SKIP_CONTEXT = re.compile(r"seed|step|replay|F\d|k\s*=|local\[|20\d\d-\d\d|python|version|\bv\d", re.I)


def numbers_in(text: str):
    """(value, decimals, raw, line number, line, is percentage, position, cleaned line) per number outside code."""
    text = re.sub(r"```.*?```", lambda m: "\n" * m.group().count("\n"), text, flags=re.S)
    for no, line in enumerate(text.splitlines(), 1):
        clean = re.sub(r"`[^`]*`", " ", line)
        clean = re.sub(r"\]\([^)]*\)", "]", clean)  # link targets
        for m in NUMBER.finditer(clean):
            sign, whole, frac, pct = m.groups()
            value = float(whole.replace(",", "") + (frac or ""))
            if sign:
                value = -value
            yield value, len(frac) - 1 if frac else 0, m.group(), no, line.strip(), bool(pct), m.start(), clean


def docx_text(path: Path) -> str:
    """The report's paragraphs and table cells, one per line, from the title page's end to the references.

    Heading numbers ("5.2"), citations ("[12]", "[29, 30, 31]") and DOIs are removed first: they are not results.
    Uses only the standard library, so the check runs without python-docx.
    """
    import zipfile
    from xml.etree import ElementTree

    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(path) as z:
        root = ElementTree.fromstring(z.read("word/document.xml"))
    lines, started = [], False
    for p in root.iter(f"{w}p"):
        style = p.find(f"{w}pPr/{w}pStyle")
        style = style.get(f"{w}val") if style is not None else ""
        text = "".join(t.text or "" for t in p.iter(f"{w}t"))
        if style.startswith("Heading"):
            if text.strip() == "References":
                break
            started = started or text.startswith("1. Problem ID")
            text = re.sub(r"^\d+(\.\d+)*\s+", "", text)
        if not started:
            continue
        text = re.sub(r"\[\d+(?:,\s*\d+)*\]", " ", text)
        text = re.sub(r"\b10\.\d{4,}/\S+", " ", text)
        lines.append(text)
    return "\n".join(lines)


def pool_for(patterns) -> list[float]:
    files = sorted({p for pat in patterns for p in RESULTS.glob(pat) if p.suffix in (".md", ".csv", ".json")})
    values = []
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix == ".json":
            def walk(x):
                if isinstance(x, bool):
                    return
                if isinstance(x, (int, float)):
                    values.append(float(x))
                elif isinstance(x, dict):
                    for v in x.values():
                        walk(v)
                elif isinstance(x, list):
                    for v in x:
                        walk(v)
                elif isinstance(x, str):
                    values.extend(v for v, *_ in numbers_in(x))
            walk(json.loads(text))
        elif path.suffix == ".csv":
            for row in csv.reader(text.splitlines()):
                for cell in row:
                    try:
                        values.append(float(cell))
                    except ValueError:
                        values.extend(v for v, *_ in numbers_in(cell))
        else:
            values.extend(v for v, *_ in numbers_in(text))
    return values


def matches(value, decimals, pct, pool) -> bool:
    tol = 0.5 * 10**-decimals + 1e-9
    for v in pool:
        if pct:  # 24% may be written from 0.24 or from 24
            if abs(v * 100 - value) <= tol or abs(v - value) <= tol:
                return True
            continue
        if abs(v - value) <= tol and (value == 0 or (v < 0) == (value < 0) or abs(v) < tol):
            return True
    return False


def main() -> int:
    out, summary = [], []
    for doc, patterns in DOCS.items():
        pool = pool_for(patterns)
        found = skipped = 0
        path = ROOT / doc
        text = docx_text(path) if path.suffix == ".docx" else path.read_text(encoding="utf-8")
        for value, decimals, raw, no, line, pct, start, clean in numbers_in(text):
            before = clean[max(0, start - 12) : start]
            if SKIP_CONTEXT.search(before) or (decimals == 0 and abs(value) < 20 and not pct):
                skipped += 1
                continue
            if matches(value, decimals, pct, pool):
                found += 1
            else:
                out.append(dict(document=doc, line=no, number=raw, text=line[:220]))
        summary.append((doc, found, skipped, sum(1 for o in out if o["document"] == doc)))
    target = ROOT / "docs" / "audit" / "numbers_unmatched.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["document", "line", "number", "text"])
        w.writeheader()
        w.writerows(out)
    for doc, found, skipped, missing in summary:
        print(f"{doc}: {found} matched, {missing} unmatched, {skipped} skipped (identifiers / small integers)")
    print(f"unmatched written to {target.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
