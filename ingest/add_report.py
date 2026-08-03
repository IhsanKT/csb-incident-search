"""Add new report PDFs to the manifest.

Drop any number of PDFs into reports/, run this, and it finds the ones that
are not in reports/manifest.csv yet. For each, it reads the first pages and
fills in whatever it can recognise -- title, company, date, report number --
then writes the rows for you to check.

It guesses. It is meant to save typing, not to be trusted. Anything it could
not work out is left blank and listed at the end so you can fill it in.

Usage:
    python ingest/add_report.py            # show what it found, change nothing
    python ingest/add_report.py --write    # append the rows to manifest.csv
"""

import argparse
import csv
import re
import sys
import unicodedata
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REPORTS_DIR = ROOT / "reports"
MANIFEST = REPORTS_DIR / "manifest.csv"

FIELDS = ["file", "title", "company", "location", "incident_date",
          "csb_report_no", "doc_type", "pages"]

MONTHS = {m.lower(): i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}

# "2008-3-I-FL", "2001-01-H" -- the CSB's own report numbering.
_REPORT_NO = re.compile(r"\b\d{4}-\d{1,2}(?:-[A-Za-z]{1,2})?(?:-[A-Z]{2})?\b")
_DATE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+(\d{1,2}),?\s+((?:19|20)\d\d)\b", re.I)
# "Jacksonville, FL" or "Morganton, North Carolina"
_LOCATION = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}),\s*"
                       r"([A-Z]{2}|[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b")

_SKIP_LINE = re.compile(
    r"CHEMICAL SAFETY AND HAZARD|INVESTIGATION BOARD|INVESTIGATION REPORT|"
    r"^\s*CASE STUDY\s*$|^\s*REPORT NO|^\s*KEY ISSUES|^\s*Page \d|"
    r"^\s*(19|20)\d\d\s*$|^[\W\d]*$", re.I)


def clean(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def guess_title(lines: list[str]) -> str:
    """First substantial line that is not boilerplate."""
    for line in lines:
        stripped = line.strip()
        if 8 <= len(stripped) <= 110 and not _SKIP_LINE.search(stripped):
            return stripped.title() if stripped.isupper() else stripped
    return ""


def guess_company(lines: list[str]) -> str:
    """A line naming a legal entity is almost always the company."""
    for line in lines:
        stripped = line.strip()
        if len(stripped) > 90:
            continue
        if re.search(r"\b(Inc|LLC|Ltd|Corporation|Corp|Company|"
                     r"University|Industries|Enterprises)\b\.?", stripped):
            if not _SKIP_LINE.search(stripped):
                return stripped
    return ""


def inspect(pdf_path: Path) -> dict:
    doc = fitz.open(pdf_path)
    front = clean("\n".join(
        doc[i].get_text() for i in range(min(4, doc.page_count))))
    lines = [l for l in front.splitlines() if l.strip()]

    date = ""
    match = _DATE.search(front)
    if match:
        month, day, year = match.groups()
        date = f"{year}-{MONTHS[month.lower()]:02d}-{int(day):02d}"

    location = ""
    loc_match = _LOCATION.search(front)
    if loc_match:
        location = f"{loc_match.group(1)}, {loc_match.group(2)}"

    report_no = ""
    no_match = _REPORT_NO.search(front)
    if no_match:
        report_no = no_match.group(0)

    row = {
        "file": pdf_path.name,
        "title": guess_title(lines),
        "company": guess_company(lines),
        "location": location,
        "incident_date": date,
        "csb_report_no": report_no,
        # A report with no single incident date is usually a study, not an
        # investigation of one event.
        "doc_type": "incident" if date else "hazard_study",
        "pages": doc.page_count,
    }
    doc.close()
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true",
                        help="append the rows to manifest.csv")
    args = parser.parse_args()

    existing: list[dict] = []
    known: set[str] = set()
    if MANIFEST.exists():
        with open(MANIFEST, encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
        known = {r["file"] for r in existing}

    new_pdfs = sorted(p for p in REPORTS_DIR.glob("*.pdf") if p.name not in known)
    if not new_pdfs:
        print(f"No new PDFs. {len(known)} already in {MANIFEST.name}.")
        return

    print(f"Found {len(new_pdfs)} new PDF(s):\n")
    rows = []
    for pdf in new_pdfs:
        row = inspect(pdf)
        rows.append(row)
        blanks = [k for k in FIELDS if not str(row[k]).strip()]
        print(f"  {row['file']}  ({row['pages']} pages)")
        for key in FIELDS[1:]:
            value = row[key] or "-- BLANK, please fill in --"
            print(f"      {key:<15} {value}")
        if blanks:
            print(f"      could not work out: {', '.join(blanks)}")
        print()

    if not args.write:
        print("Nothing written. Re-run with --write to add these to "
              f"{MANIFEST.name}.")
        return

    with open(MANIFEST, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in existing + rows:
            writer.writerow({k: row.get(k, "") for k in FIELDS})

    print(f"Added {len(rows)} row(s) to {MANIFEST.name}.")
    print("\nNow:")
    print(f"  1. Open {MANIFEST} and check the guesses, especially the title.")
    print("  2. python ingest/parse.py")
    print("  3. python ingest/index.py")


if __name__ == "__main__":
    main()
