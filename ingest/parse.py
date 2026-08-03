"""Parse CSB investigation reports into citation-ready chunks.

Reads reports/manifest.csv, extracts text page by page with PyMuPDF, strips
repeated headers/footers, and writes one JSON object per chunk to
data/chunks.jsonl.

Chunks never span a page boundary. That costs a little context at page edges
but keeps every page_number exact -- a process safety answer cited to the wrong
page is worse than no citation at all.

Usage:
    python ingest/parse.py
"""

import csv
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.pagefilter import classify_page  # noqa: E402
REPORTS_DIR = ROOT / "reports"
MANIFEST = REPORTS_DIR / "manifest.csv"
OUT_PATH = ROOT / "data" / "chunks.jsonl"

CHUNK_SIZE = 1000       # characters, approximate
CHUNK_OVERLAP = 150     # characters carried into the next chunk
MIN_PAGE_CHARS = 50     # below this a page is a photo plate or a separator
MIN_CHUNK_CHARS = 100   # trailing scraps shorter than this get merged back

# A line repeated on at least this fraction of a report's pages is running
# header/footer furniture, not content. MRR repeats its full title block on
# every one of its 50 pages; left in, every chunk of that report looks alike.
BOILERPLATE_RATIO = 0.5
BOILERPLATE_MAX_LEN = 120
BOILERPLATE_MIN_PAGES = 5


def clean_text(text: str) -> str:
    """Normalize PDF text extraction artifacts."""
    # NFKC folds ligatures: "ﬁ" -> "fi", "ﬄ" -> "ffl".
    text = unicodedata.normalize("NFKC", text)
    # Rejoin words broken across a line by a hyphen ("pro-\nduction").
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    # Bullet glyphs that survive as stray letters or symbols.
    text = re.sub(r"[•●■]", "- ", text)
    text = text.replace(" ", " ")
    return text


def normalize_line(line: str) -> str:
    """Collapse a line to a form stable enough to compare across pages."""
    line = re.sub(r"\s+", " ", line).strip()
    # Page numbers differ per page; blank them so the rest can still match.
    return re.sub(r"\d+", "#", line)


def find_boilerplate(raw_pages: list[str]) -> set[str]:
    """Return normalized lines that repeat across most pages of a report."""
    if len(raw_pages) < BOILERPLATE_MIN_PAGES:
        return set()

    counts: Counter[str] = Counter()
    for page in raw_pages:
        seen_on_page = set()
        for line in page.splitlines():
            norm = normalize_line(line)
            if norm and len(norm) <= BOILERPLATE_MAX_LEN:
                seen_on_page.add(norm)
        counts.update(seen_on_page)

    threshold = len(raw_pages) * BOILERPLATE_RATIO
    return {line for line, n in counts.items() if n >= threshold}


def strip_boilerplate(page: str, boilerplate: set[str]) -> str:
    kept = [
        line for line in page.splitlines()
        if normalize_line(line) not in boilerplate
    ]
    text = "\n".join(kept)
    # Collapse the whitespace left behind, but keep paragraph breaks.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n\s*", "\n\n", text)
    return text.strip()


def chunk_text(text: str) -> list[str]:
    """Split one page into overlapping chunks, breaking on whitespace."""
    if len(text) <= CHUNK_SIZE:
        return [text]

    chunks: list[str] = []
    words = text.split()
    current: list[str] = []
    length = 0

    for word in words:
        current.append(word)
        length += len(word) + 1
        if length >= CHUNK_SIZE:
            chunks.append(" ".join(current))
            # Carry the tail of this chunk into the next one so a sentence
            # split across the boundary is still retrievable from both sides.
            overlap: list[str] = []
            overlap_len = 0
            for w in reversed(current):
                if overlap_len >= CHUNK_OVERLAP:
                    break
                overlap.insert(0, w)
                overlap_len += len(w) + 1
            current = overlap
            length = overlap_len

    tail = " ".join(current)
    # Anything left over is either a real chunk or a scrap; scraps get folded
    # back into the previous chunk rather than indexed on their own.
    if len(tail) >= MIN_CHUNK_CHARS:
        chunks.append(tail)
    elif tail and chunks:
        chunks[-1] = chunks[-1] + " " + tail
    elif tail:
        chunks.append(tail)

    return chunks


def build_citation(row: dict) -> str:
    """Human-readable source label, minus the page number."""
    year = (row.get("incident_date") or "")[:4]
    title = row["title"]
    return f"{title} ({year})" if year else title


def parse_report(row: dict) -> tuple[list[dict], dict]:
    """Parse one PDF into chunk records. Returns (records, stats)."""
    pdf_path = REPORTS_DIR / row["file"]
    doc = fitz.open(pdf_path)

    raw_pages = [clean_text(page.get_text()) for page in doc]
    boilerplate = find_boilerplate(raw_pages)

    stem = pdf_path.stem
    citation_base = build_citation(row)

    records: list[dict] = []
    skipped_pages = 0
    filler_pages = 0

    for page_index, raw in enumerate(raw_pages):
        page_number = page_index + 1  # PyMuPDF is 0-indexed; humans are not
        text = strip_boilerplate(raw, boilerplate)

        if len(text) < MIN_PAGE_CHARS:
            skipped_pages += 1
            continue

        # Covers, contents pages, and bibliographies are tagged rather than
        # dropped: retrieval filters them by default, but keeping them indexed
        # means the filter can be switched off and measured.
        section_type = classify_page(text, page_number)
        if section_type != "content":
            filler_pages += 1

        for chunk_index, chunk in enumerate(chunk_text(text)):
            records.append({
                "chunk_id": f"{stem}_p{page_number}_c{chunk_index}",
                "text": chunk,
                "file": row["file"],
                "title": row["title"],
                "company": row["company"],
                "location": row["location"],
                "incident_date": row["incident_date"],
                "csb_report_no": row["csb_report_no"],
                "doc_type": row["doc_type"],
                "section_type": section_type,
                "page_number": page_number,
                "citation": f"{citation_base} - p.{page_number}",
            })

    stats = {
        "file": row["file"],
        "pages": doc.page_count,
        "skipped_pages": skipped_pages,
        "filler_pages": filler_pages,
        "boilerplate_lines": len(boilerplate),
        "chunks": len(records),
    }
    doc.close()
    return records, stats


def main() -> None:
    with open(MANIFEST, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    all_stats: list[dict] = []
    total_chunks = 0

    with open(OUT_PATH, "w", encoding="utf-8") as out:
        for row in rows:
            records, stats = parse_report(row)
            for record in records:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
            all_stats.append(stats)
            total_chunks += stats["chunks"]

    header = (f"{'file':<40}{'pages':>6}{'skip':>6}{'filler':>7}"
              f"{'boiler':>8}{'chunks':>8}")
    print(header)
    print("-" * len(header))
    for s in all_stats:
        print(f"{s['file']:<40}{s['pages']:>6}{s['skipped_pages']:>6}"
              f"{s['filler_pages']:>7}{s['boilerplate_lines']:>8}{s['chunks']:>8}")
    print("-" * len(header))
    print(f"{'TOTAL':<40}{sum(s['pages'] for s in all_stats):>6}"
          f"{sum(s['skipped_pages'] for s in all_stats):>6}"
          f"{sum(s['filler_pages'] for s in all_stats):>7}"
          f"{'':>8}{total_chunks:>8}")
    print(f"\nWrote {total_chunks} chunks to {OUT_PATH}")


if __name__ == "__main__":
    main()
