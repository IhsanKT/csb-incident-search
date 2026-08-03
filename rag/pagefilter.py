"""Classify a report page as substantive content or navigational filler.

CSB reports carry a lot of pages that are keyword-dense but answer nothing:
cover pages that repeat the incident title, tables of contents, figure lists,
and bibliographies. An embedding model rates these highly -- a cover page is
literally the question restated -- so they crowd real findings out of the top
results. Tagging them here lets retrieval exclude them.

Kept as a separate module because both the parser and the eval harness need
the same definition; measuring with one rule and filtering with another would
make the before/after numbers meaningless.
"""

import re

CONTENT = "content"
COVER = "cover"
TOC = "toc"
REFERENCES = "references"

_BOARD = re.compile(
    r"CHEMICAL SAFETY AND HAZARD INVESTIGATION BOARD|"
    r"U\.?S\.? CHEMICAL SAFETY", re.I)
_REPORT_NO = re.compile(r"REPORT\s+NO\.?\s*[\d\-]|No\.\s*\d{4}-\d{2}", re.I)

_TOC_HEADING = re.compile(
    r"^\s*(TABLE OF CONTENTS|CONTENTS|LIST OF (FIGURES|TABLES|ACRONYMS)|"
    r"FIGURES|TABLES|ABBREVIATIONS|ACRONYMS)\s*$", re.I | re.M)
# "3.2 Process Description ......... 24" and the same layout without leaders.
_TOC_LINE = re.compile(r"\.{3,}\s*\d+\s*$|^\s*[\d.]+\s+\S.{0,70}?\s+\d{1,3}\s*$", re.M)

_REF_HEADING = re.compile(
    r"^\s*(REFERENCES|BIBLIOGRAPHY|WORKS CITED|APPENDIX [A-Z][:.]?\s*REFERENCES)\s*$",
    re.I | re.M)
# "Smith, J., 2001." / "(CCPS, 1995)" / "pp. 12-18" / "Retrieved from http..."
_REF_LINE = re.compile(
    r"^\s*[A-Z][A-Za-z'\-]+,\s+[A-Z]\.|"
    r"\b(19|20)\d{2}[a-z]?\.\s|"
    r"\bpp?\.\s*\d+|"
    r"\bRetrieved from\b|"
    r"\bhttps?://", re.M)


def classify_page(text: str, page_number: int) -> str:
    """Return one of: content, cover, toc, references."""
    stripped = text.strip()
    if not stripped:
        return CONTENT  # empty pages are dropped elsewhere by length

    lines = [l for l in stripped.splitlines() if l.strip()]
    n_lines = max(len(lines), 1)

    # Cover / title block. Restricted to the first few pages so that a body
    # page merely quoting the Board's name is not thrown away.
    if page_number <= 3 and _BOARD.search(stripped) and _REPORT_NO.search(stripped):
        # Real content pages have prose; covers are stacked short lines.
        if len(stripped) < 2500 and stripped.count(".") < 25:
            return COVER

    # Contents / figure lists: many lines that are "label ... number".
    toc_lines = len(_TOC_LINE.findall(stripped))
    if _TOC_HEADING.search(stripped) and toc_lines >= 3:
        return TOC
    if toc_lines / n_lines > 0.45 and toc_lines >= 6:
        return TOC

    # Bibliographies: dense with citation formatting, sparse on sentences.
    ref_lines = len(_REF_LINE.findall(stripped))
    if _REF_HEADING.search(stripped) and ref_lines >= 2:
        return REFERENCES
    if ref_lines / n_lines > 0.5 and ref_lines >= 5:
        return REFERENCES

    return CONTENT
