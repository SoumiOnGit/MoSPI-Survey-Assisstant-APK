"""PDF page extraction with PyMuPDF (PRD FR-01).

Extracts, per page: text lines with font size/bold, printed page number,
tables (as row grids), and image counts. Nothing is dropped here — cleaning
happens in ``clean.py`` so the raw extraction stays auditable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

# "38 | P a g e" style footer used by MoSPI manuals to mark printed page numbers.
PRINTED_PAGE_RE = re.compile(r"(\d{1,3})\s*\|\s*P\s*a\s*g\s*e", re.IGNORECASE)
# Fallback: a bare page number alone in the footer area.
BARE_FOOTER_PAGE_RE = re.compile(r"^\s*(\d{1,3})\s*$")
# Letter-prefixed printed pages used in some volumes (e.g. "A-1", "C-40").
LETTER_PAGE_RE = re.compile(r"^\s*([A-Z])\s*-\s*(\d{1,3})\s*$")


@dataclass
class Line:
    text: str
    size: float
    bold: bool
    block_no: int
    y0: float
    y1: float
    in_table: bool = False


@dataclass
class Table:
    rows: list[list[str]]
    bbox: tuple[float, float, float, float]
    caption: str = ""


@dataclass
class Page:
    pdf_page: int                      # 1-based PDF page number
    printed_page: int | str | None = None  # printed number: 42, "A-1", or None
    lines: list[Line] = field(default_factory=list)
    tables: list[Table] = field(default_factory=list)
    n_images: int = 0
    char_count: int = 0                # chars of text outside tables
    height: float = 0.0                # page height in points (for zones)

    @property
    def is_image_only(self) -> bool:
        """No meaningful text layer; page content is an image (OCR candidate)."""
        return self.char_count < 20 and self.n_images > 0


def _merge_spans(line_dict: dict) -> tuple[str, float, bool]:
    spans = line_dict.get("spans", [])
    if not spans:
        return "", 0.0, False
    text = "".join(s["text"] for s in spans).strip()
    size = max(s["size"] for s in spans)
    bold = any(bool(s["flags"] & 2 ** 4) for s in spans)  # bit 16 = bold
    return text, round(size, 1), bold


def _detect_printed_page(page: pymupdf.Page, fallback_lines: list[Line]) -> int | str | None:
    """Find the printed page number.

    Tries, in order: pipe-style footer ("38 | P a g e"), letter-prefixed
    number in the bottom zone ("A-1", "C-40"), bare number in the bottom zone.
    """
    text = page.get_text("text")
    m = PRINTED_PAGE_RE.search(text)
    if m:
        return int(m.group(1))
    page_h = page.rect.height
    for ln in fallback_lines:
        if ln.y0 > page_h * 0.9:
            m_letter = LETTER_PAGE_RE.match(ln.text)
            if m_letter:
                return f"{m_letter.group(1)}-{m_letter.group(2)}"
            if BARE_FOOTER_PAGE_RE.match(ln.text):
                return int(ln.text)
    return None


def _extract_tables(page: pymupdf.Page) -> list[Table]:
    tables: list[Table] = []
    try:
        found = page.find_tables()
    except Exception:  # find_tables is heuristic; a failure must not kill ingestion
        return tables
    for t in found.tables:
        try:
            rows = [[(c or "").strip() for c in row] for row in t.extract()]
        except Exception:
            continue
        rows = [r for r in rows if any(c for c in r)]
        if rows:
            tables.append(Table(rows=rows, bbox=t.bbox))
    return tables


def _bbox_center_in(x0: float, y0: float, x1: float, y1: float, box) -> bool:
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def _table_caption(page_lines: list[Line], table: Table) -> str:
    """Nearest short line above the table, typically 'Table 6.1: ...'."""
    above = [
        ln for ln in page_lines
        if not ln.in_table and ln.y1 <= table.bbox[1] and (table.bbox[1] - ln.y1) < 60
    ]
    if not above:
        return ""
    candidate = above[-1]
    return candidate.text if len(candidate.text) < 160 else ""


def extract_pages(pdf_path: str | Path) -> list[Page]:
    doc = pymupdf.open(pdf_path)
    pages: list[Page] = []
    for idx, pdf_page in enumerate(doc):
        page = Page(pdf_page=idx + 1, n_images=len(pdf_page.get_images(full=True)),
                    height=round(pdf_page.rect.height, 1))
        page.tables = _extract_tables(pdf_page)

        d = pdf_page.get_text("dict")
        for block_no, block in enumerate(d.get("blocks", [])):
            if block.get("type") != 0:  # image block
                continue
            for line_dict in block.get("lines", []):
                text, size, bold = _merge_spans(line_dict)
                if not text:
                    continue
                x0, y0, x1, y1 = line_dict["bbox"]
                in_table = any(_bbox_center_in(x0, y0, x1, y1, t.bbox) for t in page.tables)
                page.lines.append(
                    Line(text=text, size=size, bold=bold, block_no=block_no,
                         y0=round(y0, 1), y1=round(y1, 1), in_table=in_table)
                )

        for t in page.tables:
            t.caption = _table_caption(page.lines, t)

        page.printed_page = _detect_printed_page(pdf_page, page.lines)
        page.char_count = sum(len(l.text) for l in page.lines if not l.in_table)
        pages.append(page)
    doc.close()
    return pages


def table_to_text(table: Table) -> str:
    """Render a table as pipe-joined rows for chunk text and QA."""
    if not table.rows:
        return ""
    out_lines = []
    if table.caption:
        out_lines.append(table.caption)
    for row in table.rows:
        cells = [c.replace("\n", " ").strip() for c in row]
        out_lines.append(" | ".join(cells).strip(" |"))
    return "\n".join(out_lines)


def body_size(pages: list[Page]) -> float:
    """Character-weighted modal font size — the document's body text size."""
    counts: dict[float, int] = {}
    for p in pages:
        for ln in p.lines:
            if not ln.in_table:
                counts[ln.size] = counts.get(ln.size, 0) + len(ln.text)
    if not counts:
        return 0.0
    return max(counts.items(), key=lambda kv: kv[1])[0]
