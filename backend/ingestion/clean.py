"""Text cleaning (PRD FR-01/FR-02 support).

- Removes running headers/footers detected by frequency across pages
  (works for any manual, not just CPI), plus the "N | P a g e" footer.
- De-hyphenates words broken across lines.
- Produces per-page cleaned line streams used by the structure stage.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from .extract import PRINTED_PAGE_RE, Line, Page, body_size, table_to_text

_FREQUENCY_THRESHOLD = 0.6  # a line on >60% of pages is boilerplate
_ZONE = 0.08                # top/bottom 8% of page height = header/footer zone


@dataclass
class CleanedPage:
    pdf_page: int
    printed_page: int | None
    lines: list[Line]          # content lines only (boilerplate removed)
    tables_text: list[tuple[float, str]]  # (y-position, rendered table text)
    n_images: int
    is_image_only: bool        # decided AFTER boilerplate removal (see clean_pages)


def find_boilerplate(pages: list[Page]) -> set[str]:
    """Header/footer line texts repeated across most pages.

    Requires at least 3 pages — on tiny documents the frequency heuristic
    would flag every line as boilerplate.
    """
    if len(pages) < 3:
        return set()
    counts: Counter[str] = Counter()
    for p in pages:
        seen = {l.text for l in p.lines if not l.in_table}
        counts.update(seen)
    threshold = _FREQUENCY_THRESHOLD * len(pages)
    boilerplate = {text for text, n in counts.items() if n >= threshold and len(text) < 120}
    return boilerplate


def _is_footer(line: Line) -> bool:
    if PRINTED_PAGE_RE.search(line.text):
        return True
    if re.match(r"^\s*\d{1,3}\s*$", line.text) and line.y0 > 700:
        return True
    return False


def _is_zone_boilerplate(line: Line, page_height: float, doc_body_size: float) -> bool:
    """Running headers/footers that vary per page (e.g. chapter name + page no).

    These repeat structurally but not literally, so the frequency check misses
    them. They sit in the top/bottom zone AND use a font smaller than the body
    font — real content never does both.
    """
    if doc_body_size <= 0 or page_height <= 0:
        return False
    if line.size >= doc_body_size:
        return False
    in_top = line.y1 < page_height * _ZONE
    in_bottom = line.y0 > page_height * (1 - _ZONE)
    return in_top or in_bottom


def clean_pages(pages: list[Page]) -> list[CleanedPage]:
    boilerplate = find_boilerplate(pages)
    doc_body = body_size(pages)
    cleaned: list[CleanedPage] = []
    for p in pages:
        # Caption lines already travel with their table string — drop them from
        # the line stream so they neither duplicate nor pollute open clauses.
        caption_texts = {t.caption for t in p.tables if t.caption}
        content = [
            l for l in p.lines
            if not l.in_table
            and l.text not in boilerplate
            and l.text not in caption_texts
            and not _is_footer(l)
            and not _is_zone_boilerplate(l, p.height, doc_body)
        ]
        # Tables in reading order (top-to-bottom) with their y-position.
        # Drop running-header captions (boilerplate) — the real caption stays.
        table_texts = []
        for t in sorted(p.tables, key=lambda t: t.bbox[1]):
            if t.caption in boilerplate:
                t.caption = ""
            txt = table_to_text(t)
            if txt:
                table_texts.append((t.bbox[1], txt))
        # Image-only decision AFTER boilerplate removal: a page whose real
        # content is a picture has only a caption (or nothing) left as text.
        content_chars = sum(len(l.text) for l in content) + sum(len(t) for _, t in table_texts)
        is_image_only = p.n_images > 0 and content_chars < 100
        cleaned.append(
            CleanedPage(
                pdf_page=p.pdf_page,
                printed_page=p.printed_page,
                lines=content,
                tables_text=table_texts,
                n_images=p.n_images,
                is_image_only=is_image_only,
            )
        )
    return cleaned


def page_text(cleaned: CleanedPage) -> str:
    """Cleaned plain text of a page (QA view): lines in reading order, tables inline."""
    items: list[tuple[float, str]] = [(l.y0, l.text) for l in cleaned.lines]
    items.extend(cleaned.tables_text)
    items.sort(key=lambda t: t[0])
    # Join line fragments; a trailing hyphen merges with the next line
    out: list[str] = []
    pending = ""
    for _, text in items:
        if pending:
            if pending.endswith("-") and text[:1].islower():
                pending = pending[:-1] + text
                continue
            out.append(pending + " " + text)
            pending = ""
            continue
        if text.endswith("-") and len(text) > 1:
            pending = text
        else:
            out.append(text)
    if pending:
        out.append(pending.rstrip("-"))
    return "\n".join(out).strip()
