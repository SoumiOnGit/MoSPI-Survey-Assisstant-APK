"""Document structure detection (PRD FR-02).

Turns a cleaned page stream into semantic segments that respect the manual's
own hierarchy:

- chapter headings (large bold headings, e.g. 20pt bold in the CPI manual)
- numbered clauses / provisions (e.g. "6.14.") — atomic instruction units
- FAQ topics and FAQ question/answer pairs
- tables (kept whole, never split mid-row)
- image-only pages (flagged for QA/OCR, never silently dropped)

A clause segment includes every continuation line until the next structural
boundary, so a rule never gets separated from its conditions/exceptions
(FR-02).

Body font size is detected per document (character-weighted mode), so this
works for other MoSPI manuals without retuning.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .clean import CleanedPage

# Numbered clauses at 2-4 levels: "6.14.", "1.0.1.", "3.12.2.1." — a trailing
# dot is required so decimal quantities ("12.5 kg") never match.
CLAUSE_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){1,3})\.\s*(.*)$")
# Bare FAQ-style numbering: "1."
FAQ_NUM_RE = re.compile(r"^(\d{1,2})\.\s*$")
# Top-level structural headings: Chapter / Annexure / Appendix / Volume / FAQ
# (word boundary required so "Particulars of..." never matches "part")
CHAPTER_RE = re.compile(r"^(chapter|annexure|appendix|volume|part|faq)\b", re.IGNORECASE)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Segment:
    kind: str                    # chapter | clause | faq_topic | faq_qa | table | image_page
    text: str                    # full text of the segment (verbatim from manual)
    chapter: str = ""            # enclosing chapter/Block title
    section: str = ""            # clause number (e.g. "6.14") or FAQ number
    printed_page: int | str | None = None
    pdf_page: int = 0
    pdf_page_end: int = 0
    n_lines: int = 0


@dataclass
class StructureResult:
    segments: list[Segment] = field(default_factory=list)
    body_size: float = 0.0
    chapters: list[tuple[str, int | str | None]] = field(default_factory=list)  # (title, printed_page)


def detect_body_size(pages: list[CleanedPage]) -> float:
    """Character-weighted modal font size — the document's body text size."""
    counts: dict[float, int] = {}
    for p in pages:
        for ln in p.lines:
            counts[ln.size] = counts.get(ln.size, 0) + len(ln.text)
    if not counts:
        return 0.0
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _is_chapter_heading(ln, body_size: float) -> bool:
    """Top-level structural heading.

    Two signatures seen across MoSPI manuals:
    - large text (body + 2pt or more) containing Chapter/Appendix/... keywords
      (works even when the heading is NOT bold, as in NHIS Vol. I; ASUSE and
      ASISSE headings sit only ~3pt above body, so +4 missed them)
    - large BOLD short line without a leading number (e.g. CPI's "FAQs").
      Restricted to the top of the page: mid-page bold display lines such as
      "Item 6: Others (Derivatives, options, futures, ...)" are not chapters.
    """
    t = ln.text.strip()
    if len(t) >= 120:
        return False
    if ln.size >= body_size + 2 and CHAPTER_RE.match(t):
        return True
    # All-caps display heading lower on the page (NCO's "CONCORDANCE TABLE"
    # and "ALPHABETICAL INDEX" sit ~300pt down). Mixed-case mid-page bold
    # lines are row labels ("Derivatives / Options"), not chapters.
    if (
        ln.bold
        and not ln.in_table
        and ln.size >= body_size + 4
        and len(t) <= 40
        and t.isupper()
        and not t[:1].isdigit()
    ):
        return True
    return (
        ln.bold
        and ln.size >= body_size + 4
        and ln.y0 <= 150
        and not t[:1].isdigit()
    )


def _is_faq_topic(ln, body_size: float) -> bool:
    """Short bold heading at body size, e.g. 'Market Price' in the FAQ section."""
    if not (ln.bold and abs(ln.size - body_size) < 0.5):
        return False
    t = ln.text.strip()
    return (
        len(t) <= 60
        and not FAQ_NUM_RE.match(t)
        and not CLAUSE_RE.match(t)
        and not t[-1:] in ".?!"
    )


def build_segments(pages: list[CleanedPage]) -> StructureResult:
    result = StructureResult(body_size=detect_body_size(pages))
    body = result.body_size

    # Front matter (cover, TOC, ...) precedes the first numbered clause/FAQ
    # marker. Big bold title lines on those pages are NOT chapter headings.
    # Fallback for schedule-like volumes with no numbered clauses: first page
    # that has a table or substantial content.
    content_start = 0
    for p in pages:
        if any(CLAUSE_RE.match(l.text.strip()) or FAQ_NUM_RE.match(l.text.strip())
               for l in p.lines if not l.in_table):
            content_start = p.pdf_page
            break
    if content_start == 0:
        # Cover pages are page 1 by convention — never treat a cover as content.
        for p in pages:
            if p.pdf_page >= 2 and (p.tables_text or sum(len(l.text) for l in p.lines) >= 300):
                content_start = p.pdf_page
                break

    current_chapter = ""
    current_section = ""
    clause_lines: list[str] = []          # accumulating clause text
    clause_page: int | str | None = None
    clause_pdf_page = 0
    clause_pdf_end = 0
    faq_lines: list[str] = []             # accumulating FAQ Q&A text
    faq_section = ""
    faq_page: int | str | None = None
    faq_pdf_page = 0
    faq_pdf_end = 0
    last_large_y1: float | None = None    # for wrapped-heading detection
    last_large_page = 0

    def flush_clause() -> None:
        nonlocal clause_lines
        if clause_lines:
            text = _join_lines(clause_lines)
            if text.strip():
                result.segments.append(Segment(
                    kind="clause", text=text, chapter=current_chapter,
                    section=current_section, printed_page=clause_page,
                    pdf_page=clause_pdf_page, pdf_page_end=clause_pdf_end,
                    n_lines=len(clause_lines),
                ))
        clause_lines = []  # always clear: prevents stale re-emission

    def flush_faq() -> None:
        nonlocal faq_lines
        if faq_lines:
            text = _join_lines(faq_lines)
            if text.strip():
                result.segments.append(Segment(
                    kind="faq_qa", text=text, chapter=current_chapter,
                    section=faq_section, printed_page=faq_page,
                    pdf_page=faq_pdf_page, pdf_page_end=faq_pdf_end,
                    n_lines=len(faq_lines),
                ))
        faq_lines = []  # always clear: prevents stale re-emission

    def flush_all() -> None:
        flush_clause()
        flush_faq()

    for p in pages:
        # Image-only pages: content lives in the picture. Keep any caption
        # text that exists, and flag the page for QA/OCR explicitly.
        if p.is_image_only and p.pdf_page >= content_start:
            flush_all()
            caption = _join_lines([l.text for l in p.lines])
            text = "[Image-only page: content not available as text; verify in original PDF]"
            if caption:
                text = f"{caption}\n\n{text}"
            result.segments.append(Segment(
                kind="image_page", text=text, chapter=current_chapter,
                printed_page=p.printed_page,
                pdf_page=p.pdf_page, pdf_page_end=p.pdf_page, n_lines=0,
            ))
            continue

        # Front matter (cover, TOC, ...) stays out of the chunk stream —
        # it is still captured per-page in pages.jsonl for QA.
        if p.pdf_page < content_start:
            continue

        for ln in p.lines:
            t = ln.text.strip()
            if not t:
                continue

            is_large = ln.size >= body + 4
            # Wrapped heading continuation: a large line sitting right below
            # another large line on the same page continues that heading
            # (e.g. "3.20. Block 11b: Particulars of direct tax (income tax,"
            # + "expenses or any items mentioned above)").
            is_wrapped_heading = (
                is_large and p.pdf_page == last_large_page
                and last_large_y1 is not None and (ln.y0 - last_large_y1) < 45
            )
            if is_large:
                last_large_y1, last_large_page = ln.y1, p.pdf_page

            if p.pdf_page >= content_start and not is_wrapped_heading and _is_chapter_heading(ln, body):
                flush_all()
                current_chapter = t
                current_section = ""
                result.chapters.append((t, p.printed_page))
                result.segments.append(Segment(
                    kind="chapter", text=t, chapter=t, printed_page=p.printed_page,
                    pdf_page=p.pdf_page, pdf_page_end=p.pdf_page, n_lines=1,
                ))
                continue

            m_clause = CLAUSE_RE.match(t)
            m_faq = FAQ_NUM_RE.match(t)

            if m_clause:
                flush_faq()
                flush_clause()
                current_section = m_clause.group(1)
                clause_lines = [t]
                clause_page = p.printed_page
                clause_pdf_page = p.pdf_page
                clause_pdf_end = p.pdf_page
                continue

            if m_faq and (current_chapter.upper().startswith("FAQ")):
                flush_clause()
                flush_faq()
                faq_section = m_faq.group(1)
                faq_lines = [t]
                faq_page = p.printed_page
                faq_pdf_page = p.pdf_page
                faq_pdf_end = p.pdf_page
                continue

            if _is_faq_topic(ln, body) and current_chapter.upper().startswith("FAQ"):
                flush_all()
                current_section = t
                result.segments.append(Segment(
                    kind="faq_topic", text=t, chapter=current_chapter,
                    printed_page=p.printed_page, pdf_page=p.pdf_page,
                    pdf_page_end=p.pdf_page, n_lines=1,
                ))
                continue

            # Continuation line: extend whichever unit is open
            if faq_lines:
                faq_lines.append(t)
                faq_pdf_end = p.pdf_page
            elif clause_lines:
                clause_lines.append(t)
                clause_pdf_end = p.pdf_page
            # Text before the first clause of a chapter: keep as its own segment
            else:
                flush_all()
                clause_lines = [t]
                clause_page = p.printed_page
                clause_pdf_page = p.pdf_page
                clause_pdf_end = p.pdf_page
                current_section = ""

        # Tables on this page: emit whole, in reading order
        for y, table_text in p.tables_text:
            flush_all()
            result.segments.append(Segment(
                kind="table", text=table_text, chapter=current_chapter,
                section=current_section, printed_page=p.printed_page,
                pdf_page=p.pdf_page, pdf_page_end=p.pdf_page,
                n_lines=table_text.count("\n") + 1,
            ))

    flush_all()
    return result


def _join_lines(lines: list[str]) -> str:
    """Join wrapped lines; de-hyphenate line-end hyphens before lowercase."""
    out: list[str] = []
    pending = ""
    for t in lines:
        # Drop decorative separator lines ("*****", "----") found in booklets
        if re.fullmatch(r"[\*\-_=~·•]{3,}", t.strip()):
            continue
        if pending:
            if pending.endswith("-") and t[:1].islower():
                pending = pending[:-1] + t
            else:
                out.append(pending + " " + t)
                pending = ""
            continue
        if t.endswith("-") and len(t) > 1:
            pending = t
        else:
            out.append(t)
    if pending:
        out.append(pending.rstrip("-"))
    return " ".join(out).strip()


def split_long_text(text: str, max_chars: int) -> list[str]:
    """Split an oversized segment at sentence boundaries (last resort, FR-02)."""
    if len(text) <= max_chars:
        return [text]
    sentences = SENTENCE_SPLIT_RE.split(text)
    parts: list[str] = []
    current = ""
    for s in sentences:
        if current and len(current) + len(s) + 1 > max_chars:
            parts.append(current.strip())
            current = s
        else:
            current = f"{current} {s}".strip()
    if current.strip():
        parts.append(current.strip())
    return parts
