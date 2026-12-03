"""Semantic chunking (PRD FR-02, FR-03).

Packs structure segments into retrieval-sized chunks while respecting
document hierarchy:

- a chunk never spans two chapters
- numbered clauses (atomic instruction units) are kept whole whenever possible
- oversized clauses are split at sentence boundaries (fallback only)
- tables stay whole (a table is a single unit)
- each chunk carries full metadata: survey, round, document, version, section,
  printed page + pdf page range, and a deterministic chunk_id

Chunk text is prefixed with a compact provenance header so the LLM sees the
source context inline ("Chapter VI: House Rent > 6.14 (p. 38)").
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .manifest import DocumentSpec, SurveyManifest
from .structure import Segment, StructureResult, split_long_text

# Chunk size targets (characters). ~600-700 chars ≈ 150 tokens, generous for
# the 3B model's context budget with top-k=8.
CHUNK_TARGET_CHARS = 1200
CHUNK_HARD_MAX = 2200      # a single clause longer than this gets split
CHUNK_MIN_CHARS = 150      # merge tiny segments forward

# A page label that reached the segment stream on its own ("A - 27", "C-3",
# "8", "(NIC-2025)"). Some manuals repeat the printed page number as a text
# line on image-heavy pages, where it becomes a segment with no instruction.
_PAGE_LABEL_RE = re.compile(
    r"^\(?[A-Z]?\s*[-–—]?\s*\d{1,4}(?:\s*[-–—/]\s*\d{1,4})?\)?$"
)


def _is_page_label(text: str) -> bool:
    """True when a segment is only a page number, not instruction text."""
    compact = " ".join(text.split())
    if not compact:
        return True
    # Fewer than four letters cannot carry an instruction ("A - 27", "8").
    if sum(ch.isalpha() for ch in compact) < 4:
        return True
    return bool(_PAGE_LABEL_RE.match(compact))


@dataclass
class Chunk:
    chunk_id: str
    text: str                    # provenance header + segment text
    body: str                    # segment text only (for citation checks)
    survey_id: str
    survey_name: str
    round: str
    document_id: str
    document_title: str
    version: str
    effective_date: str
    chapter: str
    section: str
    printed_page: int | str | None   # 42, "A-1", or None (front matter)
    pdf_page: int
    pdf_page_end: int
    kind: str
    n_chars: int = 0

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "body": self.body,
            "survey_id": self.survey_id,
            "survey_name": self.survey_name,
            "round": self.round,
            "document_id": self.document_id,
            "document_title": self.document_title,
            "version": self.version,
            "effective_date": self.effective_date,
            "chapter": self.chapter,
            "section": self.section,
            "printed_page": self.printed_page,
            "pdf_page": self.pdf_page,
            "pdf_page_end": self.pdf_page_end,
            "kind": self.kind,
            "n_chars": self.n_chars,
        }


@dataclass
class ChunkStats:
    total: int = 0
    by_kind: dict[str, int] = field(default_factory=dict)
    max_chars: int = 0
    oversized_splits: int = 0


def _chunk_id(survey_id: str, document_id: str, version: str, seq: int) -> str:
    """Deterministic id: survey-document-version-sequence (stable across rebuilds)."""
    ver = re.sub(r"[^0-9A-Za-z.]", "", version) or "v?"
    return f"{survey_id}-{document_id}-{ver}-c{seq:04d}"


def _provenance_header(chunk: Chunk) -> str:
    page = f"p. {chunk.printed_page}" if chunk.printed_page is not None else f"PDF p. {chunk.pdf_page}"
    section = f" > {chunk.section}" if chunk.section else ""
    return f"[{chunk.document_title}, {chunk.version} | {chunk.chapter}{section} | {page}]"


def build_chunks(
    structure: StructureResult,
    manifest: SurveyManifest,
    doc: DocumentSpec,
    target_chars: int = CHUNK_TARGET_CHARS,
    hard_max: int = CHUNK_HARD_MAX,
) -> tuple[list[Chunk], ChunkStats]:
    """Pack segments into chunks for one document."""
    chunks: list[Chunk] = []
    stats = ChunkStats()
    seq = 0

    buf: list[Segment] = []
    buf_chars = 0
    buf_chapter = ""

    def flush_buf() -> None:
        nonlocal buf, buf_chars, buf_chapter
        if not buf:
            return
        seq_local = len(chunks) + 1
        body = "\n\n".join(s.text for s in buf).strip()
        first, last = buf[0], buf[-1]
        chunk = Chunk(
            chunk_id=_chunk_id(manifest.survey_id, doc.document_id, doc.version, seq_local),
            text="", body=body,
            survey_id=manifest.survey_id, survey_name=manifest.survey_name,
            round=manifest.round, document_id=doc.document_id,
            document_title=doc.title, version=doc.version,
            effective_date=doc.effective_date,
            chapter=first.chapter or last.chapter,
            section=first.section,
            printed_page=first.printed_page,
            pdf_page=first.pdf_page,
            pdf_page_end=max(first.pdf_page, last.pdf_page_end),
            kind=first.kind,
            n_chars=len(body),
        )
        chunk.text = _provenance_header(chunk) + "\n\n" + body
        chunks.append(chunk)
        stats.total += 1
        stats.by_kind[chunk.kind] = stats.by_kind.get(chunk.kind, 0) + 1
        stats.max_chars = max(stats.max_chars, len(body))
        buf, buf_chars = [], 0
        buf_chapter = ""

    for seg in structure.segments:
        # Chapter boundary: always flush (FR-02: chunks respect hierarchy)
        if seg.kind == "chapter":
            flush_buf()
            buf = [seg]
            buf_chars = len(seg.text)
            buf_chapter = seg.chapter
            flush_buf()
            continue

        # Image-only page markers stand alone: they are navigation/QA signals,
        # not retrievable content, and must not dilute a content chunk.
        if seg.kind == "image_page":
            flush_buf()
            buf = [seg]
            flush_buf()
            continue

        # Page-label-only clause segments ("A - 27") carry no instruction and
        # must never become retrievable chunks. Tables, chapters and image-page
        # markers are structural and are never dropped here.
        if seg.kind in ("clause", "faq_qa", "faq_topic") and _is_page_label(seg.text):
            continue

        seg_len = len(seg.text)

        # Oversized segment: emit standalone, splitting only as a last resort
        if seg_len > hard_max:
            flush_buf()
            parts = split_long_text(seg.text, hard_max)
            stats.oversized_splits += len(parts) - 1
            for part in parts:
                sub = Segment(
                    kind=seg.kind, text=part, chapter=seg.chapter, section=seg.section,
                    printed_page=seg.printed_page, pdf_page=seg.pdf_page,
                    pdf_page_end=seg.pdf_page_end, n_lines=seg.n_lines,
                )
                buf = [sub]
                flush_buf()
            continue

        # New buffer if chapter changes or target size would be exceeded
        if buf and (buf_chapter != seg.chapter or buf_chars + seg_len > target_chars):
            flush_buf()

        buf.append(seg)
        buf_chars += seg_len
        buf_chapter = seg.chapter

    flush_buf()
    return chunks, stats
