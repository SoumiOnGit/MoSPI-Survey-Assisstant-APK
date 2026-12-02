"""Structured evidence built from indexed chunks.

Stage 2 keeps the exact source passage and its provenance, and adds a small,
deterministic classification layer.  Nothing here invents metadata:

* ``chunk_id``, survey/document/page/section come from the index record and
  stay ``None`` when the record does not carry them;
* conditions/scope/exceptions are short phrases copied verbatim from the
  source body, only when an explicit cue word is present;
* ``evidence_type`` is an inferred label.  ``evidence_type_source`` records
  whether it came from document metadata (a table), an inferred cue, or is
  ``unknown`` because the record is too thin to classify.

The passage text is the chunk's ``body`` exactly as ingested.  The provenance
header in ``chunk['text']`` is deliberately not used here; callers already
carry page/section metadata separately, and the prompt labels it as metadata.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

EVIDENCE_TYPES = frozenset({
    "definition", "rule", "procedure", "condition", "exception", "exclusion",
    "example", "table", "other", "unknown",
})

# --- cue patterns ------------------------------------------------------------
# These are surface cues only.  A match makes a label possible; it never
# asserts that the passage *is* a rule for the user's situation.
_EXCLUSION_RE = re.compile(
    r"\b(?:not covered|outside (?:the )?coverage|out of coverage|excluded|"
    r"will not be considered|not (?:to be )?included|not recorded|"
    r"not eligible|does not apply|not applicable|outside the scope)\b",
    re.I,
)
_EXCEPTION_RE = re.compile(
    r"\b(?:except|unless|other than|notwithstanding|waiver|exempt|"
    r"special case)\b",
    re.I,
)
_CONDITION_RE = re.compile(
    r"\b(?:if|when|whenever|provided that|subject to|only if|in case|"
    r"in the event)\b",
    re.I,
)
_DEFINITION_RE = re.compile(
    r"\b(?:means|is defined as|refers to|stands for|is called|"
    r"constitute|constitutes|is a group of)\b",
    re.I,
)
_PROCEDURE_RE = re.compile(
    r"\b(?:procedure|following steps|step\s*\d|first|then|thereafter|"
    r"shall be followed|as follows)\b",
    re.I,
)
_EXAMPLE_RE = re.compile(
    r"\b(?:for example|e\.g\.|for instance|such as|suppose)\b", re.I)
_RULE_RE = re.compile(
    r"\b(?:shall|must|should|is required|are required|will be|is to be|"
    r"are to be)\b",
    re.I,
)

_SCOPE_RE = re.compile(
    r"\b(?:applies to|applicable to|covered|coverage|eligible|eligibility|"
    r"scope|in rural|in urban|rural areas?|urban areas?|in respect of|"
    r"only for)\b",
    re.I,
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+")


def classify_evidence_type(chunk: dict[str, Any]) -> tuple[str, str]:
    """Return ``(evidence_type, source)`` for a chunk.

    ``source`` is ``metadata`` for tables, ``inferred`` when a cue matched,
    and ``unknown`` when the record has no usable kind.  A known kind with no
    cue is labelled ``other`` rather than guessed at a specific type.
    """
    kind = str(chunk.get("kind") or "").strip().lower()
    text = str(chunk.get("body") or "")
    if kind == "table":
        return "table", "metadata"
    if not kind:
        return "unknown", "unknown"

    # Order matters: a qualifying clause should be labelled by its qualifier,
    # not by the general rule it modifies.
    for label, pattern in (
        ("exclusion", _EXCLUSION_RE),
        ("exception", _EXCEPTION_RE),
        ("definition", _DEFINITION_RE),
        ("condition", _CONDITION_RE),
        ("procedure", _PROCEDURE_RE),
        ("example", _EXAMPLE_RE),
        ("rule", _RULE_RE),
    ):
        if pattern.search(text):
            return label, "inferred"
    return "other", "inferred"


def _phrases(text: str, pattern: re.Pattern[str], limit: int = 3,
             max_chars: int = 240) -> tuple[str, ...]:
    """Copy cue-bearing sentences verbatim, capped for prompt/UI sanity."""
    out: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(text):
        sentence = " ".join(sentence.split())
        if not sentence or not pattern.search(sentence):
            continue
        if len(sentence) > max_chars:
            # Keep the cue-bearing window instead of truncating the cue away.
            match = pattern.search(sentence)
            start = max(0, match.start() - 60) if match else 0
            sentence = sentence[start:start + max_chars]
        if sentence and sentence not in out:
            out.append(sentence)
        if len(out) >= limit:
            break
    return tuple(out)


def _page_range(printed_page: Any, pdf_page: Any, pdf_page_end: Any) -> str | None:
    if printed_page is not None:
        return f"p. {printed_page}"
    if pdf_page is None:
        return None
    if pdf_page_end is not None and pdf_page_end != pdf_page:
        return f"PDF pp. {pdf_page}-{pdf_page_end}"
    return f"PDF p. {pdf_page}"


@dataclass(frozen=True)
class StructuredEvidence:
    """One passage plus the provenance and qualifiers Stage 2 can justify."""

    chunk_id: str
    survey_id: str | None
    document_id: str | None
    document_title: str | None
    document_version: str | None
    printed_page: int | None
    pdf_page: int | None
    pdf_page_end: int | None
    page_range: str | None
    chapter: str | None
    section: str | None
    text: str
    evidence_type: str
    evidence_type_source: str
    scope: tuple[str, ...]
    conditions: tuple[str, ...]
    exceptions: tuple[str, ...]
    exclusions: tuple[str, ...]
    related_chunk_ids: tuple[str, ...]
    retrieval_query: str | None
    retrieval_role: str | None
    semantic_rank: int | None
    keyword_rank: int | None
    semantic_score: float | None
    fused_score: float | None
    expansion: bool
    neighbor_of: str | None

    def as_dict(self) -> dict[str, Any]:
        """Plain-data form for tests/diagnostics (never sent to Flutter)."""
        return {
            "chunk_id": self.chunk_id,
            "survey_id": self.survey_id,
            "document_id": self.document_id,
            "document_title": self.document_title,
            "document_version": self.document_version,
            "printed_page": self.printed_page,
            "pdf_page": self.pdf_page,
            "pdf_page_end": self.pdf_page_end,
            "page_range": self.page_range,
            "chapter": self.chapter,
            "section": self.section,
            "text": self.text,
            "evidence_type": {
                "value": self.evidence_type,
                "source": self.evidence_type_source,
            },
            "scope": list(self.scope),
            "conditions": list(self.conditions),
            "exceptions": list(self.exceptions),
            "exclusions": list(self.exclusions),
            "related_chunk_ids": list(self.related_chunk_ids),
            "retrieval_query": self.retrieval_query,
            "retrieval_role": self.retrieval_role,
            "semantic_rank": self.semantic_rank,
            "keyword_rank": self.keyword_rank,
            "semantic_score": self.semantic_score,
            "fused_score": self.fused_score,
            "expansion": self.expansion,
            "neighbor_of": self.neighbor_of,
        }


def build_structured_evidence(
    chunk: dict[str, Any],
    *,
    retrieval_query: str | None = None,
    retrieval_role: str | None = None,
    semantic_rank: int | None = None,
    keyword_rank: int | None = None,
    semantic_score: float | None = None,
    fused_score: float | None = None,
    expansion: bool = False,
    neighbor_of: str | None = None,
    related_chunk_ids: tuple[str, ...] = (),
) -> StructuredEvidence:
    """Build structured evidence without inventing missing metadata."""
    body = str(chunk.get("body") or "")
    evidence_type, type_source = classify_evidence_type(chunk)
    return StructuredEvidence(
        chunk_id=str(chunk.get("chunk_id") or ""),
        survey_id=chunk.get("survey_id"),
        document_id=chunk.get("document_id"),
        document_title=chunk.get("document_title"),
        document_version=chunk.get("version"),
        printed_page=chunk.get("printed_page"),
        pdf_page=chunk.get("pdf_page"),
        pdf_page_end=chunk.get("pdf_page_end"),
        page_range=_page_range(chunk.get("printed_page"),
                               chunk.get("pdf_page"),
                               chunk.get("pdf_page_end")),
        chapter=chunk.get("chapter") or None,
        section=chunk.get("section") or None,
        text=body,
        evidence_type=evidence_type,
        evidence_type_source=type_source,
        scope=_phrases(body, _SCOPE_RE),
        conditions=_phrases(body, _CONDITION_RE),
        exceptions=_phrases(body, _EXCEPTION_RE),
        exclusions=_phrases(body, _EXCLUSION_RE),
        related_chunk_ids=tuple(related_chunk_ids),
        retrieval_query=retrieval_query,
        retrieval_role=retrieval_role,
        semantic_rank=semantic_rank,
        keyword_rank=keyword_rank,
        semantic_score=semantic_score,
        fused_score=fused_score,
        expansion=expansion,
        neighbor_of=neighbor_of,
    )


def structured_from_result(result: Any) -> StructuredEvidence:
    """Build structured evidence from a ``SearchResult``-like object."""
    return build_structured_evidence(
        result.chunk,
        retrieval_query=getattr(result, "retrieval_query", None),
        retrieval_role=getattr(result, "retrieval_role", None),
        semantic_rank=getattr(result, "semantic_rank", None),
        keyword_rank=getattr(result, "keyword_rank", None),
        semantic_score=getattr(result, "semantic_score", None),
        fused_score=getattr(result, "score", None),
        expansion=bool(getattr(result, "expansion", False)),
        neighbor_of=getattr(result, "neighbor_of", None),
        related_chunk_ids=tuple(getattr(result, "related_chunk_ids", ()) or ()),
    )
