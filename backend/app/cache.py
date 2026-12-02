"""Small in-process cache for complete, evidence-grounded answers.

The cache is deliberately at the HTTP boundary rather than inside the RAG
pipeline: it stores the exact JSON payload that was returned, so citations,
manual page references, warnings and provenance are reused verbatim. The key
contains every input that can change the answer:

* index/document version (a rebuild misses every old key),
* survey id,
* requested language (the Hindi path adds translated fields),
* top_k,
* retrieval configuration, prompt version and cache-key version (passed as
  ``context`` by the API layer),
* whitespace/case-normalised question.

Repeated questions are common in field use ("what is the Jevons index?" asked
by several officials on the same laptop), but the cache is never shared across
manuals or languages. Entries are deep-copied on the way in and out so a caller
cannot mutate a stored payload.

Policy (enforced by :func:`is_cacheable` and :meth:`AnswerCache.put_if_cacheable`):

* only ``answered`` responses are cached;
* the answer must carry at least one citation and some answer text;
* answers with warnings that weaken grounding (no citation in the answer, a
  low evidence margin, a stripped unverifiable marker, a truncated answer, a
  lost/changed citation in translation, or a failed translation) are **not**
  cached;
* abstentions, conflicts, ``evidence_only`` fallbacks and provider errors are
  never cached, so a transient outage cannot pin a refusal for the session.

The cache is per-process and cold after a restart. That is a performance
property, not a correctness one: every key component is versioned, so a stale
answer cannot be served after an index or prompt change.

``AnswerCache.put`` remains the raw storage primitive used by unit tests and
internal callers; the API uses :meth:`put_if_cacheable` so the policy cannot be
bypassed accidentally.
"""

from __future__ import annotations

import copy
import threading
import time
from collections import OrderedDict

# Warnings that mean the answer is not safe to reuse as a validated answer.
# ``unverifiable_citation_marker_*`` is handled by prefix below.
_BLOCKING_WARNINGS = frozenset({
    "no_citations_in_answer",
    "low_evidence_margin",
    "citation_removed_unverifiable",
    "translation_number_changed",
    "translation_citation_lost",
    "translation_acronym_changed",
    "translation_left_in_english",
    "question_acronym_changed",
    "translation_unavailable",
    "answer_truncated",
    "generation_unavailable",
    "llm_abstained",
    "conflict_flagged",
    # Stage-1 claim validation: any of these means the answer is not safe to
    # reuse as a validated answer for the next hour.
    "malformed_answer_format",
    "empty_answer",
    "unsupported_core_claim",
    "unsupported_claim",
    "claim_removed_unsupported",
    "claim_partially_supported",
    "citation_mismatch",
    "number_mismatch",
    "date_mismatch",
    "unit_mismatch",
    "acronym_mismatch",
    "negation_mismatch",
    "validation_failed",
})

# Warnings that carry an index, e.g. unverifiable_citation_marker[7] or
# citation_mismatch[2]. Match on the prefix so every instance is blocked.
_BLOCKING_PREFIXES = ("unverifiable_citation_marker", "citation_mismatch[")


def normalise_question(question: str) -> str:
    """Case- and whitespace-insensitive form; punctuation is preserved."""
    return " ".join((question or "").lower().split())


def make_key(index_version: str | None, survey_id: str | None,
             language: str, top_k: int, question: str,
             context: tuple = ()) -> tuple:
    return (
        index_version or "",
        survey_id or "",
        language or "auto",
        int(top_k),
        *context,
        normalise_question(question),
    )


def is_cacheable(payload: dict | None) -> bool:
    """True only for a successful, cited, evidence-grounded answer."""
    if not isinstance(payload, dict):
        return False
    if payload.get("status") != "answered":
        return False
    citations = payload.get("citations") or []
    if not citations:
        return False
    answer = payload.get("answer") or {}
    if not any(str(answer.get(field) or "").strip()
               for field in ("situation", "instruction", "application")):
        return False
    for warning in payload.get("warnings") or []:
        text = str(warning)
        if text in _BLOCKING_WARNINGS:
            return False
        if text.startswith(_BLOCKING_PREFIXES):
            return False
    return True


class AnswerCache:
    """Thread-safe bounded LRU of response payloads with an optional TTL."""

    def __init__(self, max_entries: int = 64, ttl_s: float = 0.0,
                 clock=time.monotonic):
        self.max_entries = max(1, int(max_entries))
        self.ttl_s = max(0.0, float(ttl_s))
        self._clock = clock
        self._entries: OrderedDict[tuple, tuple[float | None, dict]] = \
            OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.expired = 0
        self.rejected = 0

    def get(self, key: tuple) -> dict | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, value = entry
            if expires_at is not None and self._clock() >= expires_at:
                del self._entries[key]
                self.expired += 1
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return copy.deepcopy(value)

    def put(self, key: tuple, value: dict) -> None:
        """Raw store (no cacheability policy). Prefer put_if_cacheable."""
        with self._lock:
            expires_at = (self._clock() + self.ttl_s) if self.ttl_s > 0 else None
            self._entries[key] = (expires_at, copy.deepcopy(value))
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self.evictions += 1

    def put_if_cacheable(self, key: tuple, value: dict) -> bool:
        """Store only a validated, cited answer; returns whether it stored."""
        if not is_cacheable(value):
            with self._lock:
                self.rejected += 1
            return False
        self.put(key, value)
        return True

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def stats(self) -> dict:
        with self._lock:
            total = self.hits + self.misses
            return {
                "entries": len(self._entries),
                "max_entries": self.max_entries,
                "ttl_s": self.ttl_s,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 3) if total else 0.0,
                "evictions": self.evictions,
                "expired": self.expired,
                "rejected_uncacheable": self.rejected,
            }
