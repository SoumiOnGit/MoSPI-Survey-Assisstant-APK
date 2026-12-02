"""Data model for the Stage 3 deterministic rule-engine pilot.

The model is deliberately small and conservative:

* a rule is an authored object, not a passage label;
* every rule points at exact source spans in the existing index;
* unknown metadata stays ``None`` / ``"unknown"``;
* only ``verification.status == "approved"`` may produce a conclusive
  outcome.

No manual text is stored here.  Source spans carry a chunk id, character
offsets and a body hash; the registry resolves the text from the loaded
index at validation/use time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = "1.0"

RULE_TYPES = frozenset({
    "definition", "scope", "eligibility", "exclusion", "condition",
    "exception", "procedure", "reporting", "calculation", "other",
})
AUTHORITIES = frozenset({
    "source_text", "derived_structure", "llm_candidate", "human_verified",
})
VERIFICATION_STATUSES = frozenset({
    "draft", "candidate", "approved", "rejected",
})
EXTRACTION_METHODS = frozenset({
    "manual_authoring", "deterministic_cue", "llm_candidate",
})
APPLICABILITY_KINDS = frozenset({
    "survey", "document", "chapter", "section", "scope", "entity", "time",
})
RELATIONS = frozenset({
    "refines", "exception_to", "excludes", "continues", "supersedes",
    "superseded_by", "companion", "cross_reference", "same_topic",
})
EXCEPTION_EFFECTS = frozenset({
    "include", "exclude", "qualify", "override",
})
PRECEDENCE_BASES = frozenset({
    "explicit_text", "cross_reference", "human_verified", "none",
})
EFFECTIVE_BASES = frozenset({"manifest", "text", "human_verified", "unknown"})

OUTCOME_SATISFIED = "SATISFIED"
OUTCOME_NOT_SATISFIED = "NOT_SATISFIED"
OUTCOME_UNKNOWN = "UNKNOWN"
CONDITION_OUTCOMES = frozenset({
    OUTCOME_SATISFIED, OUTCOME_NOT_SATISFIED, OUTCOME_UNKNOWN,
})

EXCEPTION_APPLIED = "APPLIED"
EXCEPTION_NOT_APPLIED = "NOT_APPLIED"
EXCEPTION_UNKNOWN = "UNKNOWN"
EXCEPTION_CONFLICT = "CONFLICT"
EXCEPTION_OUTCOMES = frozenset({
    EXCEPTION_APPLIED, EXCEPTION_NOT_APPLIED, EXCEPTION_UNKNOWN,
    EXCEPTION_CONFLICT,
})

RULE_CONCLUSIVE = "CONCLUSIVE"
RULE_UNKNOWN = "UNKNOWN"
RULE_CONFLICT = "CONFLICT"
RULE_NOT_APPLICABLE = "NOT_APPLICABLE"
RULE_NO_RULE = "NO_RULE"
RULE_STATUSES = frozenset({
    RULE_CONCLUSIVE, RULE_UNKNOWN, RULE_CONFLICT, RULE_NOT_APPLICABLE,
    RULE_NO_RULE,
})

DISPOSITIONS = frozenset({
    "covered", "not_covered", "rule_applies", "rule_does_not_apply",
    "procedure", "definition", "unknown", "conflict", "abstain",
})

CONFLICT_TYPES = frozenset({
    "contradiction", "scope_overlap", "general_vs_specific",
    "version_supersession", "duplicate_inconsistent", "ambiguous_reference",
})
CONFLICT_UNRESOLVED = "unresolved"
CONFLICT_RESOLVED = "resolved"

FACT_TYPES = frozenset({
    "boolean", "integer", "decimal", "date", "duration", "category",
    "string", "unknown",
})


@dataclass(frozen=True)
class SourceSpan:
    span_id: str
    chunk_id: str
    document_id: str | None
    document_version: str | None
    chapter: str | None
    section: str | None
    printed_page: str | int | None
    pdf_page: int | None
    body_sha256: str
    char_start: int
    char_end: int
    source_text: str | None = None

    @property
    def descriptor(self) -> str:
        parts = [self.chunk_id]
        if self.section:
            parts.append(f"section {self.section}")
        if self.printed_page is not None:
            parts.append(f"p. {self.printed_page}")
        elif self.pdf_page is not None:
            parts.append(f"PDF p. {self.pdf_page}")
        return " | ".join(parts)


@dataclass(frozen=True)
class Verification:
    status: str
    reviewer: str | None = None
    reviewed_at: str | None = None
    notes: str | None = None

    @property
    def approved(self) -> bool:
        return self.status == "approved"


@dataclass(frozen=True)
class Extraction:
    method: str
    confidence: float | None = None
    extracted_at: str | None = None


@dataclass(frozen=True)
class Applicability:
    kind: str
    value: str
    basis: str
    source_span: str | None = None


@dataclass(frozen=True)
class Condition:
    condition_id: str
    expression: dict[str, Any]
    source_span: str
    basis: str = "explicit_text"


@dataclass(frozen=True)
class Precedence:
    rank: int | None = None
    overrides: tuple[str, ...] = ()
    basis: str = "none"
    source_span: str | None = None

    @property
    def established(self) -> bool:
        return self.basis in {"explicit_text", "cross_reference",
                              "human_verified"} and bool(self.overrides)


@dataclass(frozen=True)
class ExceptionRef:
    exception_id: str
    applies_to: tuple[str, ...]
    effect: str
    expression: dict[str, Any]
    source_span: str
    basis: str = "explicit_text"
    precedence: Precedence = field(default_factory=Precedence)


@dataclass(frozen=True)
class Effective:
    start: str | None = None
    end: str | None = None
    basis: str = "unknown"
    source: str | None = None


@dataclass(frozen=True)
class RelatedRule:
    rule_id: str
    relation: str
    basis: str
    source_span: str | None = None


@dataclass(frozen=True)
class FactSchema:
    key: str
    type: str
    unit: str | None = None
    required: bool = False
    allowed_values: tuple[str, ...] = ()
    question_hint: str | None = None


@dataclass(frozen=True)
class Proposition:
    subject: str
    predicate: str
    object: str
    scope: str | None = None
    time: str | None = None


@dataclass(frozen=True)
class Rule:
    rule_id: str
    rule_version: int
    survey_id: str
    rule_type: str
    title: str
    summary: str | None
    authority: str
    verification: Verification
    source_spans: tuple[SourceSpan, ...]
    applicability: tuple[Applicability, ...]
    conditions: tuple[Condition, ...]
    exceptions: tuple[ExceptionRef, ...]
    exclusions: tuple[ExceptionRef, ...]
    effective: Effective
    related_rules: tuple[RelatedRule, ...]
    precedence: Precedence
    conflict_group: str | None
    fact_schema: tuple[FactSchema, ...]
    extraction: Extraction
    proposition: Proposition | None = None
    source_path: str | None = None

    @property
    def approved(self) -> bool:
        return self.verification.approved

    @property
    def source_chunk_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(s.chunk_id for s in self.source_spans))

    @property
    def all_exceptions(self) -> tuple[ExceptionRef, ...]:
        return tuple((*self.exceptions, *self.exclusions))

    @property
    def fact_keys(self) -> tuple[str, ...]:
        return tuple(f.key for f in self.fact_schema)

    def fact_schema_for(self, key: str) -> FactSchema | None:
        for item in self.fact_schema:
            if item.key == key:
                return item
        return None

    def span_by_id(self, span_id: str | None) -> SourceSpan | None:
        if not span_id:
            return None
        for span in self.source_spans:
            if span.span_id == span_id:
                return span
        return None


@dataclass(frozen=True)
class ConditionOutcome:
    condition_id: str
    outcome: str
    reason: str
    fact_keys: tuple[str, ...]
    source_span: str | None
    explanation: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "outcome": self.outcome,
            "reason": self.reason,
            "fact_keys": list(self.fact_keys),
            "source_span": self.source_span,
            "explanation": self.explanation,
        }


@dataclass(frozen=True)
class ExceptionOutcome:
    exception_id: str
    outcome: str
    reason: str
    fact_keys: tuple[str, ...]
    source_span: str | None
    explanation: str
    effect: str
    applied: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "exception_id": self.exception_id,
            "outcome": self.outcome,
            "reason": self.reason,
            "fact_keys": list(self.fact_keys),
            "source_span": self.source_span,
            "explanation": self.explanation,
            "effect": self.effect,
            "applied": self.applied,
        }


@dataclass(frozen=True)
class Conflict:
    conflict_id: str
    type: str
    rule_ids: tuple[str, ...]
    sides: tuple[dict[str, Any], ...]
    status: str = CONFLICT_UNRESOLVED
    resolution: str | None = None
    requires_review: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "conflict_id": self.conflict_id,
            "type": self.type,
            "rule_ids": list(self.rule_ids),
            "sides": list(self.sides),
            "status": self.status,
            "resolution": self.resolution,
            "requires_review": self.requires_review,
        }


@dataclass(frozen=True)
class RuleEvaluation:
    status: str
    disposition: str
    rule_ids: tuple[str, ...] = ()
    condition_outcomes: tuple[ConditionOutcome, ...] = ()
    exception_outcomes: tuple[ExceptionOutcome, ...] = ()
    missing_facts: tuple[str, ...] = ()
    conflicts: tuple[Conflict, ...] = ()
    source_chunk_ids: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    registry_version: str | None = None
    latency_ms: float = 0.0
    facts_used: tuple[str, ...] = ()
    # Audit metadata.  Additive and deliberately limited to rule/span/fact
    # metadata: never the question text.
    rule_details: tuple[dict[str, Any], ...] = ()
    source_spans: tuple[dict[str, Any], ...] = ()
    fact_details: tuple[dict[str, Any], ...] = ()

    @property
    def conclusive(self) -> bool:
        return self.status == RULE_CONCLUSIVE

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "disposition": self.disposition,
            "rule_ids": list(self.rule_ids),
            "condition_outcomes": [c.as_dict() for c in self.condition_outcomes],
            "exception_outcomes": [e.as_dict() for e in self.exception_outcomes],
            "missing_facts": list(self.missing_facts),
            "conflicts": [c.as_dict() for c in self.conflicts],
            "source_chunk_ids": list(self.source_chunk_ids),
            "reasons": list(self.reasons),
            "registry_version": self.registry_version,
            "latency_ms": round(self.latency_ms, 2),
            "facts_used": list(self.facts_used),
            "rule_details": [dict(item) for item in self.rule_details],
            "source_spans": [dict(item) for item in self.source_spans],
            "fact_details": [dict(item) for item in self.fact_details],
        }


@dataclass(frozen=True)
class RuleMatch:
    rule: Rule
    matched_by: str


@dataclass(frozen=True)
class RuleCandidate:
    """A non-authoritative candidate, kept only for diagnostics/tests."""

    rule: Rule
    reason: str
