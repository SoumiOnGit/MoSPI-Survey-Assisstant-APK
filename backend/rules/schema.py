"""Strict JSON rule-schema parsing for the Stage 3 pilot.

A rule that cannot be validated is rejected before it can influence a
request.  This module never "repairs" a rule: missing required fields,
unknown enum values, bad spans, undeclared fact keys and invalid condition
expressions all raise :class:`RuleSchemaError`.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable, Mapping

from .expression import ExpressionError, validate_expression
from .model import (
    APPLICABILITY_KINDS,
    AUTHORITIES,
    EXCEPTION_EFFECTS,
    EXTRACTION_METHODS,
    PRECEDENCE_BASES,
    RELATIONS,
    RULE_TYPES,
    SCHEMA_VERSION,
    VERIFICATION_STATUSES,
    Applicability,
    Condition,
    Effective,
    ExceptionRef,
    Extraction,
    FactSchema,
    Precedence,
    Proposition,
    RelatedRule,
    Rule,
    SourceSpan,
    Verification,
)

_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
_RULE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,80}$")
_SPAN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,80}$")
_CONDITION_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{2,80}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

REQUIRED_RULE_FIELDS = {
    "schema_version", "rule_id", "rule_version", "survey_id", "rule_type",
    "title", "authority", "verification", "source_spans", "applicability",
    "conditions", "fact_schema",
}
OPTIONAL_RULE_FIELDS = {
    "summary", "exceptions", "exclusions", "effective", "related_rules",
    "precedence", "conflict_group", "extraction", "proposition",
}
ALLOWED_RULE_FIELDS = REQUIRED_RULE_FIELDS | OPTIONAL_RULE_FIELDS

_ALLOWED_VERIFICATION_KEYS = {"status", "reviewer", "reviewed_at", "notes"}
_ALLOWED_SPAN_KEYS = {
    "span_id", "chunk_id", "document_id", "document_version", "chapter",
    "section", "printed_page", "pdf_page", "body_sha256", "char_start",
    "char_end", "source_text",
}
_ALLOWED_APPLICABILITY_KEYS = {"kind", "value", "basis", "source_span"}
_ALLOWED_CONDITION_KEYS = {"condition_id", "expression", "source_span", "basis"}
_ALLOWED_EXCEPTION_KEYS = {
    "exception_id", "applies_to", "effect", "expression", "source_span",
    "basis", "precedence",
}
_ALLOWED_PRECEDENCE_KEYS = {"rank", "overrides", "basis", "source_span"}
_ALLOWED_EFFECTIVE_KEYS = {"start", "end", "basis", "source"}
_ALLOWED_RELATED_KEYS = {"rule_id", "relation", "basis", "source_span"}
_ALLOWED_FACT_KEYS = {
    "key", "type", "unit", "required", "allowed_values", "question_hint",
}
_ALLOWED_EXTRACTION_KEYS = {"method", "confidence", "extracted_at"}
_ALLOWED_PROPOSITION_KEYS = {"subject", "predicate", "object", "scope", "time"}


class RuleSchemaError(ValueError):
    """Raised when a rule document cannot be validated."""


def _require(obj: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in obj:
        raise RuleSchemaError(f"{where}: missing required field {key!r}")
    return obj[key]


def _check_keys(obj: Mapping[str, Any], allowed: set[str], where: str) -> None:
    if not isinstance(obj, Mapping):
        raise RuleSchemaError(f"{where}: expected an object")
    extra = set(obj) - allowed
    if extra:
        raise RuleSchemaError(f"{where}: unexpected fields {sorted(extra)}")


def _string(value: Any, where: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise RuleSchemaError(f"{where}: expected a string")
    text = value.strip()
    if not text and not allow_empty:
        raise RuleSchemaError(f"{where}: must not be empty")
    return text


def _optional_string(value: Any, where: str) -> str | None:
    if value is None:
        return None
    return _string(value, where)


def _int(value: Any, where: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuleSchemaError(f"{where}: expected an integer")
    if minimum is not None and value < minimum:
        raise RuleSchemaError(f"{where}: must be >= {minimum}")
    return value


def _iso_date(value: Any, where: str) -> str | None:
    if value is None:
        return None
    text = _string(value, where)
    if not _ISO_DATE_RE.match(text):
        raise RuleSchemaError(f"{where}: expected YYYY-MM-DD")
    try:
        date.fromisoformat(text)
    except ValueError as exc:
        raise RuleSchemaError(f"{where}: invalid date {text!r}") from exc
    return text


def _parse_verification(data: Any) -> Verification:
    where = "verification"
    _check_keys(data, _ALLOWED_VERIFICATION_KEYS, where)
    status = _string(_require(data, "status", where), f"{where}.status")
    if status not in VERIFICATION_STATUSES:
        raise RuleSchemaError(
            f"{where}.status: unknown status {status!r}; expected one of "
            f"{sorted(VERIFICATION_STATUSES)}")
    return Verification(
        status=status,
        reviewer=_optional_string(data.get("reviewer"), f"{where}.reviewer"),
        reviewed_at=_optional_string(data.get("reviewed_at"),
                                      f"{where}.reviewed_at"),
        notes=_optional_string(data.get("notes"), f"{where}.notes"),
    )


def _parse_span(data: Any, where: str) -> SourceSpan:
    _check_keys(data, _ALLOWED_SPAN_KEYS, where)
    span_id = _string(_require(data, "span_id", where), f"{where}.span_id")
    if not _SPAN_ID_RE.match(span_id):
        raise RuleSchemaError(f"{where}.span_id: invalid id {span_id!r}")
    chunk_id = _string(_require(data, "chunk_id", where), f"{where}.chunk_id")
    sha = _string(_require(data, "body_sha256", where), f"{where}.body_hash")
    if not _SHA256_RE.match(sha):
        raise RuleSchemaError(
            f"{where}.body_sha256: expected 64 lowercase hex characters")
    start = _int(_require(data, "char_start", where), f"{where}.char_start",
                 minimum=0)
    end = _int(_require(data, "char_end", where), f"{where}.char_end",
               minimum=0)
    if end <= start:
        raise RuleSchemaError(f"{where}: char_end must be greater than char_start")
    printed = data.get("printed_page")
    if printed is not None and not isinstance(printed, (str, int)):
        raise RuleSchemaError(f"{where}.printed_page: must be string, int or null")
    pdf = data.get("pdf_page")
    if pdf is not None:
        pdf = _int(pdf, f"{where}.pdf_page", minimum=0)
    return SourceSpan(
        span_id=span_id,
        chunk_id=chunk_id,
        document_id=_optional_string(data.get("document_id"),
                                     f"{where}.document_id"),
        document_version=_optional_string(data.get("document_version"),
                                          f"{where}.document_version"),
        chapter=_optional_string(data.get("chapter"), f"{where}.chapter"),
        section=_optional_string(data.get("section"), f"{where}.section"),
        printed_page=printed,
        pdf_page=pdf,
        body_sha256=sha,
        char_start=start,
        char_end=end,
        source_text=_optional_string(data.get("source_text"),
                                     f"{where}.source_text"),
    )


def _parse_applicability(data: Any, where: str) -> Applicability:
    _check_keys(data, _ALLOWED_APPLICABILITY_KEYS, where)
    kind = _string(_require(data, "kind", where), f"{where}.kind")
    if kind not in APPLICABILITY_KINDS:
        raise RuleSchemaError(f"{where}.kind: unknown kind {kind!r}")
    return Applicability(
        kind=kind,
        value=_string(_require(data, "value", where), f"{where}.value"),
        basis=_string(data.get("basis", "explicit_text"), f"{where}.basis"),
        source_span=_optional_string(data.get("source_span"),
                                     f"{where}.source_span"),
    )


def _parse_fact_schema(data: Any, where: str) -> FactSchema:
    _check_keys(data, _ALLOWED_FACT_KEYS, where)
    key = _string(_require(data, "key", where), f"{where}.key")
    kind = _string(_require(data, "type", where), f"{where}.type")
    from .model import FACT_TYPES
    if kind not in FACT_TYPES:
        raise RuleSchemaError(f"{where}.type: unknown type {kind!r}")
    allowed = data.get("allowed_values") or []
    if not isinstance(allowed, (list, tuple)):
        raise RuleSchemaError(f"{where}.allowed_values: expected a list")
    allowed_values = tuple(_string(v, f"{where}.allowed_values") for v in allowed)
    if kind == "category" and not allowed_values:
        raise RuleSchemaError(
            f"{where}.allowed_values: category facts need an explicit set")
    unit = _optional_string(data.get("unit"), f"{where}.unit")
    required = data.get("required", False)
    if not isinstance(required, bool):
        raise RuleSchemaError(f"{where}.required: expected a boolean")
    return FactSchema(
        key=key, type=kind, unit=unit, required=required,
        allowed_values=allowed_values,
        question_hint=_optional_string(data.get("question_hint"),
                                       f"{where}.question_hint"),
    )


def _parse_condition(data: Any, where: str,
                     schema: Iterable[FactSchema]) -> Condition:
    _check_keys(data, _ALLOWED_CONDITION_KEYS, where)
    condition_id = _string(_require(data, "condition_id", where),
                           f"{where}.condition_id")
    if not _CONDITION_ID_RE.match(condition_id):
        raise RuleSchemaError(
            f"{where}.condition_id: invalid id {condition_id!r}")
    expression = _require(data, "expression", where)
    try:
        validate_expression(expression, schema)
    except ExpressionError as exc:
        raise RuleSchemaError(f"{where}.expression: {exc}") from exc
    return Condition(
        condition_id=condition_id,
        expression=expression,
        source_span=_string(_require(data, "source_span", where),
                            f"{where}.source_span"),
        basis=_string(data.get("basis", "explicit_text"), f"{where}.basis"),
    )


def _parse_precedence(data: Any, where: str) -> Precedence:
    _check_keys(data, _ALLOWED_PRECEDENCE_KEYS, where)
    basis = _string(data.get("basis", "none"), f"{where}.basis")
    if basis not in PRECEDENCE_BASES:
        raise RuleSchemaError(
            f"{where}.basis: unknown basis {basis!r}; expected one of "
            f"{sorted(PRECEDENCE_BASES)}")
    overrides = data.get("overrides") or []
    if not isinstance(overrides, (list, tuple)):
        raise RuleSchemaError(f"{where}.overrides: expected a list")
    overrides = tuple(_string(v, f"{where}.overrides") for v in overrides)
    rank = data.get("rank")
    if rank is not None:
        rank = _int(rank, f"{where}.rank")
    if basis != "none" and not overrides:
        raise RuleSchemaError(
            f"{where}: precedence basis {basis!r} requires explicit overrides")
    if basis == "none" and overrides:
        raise RuleSchemaError(
            f"{where}: overrides require an explicit admissible precedence basis")
    return Precedence(rank=rank, overrides=overrides, basis=basis,
                      source_span=_optional_string(data.get("source_span"),
                                                   f"{where}.source_span"))


def _parse_exception(data: Any, where: str,
                     schema: Iterable[FactSchema]) -> ExceptionRef:
    _check_keys(data, _ALLOWED_EXCEPTION_KEYS, where)
    exception_id = _string(_require(data, "exception_id", where),
                           f"{where}.exception_id")
    if not _CONDITION_ID_RE.match(exception_id):
        raise RuleSchemaError(
            f"{where}.exception_id: invalid id {exception_id!r}")
    effect = _string(_require(data, "effect", where), f"{where}.effect")
    if effect not in EXCEPTION_EFFECTS:
        raise RuleSchemaError(
            f"{where}.effect: unknown effect {effect!r}; expected one of "
            f"{sorted(EXCEPTION_EFFECTS)}")
    applies_to = data.get("applies_to") or []
    if not isinstance(applies_to, (list, tuple)):
        raise RuleSchemaError(f"{where}.applies_to: expected a list")
    applies_to = tuple(_string(v, f"{where}.applies_to") for v in applies_to)
    expression = _require(data, "expression", where)
    try:
        validate_expression(expression, schema)
    except ExpressionError as exc:
        raise RuleSchemaError(f"{where}.expression: {exc}") from exc
    precedence = _parse_precedence(data.get("precedence") or {},
                                   f"{where}.precedence")
    return ExceptionRef(
        exception_id=exception_id,
        applies_to=applies_to,
        effect=effect,
        expression=expression,
        source_span=_string(_require(data, "source_span", where),
                            f"{where}.source_span"),
        basis=_string(data.get("basis", "explicit_text"), f"{where}.basis"),
        precedence=precedence,
    )


def _parse_effective(data: Any, where: str) -> Effective:
    _check_keys(data, _ALLOWED_EFFECTIVE_KEYS, where)
    basis = _string(data.get("basis", "unknown"), f"{where}.basis")
    from .model import EFFECTIVE_BASES
    if basis not in EFFECTIVE_BASES:
        raise RuleSchemaError(f"{where}.basis: unknown basis {basis!r}")
    start = _iso_date(data.get("start"), f"{where}.start")
    end = _iso_date(data.get("end"), f"{where}.end")
    if start and end and end < start:
        raise RuleSchemaError(f"{where}: end is before start")
    return Effective(start=start, end=end, basis=basis,
                     source=_optional_string(data.get("source"),
                                             f"{where}.source"))


def _parse_related(data: Any, where: str) -> RelatedRule:
    _check_keys(data, _ALLOWED_RELATED_KEYS, where)
    relation = _string(_require(data, "relation", where), f"{where}.relation")
    if relation not in RELATIONS:
        raise RuleSchemaError(
            f"{where}.relation: unknown relation {relation!r}")
    return RelatedRule(
        rule_id=_string(_require(data, "rule_id", where), f"{where}.rule_id"),
        relation=relation,
        basis=_string(data.get("basis", "explicit_text"), f"{where}.basis"),
        source_span=_optional_string(data.get("source_span"),
                                     f"{where}.source_span"),
    )


def _parse_extraction(data: Any) -> Extraction:
    if not data:
        return Extraction(method="manual_authoring")
    where = "extraction"
    _check_keys(data, _ALLOWED_EXTRACTION_KEYS, where)
    method = _string(data.get("method", "manual_authoring"),
                     f"{where}.method")
    if method not in EXTRACTION_METHODS:
        raise RuleSchemaError(
            f"{where}.method: unknown method {method!r}; expected one of "
            f"{sorted(EXTRACTION_METHODS)}")
    confidence = data.get("confidence")
    if confidence is not None:
        try:
            confidence = float(Decimal(str(confidence)))
        except (InvalidOperation, ValueError, TypeError) as exc:
            raise RuleSchemaError(f"{where}.confidence: not a number") from exc
        if not 0.0 <= confidence <= 1.0:
            raise RuleSchemaError(f"{where}.confidence: must be in [0, 1]")
    return Extraction(method=method, confidence=confidence,
                      extracted_at=_optional_string(data.get("extracted_at"),
                                                    f"{where}.extracted_at"))


def _parse_proposition(data: Any) -> Proposition | None:
    if data is None:
        return None
    where = "proposition"
    _check_keys(data, _ALLOWED_PROPOSITION_KEYS, where)
    return Proposition(
        subject=_string(_require(data, "subject", where), f"{where}.subject"),
        predicate=_string(_require(data, "predicate", where),
                          f"{where}.predicate"),
        object=_string(_require(data, "object", where), f"{where}.object"),
        scope=_optional_string(data.get("scope"), f"{where}.scope"),
        time=_optional_string(data.get("time"), f"{where}.time"),
    )


def parse_rule(data: Any, *, source_path: str | None = None) -> Rule:
    """Parse and validate one rule document."""
    if not isinstance(data, Mapping):
        raise RuleSchemaError("rule: expected an object")
    _check_keys(data, ALLOWED_RULE_FIELDS, "rule")
    schema_version = _string(_require(data, "schema_version", "rule"),
                             "schema_version")
    if schema_version != SCHEMA_VERSION:
        raise RuleSchemaError(
            f"schema_version: unsupported version {schema_version!r}; "
            f"expected {SCHEMA_VERSION!r}")
    rule_id = _string(_require(data, "rule_id", "rule"), "rule_id")
    if not _RULE_ID_RE.match(rule_id):
        raise RuleSchemaError(f"rule_id: invalid id {rule_id!r}")
    rule_version = _int(_require(data, "rule_version", "rule"), "rule_version",
                        minimum=1)
    survey_id = _string(_require(data, "survey_id", "rule"), "survey_id")
    rule_type = _string(_require(data, "rule_type", "rule"), "rule_type")
    if rule_type not in RULE_TYPES:
        raise RuleSchemaError(
            f"rule_type: unknown type {rule_type!r}; expected one of "
            f"{sorted(RULE_TYPES)}")
    title = _string(_require(data, "title", "rule"), "title")
    authority = _string(_require(data, "authority", "rule"), "authority")
    if authority not in AUTHORITIES:
        raise RuleSchemaError(
            f"authority: unknown authority {authority!r}; expected one of "
            f"{sorted(AUTHORITIES)}")

    verification = _parse_verification(_require(data, "verification", "rule"))

    spans_raw = _require(data, "source_spans", "rule")
    if not isinstance(spans_raw, (list, tuple)) or not spans_raw:
        raise RuleSchemaError("source_spans: at least one span is required")
    spans = tuple(_parse_span(item, f"source_spans[{i}]")
                  for i, item in enumerate(spans_raw))
    span_ids = [s.span_id for s in spans]
    if len(set(span_ids)) != len(span_ids):
        raise RuleSchemaError("source_spans: duplicate span_id")

    applicability_raw = _require(data, "applicability", "rule")
    if not isinstance(applicability_raw, (list, tuple)) or not applicability_raw:
        raise RuleSchemaError("applicability: at least one entry is required")
    applicability = tuple(_parse_applicability(item, f"applicability[{i}]")
                          for i, item in enumerate(applicability_raw))

    facts_raw = _require(data, "fact_schema", "rule")
    if not isinstance(facts_raw, (list, tuple)):
        raise RuleSchemaError("fact_schema: expected a list")
    fact_schema = tuple(_parse_fact_schema(item, f"fact_schema[{i}]")
                        for i, item in enumerate(facts_raw))
    if len({f.key for f in fact_schema}) != len(fact_schema):
        raise RuleSchemaError("fact_schema: duplicate fact key")

    conditions_raw = _require(data, "conditions", "rule")
    if not isinstance(conditions_raw, (list, tuple)):
        raise RuleSchemaError("conditions: expected a list")
    conditions = tuple(_parse_condition(item, f"conditions[{i}]", fact_schema)
                       for i, item in enumerate(conditions_raw))
    if len({c.condition_id for c in conditions}) != len(conditions):
        raise RuleSchemaError("conditions: duplicate condition_id")

    def _exceptions(field: str) -> tuple[ExceptionRef, ...]:
        raw = data.get(field) or []
        if not isinstance(raw, (list, tuple)):
            raise RuleSchemaError(f"{field}: expected a list")
        items = tuple(_parse_exception(item, f"{field}[{i}]", fact_schema)
                      for i, item in enumerate(raw))
        if len({e.exception_id for e in items}) != len(items):
            raise RuleSchemaError(f"{field}: duplicate exception_id")
        return items

    exceptions = _exceptions("exceptions")
    exclusions = _exceptions("exclusions")
    all_effects = {e.exception_id for e in exceptions}
    overlap = all_effects & {e.exception_id for e in exclusions}
    if overlap:
        raise RuleSchemaError(
            f"exceptions/exclusions: duplicate ids {sorted(overlap)}")

    span_id_set = set(span_ids)
    for condition in conditions:
        if condition.source_span not in span_id_set:
            raise RuleSchemaError(
                f"condition {condition.condition_id!r}: source_span "
                f"{condition.source_span!r} is not declared")
    for exception in (*exceptions, *exclusions):
        if exception.source_span not in span_id_set:
            raise RuleSchemaError(
                f"exception {exception.exception_id!r}: source_span "
                f"{exception.source_span!r} is not declared")
        for target in exception.applies_to:
            if target not in {c.condition_id for c in conditions}:
                raise RuleSchemaError(
                    f"exception {exception.exception_id!r}: applies_to "
                    f"{target!r} is not a declared condition")

    related_raw = data.get("related_rules") or []
    if not isinstance(related_raw, (list, tuple)):
        raise RuleSchemaError("related_rules: expected a list")
    related_rules = tuple(_parse_related(item, f"related_rules[{i}]")
                          for i, item in enumerate(related_raw))

    effective = _parse_effective(data.get("effective") or {},
                                 "effective")
    precedence = _parse_precedence(data.get("precedence") or {},
                                   "precedence")
    extraction = _parse_extraction(data.get("extraction"))
    proposition = _parse_proposition(data.get("proposition"))

    return Rule(
        rule_id=rule_id,
        rule_version=rule_version,
        survey_id=survey_id,
        rule_type=rule_type,
        title=title,
        summary=_optional_string(data.get("summary"), "summary"),
        authority=authority,
        verification=verification,
        source_spans=spans,
        applicability=applicability,
        conditions=conditions,
        exceptions=exceptions,
        exclusions=exclusions,
        effective=effective,
        related_rules=related_rules,
        precedence=precedence,
        conflict_group=_optional_string(data.get("conflict_group"),
                                        "conflict_group"),
        fact_schema=fact_schema,
        extraction=extraction,
        proposition=proposition,
        source_path=source_path,
    )
