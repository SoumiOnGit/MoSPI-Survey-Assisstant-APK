"""Request-scoped, immutable facts for the Stage 3 rule-engine pilot.

Facts exist only for one question.  Extraction is deliberately conservative:

* only an explicit number **with its unit**, an ISO date, an explicit
  month/year reference, an explicit yes/no statement, an explicit negated
  clause, or an exact declared category becomes a fact;
* nothing is inferred from demographics, likely answers, retrieval rank or
  model confidence;
* two different explicit values for the same key become one *ambiguous*
  fact, which the evaluator turns into ``UNKNOWN``;
* the original question, the exact source slice and its character offsets are
  preserved on every fact.

There is no LLM here and no mandatory API field: facts are derived from the
question that was already sent.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from .model import FactSchema

EXTRACTION_METHODS = frozenset({
    "explicit_number", "explicit_unit", "explicit_yes_no", "explicit_negation",
    "explicit_date", "explicit_month_year", "declared_category",
    "stage2_entity", "not_extractable",
})

_DATE_ISO_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")
_DATE_MONTH_RE = re.compile(r"(?<!\d)(\d{4}-\d{2})(?!-\d)(?!\d)")
_MONTH_NAMES = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
    "june": 6, "july": 7, "august": 8, "september": 9, "october": 10,
    "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7,
    "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTH_YEAR_RE = re.compile(
    r"\b(" + "|".join(sorted(_MONTH_NAMES, key=len, reverse=True)) +
    r")\s+(\d{4})\b", re.I)
_NUMBER_RE = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])")
_UNIT_WORDS = {
    "month": "month", "months": "month",
    "year": "year", "years": "year",
    "day": "day", "days": "day",
    "week": "week", "weeks": "week",
    "hour": "hour", "hours": "hour",
}
_KNOWN_MEASURE_UNITS = frozenset(_UNIT_WORDS) | frozenset({
    "%", "percent", "percentage", "kg", "kgs", "kilogram", "kilograms",
    "g", "gram", "grams", "litre", "litres", "liter", "liters", "ml",
    "metre", "metres", "meter", "meters", "km", "cm", "mm", "hectare",
    "hectares", "acre", "acres", "rupee", "rupees", "rs", "lakh", "lakhs",
    "crore", "crores", "tonne", "tonnes", "quintal", "quintals", "minute",
    "minutes",
})
_YES_NO_RE = re.compile(r"\b(yes|no)\b", re.I)
_NEGATION_RE = re.compile(
    r"\b(?:not|isn't|aren't|wasn't|weren't|doesn't|don't|didn't|never|"
    r"cannot|can't|no longer|without)\b", re.I)
_CLAUSE_BREAK_RE = re.compile(r"[,.;:?!]")

_MONTH_PRECISION = "month"
_DAY_PRECISION = "day"


def normalize_text(value: Any) -> str:
    return unicodedata.normalize("NFKC", str(value)).strip().casefold()


def _serialised_value(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, date):
        return value.isoformat()
    return value


def _clamp_offset(text: str, start: int, end: int) -> tuple[int, int]:
    start = max(0, min(start, len(text)))
    end = max(start, min(end, len(text)))
    return start, end


@dataclass(frozen=True)
class Fact:
    """One explicit value taken from the investigator's question."""

    key: str
    type: str
    value: Any
    unit: str | None
    source_text: str
    char_start: int
    char_end: int
    method: str
    precision: str | None = None
    ambiguous: bool = False
    reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "type": self.type,
            "value": _serialised_value(self.value),
            "unit": self.unit,
            "precision": self.precision,
            "source_text": self.source_text,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "method": self.method,
            "ambiguous": self.ambiguous,
            "reason": self.reason,
        }

    def audit_dict(self) -> dict[str, Any]:
        """Provenance-safe view: no raw question slice.

        An audit needs the typed value, unit, extraction method, ambiguity flag
        and offsets to explain a rule decision.  The exact question text is not
        needed and may be sensitive, so ``source_text`` is intentionally
        omitted.  Offsets alone do not reveal the question.
        """
        return {
            "key": self.key,
            "type": self.type,
            "value": _serialised_value(self.value),
            "unit": self.unit,
            "precision": self.precision,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "method": self.method,
            "ambiguous": self.ambiguous,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class FactSet:
    """Immutable per-request mapping of fact key -> :class:`Fact`."""

    question: str = ""
    _facts: Mapping[str, Fact] = field(
        default_factory=lambda: MappingProxyType({}))

    @classmethod
    def of(cls, question: str, facts: Iterable[Fact]) -> "FactSet":
        return cls(question=question,
                   _facts=MappingProxyType({f.key: f for f in facts}))

    def get(self, key: str, default: Any = None) -> Fact | None:
        return self._facts.get(key, default)

    def __contains__(self, key: object) -> bool:
        return key in self._facts

    def __iter__(self):
        return iter(self._facts)

    def __len__(self) -> int:
        return len(self._facts)

    def keys(self):
        return self._facts.keys()

    def items(self):
        return self._facts.items()

    def values(self):
        return self._facts.values()

    def as_dict(self) -> dict[str, dict[str, Any]]:
        return {k: f.as_dict() for k, f in self._facts.items()}


@dataclass(frozen=True)
class FactExtraction:
    facts: FactSet
    question: str
    notes: tuple[str, ...] = ()

    @property
    def by_key(self) -> Mapping[str, Fact]:
        return self.facts._facts


def _make_fact(key: str, schema_type: str, value: Any, unit: str | None,
               question: str, start: int, end: int, method: str,
               *, precision: str | None = None,
               ambiguous: bool = False, reason: str | None = None) -> Fact:
    start, end = _clamp_offset(question, start, end)
    return Fact(
        key=key, type=schema_type, value=value, unit=unit,
        source_text=question[start:end], char_start=start, char_end=end,
        method=method, precision=precision, ambiguous=ambiguous, reason=reason)


def _unique(candidates: list[Fact]) -> Fact | None:
    """Collapse repeated identical values; distinct values are ambiguous."""
    if not candidates:
        return None
    distinct = {_fact_signature(c): c for c in candidates}
    if len(distinct) == 1:
        return next(iter(distinct.values()))
    first = candidates[0]
    values = ", ".join(sorted(_display_signature(c) for c in distinct.values()))
    return Fact(
        key=first.key, type=first.type, value=None, unit=first.unit,
        source_text=first.source_text, char_start=first.char_start,
        char_end=first.char_end, method=first.method,
        precision=first.precision, ambiguous=True,
        reason=f"contradictory explicit values: {values}")


def _fact_signature(fact: Fact) -> tuple:
    return (fact.type, str(fact.value), fact.unit, fact.precision)


def _display_signature(fact: Fact) -> str:
    return f"{fact.value}{(' ' + fact.unit) if fact.unit else ''}"


def _schema_unit(schema: FactSchema) -> str | None:
    if not schema.unit:
        return None
    text = normalize_text(schema.unit)
    if schema.type == "duration":
        return _UNIT_WORDS.get(text)
    return text


def _number_facts(key: str, schema: FactSchema, question: str) -> list[Fact]:
    out: list[Fact] = []
    wanted_unit = _schema_unit(schema)
    for match in _NUMBER_RE.finditer(question):
        raw = match.group(1)
        try:
            number = Decimal(raw)
        except InvalidOperation:
            continue
        # The unit must be written next to the number; never inferred.
        tail = question[match.end():match.end() + 12]
        unit_match = re.match(r"\s*([A-Za-z%]+)", tail)
        unit_word = None
        if unit_match:
            token = normalize_text(unit_match.group(1))
            unit_word = _UNIT_WORDS.get(token, token)
        if schema.type in {"integer", "decimal"}:
            if schema.unit:
                if unit_word != wanted_unit:
                    continue
                unit = wanted_unit
                method = "explicit_unit"
                end = match.end() + unit_match.end()
            else:
                if unit_word is not None and unit_word in _KNOWN_MEASURE_UNITS:
                    # A bare number is a numeric fact; a number carrying an
                    # unrelated unit is not silently converted.
                    continue
                unit = None
                method = "explicit_number"
                end = match.end()
            if schema.type == "integer" and number != number.to_integral_value():
                continue
            out.append(_make_fact(key, schema.type, number, unit, question,
                                  match.start(), end, method))
        elif schema.type == "duration":
            if unit_match is None:
                continue
            raw_unit = normalize_text(unit_match.group(1))
            if raw_unit not in _UNIT_WORDS:
                continue
            unit = _UNIT_WORDS[raw_unit]
            if wanted_unit is not None and unit != wanted_unit:
                # Durations are never converted (months vs years vs days).
                continue
            out.append(_make_fact(key, "duration", number, unit, question,
                                  match.start(), match.end() + unit_match.end(),
                                  "explicit_unit"))
    return out


def _date_facts(key: str, question: str) -> list[Fact]:
    out: list[Fact] = []
    for match in _DATE_ISO_RE.finditer(question):
        try:
            value = date.fromisoformat(match.group(1))
        except ValueError:
            continue
        out.append(_make_fact(key, "date", value, None, question,
                              match.start(), match.end(), "explicit_date",
                              precision=_DAY_PRECISION))
    for match in _DATE_MONTH_RE.finditer(question):
        try:
            value = date.fromisoformat(match.group(1) + "-01")
        except ValueError:
            continue
        out.append(_make_fact(key, "date", value, None, question,
                              match.start(), match.end(),
                              "explicit_month_year",
                              precision=_MONTH_PRECISION))
    for match in _MONTH_YEAR_RE.finditer(question):
        month = _MONTH_NAMES[normalize_text(match.group(1))]
        value = date(int(match.group(2)), month, 1)
        out.append(_make_fact(key, "date", value, None, question,
                              match.start(), match.end(),
                              "explicit_month_year",
                              precision=_MONTH_PRECISION))
    return out


def _negated_before(question: str, start: int, window: int = 48) -> bool:
    left = question[max(0, start - window):start]
    clause = _CLAUSE_BREAK_RE.split(left)[-1]
    return bool(_NEGATION_RE.search(clause))


def _boolean_facts(key: str, schema: FactSchema, question: str,
                   boolean_schemas: int) -> list[Fact]:
    out: list[Fact] = []
    hint = (schema.question_hint or "").strip()
    if hint:
        for match in re.finditer(re.escape(hint), question, flags=re.I):
            negated = _negated_before(question, match.start())
            out.append(_make_fact(
                key, "boolean", not negated, None, question, match.start(),
                match.end(),
                "explicit_negation" if negated else "explicit_yes_no"))
        if out:
            return out
    if boolean_schemas == 1:
        for match in _YES_NO_RE.finditer(question):
            out.append(_make_fact(
                key, "boolean", normalize_text(match.group(1)) == "yes",
                None, question, match.start(), match.end(),
                "explicit_yes_no"))
    return out


def _category_facts(key: str, schema: FactSchema, question: str,
                    entities: Iterable[str]) -> list[Fact]:
    allowed = [v for v in schema.allowed_values if str(v).strip()]
    if not allowed:
        return []
    out: list[Fact] = []
    lowered = normalize_text(question)
    entity_set = {normalize_text(e) for e in entities}
    for value in allowed:
        needle = normalize_text(value)
        if not needle:
            continue
        pattern = re.compile(r"(?<!\w)" + re.escape(needle) + r"(?!\w)")
        for match in pattern.finditer(lowered):
            out.append(_make_fact(key, "category", needle, None, question,
                                  match.start(), match.end(),
                                  "declared_category"))
        if needle in entity_set and not any(
                f.value == needle for f in out):
            out.append(_make_fact(key, "category", needle, None, question,
                                  0, len(question), "stage2_entity"))
    return out


def extract_facts(question: str,
                  fact_schema: Iterable[FactSchema],
                  entities: Iterable[str] = ()) -> FactExtraction:
    """Extract only explicit facts declared by the selected rules.

    The same declared key may appear in several rules; schema entries are
    merged by key before extraction so a value is never extracted twice.
    """
    merged: dict[str, FactSchema] = {}
    for schema in fact_schema:
        merged.setdefault(schema.key, schema)
    boolean_count = sum(1 for s in merged.values() if s.type == "boolean")

    facts: list[Fact] = []
    notes: list[str] = []
    for key, schema in merged.items():
        candidates: list[Fact] = []
        if schema.type in {"integer", "decimal", "duration"}:
            candidates = _number_facts(key, schema, question)
        elif schema.type == "date":
            candidates = _date_facts(key, question)
        elif schema.type == "boolean":
            candidates = _boolean_facts(key, schema, question, boolean_count)
        elif schema.type == "category":
            candidates = _category_facts(key, schema, question, entities)
        elif schema.type in {"string", "unknown"}:
            candidates = []
        else:
            notes.append(f"{key}: unsupported fact type {schema.type!r}")
        fact = _unique(candidates)
        if fact is not None:
            facts.append(fact)
            if fact.ambiguous:
                notes.append(f"{key}: ambiguous because {fact.reason}")
    return FactExtraction(facts=FactSet.of(question, facts),
                          question=question, notes=tuple(notes))


def fact_set_from_values(question: str, values: Mapping[str, Any],
                         fact_schema: Iterable[FactSchema]) -> FactSet:
    """Build an explicit fact set, mainly for tests and fixtures.

    Values must already match the declared type; no coercion happens here.
    """
    schema_by_key = {s.key: s for s in fact_schema}
    facts: list[Fact] = []
    for key, value in values.items():
        schema = schema_by_key.get(key)
        if schema is None:
            continue
        if isinstance(value, Fact):
            facts.append(value)
            continue
        facts.append(Fact(
            key=key, type=schema.type, value=value, unit=schema.unit,
            source_text=question, char_start=0, char_end=len(question),
            method="not_extractable"))
    return FactSet.of(question, facts)
