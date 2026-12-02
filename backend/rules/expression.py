"""Closed, typed condition AST for the Stage 3 rule-engine pilot.

There is no ``eval``/``exec`` and no dynamic callable.  The supported
operators are a deliberately small set; an unknown operator, an undeclared
fact key or an over-deep expression is rejected at registry load time.

Evaluation is three-valued:

    SATISFIED | NOT_SATISFIED | UNKNOWN

Missing, ambiguous and type/unit-incompatible facts are ``UNKNOWN``; they are
never silently treated as false.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable

from .model import (
    CONDITION_OUTCOMES,
    FACT_TYPES,
    OUTCOME_NOT_SATISFIED,
    OUTCOME_SATISFIED,
    OUTCOME_UNKNOWN,
    FactSchema,
)

MAX_DEPTH = 8
MAX_NODES = 64

LOGICAL_OPS = frozenset({"all", "any", "not"})
COMPARISON_OPS = frozenset({"eq", "ne", "lt", "lte", "gt", "gte"})
SET_OPS = frozenset({"in", "not_in"})
RANGE_OPS = frozenset({"between", "between_dates"})
EXISTENCE_OPS = frozenset({"is_present", "is_absent", "is_unknown"})
BOOLEAN_OPS = frozenset({"is_true", "is_false"})
DATE_OPS = frozenset({"before", "on_or_before", "after", "on_or_after"})
STRING_OPS = frozenset({"equals_normalized", "one_of"})
VALUE_OPS = (
    COMPARISON_OPS | SET_OPS | RANGE_OPS | DATE_OPS | STRING_OPS
)
ALL_OPS = LOGICAL_OPS | VALUE_OPS | EXISTENCE_OPS | BOOLEAN_OPS

_DURATION_UNITS = {
    "month": "month", "months": "month",
    "year": "year", "years": "year",
    "day": "day", "days": "day",
    "week": "week", "weeks": "week",
    "hour": "hour", "hours": "hour",
}
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ExpressionError(ValueError):
    """Raised when a rule expression cannot be validated."""


@dataclass(frozen=True)
class TypedValue:
    type: str
    value: Any
    unit: str | None = None
    display: str | None = None


@dataclass(frozen=True)
class EvalResult:
    outcome: str
    reason: str
    fact_keys: tuple[str, ...]
    explanation: str


def normalize_text(value: str) -> str:
    import unicodedata

    return unicodedata.normalize("NFKC", str(value)).strip().casefold()


def _number(value: Any) -> Decimal:
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ExpressionError(f"not a number: {value!r}") from exc


def _date(value: Any) -> date:
    text = str(value).strip()
    if not _DATE_RE.match(text):
        raise ExpressionError(f"date must be YYYY-MM-DD: {value!r}")
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ExpressionError(f"invalid date: {value!r}") from exc


def _unit(value: Any) -> str:
    text = normalize_text(str(value))
    if text not in _DURATION_UNITS:
        raise ExpressionError(f"unsupported duration unit: {value!r}")
    return _DURATION_UNITS[text]


def _numeric_unit(value: Any) -> str:
    """Numeric units are compared verbatim after normalization; no conversion."""
    text = normalize_text(str(value))
    if not text:
        raise ExpressionError("empty numeric unit")
    return text


def _node_count(expr: Any) -> int:
    if not isinstance(expr, dict):
        return 1
    if expr.get("op") in LOGICAL_OPS:
        return 1 + sum(_node_count(child) for child in expr.get("args", []))
    return 1


def validate_expression(expr: Any, fact_schema: Iterable[FactSchema],
                        *, depth: int = 0) -> int:
    """Validate an expression and return its node count.

    Raises :class:`ExpressionError` for anything the runtime cannot evaluate.
    """
    schema = {item.key: item for item in fact_schema}
    if depth > MAX_DEPTH:
        raise ExpressionError(f"expression depth exceeds {MAX_DEPTH}")
    if not isinstance(expr, dict):
        raise ExpressionError("expression must be an object")
    op = expr.get("op")
    if op not in ALL_OPS:
        raise ExpressionError(f"unknown operator: {op!r}")
    if _node_count(expr) > MAX_NODES:
        raise ExpressionError(f"expression exceeds {MAX_NODES} nodes")

    if op in LOGICAL_OPS:
        args = expr.get("args")
        if not isinstance(args, list):
            raise ExpressionError(f"{op} requires an args list")
        if op == "not":
            if len(args) != 1:
                raise ExpressionError("not requires exactly one argument")
        elif not args:
            raise ExpressionError(f"{op} requires at least one argument")
        for child in args:
            validate_expression(child, fact_schema, depth=depth + 1)
        return _node_count(expr)

    fact_key = expr.get("fact")
    if not isinstance(fact_key, str) or not fact_key:
        raise ExpressionError(f"{op} requires a fact key")
    if fact_key not in schema:
        raise ExpressionError(f"undeclared fact key: {fact_key!r}")
    spec = schema[fact_key]
    if spec.type not in FACT_TYPES:
        raise ExpressionError(f"invalid fact type: {spec.type!r}")

    if op in EXISTENCE_OPS:
        _ensure_keys(expr, {"op", "fact"})
        return 1
    if op in BOOLEAN_OPS:
        _ensure_keys(expr, {"op", "fact"})
        if spec.type != "boolean":
            raise ExpressionError(f"{op} requires a boolean fact")
        return 1

    if "value" not in expr:
        raise ExpressionError(f"{op} requires a value")
    value = expr["value"]
    if op in SET_OPS:
        if not isinstance(value, list) or not value:
            raise ExpressionError(f"{op} requires a non-empty list")
        for item in value:
            _validate_literal_for_schema(item, spec, op)
        return 1
    if op in RANGE_OPS:
        if not isinstance(value, dict):
            raise ExpressionError(f"{op} requires low/high object")
        _ensure_keys(value, {"low", "high", "inclusive_low",
                             "inclusive_high"}, allow_extra=True)
        if not isinstance(value.get("inclusive_low"), bool) or not isinstance(
                value.get("inclusive_high"), bool):
            raise ExpressionError(f"{op} requires explicit inclusive flags")
        _validate_literal_for_schema(value["low"], spec, op)
        _validate_literal_for_schema(value["high"], spec, op)
        return 1

    _validate_literal_for_schema(value, spec, op)
    return 1


def _ensure_keys(obj: dict, required: set[str], *, allow_extra: bool = False) -> None:
    missing = required - obj.keys()
    if missing:
        raise ExpressionError(f"missing keys: {sorted(missing)}")
    if not allow_extra:
        extra = obj.keys() - required
        if extra:
            raise ExpressionError(f"unexpected keys: {sorted(extra)}")


def _validate_literal_for_schema(value: Any, spec: FactSchema, op: str) -> None:
    literal = _coerce_literal(value, spec, op)
    if literal.type != spec.type:
        raise ExpressionError(
            f"literal type {literal.type!r} does not match fact type "
            f"{spec.type!r} for {spec.key!r}")
    if spec.type == "duration" and literal.unit is None:
        raise ExpressionError(f"duration literal for {spec.key!r} needs a unit")
    if spec.type == "category" and spec.allowed_values:
        allowed = {normalize_text(v) for v in spec.allowed_values}
        if literal.type == "category" and literal.value not in allowed:
            raise ExpressionError(
                f"category {literal.value!r} is not allowed for {spec.key!r}")
    if spec.type in {"integer", "decimal"} and literal.unit and spec.unit:
        if _numeric_unit(literal.unit) != _numeric_unit(spec.unit):
            raise ExpressionError(
                f"literal unit {literal.unit!r} does not match "
                f"{spec.unit!r} for {spec.key!r}")


def _coerce_literal(value: Any, spec: FactSchema, op: str) -> TypedValue:
    if isinstance(value, dict) and "type" in value:
        kind = str(value.get("type"))
        raw = value.get("value")
        unit = value.get("unit")
    else:
        kind = spec.type
        raw = value
        unit = spec.unit

    if kind == "boolean":
        if not isinstance(raw, bool):
            raise ExpressionError(f"boolean literal required: {raw!r}")
        return TypedValue("boolean", raw)
    if kind in {"integer", "decimal"}:
        number = _number(raw)
        if kind == "integer" and number != number.to_integral_value():
            raise ExpressionError(f"integer literal required: {raw!r}")
        return TypedValue(kind, number,
                          _numeric_unit(unit) if unit else spec.unit)
    if kind == "date":
        return TypedValue("date", _date(raw))
    if kind == "duration":
        if not unit:
            raise ExpressionError("duration literal needs a unit")
        return TypedValue("duration", _number(raw), _unit(unit))
    if kind in {"category", "string"}:
        if not isinstance(raw, (str, int)):
            raise ExpressionError(f"string/category literal required: {raw!r}")
        return TypedValue(kind, normalize_text(str(raw)))
    raise ExpressionError(f"unsupported literal type: {kind!r}")


def expression_fact_keys(expr: Any) -> tuple[str, ...]:
    """Return fact keys referenced by an expression, in first-seen order."""
    seen: list[str] = []

    def walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        if node.get("op") in LOGICAL_OPS:
            for child in node.get("args", []):
                walk(child)
            return
        key = node.get("fact")
        if isinstance(key, str) and key not in seen:
            seen.append(key)

    walk(expr)
    return tuple(seen)


# ------------------------------------------------------------------ evaluation

def _unknown(reason: str, fact_key: str, explanation: str) -> EvalResult:
    return EvalResult(OUTCOME_UNKNOWN, reason, (fact_key,), explanation)


def _fact_of(facts: Any, key: str):
    return facts.get(key) if facts is not None else None


def _fact_value(fact: Any, spec: FactSchema) -> tuple[TypedValue | None, EvalResult | None]:
    if fact is None:
        return None, _unknown(
            "fact_missing", spec.key,
            f"No explicit value was supplied for {spec.key}.")
    if getattr(fact, "ambiguous", False):
        return None, _unknown(
            "fact_ambiguous", spec.key,
            f"The supplied value for {spec.key} is ambiguous.")
    if getattr(fact, "value", None) is None:
        return None, _unknown(
            "fact_missing", spec.key,
            f"No explicit value was supplied for {spec.key}.")
    fact_type = getattr(fact, "type", None) or spec.type
    fact_unit = getattr(fact, "unit", None) or spec.unit
    if fact_type != spec.type:
        return None, _unknown(
            "type_mismatch", spec.key,
            f"{spec.key} was supplied as {fact_type}, expected {spec.type}.")
    raw = fact.value
    try:
        if spec.type == "boolean":
            if not isinstance(raw, bool):
                raise ExpressionError("boolean required")
            return TypedValue("boolean", raw), None
        if spec.type in {"integer", "decimal"}:
            number = _number(raw)
            if spec.type == "integer" and number != number.to_integral_value():
                return None, _unknown(
                    "type_mismatch", spec.key,
                    f"{spec.key} must be an integer.")
            return TypedValue(spec.type, number,
                              _numeric_unit(fact_unit) if fact_unit else None), None
        if spec.type == "date":
            precision = getattr(fact, "precision", None)
            if precision is not None and precision != "day":
                return None, _unknown(
                    "date_precision", spec.key,
                    f"{spec.key} is only known to {precision} precision, "
                    "so a day-level comparison would assume a date.")
            return TypedValue("date", _date(raw)), None
        if spec.type == "duration":
            if not fact_unit:
                return None, _unknown(
                    "unit_missing", spec.key,
                    f"{spec.key} has no duration unit.")
            return TypedValue("duration", _number(raw), _unit(fact_unit)), None
        if spec.type in {"category", "string"}:
            value = normalize_text(str(raw))
            if spec.type == "category" and spec.allowed_values:
                allowed = {normalize_text(v) for v in spec.allowed_values}
                if value not in allowed:
                    return None, _unknown(
                        "category_not_allowed", spec.key,
                        f"{spec.key} value {value!r} is not in the declared "
                        "category set.")
            return TypedValue(spec.type, value), None
    except ExpressionError as exc:
        return None, _unknown("invalid_fact", spec.key, str(exc))
    return None, _unknown("unsupported_type", spec.key,
                          f"Unsupported fact type for {spec.key}.")


def _literal_for_fact(value: Any, spec: FactSchema) -> TypedValue:
    return _coerce_literal(value, spec, "value")


def _compare(op: str, left: TypedValue, right: TypedValue) -> bool:
    if left.type != right.type:
        raise ExpressionError(
            f"cannot compare {left.type} with {right.type}")
    if left.type in {"integer", "decimal", "duration"}:
        if left.type == "duration" and left.unit != right.unit:
            raise ExpressionError(
                f"cannot compare durations in units {left.unit} and {right.unit}")
        if left.unit != right.unit and (left.unit or right.unit):
            raise ExpressionError(
                f"cannot compare units {left.unit} and {right.unit}")
        a, b = left.value, right.value
    elif left.type == "date":
        a, b = left.value, right.value
    elif left.type in {"category", "string"}:
        if op not in {"eq", "ne"}:
            raise ExpressionError(f"{op} is not supported for {left.type}")
        a, b = left.value, right.value
    elif left.type == "boolean":
        if op not in {"eq", "ne"}:
            raise ExpressionError(f"{op} is not supported for boolean")
        a, b = left.value, right.value
    else:
        raise ExpressionError(f"unsupported comparison type {left.type}")

    if op == "eq":
        return a == b
    if op == "ne":
        return a != b
    if op == "lt":
        return a < b
    if op == "lte":
        return a <= b
    if op == "gt":
        return a > b
    if op == "gte":
        return a >= b
    raise ExpressionError(f"unknown comparison operator {op}")


def evaluate_expression(expr: Any, facts: Any,
                        fact_schema: Iterable[FactSchema]) -> EvalResult:
    """Evaluate one valid expression against request-scoped facts."""
    schema = {item.key: item for item in fact_schema}
    try:
        validate_expression(expr, fact_schema)
    except ExpressionError as exc:
        return EvalResult(OUTCOME_UNKNOWN, "invalid_expression", (),
                          f"The condition is not evaluable: {exc}")
    return _eval(expr, facts, schema)


def _eval(expr: dict, facts: Any, schema: dict[str, FactSchema]) -> EvalResult:
    op = expr["op"]
    if op == "all":
        results = [_eval(child, facts, schema) for child in expr["args"]]
        keys = tuple(dict.fromkeys(k for r in results for k in r.fact_keys))
        if any(r.outcome == OUTCOME_NOT_SATISFIED for r in results):
            return EvalResult(OUTCOME_NOT_SATISFIED, "all_false", keys,
                              "At least one required condition was not met.")
        if any(r.outcome == OUTCOME_UNKNOWN for r in results):
            return EvalResult(OUTCOME_UNKNOWN, "all_unknown", keys,
                              "At least one required condition cannot be evaluated.")
        return EvalResult(OUTCOME_SATISFIED, "all_true", keys,
                          "Every required condition was met.")
    if op == "any":
        results = [_eval(child, facts, schema) for child in expr["args"]]
        keys = tuple(dict.fromkeys(k for r in results for k in r.fact_keys))
        if any(r.outcome == OUTCOME_SATISFIED for r in results):
            return EvalResult(OUTCOME_SATISFIED, "any_true", keys,
                              "At least one alternative condition was met.")
        if any(r.outcome == OUTCOME_UNKNOWN for r in results):
            return EvalResult(OUTCOME_UNKNOWN, "any_unknown", keys,
                              "No alternative can be confirmed; at least one "
                              "cannot be evaluated.")
        return EvalResult(OUTCOME_NOT_SATISFIED, "any_false", keys,
                          "No alternative condition was met.")
    if op == "not":
        result = _eval(expr["args"][0], facts, schema)
        if result.outcome == OUTCOME_UNKNOWN:
            return result
        flipped = (OUTCOME_NOT_SATISFIED
                   if result.outcome == OUTCOME_SATISFIED
                   else OUTCOME_SATISFIED)
        return EvalResult(flipped, "negated", result.fact_keys,
                          "The negated condition was evaluated.")

    key = expr["fact"]
    spec = schema[key]
    fact = _fact_of(facts, key)

    if op in EXISTENCE_OPS:
        present = (fact is not None
                   and not getattr(fact, "ambiguous", False)
                   and getattr(fact, "value", None) is not None)
        ambiguous = fact is not None and getattr(fact, "ambiguous", False)
        if op == "is_present":
            if ambiguous:
                return _unknown("fact_ambiguous", key,
                                f"{key} is ambiguous, so presence is unknown.")
            return EvalResult(
                OUTCOME_SATISFIED if present else OUTCOME_NOT_SATISFIED,
                "fact_present" if present else "fact_absent", (key,),
                f"{key} is {'present' if present else 'absent'}.")
        if op == "is_absent":
            if ambiguous:
                return _unknown("fact_ambiguous", key,
                                f"{key} is ambiguous, so absence is unknown.")
            return EvalResult(
                OUTCOME_NOT_SATISFIED if present else OUTCOME_SATISFIED,
                "fact_present" if present else "fact_absent", (key,),
                f"{key} is {'present' if present else 'absent'}.")
        if op == "is_unknown":
            if ambiguous or not present:
                return EvalResult(OUTCOME_SATISFIED, "fact_unknown", (key,),
                                  f"{key} is unknown.")
            return EvalResult(OUTCOME_NOT_SATISFIED, "fact_known", (key,),
                              f"{key} is known.")

    left, error = _fact_value(fact, spec)
    if error is not None:
        return error
    assert left is not None

    if op in BOOLEAN_OPS:
        if left.type != "boolean":
            return _unknown("type_mismatch", key,
                            f"{key} is not boolean.")
        expected = op == "is_true"
        if left.value == expected:
            return EvalResult(OUTCOME_SATISFIED, "boolean_match", (key,),
                              f"{key} is {left.value}.")
        return EvalResult(OUTCOME_NOT_SATISFIED, "boolean_mismatch", (key,),
                          f"{key} is {left.value}, expected {expected}.")

    if op in SET_OPS:
        values = [_literal_for_fact(item, spec) for item in expr["value"]]
        normalized = {v.value for v in values if v.type == left.type}
        if len(normalized) != len(values):
            return _unknown("type_mismatch", key,
                            f"A set literal for {key} has the wrong type.")
        found = left.value in normalized
        result = found if op == "in" else not found
        return EvalResult(
            OUTCOME_SATISFIED if result else OUTCOME_NOT_SATISFIED,
            "set_match" if found else "set_miss", (key,),
            f"{key} is {'in' if found else 'not in'} the declared set.")

    if op in RANGE_OPS:
        value = expr["value"]
        low = _literal_for_fact(value["low"], spec)
        high = _literal_for_fact(value["high"], spec)
        if low.type != left.type or high.type != left.type:
            return _unknown("type_mismatch", key,
                            f"A range literal for {key} has the wrong type.")
        try:
            if op == "between_dates" and left.type != "date":
                raise ExpressionError("between_dates requires a date fact")
            low_ok = (left.value >= low.value
                      if value["inclusive_low"] else left.value > low.value)
            high_ok = (left.value <= high.value
                       if value["inclusive_high"] else left.value < high.value)
        except (ExpressionError, TypeError) as exc:
            return _unknown("type_mismatch", key, str(exc))
        ok = low_ok and high_ok
        return EvalResult(
            OUTCOME_SATISFIED if ok else OUTCOME_NOT_SATISFIED,
            "in_range" if ok else "out_of_range", (key,),
            f"{key} is {'inside' if ok else 'outside'} the declared range.")

    if op in DATE_OPS:
        if left.type != "date":
            return _unknown("type_mismatch", key,
                            f"{key} is not a date.")
        right = _literal_for_fact(expr["value"], spec)
        if right.type != "date":
            return _unknown("type_mismatch", key,
                            f"The comparison value for {key} is not a date.")
        a, b = left.value, right.value
        ok = {
            "before": a < b,
            "on_or_before": a <= b,
            "after": a > b,
            "on_or_after": a >= b,
        }[op]
        return EvalResult(
            OUTCOME_SATISFIED if ok else OUTCOME_NOT_SATISFIED,
            "date_match" if ok else "date_miss", (key,),
            f"{key} is {'within' if ok else 'outside'} the date comparison.")

    if op in STRING_OPS:
        if left.type not in {"category", "string"}:
            return _unknown("type_mismatch", key,
                            f"{key} is not a string/category.")
        if op == "equals_normalized":
            right = _literal_for_fact(expr["value"], spec)
            if right.type != left.type:
                return _unknown("type_mismatch", key,
                                f"The comparison value for {key} has the wrong type.")
            ok = left.value == right.value
        else:
            values = [_literal_for_fact(item, spec) for item in expr["value"]]
            if any(v.type != left.type for v in values):
                return _unknown("type_mismatch", key,
                                f"A set literal for {key} has the wrong type.")
            ok = left.value in {v.value for v in values}
        return EvalResult(
            OUTCOME_SATISFIED if ok else OUTCOME_NOT_SATISFIED,
            "string_match" if ok else "string_miss", (key,),
            f"{key} {'matches' if ok else 'does not match'} the declared value.")

    try:
        right = _literal_for_fact(expr["value"], spec)
        ok = _compare(op, left, right)
    except ExpressionError as exc:
        reason = "unit_mismatch" if "unit" in str(exc) else "type_mismatch"
        return _unknown(reason, key, str(exc))
    return EvalResult(
        OUTCOME_SATISFIED if ok else OUTCOME_NOT_SATISFIED,
        "comparison_true" if ok else "comparison_false", (key,),
        f"{key} {'satisfies' if ok else 'does not satisfy'} {op}.")


def outcome_is_valid(value: str) -> bool:
    return value in CONDITION_OUTCOMES
