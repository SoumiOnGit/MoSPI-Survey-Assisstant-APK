"""Three-state rule evaluation with conservative exception handling.

Only an ``approved`` rule can reach ``CONCLUSIVE``.  Every other verification
status is reported as ``UNKNOWN`` with ``abstain`` as its disposition, even if
its conditions happen to evaluate to ``SATISFIED``.

Missing, ambiguous, type-incompatible and unit-incompatible facts remain
``UNKNOWN``.  An unknown exception prevents a conclusive disposition.  Two
competing exception effects with no explicit precedence produce ``CONFLICT``;
the evaluator never picks the newer, higher-ranked or more specific one on its
own.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from .expression import EvalResult, evaluate_expression
from .facts import FactSet
from .model import (
    CONFLICT_UNRESOLVED,
    EXCEPTION_APPLIED,
    EXCEPTION_CONFLICT,
    EXCEPTION_NOT_APPLIED,
    EXCEPTION_UNKNOWN,
    OUTCOME_NOT_SATISFIED,
    OUTCOME_SATISFIED,
    OUTCOME_UNKNOWN,
    RULE_CONCLUSIVE,
    RULE_CONFLICT,
    RULE_UNKNOWN,
    ConditionOutcome,
    Conflict,
    ExceptionOutcome,
    ExceptionRef,
    Rule,
    RuleEvaluation,
)

_UNKNOWN_REASONS = frozenset({
    "fact_missing", "fact_ambiguous", "type_mismatch", "unit_missing",
    "unit_mismatch", "invalid_fact", "category_not_allowed", "date_precision",
    "invalid_expression",
})

_EFFECT_DISPOSITION = {
    "include": "covered",
    "exclude": "not_covered",
    "qualify": "rule_applies",
    "override": "rule_applies",
}


def _condition_outcome(rule: Rule, condition, facts: FactSet
                       ) -> ConditionOutcome:
    result: EvalResult = evaluate_expression(condition.expression, facts,
                                             rule.fact_schema)
    return ConditionOutcome(
        condition_id=condition.condition_id,
        outcome=result.outcome,
        reason=result.reason,
        fact_keys=result.fact_keys,
        source_span=condition.source_span,
        explanation=result.explanation,
    )


def evaluate_conditions(rule: Rule, facts: FactSet) -> tuple[ConditionOutcome, ...]:
    return tuple(_condition_outcome(rule, c, facts) for c in rule.conditions)


def _unknown_reasons(outcomes: Iterable[ConditionOutcome | ExceptionOutcome]
                     ) -> tuple[str, ...]:
    reasons: list[str] = []
    for outcome in outcomes:
        if outcome.outcome != OUTCOME_UNKNOWN:
            continue
        if outcome.reason not in reasons:
            reasons.append(outcome.reason)
    return tuple(reasons)


def _missing_facts(outcomes: Iterable[ConditionOutcome | ExceptionOutcome]
                   ) -> tuple[str, ...]:
    keys: list[str] = []
    for outcome in outcomes:
        if outcome.outcome != OUTCOME_UNKNOWN:
            continue
        if outcome.reason not in _UNKNOWN_REASONS:
            continue
        for key in outcome.fact_keys:
            if key not in keys:
                keys.append(key)
    return tuple(keys)


def _facts_used(outcomes: Iterable[ConditionOutcome | ExceptionOutcome]
                ) -> tuple[str, ...]:
    keys: list[str] = []
    for outcome in outcomes:
        for key in outcome.fact_keys:
            if key not in keys:
                keys.append(key)
    return tuple(keys)


def _exception_outcome(rule: Rule, exception: ExceptionRef, facts: FactSet
                       ) -> ExceptionOutcome:
    result = evaluate_expression(exception.expression, facts, rule.fact_schema)
    applied = result.outcome == OUTCOME_SATISFIED
    if result.outcome == OUTCOME_SATISFIED:
        outcome = EXCEPTION_APPLIED
    elif result.outcome == OUTCOME_NOT_SATISFIED:
        outcome = EXCEPTION_NOT_APPLIED
    else:
        outcome = EXCEPTION_UNKNOWN
    return ExceptionOutcome(
        exception_id=exception.exception_id,
        outcome=outcome,
        reason=result.reason,
        fact_keys=result.fact_keys,
        source_span=exception.source_span,
        explanation=result.explanation,
        effect=exception.effect,
        applied=applied,
    )


def evaluate_exceptions(rule: Rule, facts: FactSet
                        ) -> tuple[ExceptionOutcome, ...]:
    return tuple(_exception_outcome(rule, item, facts)
                 for item in rule.all_exceptions)


def _base_disposition(rule: Rule) -> str:
    if rule.rule_type == "exclusion":
        return "not_covered"
    if rule.rule_type in {"eligibility", "scope", "condition"}:
        return "covered"
    return "rule_applies"


def _effect_disposition(rule: Rule, effect: str) -> str:
    if effect == "include":
        return ("covered" if rule.rule_type in
                {"eligibility", "scope", "condition", "exclusion"}
                else "rule_applies")
    if effect == "exclude":
        return "not_covered"
    return "rule_applies"


def _precedence_winner(rule: Rule, applied: Sequence[ExceptionOutcome]
                       ) -> ExceptionOutcome | None:
    by_id = {e.exception_id: e for e in rule.all_exceptions}
    established = [
        outcome for outcome in applied
        if outcome.exception_id in by_id
        and by_id[outcome.exception_id].precedence.established
    ]
    for winner in established:
        item = by_id[winner.exception_id]
        others = [o for o in applied if o.exception_id != winner.exception_id]
        if item.precedence.overrides and all(
                other.exception_id in item.precedence.overrides
                for other in others):
            return winner
    ranked = [o for o in established
              if by_id[o.exception_id].precedence.rank is not None]
    if ranked:
        best_rank = max(by_id[o.exception_id].precedence.rank for o in ranked)
        leaders = [o for o in ranked
                   if by_id[o.exception_id].precedence.rank == best_rank]
        if len(leaders) == 1:
            return leaders[0]
    return None


def _exception_conflict(rule: Rule, applied: Sequence[ExceptionOutcome]
                        ) -> Conflict:
    sides = tuple(
        {
            "exception_id": outcome.exception_id,
            "effect": outcome.effect,
            "outcome": outcome.outcome,
            "source_span": outcome.source_span,
            "fact_keys": list(outcome.fact_keys),
        }
        for outcome in applied
    )
    return Conflict(
        conflict_id=f"{rule.rule_id}:exception-conflict",
        type="contradiction",
        rule_ids=(rule.rule_id,),
        sides=sides,
        status=CONFLICT_UNRESOLVED,
        resolution=(
            "Two exception/exclusion effects apply and neither declares "
            "explicit precedence over the other."),
    )


def _rule_detail(rule: Rule) -> dict:
    return {
        "rule_id": rule.rule_id,
        "rule_version": rule.rule_version,
        "survey_id": rule.survey_id,
        "rule_type": rule.rule_type,
        "conflict_group": rule.conflict_group,
        "verification_status": rule.verification.status,
        "approved": rule.approved,
    }


def _span_detail(span) -> dict:
    return {
        "span_id": span.span_id,
        "chunk_id": span.chunk_id,
        "document_id": span.document_id,
        "document_version": span.document_version,
        "chapter": span.chapter,
        "section": span.section,
        "printed_page": span.printed_page,
        "pdf_page": span.pdf_page,
        "body_sha256": span.body_sha256,
        "char_start": span.char_start,
        "char_end": span.char_end,
    }


def _fact_details(facts: FactSet, keys: tuple[str, ...]) -> tuple[dict, ...]:
    details: list[dict] = []
    for key in keys:
        fact = facts.get(key)
        if fact is not None:
            details.append(fact.audit_dict())
    return tuple(details)


def evaluate_rule(rule: Rule, facts: FactSet) -> RuleEvaluation:
    """Evaluate one rule against one immutable fact set."""
    condition_outcomes = evaluate_conditions(rule, facts)
    exception_outcomes = evaluate_exceptions(rule, facts)
    source_chunks = rule.source_chunk_ids
    base_keys = _facts_used(condition_outcomes)
    all_keys = _facts_used((*condition_outcomes, *exception_outcomes))
    used_keys = all_keys if all_keys else base_keys
    rule_details = (_rule_detail(rule),)
    source_spans = tuple(_span_detail(span) for span in rule.source_spans)
    fact_details = _fact_details(facts, used_keys)

    def result(status: str, disposition: str, reasons: tuple[str, ...],
               *, conflicts: tuple[Conflict, ...] = (),
               missing: tuple[str, ...] | None = None) -> RuleEvaluation:
        return RuleEvaluation(
            status=status,
            disposition=disposition,
            rule_ids=(rule.rule_id,),
            condition_outcomes=condition_outcomes,
            exception_outcomes=exception_outcomes,
            missing_facts=(missing if missing is not None
                           else _missing_facts((*condition_outcomes,
                                                *exception_outcomes))),
            conflicts=conflicts,
            source_chunk_ids=source_chunks,
            reasons=reasons,
            registry_version=None,
            facts_used=used_keys,
            rule_details=rule_details,
            source_spans=source_spans,
            fact_details=fact_details,
        )

    if not rule.approved:
        return result(
            RULE_UNKNOWN, "abstain",
            (f"rule_not_authoritative:{rule.verification.status}",),
            missing=())

    if any(o.outcome == OUTCOME_NOT_SATISFIED for o in condition_outcomes):
        return result(RULE_CONCLUSIVE, "rule_does_not_apply",
                      ("conditions_not_satisfied",))

    if any(o.outcome == OUTCOME_UNKNOWN for o in condition_outcomes):
        return result(RULE_UNKNOWN, "unknown",
                      ("conditions_unknown", *_unknown_reasons(condition_outcomes)))

    applied = [o for o in exception_outcomes if o.applied]
    unknown = [o for o in exception_outcomes
               if o.outcome == EXCEPTION_UNKNOWN]
    if unknown:
        return result(
            RULE_UNKNOWN, "unknown",
            ("exception_unknown", *_unknown_reasons(unknown)),
            missing=_missing_facts((*condition_outcomes, *unknown)))

    if applied:
        dispositions = {_effect_disposition(rule, o.effect) for o in applied}
        if len(dispositions) > 1:
            winner = _precedence_winner(rule, applied)
            if winner is None:
                return result(
                    RULE_CONFLICT, "conflict",
                    ("competing_exception_effects",),
                    conflicts=(_exception_conflict(rule, applied),),
                    missing=())
            disposition = _effect_disposition(rule, winner.effect)
            return result(
                RULE_CONCLUSIVE, disposition,
                ("exception_applied_with_precedence",))
        disposition = next(iter(dispositions))
        if len(applied) == 1 and applied[0].effect == "override":
            item = next((e for e in rule.all_exceptions
                         if e.exception_id == applied[0].exception_id), None)
            if item is not None and not item.precedence.established:
                return result(
                    RULE_CONFLICT, "conflict",
                    ("override_without_precedence",),
                    conflicts=(_exception_conflict(rule, applied),),
                    missing=())
        return result(RULE_CONCLUSIVE, disposition, ("exception_applied",))

    return result(RULE_CONCLUSIVE, _base_disposition(rule),
                  ("conditions_satisfied",))


def evaluate_rules(rules: Iterable[Rule], facts: FactSet
                   ) -> tuple[RuleEvaluation, ...]:
    return tuple(evaluate_rule(rule, facts) for rule in rules)
