"""Deterministic conflict detection for approved, structured pilot rules.

Only rules that passed registry verification are examined.  The checks are
deliberately narrow:

* two rules describe the same subject/predicate with different objects;
* two rule dispositions disagree;
* two rules share a source passage but disagree;
* a relation claims supersession without verified metadata;
* a rule claims precedence without its basis.

Nothing here ranks documents by date, retrieval score, confidence or
specificity.  A pair is resolved only by an explicit declared precedence or a
human-verified/explicit supersession relation; otherwise it stays unresolved
and is reported in provenance.
"""

from __future__ import annotations

from itertools import combinations
from typing import Iterable, Sequence

from .model import (
    CONFLICT_RESOLVED,
    CONFLICT_UNRESOLVED,
    RULE_CONCLUSIVE,
    Conflict,
    Rule,
    RuleEvaluation,
)

_VERIFIED_SUPERSESSION_BASES = frozenset({
    "explicit_text", "cross_reference", "human_verified",
})


def _precedence_winner(a: Rule, b: Rule) -> str | None:
    if a.precedence.established and b.rule_id in a.precedence.overrides:
        return a.rule_id
    if b.precedence.established and a.rule_id in b.precedence.overrides:
        return b.rule_id
    return None


def _sides(a: Rule, b: Rule) -> tuple[dict, dict]:
    def side(rule: Rule) -> dict:
        proposition = rule.proposition
        return {
            "rule_id": rule.rule_id,
            "rule_version": rule.rule_version,
            "document_version": (
                rule.source_spans[0].document_version
                if rule.source_spans else None),
            "proposition": (proposition.object if proposition else None),
            "scope": proposition.scope if proposition else None,
            "effective": {"start": rule.effective.start,
                          "end": rule.effective.end},
            "source_spans": [s.span_id for s in rule.source_spans],
            "source_chunk_ids": list(rule.source_chunk_ids),
        }
    return side(a), side(b)


def _conflict(kind: str, a: Rule, b: Rule, *,
              unresolved: bool, resolution: str | None = None) -> Conflict:
    winner = _precedence_winner(a, b) if unresolved else None
    if not unresolved:
        status = CONFLICT_RESOLVED
    elif winner:
        status = CONFLICT_RESOLVED
    else:
        status = CONFLICT_UNRESOLVED
    return Conflict(
        conflict_id=f"{a.rule_id}::{b.rule_id}::{kind}",
        type=kind,
        rule_ids=(a.rule_id, b.rule_id),
        sides=_sides(a, b),
        status=status,
        resolution=(resolution if winner is None
                    else f"explicit precedence declared by {winner}"),
        requires_review=(status == CONFLICT_UNRESOLVED),
    )


def _pair_conflicts(a: Rule, b: Rule,
                    evaluations: dict[str, RuleEvaluation]
                    ) -> list[Conflict]:
    conflicts: list[Conflict] = []
    proposition_a, proposition_b = a.proposition, b.proposition
    eval_a, eval_b = evaluations.get(a.rule_id), evaluations.get(b.rule_id)
    both_conclusive = all(
        e is not None and e.status == RULE_CONCLUSIVE for e in (eval_a, eval_b))

    # Explicit supersession relations are checked even without propositions.
    for rule, other in ((a, b), (b, a)):
        for relation in rule.related_rules:
            if relation.rule_id != other.rule_id:
                continue
            if relation.relation not in {"supersedes", "superseded_by"}:
                continue
            verified = relation.basis in _VERIFIED_SUPERSESSION_BASES
            conflicts.append(_conflict(
                "version_supersession", rule, other,
                unresolved=not verified,
                resolution=(None if not verified else
                            f"verified {relation.relation} relation")))
            return conflicts

    if proposition_a is None or proposition_b is None:
        return conflicts

    same_subject = (
        proposition_a.subject.casefold() == proposition_b.subject.casefold()
        and proposition_a.predicate.casefold() == proposition_b.predicate.casefold())
    if not same_subject:
        return conflicts
    if proposition_a.time and proposition_b.time \
            and proposition_a.time != proposition_b.time:
        return conflicts

    same_object = (proposition_a.object.casefold()
                   == proposition_b.object.casefold())
    if same_object:
        if both_conclusive and eval_a.disposition != eval_b.disposition:
            conflicts.append(_conflict("contradiction", a, b,
                                       unresolved=True))
        return conflicts

    shared_chunks = set(a.source_chunk_ids) & set(b.source_chunk_ids)
    if shared_chunks:
        kind = "duplicate_inconsistent"
    elif proposition_a.scope and proposition_b.scope \
            and proposition_a.scope != proposition_b.scope:
        kind = "scope_overlap"
    elif (proposition_a.scope is None) != (proposition_b.scope is None):
        kind = "general_vs_specific"
    else:
        kind = "contradiction"
    conflicts.append(_conflict(kind, a, b, unresolved=True))
    return conflicts


def detect_conflicts(rules: Sequence[Rule],
                     evaluations: Iterable[RuleEvaluation]
                     ) -> tuple[Conflict, ...]:
    """Return unresolved/resolved conflicts among approved rules."""
    by_id = {evaluation.rule_ids[0]: evaluation
             for evaluation in evaluations if evaluation.rule_ids}
    approved = [r for r in rules if r.approved]
    found: list[Conflict] = []
    for a, b in combinations(approved, 2):
        if a.survey_id != b.survey_id:
            continue
        found.extend(_pair_conflicts(a, b, by_id))
    # A rule that declares overrides without a basis is an ambiguous reference.
    for rule in approved:
        if rule.precedence.overrides and not rule.precedence.established:
            found.append(Conflict(
                conflict_id=f"{rule.rule_id}:ambiguous-precedence",
                type="ambiguous_reference",
                rule_ids=(rule.rule_id,),
                sides=(_sides(rule, rule)[0],),
                status=CONFLICT_UNRESOLVED,
                resolution=("The rule declares overrides but no admissible "
                            "precedence basis."),
                requires_review=True,
            ))
    seen: set[str] = set()
    unique: list[Conflict] = []
    for conflict in found:
        if conflict.conflict_id in seen:
            continue
        seen.add(conflict.conflict_id)
        unique.append(conflict)
    return tuple(unique)


def unresolved(conflicts: Iterable[Conflict]) -> tuple[Conflict, ...]:
    return tuple(c for c in conflicts if c.status == CONFLICT_UNRESOLVED)
