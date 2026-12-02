"""Deterministic Stage 3 evaluation set and runner.

The dataset is a JSONL file of rule-engine cases.  Each case names the survey,
the question (facts are extracted by the same conservative extractor used at
runtime), the retrieved evidence chunk ids, and the expected three-state
outcome.  No LLM is involved.

Every case declares its own ground-truth status:

* ``source_verified`` - the expectation is anchored in an exact source passage
  and/or the deterministic contract, not in the implementation's output;
* ``requires_sme_review`` - the expectation needs a subject-matter decision
  (for example, what happens exactly at a numeric boundary) and is excluded
  from authoritative accuracy until reviewed.

``fixture_approved_registry`` exists **only** for tests and the evaluation
script: the repository rules are ``candidate`` because no SME approval was
available.  Promoting a copy in memory measures the engine mechanics; it does
not make the rules authoritative in production.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping

from .integration import RuleEngine
from .model import RULE_CONCLUSIVE, RULE_CONFLICT, RULE_UNKNOWN
from .registry import RuleRegistry

CASE_CATEGORIES = frozenset({
    "approved_authority", "candidate_authority", "schema", "source_span",
    "operator", "truth_table", "missing_fact", "ambiguous_fact",
    "contradictory_fact", "numeric_boundary", "decimal", "unit_mismatch",
    "date_anchor", "date_missing_anchor", "exception_satisfied",
    "exception_not_satisfied", "exception_unknown", "exclusion_precedence",
    "exception_conflict", "version_conflict", "companion_document",
    "hash_changed", "missing_evidence", "survey_isolation", "disabled",
    "no_rule_fallback", "stage1_validation", "citation_integrity",
})

REQUIRED_FIELDS = {
    "id", "survey_id", "category", "question", "expected_status",
    "evidence_chunk_ids", "expected_citation_chunk_ids", "reason",
    "source_verified", "requires_sme_review",
}
VALID_STATUSES = {RULE_CONCLUSIVE, RULE_UNKNOWN, RULE_CONFLICT, "NO_RULE"}


class RuleDatasetError(ValueError):
    pass


@dataclass(frozen=True)
class RuleCase:
    id: str
    survey_id: str
    category: str
    question: str
    expected_status: str
    evidence_chunk_ids: tuple[str, ...]
    expected_citation_chunk_ids: tuple[str, ...]
    reason: str
    source_verified: bool
    requires_sme_review: bool
    expected_disposition: str | None = None
    expected_rule_ids: tuple[str, ...] = ()
    expected_missing_facts: tuple[str, ...] = ()
    notes: str = ""

    @property
    def authoritative(self) -> bool:
        """True when the case may count toward authoritative accuracy."""
        return self.source_verified and not self.requires_sme_review


def _fail(lineno: int, message: str) -> RuleDatasetError:
    return RuleDatasetError(f"line {lineno}: {message}")


def load_cases(path: str | Path) -> list[RuleCase]:
    path = Path(path)
    if not path.is_file():
        raise RuleDatasetError(f"dataset not found: {path}")
    cases: list[RuleCase] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        raw = raw.strip()
        if not raw:
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuleDatasetError(f"line {lineno}: invalid JSON: {exc}") from exc
        missing = REQUIRED_FIELDS - record.keys()
        if missing:
            raise _fail(lineno, f"missing {sorted(missing)}")
        if record["category"] not in CASE_CATEGORIES:
            raise _fail(lineno, f"unknown category {record['category']!r}")
        if record["expected_status"] not in VALID_STATUSES:
            raise _fail(
                lineno,
                f"invalid expected_status {record['expected_status']!r}")
        for flag in ("source_verified", "requires_sme_review"):
            if not isinstance(record[flag], bool):
                raise _fail(lineno, f"{flag} must be a boolean")
        if record["id"] in seen:
            raise _fail(lineno, f"duplicate id {record['id']!r}")
        seen.add(record["id"])
        evidence = tuple(record["evidence_chunk_ids"] or ())
        if not evidence:
            raise _fail(lineno, f"{record['id']}: evidence_chunk_ids required")
        expected_citations = tuple(record["expected_citation_chunk_ids"] or ())
        not_retrieved = set(expected_citations) - set(evidence)
        if not_retrieved:
            raise _fail(
                lineno,
                f"{record['id']}: expected citations are not retrieved: "
                f"{sorted(not_retrieved)}")
        reason = str(record.get("reason") or "").strip()
        if not reason:
            raise _fail(lineno, f"{record['id']}: reason is required")
        expected_status = record["expected_status"]
        if expected_status == RULE_CONCLUSIVE:
            if not record.get("expected_disposition"):
                raise _fail(
                    lineno, f"{record['id']}: conclusive case needs a disposition")
            if not record.get("expected_rule_ids"):
                raise _fail(
                    lineno, f"{record['id']}: conclusive case needs rule ids")
            if not expected_citations:
                raise _fail(
                    lineno, f"{record['id']}: conclusive case needs citations")
        elif expected_citations:
            raise _fail(
                lineno,
                f"{record['id']}: a non-conclusive case must not expect citations")
        cases.append(RuleCase(
            id=record["id"],
            survey_id=record["survey_id"],
            category=record["category"],
            question=record["question"].strip(),
            expected_status=expected_status,
            evidence_chunk_ids=evidence,
            expected_citation_chunk_ids=expected_citations,
            reason=reason,
            source_verified=record["source_verified"],
            requires_sme_review=record["requires_sme_review"],
            expected_disposition=record.get("expected_disposition"),
            expected_rule_ids=tuple(record.get("expected_rule_ids") or ()),
            expected_missing_facts=tuple(record.get("expected_missing_facts") or ()),
            notes=str(record.get("notes") or ""),
        ))
    if not cases:
        raise RuleDatasetError(f"dataset is empty: {path}")
    return cases


def fixture_approved_registry(registry: RuleRegistry) -> RuleRegistry:
    """Return an in-memory copy with every candidate marked approved.

    Test/evaluation only.  The repository file still says ``candidate`` and a
    production run loads it as non-authoritative.
    """
    rules = tuple(
        replace(rule, verification=replace(rule.verification, status="approved"))
        if rule.verification.status == "candidate" else rule
        for rule in registry.rules)
    return RuleRegistry(rules, registry.version + ":fixture-approved",
                        registry.issues, registry.source_paths)


def _make_evidence(chunk_lookup, chunk_ids: Iterable[str]):
    lookup = chunk_lookup if callable(chunk_lookup) else chunk_lookup.get
    evidence = []
    for index, chunk_id in enumerate(chunk_ids, start=1):
        chunk = lookup(chunk_id)
        if chunk is None:
            continue
        evidence.append(SimpleNamespace(citation_id=index, chunk=chunk))
    return evidence


def run_case(case: RuleCase, engine: RuleEngine, chunk_lookup) -> dict[str, Any]:
    evidence = _make_evidence(chunk_lookup, case.evidence_chunk_ids)
    evaluation = engine.evaluate(case.question, case.survey_id, evidence)
    status = "NO_RULE" if evaluation is None else evaluation.status
    disposition = None if evaluation is None else evaluation.disposition
    rule_ids = () if evaluation is None else evaluation.rule_ids
    missing = () if evaluation is None else evaluation.missing_facts
    exception_ids = () if evaluation is None else tuple(
        outcome.exception_id for outcome in evaluation.exception_outcomes)
    citations: list[int] = []
    citation_chunks: list[str] = []
    if evaluation is not None and evaluation.conclusive:
        built = engine.answer_sections(evaluation, engine.registry, evidence)
        if built is not None:
            _sections, citations = built
            by_id = {e.citation_id: e.chunk["chunk_id"] for e in evidence}
            citation_chunks = [by_id.get(i, "") for i in citations]
    expected_citations = set(case.expected_citation_chunk_ids)
    actual_citations = set(citation_chunks)
    return {
        "id": case.id,
        "category": case.category,
        "source_verified": case.source_verified,
        "requires_sme_review": case.requires_sme_review,
        "authoritative": case.authoritative,
        "reason": case.reason,
        "status": status,
        "disposition": disposition,
        "rule_ids": list(rule_ids),
        "missing_facts": list(missing),
        "exception_ids": list(exception_ids),
        "citation_ids": citations,
        "citation_chunk_ids": citation_chunks,
        "expected_status": case.expected_status,
        "expected_disposition": case.expected_disposition,
        "expected_rule_ids": list(case.expected_rule_ids),
        "expected_missing_facts": list(case.expected_missing_facts),
        "expected_citation_chunk_ids": list(case.expected_citation_chunk_ids),
        "status_correct": status == case.expected_status,
        "disposition_correct": (
            case.expected_disposition is None
            or disposition == case.expected_disposition),
        "rules_correct": (
            not case.expected_rule_ids
            or set(case.expected_rule_ids).issubset(set(rule_ids))),
        "missing_correct": (
            not case.expected_missing_facts
            or set(case.expected_missing_facts).issubset(set(missing))),
        "citations_correct": actual_citations == expected_citations,
        "citations_are_retrieved": all(
            cid in case.evidence_chunk_ids for cid in citation_chunks),
        "false_authoritative": (
            status == RULE_CONCLUSIVE
            and case.expected_status != RULE_CONCLUSIVE),
    }


def _rate(results: list[dict], predicate) -> float | None:
    if not results:
        return None
    return round(sum(1 for r in results if predicate(r)) / len(results), 4)


def _metrics(results: list[dict]) -> dict[str, Any]:
    return {
        "total": len(results),
        "status_accuracy": _rate(results, lambda r: r["status_correct"]),
        "disposition_accuracy": _rate(
            results, lambda r: r["disposition_correct"]),
        "rule_id_accuracy": _rate(results, lambda r: r["rules_correct"]),
        "missing_fact_accuracy": _rate(results, lambda r: r["missing_correct"]),
        "citation_integrity": _rate(
            results, lambda r: r["citations_are_retrieved"]),
        "citation_expectation_accuracy": _rate(
            results, lambda r: r["citations_correct"]),
        "false_authoritative_conclusions": sum(
            1 for r in results if r["false_authoritative"]),
    }


def evaluate_cases(cases: Iterable[RuleCase], engine: RuleEngine,
                   chunk_lookup) -> dict[str, Any]:
    results = [run_case(case, engine, chunk_lookup) for case in cases]
    total = len(results)
    authoritative = [r for r in results if r["authoritative"]]
    sme_review = [r for r in results if r["requires_sme_review"]]
    by_category: dict[str, dict[str, int]] = {}
    for result in results:
        bucket = by_category.setdefault(
            result["category"], {"total": 0, "status_correct": 0})
        bucket["total"] += 1
        bucket["status_correct"] += int(result["status_correct"])

    conflict = [r for r in results if r["expected_status"] == RULE_CONFLICT]
    exception = [r for r in results if r["exception_ids"]]
    exclusion = [r for r in results
                 if r["expected_disposition"] == "not_covered"]

    report = {
        "total": total,
        "source_verified_cases": sum(
            1 for r in results if r["source_verified"]),
        "sme_review_cases": len(sme_review),
        "authoritative_cases": len(authoritative),
        "all_cases": _metrics(results),
        "authoritative": _metrics(authoritative),
        "conflict_cases": len(conflict),
        "conflict_accuracy": _rate(
            conflict,
            lambda r: r["status_correct"] and r["disposition_correct"]),
        "exception_cases": len(exception),
        "exception_accuracy": _rate(
            exception,
            lambda r: r["status_correct"] and r["disposition_correct"]),
        "exclusion_cases": len(exclusion),
        "exclusion_accuracy": _rate(
            exclusion,
            lambda r: r["status_correct"] and r["disposition_correct"]),
        "by_category": by_category,
        "results": results,
    }
    return report

