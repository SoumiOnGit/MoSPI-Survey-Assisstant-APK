"""Feature-flagged integration between the rule engine and the RAG pipeline.

The engine is a pure layer: it is given already-retrieved evidence, selects
**approved** rules for the selected survey, extracts facts from the question,
and returns a three-state :class:`RuleEvaluation`.  ``None`` means "no
applicable approved rule" and the caller must continue with the existing RAG
path.

The engine never creates a citation.  A deterministic answer quotes a source
span that is already present in the retrieved evidence, and returns only the
citation ids of those passages.  The pipeline still runs Stage 1 validation
over the generated sections.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Iterable, Mapping, Sequence

from .conflicts import detect_conflicts, unresolved
from .evaluator import evaluate_rules
from .facts import FactSet, extract_facts
from .model import (
    CONFLICT_UNRESOLVED,
    RULE_CONCLUSIVE,
    RULE_CONFLICT,
    RULE_UNKNOWN,
    ConditionOutcome,
    Conflict,
    ExceptionOutcome,
    Rule,
    RuleEvaluation,
)
from .registry import RuleRegistry


def _chunk_of(item: Any) -> Mapping[str, Any] | None:
    chunk = getattr(item, "chunk", item)
    return chunk if isinstance(chunk, Mapping) else None


def _chunk_id(item: Any) -> str | None:
    chunk = _chunk_of(item)
    if chunk is not None:
        value = chunk.get("chunk_id")
        return str(value) if value else None
    value = getattr(item, "chunk_id", None)
    return str(value) if value else None


_TOPIC_STOPWORDS = frozenset("""
a about above after all also an and any are as at be been before being but by
can could did do does for from had has have how if in into is it its may me might
more my no not of on or our shall should so some than that the their them then
there these they this those to was we were what when where which who why will
with would you your item items passage question rule rules section survey text
apply applies applicable covered coverage document manual
""".split())
_WORD_RE = re.compile(r"[a-z0-9]+")


def _topic_terms(rule: Rule) -> set[str]:
    parts = [rule.title]
    if rule.proposition is not None:
        parts.extend((rule.proposition.subject, rule.proposition.predicate,
                      rule.proposition.object, rule.proposition.scope or ""))
    for schema in rule.fact_schema:
        parts.extend(schema.key.split("_"))
    words = _WORD_RE.findall(" ".join(parts).lower())
    return {w for w in words if len(w) > 2 and w not in _TOPIC_STOPWORDS}


def _topic_match(rule: Rule, question: str) -> bool:
    """Require an explicit topical word shared with the rule.

    A retrieved passage is not evidence that *this question* is about the rule.
    Without this gate any question that happens to retrieve a rule passage
    would abstain on a missing fact instead of reaching the normal RAG path.
    """
    words = {w for w in _WORD_RE.findall((question or "").lower())
             if len(w) > 2 and w not in _TOPIC_STOPWORDS}
    return bool(words & _topic_terms(rule))


def _merge(evaluations: Sequence[RuleEvaluation], status: str,
           disposition: str, reasons: tuple[str, ...],
           conflicts: tuple[Conflict, ...] = (),
           registry_version: str | None = None) -> RuleEvaluation:
    rule_ids: list[str] = []
    conditions: list[ConditionOutcome] = []
    exceptions: list[ExceptionOutcome] = []
    missing: list[str] = []
    chunks: list[str] = []
    facts: list[str] = []
    rule_details: list[dict] = []
    source_spans: list[dict] = []
    fact_details: list[dict] = []
    seen_rules: set[str] = set()
    seen_spans: set[tuple] = set()
    seen_facts: set[str] = set()
    for evaluation in evaluations:
        for rule_id in evaluation.rule_ids:
            if rule_id not in rule_ids:
                rule_ids.append(rule_id)
        for detail in evaluation.rule_details:
            rule_id = str(detail.get("rule_id"))
            if rule_id not in seen_rules:
                seen_rules.add(rule_id)
                rule_details.append(dict(detail))
        for span in evaluation.source_spans:
            key = (span.get("span_id"), span.get("chunk_id"),
                   span.get("char_start"), span.get("char_end"))
            if key not in seen_spans:
                seen_spans.add(key)
                source_spans.append(dict(span))
        for detail in evaluation.fact_details:
            key = str(detail.get("key"))
            if key not in seen_facts:
                seen_facts.add(key)
                fact_details.append(dict(detail))
        conditions.extend(evaluation.condition_outcomes)
        exceptions.extend(evaluation.exception_outcomes)
        for key in evaluation.missing_facts:
            if key not in missing:
                missing.append(key)
        for chunk in evaluation.source_chunk_ids:
            if chunk not in chunks:
                chunks.append(chunk)
        for key in evaluation.facts_used:
            if key not in facts:
                facts.append(key)
    return RuleEvaluation(
        status=status,
        disposition=disposition,
        rule_ids=tuple(rule_ids),
        condition_outcomes=tuple(conditions),
        exception_outcomes=tuple(exceptions),
        missing_facts=tuple(missing),
        conflicts=conflicts,
        source_chunk_ids=tuple(chunks),
        reasons=reasons,
        registry_version=registry_version,
        facts_used=tuple(facts),
        rule_details=tuple(rule_details),
        source_spans=tuple(source_spans),
        fact_details=tuple(fact_details),
    )


def _mark_quote(quote: str, marker: str) -> str:
    """Attach the citation marker to every sentence of a multi-sentence quote.

    Stage 1 splits an ANSWER into sentences and requires every core claim to
    carry its own marker.  The marker goes *before* the sentence's terminal
    punctuation: Stage 1 assigns a trailing marker to the following sentence,
    which would leave the quoted sentence uncited and create an empty claim.
    """
    try:
        from ..generation.claims import split_claims
        claims = split_claims(quote, "answer")
    except Exception:            # pragma: no cover - fallback is conservative
        claims = []
    if not claims:
        return f"{quote} {marker}"
    marked: list[str] = []
    for claim in claims:
        raw = claim.raw_text.rstrip()
        if raw and raw[-1] in ".!?":
            marked.append(f"{raw[:-1]} {marker}{raw[-1]}")
        else:
            marked.append(f"{raw} {marker}")
    return " ".join(marked)


class RuleEngine:
    """Request-time rule selection and evaluation."""

    def __init__(self, registry: RuleRegistry, chunk_lookup=None,
                 *, approved_only: bool = True):
        self.registry = registry
        self.chunk_lookup = chunk_lookup
        self.approved_only = approved_only

    @property
    def version(self) -> str:
        return self.registry.version

    def _eligible(self, survey_id: str | None,
                  available_chunks: set[str], question: str) -> list[Rule]:
        rules = self.registry.for_survey(survey_id,
                                         approved_only=self.approved_only)
        eligible: list[Rule] = []
        for rule in rules:
            if not rule.source_chunk_ids:
                continue
            # A registry entry may not conclude from a passage that was not
            # retrieved for this question.
            if not set(rule.source_chunk_ids).issubset(available_chunks):
                continue
            if not self._applicability_ok(rule, survey_id):
                continue
            if not _topic_match(rule, question):
                continue
            eligible.append(rule)
        return eligible

    @staticmethod
    def _applicability_ok(rule: Rule, survey_id: str | None) -> bool:
        if not survey_id or rule.survey_id != survey_id:
            return False
        for item in rule.applicability:
            if item.kind == "survey" and item.value != survey_id:
                return False
        return True

    def _facts(self, question: str, rules: Sequence[Rule]) -> FactSet:
        schema = [s for rule in rules for s in rule.fact_schema]
        entities: tuple[str, ...] = ()
        try:
            from ..retrieval.question_analysis import analyze_question
            entities = analyze_question(question).entities
        except Exception:            # pragma: no cover - analysis is optional
            entities = ()
        return extract_facts(question, schema, entities).facts

    def evaluate(self, question: str, survey_id: str | None,
                 evidence: Iterable[Any]) -> RuleEvaluation | None:
        """Return a rule decision or ``None`` when no approved rule applies."""
        available = {cid for cid in (_chunk_id(e) for e in evidence) if cid}
        rules = self._eligible(survey_id, available, question)
        if not rules:
            return None
        facts = self._facts(question, rules)
        evaluations = evaluate_rules(rules, facts)
        conflicts = detect_conflicts(rules, evaluations)
        if conflicts:
            status = (RULE_CONFLICT if unresolved(conflicts)
                      else RULE_CONCLUSIVE)
            disposition = ("conflict" if status == RULE_CONFLICT
                           else "rule_applies")
            return _merge(
                evaluations, status, disposition,
                ("rule_conflict",) if status == RULE_CONFLICT
                else ("conflict_resolved",),
                conflicts=conflicts, registry_version=self.registry.version)

        conclusive = [e for e in evaluations if e.status == RULE_CONCLUSIVE]
        if conclusive:
            dispositions = {e.disposition for e in conclusive}
            if len(dispositions) > 1:
                conflict = Conflict(
                    conflict_id="rule-selection:ambiguous-disposition",
                    type="ambiguous_reference",
                    rule_ids=tuple(e.rule_ids[0] for e in conclusive),
                    sides=tuple(
                        {"rule_id": e.rule_ids[0], "disposition": e.disposition}
                        for e in conclusive),
                    status=CONFLICT_UNRESOLVED,
                    resolution=("Several approved rules apply with different "
                                "dispositions and no declared precedence."),
                )
                return _merge(evaluations, RULE_CONFLICT, "conflict",
                              ("ambiguous_disposition",),
                              conflicts=(conflict,),
                              registry_version=self.registry.version)
            disposition = conclusive[0].disposition
            return replace(
                _merge(conclusive, RULE_CONCLUSIVE, disposition,
                       ("rule_conclusive",),
                       registry_version=self.registry.version),
                latency_ms=sum(e.latency_ms for e in conclusive))

        unknown = [e for e in evaluations if e.status == RULE_UNKNOWN]
        if unknown:
            return _merge(unknown, RULE_UNKNOWN, "unknown",
                          ("rule_unknown",),
                          registry_version=self.registry.version)
        return None

    # ---------------------------------------------------------- answer text

    def answer_sections(self, evaluation: RuleEvaluation,
                        registry: RuleRegistry,
                        evidence: Iterable[Any]) -> tuple[dict, list[int]] | None:
        """Build deterministic sections and citation ids from retrieved spans.

        The quoted text is the exact source slice of an already-retrieved
        passage.  No citation is manufactured: if no source passage is in the
        current evidence, ``None`` is returned.
        """
        if not evaluation.conclusive or not evaluation.rule_ids:
            return None
        by_chunk = {}
        for item in evidence:
            chunk = _chunk_of(item)
            cid = _chunk_id(item)
            if chunk is not None and cid is not None:
                by_chunk[cid] = (item, chunk)
        citations: list[int] = []
        quotes: list[str] = []
        for rule_id in evaluation.rule_ids:
            rule = registry.by_id(rule_id)
            if rule is None:
                continue
            for span in rule.source_spans:
                pair = by_chunk.get(span.chunk_id)
                if pair is None:
                    continue
                item, chunk = pair
                citation_id = getattr(item, "citation_id", None)
                if citation_id is None:
                    continue
                body = str(chunk.get("body") or "")
                quote = (span.source_text
                         if span.source_text is not None
                         else body[span.char_start:span.char_end])
                quote = " ".join(quote.split())
                if not quote:
                    continue
                if citation_id not in citations:
                    citations.append(citation_id)
                if quote not in quotes:
                    quotes.append(quote)
        if not citations or not quotes:
            return None
        quote = quotes[0]
        primary = f"[{citations[0]}]"
        disposition = evaluation.disposition
        sections = {
            "situation": _mark_quote(quote, primary),
            "instruction": f"{quote} {primary}",
            "application": (
                "Interpretation: on the explicitly stated facts the "
                f"deterministic rule disposition is {disposition} {primary}."),
            "source_summary": "",
            "limitation": (
                "This answer is a deterministic rule evaluation, not a "
                "generative interpretation. It uses only explicitly stated "
                "facts; confirm the disposition against the cited passage."),
        }
        return sections, citations
