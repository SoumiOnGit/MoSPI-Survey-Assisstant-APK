"""Lightweight, deterministic question decomposition for retrieval planning.

Stage 2 needs to know when a question has more than one part, names a
condition, or asks about eligibility/scope/exceptions.  It must do that
without a second LLM call and without inventing intent.  The rules here are
therefore deliberately surface-based and conservative:

* the original question is always the primary query;
* a subquestion is only emitted when an explicit separator (``?``, ``;``,
  ``and what/how/...``, ``also``, ``then``) splits the text into at least two
  content-bearing parts;
* conditions/exceptions/scope are recognised from explicit cue words, not
  inferred from the topic;
* retrieval variants merely append cue vocabulary to the original question so
  a qualifying passage can be reached; they never replace the original.

If no cue is present the corresponding tuple stays empty.  Callers can then
fall back to the original query, which is exactly what Stage 1 did.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Words that carry no topic.  Used only to reject fragments that are too thin
# to be a real subquestion ("and then?").
_STOPWORDS = frozenset("""
a about after all also an and any are as at be been before but by can could
did do does for from had has have how i if in into is it its me might more my
no not of on or our shall should so than that the their them then there these
they this those to was we were what when where which who why will with would
you your
""".split())

_WORD_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")

# Split points for multi-part questions.  "and" only splits when the next word
# starts another question; "and the tenant" must not become a subquestion.
_SPLIT_RE = re.compile(
    r"\?+|;\s*"
    r"|\s+and\s+(?=(?:what|how|when|where|which|who|why|can|should|does|do|is|"
    r"are|must|may|will|would)\b)"
    r"|\s+(?:also|then|after that|additionally)[, ]+",
    re.I,
)

_CONDITION_RE = re.compile(
    r"\b(?:if|when|whenever|provided that|only if|in case|in the event|"
    r"subject to)\b",
    re.I,
)
_CONDITION_CLAUSE_RE = re.compile(
    r"\b(?:if|when|whenever|provided that|only if|in case|in the event|"
    r"subject to)\b[^,.;?]{0,160}",
    re.I,
)

_EXCEPTION_RE = re.compile(
    r"\b(?:except|unless|excluding|excluded|exclusion|other than|"
    r"notwithstanding|not eligible|not covered|does not apply|"
    r"not applicable|waiver|exempt)\b",
    re.I,
)
_EXCEPTION_CLAUSE_RE = re.compile(
    r"\b(?:except|unless|excluding|excluded|exclusion|other than|"
    r"notwithstanding|not eligible|not covered|does not apply|"
    r"not applicable|waiver|exempt)\b[^,.;?]{0,160}",
    re.I,
)

# Scope/eligibility cues.  Deliberately excludes bare topic nouns such as
# "household" or "enterprise": merely mentioning a household is not a scope
# question, and using it as a trigger would expand almost every NHIS query.
_SCOPE_TERM_RE = re.compile(
    r"\b(?:eligible|eligibility|covered|coverage|scope|applies to|"
    r"applicable|outside|included|excluded|rural|urban|in respect of)\b",
    re.I,
)

_CODE_RE = re.compile(
    r"\b(?:q\d+(?:\.\d+)*|schedule\s+\d+(?:\.\d+)*|block\s+\d+[a-z]?|"
    r"nic\s*\d+|item\s+\d+(?:\.\d+)*)\b",
    re.I,
)
_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9&]{1,7}\b")
_QUOTED_RE = re.compile(r'"([^"]{2,60})"')

_QUANTITY_RE = re.compile(
    r"\b(?:"
    r"\d+(?:\.\d+)?(?:\s*%|\s*(?:months?|years?|days?|kg|litres?|"
    r"rupees?|rs\.?))?"
    r"|(?:january|february|march|april|may|june|july|august|september|"
    r"october|november|december)(?:\s+\d{4})?"
    r")(?!\w)",
    re.I,
)

# "How is the major activity determined ...?" must be able to reach the
# manual's own rule paragraph, which is phrased "For determination of the
# major activity ...".  Without this the original wording ranks definition
# and mixed-activity paragraphs first and the operative rule never enters the
# evidence set (measured on ASISSE-05, where section 13.6 was absent from the
# top 15).
_DETERMINATION_RE = re.compile(
    r"\bhow\s+(?:is|are|should|will|do|does|can)\s+(.{3,120}?)\s+"
    r"(?:determined|identified|decided|calculated|derived|computed|"
    r"established|selected|chosen|fixed|worked\s+out|ascertained)\b",
    re.I,
)
# The variant keeps only the head of the topic: appending "of an enterprise"
# pulls the enterprise/establishment definition paragraphs ahead of the rule
# paragraph the question is actually about.
_TOPIC_CUT_RE = re.compile(
    r"\s+(?:of|for|in|on|with|by|to|during|under|per)\b", re.I)


@dataclass(frozen=True)
class QueryVariant:
    """A conservative retrieval variant and the cue class that produced it."""

    text: str
    role: str          # "condition" | "exception" | "scope"


@dataclass(frozen=True)
class PlanQuery:
    """One query the retriever should run, with its plan weight."""

    text: str
    role: str          # "original" | "subquestion" | "condition" | ...
    weight: float


@dataclass(frozen=True)
class QuestionAnalysis:
    question: str
    main_intent: str
    subquestions: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()
    conditions: tuple[str, ...] = ()
    exceptions: tuple[str, ...] = ()
    dates_quantities: tuple[str, ...] = ()
    scope_terms: tuple[str, ...] = ()
    variants: tuple[QueryVariant, ...] = ()

    @property
    def decomposed(self) -> bool:
        return bool(self.subquestions)

    @property
    def has_qualifiers(self) -> bool:
        return bool(self.conditions or self.exceptions or self.scope_terms)


def _normalise(text: str) -> str:
    return " ".join((text or "").split())


def _content_words(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall(text.lower())
            if len(w) > 2 and w not in _STOPWORDS]


def _split_subquestions(question: str) -> tuple[str, ...]:
    """Return explicit sub-questions, or an empty tuple when unsure.

    A part must be at least 12 characters and carry three content words.  A
    fragment that fails that test is dropped rather than guessed at; the
    original question is still the primary query, so nothing is lost.
    """
    parts: list[str] = []
    for raw in _SPLIT_RE.split(question):
        part = _normalise(raw.strip(" ,.;:"))
        if len(part) < 12:
            continue
        if len(_content_words(part)) < 3:
            continue
        if part.lower() == question.lower():
            continue
        if part not in parts:
            parts.append(part)
    # A single part is just the original question with its punctuation
    # stripped; it is not a decomposition.
    if len(parts) < 2:
        return ()
    return tuple(parts[:4])


def _clause_matches(text: str, pattern: re.Pattern[str], limit: int = 3) -> tuple[str, ...]:
    out: list[str] = []
    for match in pattern.finditer(text):
        phrase = _normalise(match.group(0).strip(" ,.;:"))
        if phrase and phrase not in out:
            out.append(phrase[:240])
        if len(out) >= limit:
            break
    return tuple(out)


def _entities(question: str) -> tuple[str, ...]:
    found: list[str] = []
    for regex in (_CODE_RE, _QUOTED_RE, _ACRONYM_RE):
        for match in regex.finditer(question):
            value = (match.group(1) if regex is _QUOTED_RE else match.group(0)).strip()
            if value and value not in found:
                found.append(value)
    return tuple(found[:8])


def _quantities(question: str) -> tuple[str, ...]:
    found: list[str] = []
    for match in _QUANTITY_RE.finditer(question):
        value = _normalise(match.group(0))
        if value and value not in found:
            found.append(value)
    return tuple(found[:8])


def _variants(question: str, conditions: tuple[str, ...],
              exceptions: tuple[str, ...],
              scope_terms: tuple[str, ...]) -> tuple[QueryVariant, ...]:
    """Append corpus-natural qualifier vocabulary to the original question.

    A scope/eligibility question gets exclusion vocabulary even when the user
    never said "exclusion": that is the Stage 2 requirement.  Variants carry a
    low weight in :func:`plan_queries`, so they can surface a qualifying
    passage but cannot outrank a strong direct match.
    """
    out: list[QueryVariant] = []
    seen: set[str] = set()

    def add(text: str, role: str) -> None:
        key = _normalise(text).lower()
        if key in seen:
            return
        seen.add(key)
        out.append(QueryVariant(_normalise(text), role))

    if exceptions:
        add(f"{question} exception exclusion unless except not covered not eligible",
            "exception")
    if scope_terms:
        add(f"{question} eligibility coverage excluded not covered outside coverage",
            "scope")
    if conditions:
        add(f"{question} condition applies only if provided that exception",
            "condition")
    # A "how is X determined" question gets the manual's own phrasing for the
    # rule that decides X; it never replaces the original query.
    match = _DETERMINATION_RE.search(question)
    if match:
        topic = _normalise(match.group(1)).strip(" ,.;:(")
        head = _TOPIC_CUT_RE.split(topic, maxsplit=1)[0].strip(" ,.;:(")
        if head and len(_content_words(head)) >= 1:
            add(f"determination of {head} rule procedure", "determination")
    return tuple(out[:4])


def analyze_question(question: str) -> QuestionAnalysis:
    """Analyse a question without changing it or calling a model.

    ``main_intent`` is always the normalised original question.  The caller
    must keep it as the primary retrieval query; the other fields are optional
    additions.
    """
    original = _normalise(question)
    if not original:
        raise ValueError("empty query")

    subquestions = _split_subquestions(original)
    conditions = _clause_matches(original, _CONDITION_CLAUSE_RE)
    exceptions = _clause_matches(original, _EXCEPTION_CLAUSE_RE)
    scope_terms = tuple(dict.fromkeys(
        m.group(0).lower() for m in _SCOPE_TERM_RE.finditer(original)
    ))

    return QuestionAnalysis(
        question=original,
        main_intent=original,
        subquestions=subquestions,
        entities=_entities(original),
        conditions=conditions,
        exceptions=exceptions,
        dates_quantities=_quantities(original),
        scope_terms=scope_terms,
        variants=_variants(original, conditions, exceptions, scope_terms),
    )


def plan_queries(
    analysis: QuestionAnalysis,
    *,
    variant_weight: float = 0.35,
    max_subquestions: int = 3,
    max_queries: int = 6,
) -> tuple[PlanQuery, ...]:
    """Turn an analysis into weighted retrieval queries, original first."""
    queries: list[PlanQuery] = [
        PlanQuery(analysis.question, "original", 1.0),
    ]
    for subquestion in analysis.subquestions[:max(1, max_subquestions)]:
        queries.append(PlanQuery(subquestion, "subquestion", 0.8))
    for variant in analysis.variants:
        # A "determination of X" variant is a restatement of the question's
        # intent in the manual's own phrasing, not qualifier vocabulary: it
        # must be able to surface the rule paragraph the original wording
        # misses, so it carries subquestion-level weight.
        weight = (max(variant_weight, 0.8) if variant.role == "determination"
                  else max(0.0, min(1.0, variant_weight)))
        queries.append(PlanQuery(variant.text, variant.role, weight))
    return tuple(queries[:max(1, max_queries)])
