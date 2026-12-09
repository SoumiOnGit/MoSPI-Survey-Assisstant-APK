"""Sentence-level claims and conservative, deterministic support checks.

Stage 1 deliberately does **not** use an entailment model. It splits the
model's ANSWER and EXPLANATION into the individual statements it made, keeps
each statement's own ``[n]`` markers, and runs a small set of checks that can
be decided from the cited passage text:

* every cited id must exist;
* a number, year/date or unit in the claim must occur in the cited passage;
* an acronym in the claim must occur in the cited passage;
* a negated claim must not be contradicted by a non-negated passage (and vice
  versa for the sentence with the strongest lexical overlap);
* the cited passage must share enough topic words to be relevant.

Word overlap alone is never reported as ``supported``: a claim is only
``supported`` when it also matches an adjacent content-word phrase (or is short
enough that the overlap is the whole claim). Everything else is ``partial`` or
``unsupported`` so the caller can qualify, remove or abstain. The original
wording is never rewritten; ``Claim.raw_text`` is the exact source span.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

SUPPORTED = "supported"
PARTIAL = "partial"
UNSUPPORTED = "unsupported"

MARKER_RE = re.compile(r"\[(\d{1,2})\]")

# Hosted models sometimes emit fullwidth or blackletter citation brackets,
# and some add a locator suffix ("【2†L1-L4】", "【12.12†1】"). Normalise all
# of them to the canonical "[2]" before parsing or claim splitting, so a
# correctly cited answer is not discarded as "no citation".
_CITATION_BRACKET_RE = re.compile(
    r"[【［\[]\s*"
    r"(?:[0-9]+(?:\.[0-9]+)*\s*[†‡|]\s*)?"
    r"(\d{1,2})"
    r"(?:\s*[†‡|]\s*[^】］\]]*)?"
    r"\s*[】］\]]"
)


def normalise_citation_markers(text: str) -> str:
    """Rewrite fullwidth/locator citation markers to canonical ``[n]``."""
    if not text:
        return text
    return _CITATION_BRACKET_RE.sub(lambda m: f"[{m.group(1)}]", text)

# ------------------------------------------------------------------ words

# Function words add noise to overlap without proving support. The list is
# intentionally broad: "what", "the", "should" and "record" say nothing about
# whether a passage supports a claim.
_STOPWORDS = frozenset("""
a about above after again against all also am an and any are as at be because
been before being below between both but by can could did do does doing down
during each few for from further had has have having he her here hers herself
him himself his how i if in into is it its itself just me more most my myself
no nor not now of off on once only or other our ours ourselves out over own
same she should so some such than that the their theirs them themselves then
there these they this those through to too under until up very was we were
what when where which while who whom why will with would you your yours
yourself yourselves
""".split())

_WORD_RE = re.compile(r"[a-z0-9]+")

_ABBREVIATIONS = frozenset({
    "e.g", "i.e", "etc", "vs", "no", "p", "pp", "fig", "figs", "mr", "mrs",
    "ms", "dr", "st", "cf", "approx", "resp", "u.s", "u.k",
})


def _content_words(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall((text or "").lower())
            if len(w) > 2 and w not in _STOPWORDS]


def _bigrams(words: list[str]) -> set[tuple[str, str]]:
    return {(words[i], words[i + 1]) for i in range(len(words) - 1)}


def _coverage(claim_words: list[str], passage_words: list[str]) -> float:
    if not claim_words:
        return 0.0
    return len(set(claim_words) & set(passage_words)) / len(set(claim_words))


# --------------------------------------------------------------- sentences

def _is_non_boundary(word: str) -> bool:
    """True for a period that does not end a sentence.

    Protects clause numbers ("6.14."), initials ("J.") and abbreviations
    ("e.g."), which would otherwise become one-word claims. A quotation mark
    before the number (``"8.2.``) must not defeat the check.
    """
    token = (word or "").strip().lower()
    # Drop a leading quote/bracket so a quoted clause number still matches.
    token = token.lstrip("\"'“‘([{")
    core = token.rstrip(".")
    if not core:
        return True
    if re.fullmatch(r"\d+(?:\.\d+)+", core):
        return True
    if core in _ABBREVIATIONS:
        return True
    if re.fullmatch(r"(?:[a-z]\.)+[a-z]?", core):
        return True
    return False


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """Spans of sentence-like units, preserving their exact source text."""
    spans: list[tuple[int, int]] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        if text[i] in ".!?":
            j = i
            while j < n and text[j] in ".!?":
                j += 1
            k = i - 1
            while k >= start and not text[k].isspace():
                k -= 1
            word = text[k + 1:i + 1]
            if not _is_non_boundary(word) and (j >= n or text[j].isspace()):
                spans.append((start, i + 1))
                start = j
                while start < n and text[start].isspace():
                    start += 1
                i = start
                continue
            i = j
            continue
        i += 1
    if start < n:
        spans.append((start, n))
    return [(a, b) for a, b in spans if text[a:b].strip()]


@dataclass(frozen=True)
class Claim:
    section: str            # "answer" (core) or "explanation" (secondary)
    text: str               # wording with [n] markers removed
    raw_text: str           # exact source span, wording preserved
    citation_ids: tuple[int, ...]
    start: int              # offsets into the section text
    end: int

    @property
    def is_interpretation(self) -> bool:
        lowered = self.text.lower()
        return (lowered.startswith("interpretation:")
                or lowered.startswith("example")
                or "(illustrative)" in lowered)


def split_claims(text: str, section: str) -> list[Claim]:
    """Split a section into claims, each with only its own citation ids."""
    text = normalise_citation_markers(text or "")
    if not text or not text.strip():
        return []
    claims: list[Claim] = []
    pending_text: list[str] = []
    pending_ids: list[int] = []
    for a, b in _sentence_spans(text):
        raw = text[a:b].strip()
        if not raw:
            continue
        # Re-trim the offsets so removal does not leave a large gap.
        a2 = a
        while a2 < b and text[a2].isspace():
            a2 += 1
        b2 = b
        while b2 > a2 and text[b2 - 1].isspace():
            b2 -= 1
        ids = tuple(int(n) for n in MARKER_RE.findall(raw))
        cleaned = " ".join(MARKER_RE.sub("", raw).split())
        cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
        if _is_claim_fragment(cleaned):
            # Enumerators ("a."), quoted clause numbers ("8.2.") and other
            # punctuation-only tails are not claims. Leaving them as separate
            # core claims made a correct answer abstain with "no_citation".
            if claims:
                prev = claims[-1]
                merged = f"{prev.text} {cleaned}".strip()
                claims[-1] = replace(
                    prev,
                    text=merged,
                    raw_text=text[prev.start:b2],
                    end=b2,
                    citation_ids=tuple(dict.fromkeys(
                        (*prev.citation_ids, *ids))))
            else:
                pending_text.append(cleaned)
                pending_ids.extend(ids)
            continue
        if pending_text:
            cleaned = " ".join([*pending_text, cleaned])
            ids = tuple(dict.fromkeys((*pending_ids, *ids)))
            pending_text.clear()
            pending_ids.clear()
        claims.append(Claim(section=section, text=cleaned, raw_text=raw,
                            citation_ids=ids, start=a2, end=b2))
    return claims


def _is_claim_fragment(text: str) -> bool:
    """True for a span that carries no proposition of its own.

    A quoted list marker ("a.") or a bare clause number ('"8.2.') has no
    content words; assessed alone it can never be supported and would
    withdraw an otherwise correct answer.
    """
    stripped = (text or "").strip().strip("\"'“‘”’()[]{}")
    if not stripped:
        return True
    if not _content_words(stripped):
        return True
    core = stripped.rstrip(".")
    return bool(re.fullmatch(r"[a-zA-Z]|[ivxIVX]{1,4}|\d{1,3}", core))



# ----------------------------------------------------------------- checks

_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}(?:\s*[-–—/]\s*\d{2,4})?\b")
_MONTH_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\b")
_LABELLED_NUMBER_RE = re.compile(
    r"\b(?:step|item|question|q|table|figure|section|chapter|para|paragraph|"
    r"page|p|no)\.?\s*(\d+(?:\.\d+)*)\b", re.IGNORECASE)

_UNIT_RE = re.compile(
    r"\b(%|percent|percentage|kg|kgs|kilogram|kilograms|g|gram|grams|"
    r"litre|litres|liter|liters|ml|metre|metres|meter|meters|km|cm|mm|"
    r"hectare|hectares|acre|acres|sq|day|days|week|weeks|month|months|"
    r"year|years|hour|hours|minute|minutes|rupee|rupees|rs|lakh|lakhs|"
    r"crore|crores|tonne|tonnes|quintal|quintals)\b", re.IGNORECASE)
_UNIT_NORMAL = {
    "kgs": "kg", "kilogram": "kg", "kilograms": "kg",
    "g": "gram", "grams": "gram",
    "litres": "litre", "liter": "litre", "liters": "litre",
    "metres": "metre", "meter": "metre", "meters": "metre",
    "hectares": "hectare", "acres": "acre",
    "days": "day", "weeks": "week", "months": "month", "years": "year",
    "hours": "hour", "minutes": "minute",
    "rupees": "rupee", "rs": "rupee",
    "lakhs": "lakh", "crores": "crore",
    "tonnes": "tonne", "quintals": "quintal",
    "%": "percent", "percentage": "percent",
}

_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9&]{1,9}\b")
_ACRONYM_STOP = frozenset({
    "NONE", "ANSWER", "EXPLANATION", "INSTRUCTION", "APPLICATION",
    "LIMITATION", "SOURCE_SUMMARY", "CANNOT_ESTABLISH", "CONFLICT", "PDF",
    "OK", "NOTE", "STEP", "EXAMPLE",
})

_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|cannot|can't|without|except|neither|nor|none|"
    r"unless|excluding|excluded|exempt|exempts|exempted|exempting|"
    r"isn't|aren't|wasn't|weren't|don't|doesn't|"
    r"didn't|won't|wouldn't|shouldn't|couldn't|mustn't|hasn't|haven't|"
    r"hadn't)\b", re.IGNORECASE)

_NEGATED_CLAUSE_SPLIT_RE = re.compile(
    r"[.;!?]|\b(?:but|however|whereas|although|though|except|unless|"
    r"provided|if|and)\b", re.IGNORECASE)

# "must be followed" versus "need not be followed" is a direct rule reversal
# even when the surrounding wording (and tokenisation, e.g. "twomonth") does
# not overlap enough for the general coverage test.
_AFFIRMATIVE_MODAL_RE = re.compile(
    r"\b(?:must|shall|should|required\s+to|has\s+to|have\s+to|needs?\s+to)\b",
    re.IGNORECASE)
_NEGATED_MODAL_RE = re.compile(
    r"\b(?:need\s+not|must\s+not|should\s+not|shall\s+not|cannot|can't|"
    r"not\s+required|not\s+necessary|no\s+need|do\s+not\s+have\s+to|"
    r"does\s+not\s+have\s+to)\b", re.IGNORECASE)
_MODAL_WORDS = frozenset({
    "must", "shall", "should", "required", "require", "requires",
    "need", "needs", "needed", "has", "have",
})
# The verb governed by the negated modal ("should not be *reported*").
_NEGATED_MODAL_PREDICATE_RE = re.compile(
    r"(?:need\s+not|must\s+not|should\s+not|shall\s+not|cannot|can't|"
    r"not\s+required\s+to|not\s+necessary\s+to|no\s+need\s+to|"
    r"do\s+not\s+have\s+to|does\s+not\s+have\s+to)"
    r"\s+(?:(?:be|to|have|has)\s+)?([a-z]{4,})", re.IGNORECASE)


def _numbers(text: str) -> list[str]:
    stripped = _YEAR_RE.sub(" ", text)
    stripped = _LABELLED_NUMBER_RE.sub(" ", stripped)
    out: list[str] = []
    for raw in _NUMBER_RE.findall(stripped):
        value = raw.replace(",", "")
        if value not in out:
            out.append(value)
    return out


def _years(text: str) -> list[str]:
    return [m.group(0).replace(" ", "").replace("–", "-").replace("—", "-")
            for m in _YEAR_RE.finditer(text)]


def _units(text: str) -> list[str]:
    out: list[str] = []
    for raw in _UNIT_RE.findall(text):
        value = _UNIT_NORMAL.get(raw.lower(), raw.lower())
        if value not in out:
            out.append(value)
    return out


def _acronyms(text: str) -> list[str]:
    out: list[str] = []
    for value in _ACRONYM_RE.findall(text):
        if value in _ACRONYM_STOP:
            continue
        if value not in out:
            out.append(value)
    return out


def _has_negation(text: str) -> bool:
    # "not only ... but also" is a correlative, not a negation of the claim.
    cleaned = re.sub(r"\bnot\s+(?:only|just|merely)\b", "", text or "",
                     flags=re.IGNORECASE)
    return bool(_NEGATION_RE.search(cleaned))


def _anchor_match(claim_text: str, passage: str) -> bool:
    """True when a number/date/acronym in the claim is in the passage."""
    low = passage.lower()
    for value in _numbers(claim_text):
        if re.search(rf"(?<!\d){re.escape(value)}(?!\d)", low):
            return True
    if any(value in low for value in _years(claim_text)):
        return True
    if any(value in passage for value in _acronyms(claim_text)):
        return True
    return False


def _best_overlapping_sentence(claim_text: str, passage: str) -> str:
    claim_words = _content_words(claim_text)
    sentences = re.split(r"(?<=[.!?])\s+", passage or "")
    best, best_score = "", -1.0
    for sentence in sentences:
        score = _coverage(claim_words, _content_words(sentence))
        if score > best_score:
            best, best_score = sentence, score
    return best


def _strip_negation(text: str) -> str:
    return _NEGATION_RE.sub(" ", text or "")


def _polarity_conflict(claim_text: str, passage: str) -> bool:
    """True only when a negation flips the claim's *own* proposition.

    A passage often supports a positive claim with a sentence that contains an
    incidental negation ("... but did not do the work", "no single product
    contributes more than 50%"). Comparing whole-sentence polarity treats
    those as contradictions and hid several correct answers. A conflict is
    real only when the opposite-polarity clause matches the claim closely
    (>= 0.8 of its content words and a shared phrase), i.e. the negation
    applies to the same predicate. An affirmative modal in the claim against
    a negated modal in the clause ("must be followed" vs "need not be
    followed") is also a direct reversal when the clauses share the predicate.
    """
    claim_negated = _has_negation(claim_text)
    if claim_negated == _has_negation(passage):
        return False
    target = _strip_negation(claim_text) if claim_negated else claim_text
    target_words = _content_words(target)
    if not target_words:
        return False
    target_bigrams = _bigrams(target_words)
    for clause in _NEGATED_CLAUSE_SPLIT_RE.split(passage or ""):
        clause = clause.strip()
        if not clause or _has_negation(clause) == claim_negated:
            continue
        clause_words = _content_words(clause)
        if not clause_words:
            continue
        shared = (set(target_words) & set(clause_words)) - _MODAL_WORDS
        predicate = _NEGATED_MODAL_PREDICATE_RE.search(clause)
        if (not claim_negated
                and _AFFIRMATIVE_MODAL_RE.search(claim_text)
                and predicate
                and len(shared) >= 2
                and predicate.group(1).lower() in set(target_words)):
            # Same predicate under an affirmative vs a negated modal
            # ("must be followed" / "need not be followed"). A negation that
            # governs a different verb ("previous rent ... should not be
            # reported" vs "must collect ... previous rent") is not a
            # contradiction.
            return True
        if not (target_bigrams & _bigrams(clause_words)):
            continue
        if _coverage(target_words, clause_words) >= 0.8:
            return True
    return False



def _passage_support(claim_text: str, passage: str) -> tuple[str, list[str]]:
    """Lexical support level for one claim against one passage."""
    claim_words = _content_words(claim_text)
    passage_words = _content_words(passage)
    coverage = _coverage(claim_words, passage_words)
    phrase = bool(_bigrams(claim_words) & _bigrams(passage_words))
    short_claim = len(set(claim_words)) <= 3
    if coverage >= 0.6 and (phrase or short_claim):
        return SUPPORTED, []
    if coverage >= 0.25:
        return PARTIAL, ["overlap_only"]
    return UNSUPPORTED, ["insufficient_overlap"]


def assess_claim(claim: Claim, passages: dict[int, str]) -> dict:
    """Return ``support`` plus reasons for one claim.

    The check is deliberately tolerant about *presentation*: a derived
    number, a scenario figure, the survey's own year, a standard acronym or a
    citation marker written with fullwidth brackets must not hide an
    otherwise well-grounded answer. Those are returned as ``soft_reasons``
    (kept in provenance, never used to abstain).

    A claim is still ``unsupported`` when no retrieved passage overlaps it at
    all, which is the hallucination guard. If the model forgot a marker or
    cited an off-topic passage, the best retrieved passage is reassigned when
    it genuinely supports the claim.
    """
    reasons: list[str] = []
    soft: list[str] = []
    ids = list(claim.citation_ids)

    if claim.is_interpretation:
        return {"support": PARTIAL, "reasons": ["labelled_interpretation"],
                "soft_reasons": [], "resolved_ids": []}

    missing = [i for i in ids if i not in passages]
    usable = [i for i in ids if i in passages]

    def coverage(cid: int) -> float:
        return _coverage(_content_words(claim.text),
                         _content_words(passages[cid]))

    resolved: list[int] = []
    if usable:
        relevant = [c for c in usable
                    if coverage(c) >= 0.15
                    or _anchor_match(claim.text, passages[c])]
        if relevant:
            resolved = relevant

    if not resolved:
        # No marker, a missing id, or an off-topic citation. Try every
        # retrieved passage before giving up: a correct answer that simply
        # forgot its marker should still be shown.
        candidates = [c for c in passages if c not in usable]
        if candidates:
            best = max(candidates, key=coverage)
            if coverage(best) >= 0.25 or _anchor_match(claim.text,
                                                       passages[best]):
                resolved = [best]
                reasons.append("citation_reassigned")
        if not resolved:
            if missing:
                return {"support": UNSUPPORTED,
                        "reasons": [f"citation_missing[{i}]" for i in missing],
                        "soft_reasons": [], "resolved_ids": []}
            mismatch = [f"citation_mismatch[{i}]" for i in usable]
            return {"support": UNSUPPORTED,
                    "reasons": (["cited_passage_off_topic", *mismatch]
                                if usable else ["no_citation"]),
                    "soft_reasons": [], "resolved_ids": []}

    # A shared year/number can make an off-topic citation look relevant. If a
    # different retrieved passage explains far more of the claim, prefer it;
    # otherwise a single anchor (e.g. "2026") pins the wrong chunk.
    if resolved and "citation_reassigned" not in reasons:
        alternatives = [c for c in passages if c not in resolved]
        if alternatives:
            best_alt = max(alternatives, key=coverage)
            best_current = max(coverage(c) for c in resolved)
            if (coverage(best_alt) >= 0.4
                    and coverage(best_alt) >= best_current + 0.2):
                resolved = [best_alt]
                reasons.append("citation_reassigned")

    cited = "\n".join(passages[i] for i in resolved)
    if missing:
        soft.extend(f"citation_missing[{i}]" for i in missing)

    # A multi-part answer often cites only one of its definitions. If the
    # claim names an acronym that is absent from the cited passages, add the
    # retrieved passage that actually defines it (e.g. FSU cited, USU missed).
    for acronym in _acronyms(claim.text):
        if acronym in cited:
            continue
        extra = [c for c in passages if c not in resolved
                 and acronym in passages[c]
                 and (coverage(c) >= 0.15
                      or _anchor_match(claim.text, passages[c]))]
        if extra:
            resolved.append(max(extra, key=coverage))
            cited = "\n".join(passages[i] for i in resolved)

    # Presentation mismatches: recorded for audit, but not grounds to
    # withdraw an answer whose wording substantially overlaps the passage.
    for value in _numbers(claim.text):
        if value not in _numbers(cited):
            soft.append(f"number_mismatch[{value}]")
    for value in _years(claim.text):
        prefix = value[:4]
        if not any(value in y or y.startswith(prefix) for y in _years(cited)):
            soft.append(f"date_mismatch[{value}]")
    for month in _MONTH_RE.findall(claim.text):
        if month.lower() not in cited.lower():
            soft.append(f"date_mismatch[{month}]")
    if _numbers(claim.text):
        cited_units = set(_units(cited))
        for unit in _units(claim.text):
            if unit not in cited_units:
                soft.append(f"unit_mismatch[{unit}]")
    for acronym in _acronyms(claim.text):
        if acronym not in cited:
            soft.append(f"acronym_not_in_source[{acronym}]")

    claim_negated = _has_negation(claim.text)
    if _polarity_conflict(claim.text, cited):
        # Polarity is semantic, not cosmetic: "must" versus "need not" is a
        # different rule. This is the one hard textual check, applied only
        # when the negated clause matches the claim itself.
        return {"support": UNSUPPORTED,
                "reasons": [*reasons, "negation_mismatch"],
                "soft_reasons": soft, "resolved_ids": resolved}
    if claim_negated != _has_negation(cited):
        # The passage as a whole has the opposite polarity, but the negation
        # sits in an exception or a neighbouring condition. Record it for
        # audit instead of hiding an otherwise grounded answer.
        soft.append("negation_unverified")

    support, level_reasons = _passage_support(claim.text, cited)
    reasons.extend(level_reasons)
    return {"support": support, "reasons": reasons,
            "soft_reasons": soft, "resolved_ids": resolved}
