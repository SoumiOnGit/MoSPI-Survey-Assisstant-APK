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
from dataclasses import dataclass

SUPPORTED = "supported"
PARTIAL = "partial"
UNSUPPORTED = "unsupported"

MARKER_RE = re.compile(r"\[(\d{1,2})\]")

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
    ("e.g."), which would otherwise become one-word claims.
    """
    token = (word or "").strip().lower()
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
    if not text or not text.strip():
        return []
    claims: list[Claim] = []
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
        claims.append(Claim(section=section, text=cleaned, raw_text=raw,
                            citation_ids=ids, start=a2, end=b2))
    return claims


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
    r"unless|excluding|excluded|isn't|aren't|wasn't|weren't|don't|doesn't|"
    r"didn't|won't|wouldn't|shouldn't|couldn't|mustn't|hasn't|haven't|"
    r"hadn't)\b", re.IGNORECASE)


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
    return bool(_NEGATION_RE.search(text or ""))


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


def assess_claim(claim: Claim, passages: dict[int, str]) -> dict:
    """Return ``support`` plus human-readable reasons for one claim.

    ``passages`` maps citation id -> cited passage body. A missing id is a
    hard failure: the answer cites something that does not exist.
    """
    reasons: list[str] = []
    ids = list(claim.citation_ids)

    if not ids:
        if claim.is_interpretation:
            return {"support": PARTIAL, "reasons": ["labelled_interpretation"]}
        return {"support": UNSUPPORTED, "reasons": ["no_citation"]}

    missing = [i for i in ids if i not in passages]
    if missing:
        return {"support": UNSUPPORTED,
                "reasons": [f"citation_missing[{i}]" for i in missing]}

    cited = "\n".join(passages[i] for i in ids)
    if claim.is_interpretation:
        return {"support": PARTIAL, "reasons": ["labelled_interpretation"]}

    # ------------------------------------------------------- hard mismatches
    hard: list[str] = []
    for value in _numbers(claim.text):
        if value not in _numbers(cited):
            hard.append(f"number_mismatch[{value}]")
    for value in _years(claim.text):
        prefix = value[:4]
        cited_years = _years(cited)
        if not any(value in y or y.startswith(prefix) for y in cited_years):
            hard.append(f"date_mismatch[{value}]")
    for month in _MONTH_RE.findall(claim.text):
        if month.lower() not in cited.lower():
            hard.append(f"date_mismatch[{month}]")
    if _numbers(claim.text):
        cited_units = set(_units(cited))
        for unit in _units(claim.text):
            if unit not in cited_units:
                hard.append(f"unit_mismatch[{unit}]")
    for acronym in _acronyms(claim.text):
        if acronym not in cited:
            hard.append(f"acronym_not_in_source[{acronym}]")

    if _has_negation(claim.text) and not _has_negation(cited):
        hard.append("negation_mismatch")
    elif not _has_negation(claim.text):
        best = _best_overlapping_sentence(claim.text, cited)
        if (_has_negation(best)
                and _coverage(_content_words(claim.text),
                              _content_words(best)) >= 0.5):
            hard.append("negation_mismatch")

    # ---------------------------------------------------- citation relevance
    claim_words = _content_words(claim.text)
    relevant: list[int] = []
    for cid in ids:
        passage = passages[cid]
        coverage = _coverage(claim_words, _content_words(passage))
        if coverage >= 0.15 or _anchor_match(claim.text, passage):
            relevant.append(cid)
    mismatch = [f"citation_mismatch[{i}]" for i in ids if i not in relevant]

    if not relevant:
        return {"support": UNSUPPORTED,
                "reasons": ["cited_passage_off_topic", *mismatch, *hard]}

    reasons.extend(mismatch)
    reasons.extend(hard)
    if hard:
        return {"support": UNSUPPORTED, "reasons": reasons}

    # -------------------------------------------------------- overlap level
    passage_words = _content_words(cited)
    coverage = _coverage(claim_words, passage_words)
    phrase = bool(_bigrams(claim_words) & _bigrams(passage_words))
    short_claim = len(set(claim_words)) <= 3
    if coverage >= 0.6 and (phrase or short_claim):
        support = SUPPORTED
    elif coverage >= 0.25:
        support = PARTIAL
        reasons.append("overlap_only")
    else:
        support = UNSUPPORTED
        reasons.append("insufficient_overlap")

    if mismatch and support == SUPPORTED:
        support = PARTIAL
        reasons.append("citation_partially_relevant")
    return {"support": support, "reasons": reasons}
