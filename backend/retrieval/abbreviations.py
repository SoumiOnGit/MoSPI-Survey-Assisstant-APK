"""Terms the corpus itself defines (acronyms) and definition questions.

A field investigator asks "what is FSU" - four characters that the manual
expands once, on a page, as "First Stage Units (FSU)". A query of just "FSU"
does not retrieve that page, and a 3B model left with passages that merely
*use* the term will happily invent an expansion ("FSU stands for Sample
Unit" - wrong).

This module therefore does two deterministic things:

1. `AbbreviationIndex` reads the indexed chunks and records, per survey, the
   acronyms the manual defines and the chunk ids where it defines them. The
   retriever uses it to expand a query, so "what is FSU" also searches for
   "First Stage Unit" and reaches the defining page.

2. `definition_target` recognises a question that asks what a term *means*.
   The pipeline then insists that a passage actually defining the term backs
   the answer, or refuses (FR-08: abstain beats guessing).

The map is derived from the corpus at load time - nothing is stored, and no
manual text is hard-coded here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# "First Stage Units (FSUs)", "Sub-Units (SUs)" - a capitalised phrase
# followed by the acronym in brackets.
_PHRASE_THEN_ACRONYM = re.compile(
    r"\b((?:[A-Z][A-Za-z'&/-]*)(?:\s+(?:of|the|and|for|in|on|per|with|to|by|at|"
    r"[A-Z][A-Za-z'&/-]*)){0,6})\s*\(([A-Z]{2,6}s?)\)"
)

# "FSU stands for First Stage Unit".
_ACRONYM_THEN_PHRASE = re.compile(
    r"\b([A-Z]{2,6}s?)\s+(?:stands for|means|refers to|is called)\s+"
    r"([A-Za-z][A-Za-z '\-/]{3,50})"
)

# Question shapes that ask for a meaning, not for a procedure.
_DEFINITION_QUESTION = re.compile(
    r"^\s*(?:"
    r"what\s+(?:is|are|was|were)\s+(?P<a>.+?)"
    r"|what\s+does\s+(?P<h>.+?)\s+mean"
    r"|who\s+is\s+(?P<b>.+?)"
    r"|define\s+(?P<c>.+?)"
    r"|definition\s+of\s+(?P<d>.+?)"
    r"|meaning\s+of\s+(?P<e>.+?)"
    r"|full\s+(?:form|meaning)\s+of\s+(?P<f>.+?)"
    r"|expansion\s+of\s+(?P<g>.+?)"
    r")\s*\??\s*$",
    re.IGNORECASE,
)

# Words that make a "what is ..." question procedural rather than definitional.
_PROCEDURAL_WORDS = {
    "should", "must", "shall", "do", "does", "did", "can", "could", "would",
    "if", "when", "how", "why", "where", "which", "who", "record", "report",
    "enter", "fill", "be", "happen", "mean", "means", "know", "need", "tell",
    "not", "no", "any", "i", "we", "you", "it", "there", "this", "that", "these",
}

_ACRONYM_TOKEN = re.compile(r"^[A-Z]{2,6}s?$")


def is_acronym_term(term: str) -> bool:
    """True for a term written like an acronym ("FSU", "PSUs").

    A lower-case term ("what is fsu") is resolved through the corpus map
    instead, so that a field official typing without capitals still gets the
    manual's definition. A word like "sub-round" is never held to the strict
    rule: it may be explained in prose anywhere, and refusing to answer it
    would be wrong.
    """
    return bool(_ACRONYM_TOKEN.match(term.strip().rstrip("?")))
# Words that can start a captured phrase without being part of the expansion
# ("Whenever Sub-Units (SUs)", "Remarks by Field Supervisor (FS)").
_PHRASE_LEADING_NOISE = {
    "whenever", "when", "if", "after", "before", "as", "per", "for", "with",
    "by", "and", "the", "a", "an", "in", "on", "of", "to", "at", "from",
    "under", "during", "this", "that", "these", "those", "remarks",
}


def _clean_phrase(phrase: str) -> str:
    """Drop leading words that are not part of the expansion."""
    words = phrase.strip().split()
    # "Remarks by Field Supervisor" -> "Field Supervisor"
    for i, w in enumerate(words[:-1]):
        if w.lower() == "by":
            words = words[i + 1:]
            break
    while words and words[0].lower() in _PHRASE_LEADING_NOISE:
        words = words[1:]
    return " ".join(words)


def _singularize_phrase(phrase: str) -> str:
    """'First Stage Units' -> 'First Stage Unit' (the manual's singular)."""
    words = phrase.strip().split()
    if not words:
        return phrase
    last = words[-1]
    if len(last) > 3 and last.endswith("s") and not last.endswith("ss"):
        words[-1] = last[:-1]
    return " ".join(words)


def _normalize_acronym(acronym: str) -> str:
    """'FSUs' -> 'FSU'; 'SUs' -> 'SU'.

    A trailing plural 's' is dropped when what remains is at least two
    capital letters, so short acronyms are handled too.
    """
    acr = acronym.strip()
    if len(acr) >= 3 and acr.endswith("s") and acr[:-1].isupper() \
            and len(acr[:-1]) >= 2:
        acr = acr[:-1]
    return acr.upper()


# Cues that turn a mention into a definition. Checked in a window around the
# match: "... are regarded as the First Stage Units (FSU) and the households
# as the Ultimate Stage Units" defines FSU; "equal number of sample First
# Stage Units (FSUs) will be allotted" only uses it.
_DEFINITION_CUE = re.compile(
    r"\b(is|are|was|were|called|known\s+as|referred\s+to|regarded\s+as|"
    r"means|constitute[sd]?|comprise[sd]?|denote[sd]?|designate[sd]?|"
    r"indicates?|forms?)\b",
    re.IGNORECASE,
)

_DEFINITION_WINDOW_BEFORE = 130
_DEFINITION_WINDOW_AFTER = 90


@dataclass(frozen=True)
class Abbreviation:
    acronym: str            # normalized, e.g. "FSU"
    expansion: str          # e.g. "First Stage Unit"
    survey_id: str
    chunk_ids: tuple[str, ...] = field(default=())

    def defines(self, text: str) -> bool:
        return self.expansion.lower() in text.lower()


def _definition_quality(text: str, match_end: int) -> int:
    """1 when the passage around the match reads like a definition."""
    before = text[max(0, match_end - _DEFINITION_WINDOW_BEFORE):match_end]
    after = text[match_end:match_end + _DEFINITION_WINDOW_AFTER]
    return 1 if _DEFINITION_CUE.search(before) or _DEFINITION_CUE.search(after) else 0


def _record(found, order, key: str, expansion: str, chunk_id: str,
            quality: int, survey: str) -> None:
    """Remember a (survey, acronym) -> expansion and its defining chunks."""
    ident = (survey, key)
    if ident not in found:
        found[ident] = [expansion, quality, []]
        order.append(ident)
    entry = found[ident]
    if expansion == entry[0]:
        entry[2].append((quality, chunk_id))
    elif quality > entry[1]:
        # A more definitional mention replaces a weaker one.
        entry[0] = expansion
        entry[1] = quality
        entry[2] = [(quality, chunk_id)]


class AbbreviationIndex:
    """Acronyms the indexed corpus defines, per survey."""

    def __init__(self) -> None:
        self._by_survey: dict[str, dict[str, Abbreviation]] = {}

    # ------------------------------------------------------------- building

    @classmethod
    def from_rows(cls, rows: list[dict]) -> "AbbreviationIndex":
        """Read the indexed chunks and collect the acronyms they define.

        A chunk 'defines' an acronym when the expansion and the acronym sit
        next to each other, e.g. "First Stage Units (FSUs)". Merely using the
        acronym is not a definition. Chunks that read like a definition are
        ordered first, so the passage that explains the term is the one used
        to answer a "what is X?" question.
        """
        idx = cls()
        # acronym -> (expansion, [(quality, chunk_id), ...])
        found: dict[tuple[str, str], list[tuple[int, str]]] = {}
        order: list[tuple[str, str]] = []

        for row in rows:
            survey = row.get("survey_id", "")
            text = row.get("text", "") or row.get("body", "") or ""
            chunk_id = row.get("chunk_id", "")

            for m in _PHRASE_THEN_ACRONYM.finditer(text):
                phrase = _clean_phrase(m.group(1))
                if " " not in phrase:
                    continue
                key = _normalize_acronym(m.group(2))
                expansion = _singularize_phrase(phrase)
                quality = _definition_quality(text, m.end())
                _record(found, order, key, expansion, chunk_id, quality, survey)

            for m in _ACRONYM_THEN_PHRASE.finditer(text):
                key = _normalize_acronym(m.group(1))
                expansion = _singularize_phrase(
                    _clean_phrase(m.group(2).strip(" .,")))
                if " " not in expansion:
                    continue
                quality = _definition_quality(text, m.end())
                _record(found, order, key, expansion, chunk_id, quality, survey)

        for (survey, key), (expansion, _quality, hits) in found.items():
            hits.sort(key=lambda h: -h[0])
            chunk_ids = tuple(dict.fromkeys(cid for _, cid in hits))
            idx._by_survey.setdefault(survey, {})[key] = Abbreviation(
                acronym=key, expansion=expansion, survey_id=survey,
                chunk_ids=chunk_ids)
        return idx

    # -------------------------------------------------------------- lookups

    @property
    def surveys(self) -> list[str]:
        return sorted(self._by_survey)

    def get(self, acronym: str, survey_id: str | None = None) -> Abbreviation | None:
        """The abbreviation for `acronym`, in `survey_id` if given, else in any
        indexed survey (the first in a stable order)."""
        key = _normalize_acronym(acronym)
        if survey_id is not None:
            return self._by_survey.get(survey_id, {}).get(key)
        for survey in self.surveys:
            found = self._by_survey.get(survey, {}).get(key)
            if found is not None:
                return found
        return None

    def expansions_for(self, query: str, survey_id: str | None = None) -> list[str]:
        """Expansions for the acronyms that appear in `query`.

        Only a query that is *about* the acronym is expanded: a short
        question ("What is FSU?") or a question that asks for a meaning. A
        longer question that merely mentions an acronym ("What rent do I
        enter in the CPI rent schedule...") already has enough words, and
        expanding it would only dilute the search.
        """
        tokens = re.findall(r"[A-Za-z][A-Za-z0-9'-]*", query)
        definitional = definition_target(query) is not None
        if not definitional and len(tokens) > 6:
            return []
        out: list[str] = []
        for token in tokens:
            if not _ACRONYM_TOKEN.match(token):
                continue
            abbr = self.get(token, survey_id)
            if abbr is None:
                continue
            if abbr.expansion.lower() not in query.lower():
                out.append(abbr.expansion)
        return out


def definition_quote(body: str, expansion: str, acronym: str) -> str:
    """The fragment of a passage where the manual defines the term.

    Used to answer a "what is X?" question with the manual's own words
    instead of the model's recollection of an acronym.
    """
    acr = _normalize_acronym(acronym)
    patterns = [
        re.compile(re.escape(expansion) + r"[A-Za-z\s\-]{0,15}\(\s*" +
                   re.escape(acr) + r"s?\s*\)", re.IGNORECASE),
        re.compile(re.escape(expansion), re.IGNORECASE),
    ]
    match = None
    for pat in patterns:
        match = pat.search(body)
        if match:
            break
    if not match:
        return ""

    start = max(0, match.start() - 200)
    end = min(len(body), match.end() + 200)

    # Trim to readable boundaries around the definition. The two halves are
    # normalised separately so the offsets stay aligned with the body; the
    # matched text (the definition itself) stays in the quote.
    head = " ".join(body[start:match.end()].split())
    tail = " ".join(body[match.end():end].split())
    cut = max(head.rfind(". "), head.rfind(": "), head.rfind("; "))
    if cut != -1 and len(head) - cut > 40:
        head = head[cut + 1:]
    # End the quote at the first sentence end, colon or table separator.
    stops = [p for p in (tail.find(". "), tail.find(": "), tail.find(" | "))
             if 0 <= p <= 200]
    if stops:
        tail = tail[:min(stops) + 1]
    if head and tail and not head.endswith(" "):
        head += " "          # the PDF often breaks the line at the match
    return (head + tail).strip()


def definition_target(question: str) -> str | None:
    """The term a question asks about, if it asks what a term means.

    "What is FSU?" -> "FSU"; "What should I record for an FSU?" -> None
    (a procedure, not a definition).
    """
    q = question.strip()
    m = _DEFINITION_QUESTION.match(q)
    if not m:
        return None
    term = next((g for g in m.groupdict().values() if g), None)
    if not term:
        return None
    term = term.strip(" .,:;\"'")
    # "the definition of a sub-round" -> "a sub-round"
    term = re.sub(r"^(?:the\s+)?(?:definition|meaning|full\s+form|expansion)\s+of\s+",
                  "", term, flags=re.IGNORECASE)
    # Drop a leading article: "an FSU" -> "FSU".
    words = term.split()
    if words and words[0].lower() in ("a", "an", "the"):
        words = words[1:]
    term = " ".join(words).strip(" .,:;\"'")
    if not term or len(term.split()) > 6:
        return None
    lowered = {w.lower().strip(".,") for w in term.split()}
    if lowered & _PROCEDURAL_WORDS:
        return None
    if len(q.split()) > 12:
        return None
    return term
