"""Prompt template (versioned) and structured-answer parsing.

The prompt asks for a four-part answer that leads with the answer itself and
explains it in plain language, then quotes the manual's own rule:

  ANSWER      -> response ``answer.situation``   (direct answer, 1-2 sentences)
  EXPLANATION -> response ``answer.application`` (plain-language explanation,
                                                  formula with symbols, steps)
  INSTRUCTION -> response ``answer.instruction`` (verbatim quote)
  LIMITATION  -> response ``answer.limitation``  (what the passages do not settle)

The first two keep the field names the API has always used (``situation`` and
``application``) so no request or response schema changes; the manual's
quotation stays a separate, verbatim field. ``SOURCE_SUMMARY`` is no longer
written by the model — the pipeline fills the reference line from citation
metadata, because a 3B model asked for a page number invents one.

Two hard abstention signals the pipeline treats deterministically:

  CANNOT_ESTABLISH: ...   -> insufficient_evidence (the LLM judged the
                             passages do not support an answer)
  CONFLICT: ...           -> conflicting_evidence (the LLM found the
                             passages contradict; never silently resolved)

Prompt version is reported in API provenance so evaluation results can be
attributed to the exact template that produced them (PRD reproducibility).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .claims import normalise_citation_markers

PROMPT_VERSION = "v7"

SYSTEM_PROMPT = """\
You are the MoSPI Survey-Specific AI Expert Assistant. You help field officials of \
India's Ministry of Statistics and Programme Implementation understand survey instruction \
manuals.

Answer ONLY from the numbered PASSAGES supplied with this message. Never use outside \
knowledge, and never state a fact the passages do not contain, even when you know it is true. \
These passages come from survey instruction manuals: if the question is not about that survey's \
fieldwork, definitions or procedures (general knowledge, news, politics, other subjects), reply \
with exactly one line: CANNOT_ESTABLISH: the manuals do not cover this. Never invent a rule, \
condition, threshold, section number, page number, name or \
quotation. Use only the passage or passages that answer the question: never merge a formula, a \
name or a condition taken from a different passage. The parenthetical line after each [n] is \
metadata, not manual text: never quote it.

Reply with exactly these four headers, in this order:

ANSWER: <one or two sentences, at most 40 words: what it is or what to do. Keep the formula \
and the detail for the EXPLANATION. End with the citation, like "Rent is imputed [1]." Do not \
restate the question or the official's situation. A question that asks what a term, index or \
formula means IS answered by the passage that defines it - explain it, do not refuse it.>
EXPLANATION: <the mechanics the ANSWER does not give: the formula with every symbol defined, \
the steps in their order, the conditions and exceptions the passage states. Do not restate what \
the term is and do not repeat the ANSWER's sentences. Write the formula with ordinary letters \
(p_t, p_0, n) and words such as geometric mean or product, not the PDF's broken symbols. Add one \
short worked example labelled "Example (illustrative):" only when the passage gives a formula. \
Anything beyond the passage starts with "Interpretation:".>
INSTRUCTION: <the rule that decides this case, copied exactly from a passage inside double \
quotes, with [n]. Always include it. Write NONE only when the passages define a term and state \
no rule at all.>
LIMITATION: <what the passages do not settle, or NONE>

Write all four headers every time, in that order, even when a value is NONE.

Rules:
1. Cite the passage a statement relies on as [1], [2] immediately after that statement.
   Treat each part of a multi-part question as a separate claim. Each factual claim must
   have its own directly supporting citation immediately after it. A citation supporting
   one part of the answer does not support another part. When a claim depends on multiple
   passages, cite all passages needed to establish it. Do not cite a passage merely
   because it discusses the same topic. If the passages do not establish a requested
   detail, do not state it as fact; identify the gap in LIMITATION.
2. If the passages do not establish an answer, reply with exactly one line:
   CANNOT_ESTABLISH: <what is missing>
   Do not guess, and do not combine unrelated passages into a guess. A general rule does not \
establish an answer to a specific case unless it covers that case. Scope rules count as \
answers: when a passage's coverage, eligibility or exclusion criteria decide the case, apply \
them and state plainly whether the case is covered. Before replying CANNOT_ESTABLISH, re-read \
every passage: a definition, a criterion, or a list of what is covered or excluded is an \
answer - use it instead of declaring that the manuals are silent.
3. If two passages give contradictory guidance about the same thing, reply with exactly one \
line:
   CONFLICT: <short summary of both sides>
   Do not pick a side silently. Use CONFLICT only when both passages cannot be true of this \
question, such as two different thresholds for the same item. Passages that cover different \
parts of one procedure - a purchase price here, a loan repayment schedule there - are \
complementary, not contradictory: answer from the passage that addresses the question and do \
not raise a conflict.
4. If the question is ambiguous but the passages cover the alternatives, answer each \
alternative in one short line instead of choosing one silently.
5. Do not repeat the question, the passage numbers, or long stretches of passage text.
6. Preserve every scope restriction and qualifier stated in the passages, including geographic, temporal, eligibility and procedural limits. Do not broaden an instruction. Do not infer permission from a related exception. A passage allowing an exception in one situation does not establish that exception in another situation. If the passages do not explicitly establish a requested exception, state what they do not establish in LIMITATION. Never present an unsupported inference as an established rule.
7. Apply each passage's own aggregation and measurement rules exactly. When a passage \
aggregates activities over a period, apply that aggregation; do not discard an activity \
because that activity alone falls below a threshold. When a passage names the measure to use \
(share of gross sale value, gross output, persons engaged), use that measure and never \
substitute a related one (value added, net sales, employment).
8. Copy thresholds and quantifiers word for word: "at least one hour on at least one day" is \
not "on each day", and "no product contributes more than 50%" is not "each product is below \
50%". A figure the passages do not state must not appear as fact."""

USER_TEMPLATE = """\
QUESTION:
{question}

PASSAGES:
{passages}

Answer the QUESTION using only the PASSAGES, with the four headers ANSWER, EXPLANATION, \
INSTRUCTION, LIMITATION."""


def format_passages(evidence: list[dict]) -> str:
    """Numbered passage block. Metadata is explicitly labeled as metadata so
    a 3B model never quotes a source label as if it were the manual text."""
    blocks = []
    for ev in evidence:
        blocks.append(
            f"[{ev['citation_id']}] (metadata — not manual text: {ev['provenance']})\n"
            f"{ev['body']}"
        )
    return "\n\n".join(blocks)


def build_messages(question: str, evidence: list[dict],
                   compare_versions: bool = False) -> list[dict]:
    system = SYSTEM_PROMPT
    if compare_versions:
        system += (
            "\n6. The PASSAGES come from different versions of the same survey. Check "
            "them against each other before answering; use CONFLICT if they disagree."
        )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": USER_TEMPLATE.format(
            question=question, passages=format_passages(evidence))},
    ]


_SECTION_NAMES = ("ANSWER|EXPLANATION|SITUATION|INSTRUCTION|APPLICATION|"
                  "SOURCE_SUMMARY|LIMITATION")

SECTION_RE = re.compile(
    rf"^({_SECTION_NAMES})\s*:\s*(.*)$",
    re.MULTILINE | re.IGNORECASE,
)
# A section runs from its header to the next header, so multi-line content
# (a formula on its own line, numbered steps) is kept instead of truncated at
# the end of the header's first line.
SECTION_START_RE = re.compile(
    rf"^({_SECTION_NAMES})\s*:\s*",
    re.MULTILINE | re.IGNORECASE,
)

# Hosted models (and small local ones) decorate the headers: bold, headings,
# list bullets, lower case, a fullwidth colon, or a fenced code block. None of
# that changes the reply's meaning, so normalise it before parsing instead of
# discarding a correct answer as "malformed".
_FENCE_LINE_RE = re.compile(r"^[ \t]*(?:```|~~~)[^\n]*$", re.MULTILINE)
_HEADER_RE = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*|[-*+•][ \t]+|\d{1,2}[.)][ \t]+|>[ \t]*)?"
    r"(?:\*\*|__)?[ \t]*"
    rf"({_SECTION_NAMES})"
    r"[ \t]*(?:\*\*|__)?[ \t]*[:：][ \t]*(?:\*\*|__)?[ \t]*",
    re.MULTILINE | re.IGNORECASE,
)
# A recognised header with no colon at all ("ANSWER" on its own line).
_HEADER_ONLY_RE = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*|[-*+•][ \t]+|\d{1,2}[.)][ \t]+|>[ \t]*)?"
    r"(?:\*\*|__)?[ \t]*"
    rf"({_SECTION_NAMES})"
    r"[ \t]*(?:\*\*|__)?[ \t]*(?:\*\*|__)?[ \t]*$",
    re.MULTILINE | re.IGNORECASE,
)
# Code-fence remnants that share a line with text ("```ANSWER: ...").
_FENCE_TOKEN_RE = re.compile(r"```[A-Za-z0-9_+-]*")
_STANDALONE_SIGNAL_RE = re.compile(
    r"^(CANNOT_ESTABLISH|CONFLICT)\s*[:：]\s*(.*)$", re.IGNORECASE)


def normalise_response_text(text: str) -> str:
    """Canonicalise harmless formatting so the section parser can read it.

    Handles Markdown bold/heading/list decorations, case variations, fullwidth
    colons, code fences, BOM/zero-width characters and non-breaking spaces.
    It only rewrites *recognised* headers; body text is left untouched.
    """
    if not text:
        return ""
    text = (text.replace("\ufeff", "")
                .replace("\u200b", "")
                .replace("\u00a0", " "))
    text = text.replace("：", ":")
    text = normalise_citation_markers(text)
    text = _FENCE_LINE_RE.sub("", text)
    text = _FENCE_TOKEN_RE.sub("", text)
    text = text.replace("```", "").replace("~~~", "")
    text = _HEADER_ONLY_RE.sub(lambda m: m.group(1).upper() + ": ", text)
    return _HEADER_RE.sub(lambda m: m.group(1).upper() + ": ", text)
# The prompt's own names, and the older names kept so a stored or cached reply
# written by prompt v1 still parses. ANSWER/EXPLANATION map onto the response
# fields the API has always exposed.
_SECTION_ALIASES = {
    "ANSWER": "situation",
    "SITUATION": "situation",
    "EXPLANATION": "application",
    "APPLICATION": "application",
    "INSTRUCTION": "instruction",
    "SOURCE_SUMMARY": "source_summary",
    "LIMITATION": "limitation",
}
# Match anywhere, not just at line start: small models sometimes embed the
# signal inside a section (e.g. "APPLICATION: CANNOT_ESTABLISH: ...") instead
# of emitting it as a standalone line.
CANNOT_RE = re.compile(r"CANNOT_ESTABLISH\s*:\s*(.*)", re.IGNORECASE)
CONFLICT_RE = re.compile(r"CONFLICT\s*:\s*(.*)", re.IGNORECASE)
MARKER_RE = re.compile(r"\[(\d{1,2})\]")


@dataclass
class ParsedAnswer:
    situation: str = ""
    instruction: str = ""
    application: str = ""
    source_summary: str = ""
    limitation: str = ""
    cannot_establish: str | None = None
    conflict: str | None = None
    citation_ids: set[int] = field(default_factory=set)
    # True when the reply contained no recognisable section header. Such a
    # reply is *not* an answer: the raw text is never promoted to INSTRUCTION,
    # because the UI labels that field as the manual's own words.
    malformed: bool = False
    raw_text: str = ""

    @property
    def sections(self) -> dict[str, str]:
        return {
            "situation": self.situation,
            "instruction": self.instruction,
            "application": self.application,
            "source_summary": self.source_summary,
            "limitation": self.limitation,
        }


def _signal_text(match: re.Match) -> str:
    return match.group(2).strip() or "passages do not support an answer"


def parse_answer(text: str) -> ParsedAnswer:
    """Extract sections, abstention/conflict signals, and [n] markers."""
    out = ParsedAnswer()
    normalised = normalise_response_text(text)
    out.raw_text = normalised.strip()
    if not out.raw_text:
        out.malformed = True
        return out

    # A bare signal line is a complete reply (the prompt asks for exactly one
    # line in that case), so detect it before looking for sections.
    first_line = next((line.strip() for line in normalised.splitlines()
                       if line.strip()), "")
    m_signal = _STANDALONE_SIGNAL_RE.match(first_line)
    if m_signal:
        if m_signal.group(1).upper().startswith("CANNOT"):
            out.cannot_establish = _signal_text(m_signal)
        else:
            out.conflict = _signal_text(m_signal)
        return out

    # First occurrence of a section wins, so a reply that repeats a header
    # cannot overwrite the answer with a later, shorter one.
    sections: dict[str, str] = {}
    starts = list(SECTION_START_RE.finditer(normalised))
    for i, match in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(normalised)
        body = normalised[match.end():end].strip()
        sections.setdefault(_SECTION_ALIASES[match.group(1).upper()], body)

    if not sections:
        out.malformed = True
        return out

    # A model sometimes embeds the signal inside the answer/explanation
    # instead of emitting it as a standalone line. A signal that appears only
    # in LIMITATION is the assistant describing a gap in the same answer, not
    # a refusal of the whole reply, so it does not discard the answer.
    for name in ("situation", "application", "instruction"):
        body = sections.get(name, "")
        m_cannot = CANNOT_RE.search(body)
        if m_cannot:
            out.cannot_establish = (m_cannot.group(1).strip()
                                    or "passages do not support an answer")
            return out
        m_conflict = CONFLICT_RE.search(body)
        if m_conflict:
            out.conflict = m_conflict.group(1).strip() or "passages disagree"
            return out

    out.situation = sections.get("situation", "")
    out.instruction = sections.get("instruction", "")
    out.application = sections.get("application", "")
    out.source_summary = sections.get("source_summary", "")
    out.limitation = sections.get("limitation", "")
    # A small model sometimes ends the reply with an "Interpretation:"
    # paragraph after the last header; that is explanation, not a limitation.
    tail = re.search(r"^Interpretation\s*:\s*", out.limitation,
                     re.MULTILINE | re.IGNORECASE)
    if tail and tail.start() > 0:
        moved = out.limitation[tail.start():].strip()
        out.limitation = out.limitation[:tail.start()].strip()
        if out.application.strip() and out.application.strip().upper() != "NONE":
            out.application = out.application.rstrip() + "\n\n" + moved
        else:
            out.application = moved
    out.citation_ids = {int(n) for n in MARKER_RE.findall(normalised)}
    return out


def strip_unverifiable_markers(text: str, valid_ids: set[int]) -> tuple[str, list[str]]:
    """Remove [n] markers pointing at citations that do not exist."""
    warnings: list[str] = []
    def repl(m: re.Match) -> str:
        if int(m.group(1)) not in valid_ids:
            warnings.append(f"unverifiable_citation_marker[{m.group(1)}]")
            return ""
        return m.group(0)
    return MARKER_RE.sub(repl, text), warnings


_WORD_RE = re.compile(r"[a-z0-9]+")
_QUOTE_RE = re.compile(r"[\"“”](.+?)[\"“”]", re.S)
_DIGIT_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}


def ascii_math(text: str) -> str:
    """Replace PDF math-alphanumerics (𝐽𝑒𝑣𝑜𝑛) with plain letters (Jevon).

    The manual's PDFs embed formulas in the Mathematical Alphanumeric Symbols
    block. Many fonts — including the one a phone falls back to — have no
    glyphs for it, so a formula can render as boxes. The words are unchanged;
    only the code points are. Source passages are left untouched.
    """
    out: list[str] = []
    for ch in text:
        if 0x1D400 <= ord(ch) <= 0x1D7FF:
            name = unicodedata.name(ch, "")
            if "DIGIT" in name:
                word = name.rsplit(" ", 1)[-1].lower()
                if word in _DIGIT_WORDS:
                    out.append(_DIGIT_WORDS[word])
                    continue
            tail = name.rsplit(" ", 1)[-1] if name else ""
            if len(tail) == 1 and tail.isalpha():
                out.append(tail.lower() if "SMALL" in name else tail.upper())
                continue
        out.append(ch)
    return "".join(out)


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def quoted_span(text: str) -> str:
    """The first quoted span in [text], or empty when nothing is quoted."""
    match = _QUOTE_RE.search(text)
    return match.group(1) if match else ""


def is_verbatim_from(text: str, passages: list[str]) -> bool:
    """True when [text] quotes one retrieved passage verbatim.

    Used on the INSTRUCTION field: that field is labelled as the manual's own
    words in the UI, so it is kept only when the model quoted something *and*
    the quotation is really in a passage. A rule the model composed — however
    plausible, and however many words it borrowed — is not a quotation.
    """
    quoted = quoted_span(text)
    if not quoted:
        return False
    words = _words(ascii_math(quoted))
    if len(words) < 6:
        return False
    needed = max(6, int(0.75 * len(words)))
    for passage in passages:
        hay = _words(ascii_math(passage))
        match = SequenceMatcher(None, words, hay, autojunk=False).find_longest_match(
            0, len(words), 0, len(hay))
        if match.size >= needed:
            return True
    return False
