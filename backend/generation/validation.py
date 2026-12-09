"""Deterministic claim-validation policy for a generated answer.

``claims.py`` answers *how well* each statement is supported. This module
decides what the pipeline may do with that information:

* an unsupported **core** claim (ANSWER) -> ``insufficient_evidence``; the
  whole answer is withdrawn rather than shown as established;
* an unsupported **secondary** claim (EXPLANATION) -> that sentence is removed
  and a warning is recorded; the supported remainder stays;
* a partially supported core claim -> the answer is kept but qualified in
  LIMITATION and flagged;
* an answer with no ANSWER section, or one whose citations do not survive
  validation -> ``insufficient_evidence``;
* citations returned to the client are only the ones the final answer uses.

Nothing is rewritten to look supported: removal is whole-sentence, and every
decision is recorded in ``provenance.validation`` (additive; existing clients
ignore it).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .claims import (MARKER_RE, PARTIAL, SUPPORTED, UNSUPPORTED, Claim,
                     assess_claim, normalise_citation_markers, split_claims)

VALIDATION_VERSION = 1

_CORE_SECTION = "answer"
_SECONDARY_SECTION = "explanation"

_QUALIFICATION = (
    "Some statements in this answer could not be fully verified against the "
    "cited passages; treat them as provisional and confirm them in the manual.")

_SOFT_QUALIFICATION = (
    "Some figures, terms or negations in this answer could not be matched "
    "verbatim to the cited passages; cross-check them in the manual.")


@dataclass
class ValidationOutcome:
    status: str                       # "answered" | "insufficient_evidence"
    sections: dict[str, str]
    warnings: list[str] = field(default_factory=list)
    report: dict = field(default_factory=dict)
    used_citation_ids: list[int] = field(default_factory=list)


def _push(warnings: list[str], value: str) -> None:
    if value and value not in warnings:
        warnings.append(value)


def _reason_warnings(reasons: list[str]) -> list[str]:
    out: list[str] = []
    for reason in reasons:
        if reason == "no_citation":
            _push(out, "no_citations_in_answer")
        elif reason.startswith("citation_missing"):
            _push(out, "unverifiable_citation_marker")
        elif reason.startswith("number_mismatch"):
            _push(out, "number_mismatch")
        elif reason.startswith("date_mismatch"):
            _push(out, "date_mismatch")
        elif reason.startswith("unit_mismatch"):
            _push(out, "unit_mismatch")
        elif reason.startswith("acronym_not_in_source"):
            _push(out, "acronym_mismatch")
        elif reason == "negation_mismatch":
            _push(out, "negation_mismatch")
        elif (reason.startswith("citation_mismatch")
              or reason == "cited_passage_off_topic"):
            _push(out, "citation_mismatch")
        elif reason == "citation_reassigned":
            _push(out, "citation_reassigned")
        elif reason == "insufficient_overlap":
            _push(out, "unsupported_claim")
        elif reason in ("overlap_only", "citation_partially_relevant"):
            _push(out, "claim_partially_supported")
        # "labelled_interpretation" is already qualified in the answer text
        # and is not treated as an established fact.
    return out


def _claim_report(section: str, claim: Claim, verdict: dict,
                  removed: bool = False) -> dict:
    item = {
        "section": section,
        "text": claim.text,
        "citation_ids": list(claim.citation_ids),
        "support": verdict["support"],
        "reasons": list(verdict["reasons"]),
        "soft_reasons": list(verdict.get("soft_reasons") or []),
    }
    if removed:
        item["removed"] = True
    return item


def _remove_spans(text: str, spans: list[tuple[int, int]]) -> str:
    out = text
    for start, end in sorted(spans, reverse=True):
        out = out[:start] + out[end:]
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n[ \t]+", "\n", out)
    return out.strip()


def _blank(sections: dict[str, str], limitation: str) -> dict[str, str]:
    answer = dict(sections)
    answer["situation"] = ""
    answer["instruction"] = ""
    answer["application"] = ""
    answer["source_summary"] = ""
    answer["limitation"] = limitation
    return answer


def _used_ids(sections: dict[str, str], valid: set[int]) -> list[int]:
    seen: list[int] = []
    for name in ("situation", "application", "instruction"):
        for raw in MARKER_RE.findall(sections.get(name) or ""):
            value = int(raw)
            if value in valid and value not in seen:
                seen.append(value)
    return sorted(seen)


def _abstain(sections: dict[str, str], limitation: str,
             warnings: list[str], claims: list[dict],
             removed: list[dict] | None = None) -> ValidationOutcome:
    _push(warnings, "validation_failed")
    report = {
        "version": VALIDATION_VERSION,
        "status": "abstained",
        "claims": claims,
        "removed_claims": removed or [],
        "used_citation_ids": [],
    }
    return ValidationOutcome(
        status="insufficient_evidence",
        sections=_blank(sections, limitation),
        warnings=warnings,
        report=report,
        used_citation_ids=[],
    )


def validate_answer(sections: dict[str, str], passages: dict[int, str],
                    *, malformed: bool = False,
                    empty_limitation: str | None = None) -> ValidationOutcome:
    """Validate a parsed answer and apply the Stage-1 policy.

    ``passages`` maps citation id -> passage text for every retrieved passage.
    """
    sections = {name: normalise_citation_markers(text or "")
                for name, text in (sections or {}).items()}
    warnings: list[str] = []
    claims_report: list[dict] = []

    if malformed:
        warning = "malformed_answer_format"
        return _abstain(
            sections,
            (empty_limitation
             or "The generated reply was not in the required ANSWER / "
                "EXPLANATION / INSTRUCTION / LIMITATION format, so it could "
                "not be verified. Please consult the manual or your "
                "supervisor."),
            [warning], claims_report)

    situation = (sections.get("situation") or "").strip()
    if not situation:
        warning = "empty_answer"
        return _abstain(
            sections,
            (empty_limitation
             or "The generated reply did not contain a usable answer, so no "
                "answer is shown. Please consult the manual or your "
                "supervisor."),
            [warning], claims_report)

    core_claims = split_claims(situation, _CORE_SECTION)
    secondary_claims = split_claims(sections.get("application") or "",
                                    _SECONDARY_SECTION)

    core_verdicts = [(claim, assess_claim(claim, passages))
                     for claim in core_claims]
    secondary_verdicts = [(claim, assess_claim(claim, passages))
                          for claim in secondary_claims]

    for claim, verdict in core_verdicts:
        claims_report.append(_claim_report(_CORE_SECTION, claim, verdict))
    for claim, verdict in secondary_verdicts:
        claims_report.append(_claim_report(_SECONDARY_SECTION, claim, verdict))

    # ------------------------------------------------------- core claim policy
    core_unsupported = [(c, v) for c, v in core_verdicts
                        if v["support"] == UNSUPPORTED]
    if core_unsupported:
        for _, verdict in core_unsupported:
            for warning in _reason_warnings(verdict["reasons"]):
                _push(warnings, warning)
        _push(warnings, "unsupported_core_claim")
        # Do not paste the generated answer into the warning: it looks like an
        # answer shown inside an error box, and the old fixed 400-character cut
        # produced a misleading ellipsis. The generated text stays in the
        # validation report for audit; the user gets a neutral reason.
        limitation = (
            "The available documentation does not establish this answer, so "
            "it is not shown. Please check the cited manual section or consult "
            "your supervisor.")
        return _abstain(sections, limitation, warnings, claims_report)

    if any(v["support"] == PARTIAL and not c.is_interpretation
           for c, v in core_verdicts):
        _push(warnings, "claim_partially_supported")
        existing = (sections.get("limitation") or "").strip()
        if existing and existing.upper() != "NONE":
            sections["limitation"] = f"{existing}\n\n{_QUALIFICATION}"
        else:
            sections["limitation"] = _QUALIFICATION

    # -------------------------------------------------- secondary claim policy
    remove_spans: list[tuple[int, int]] = []
    removed_report: list[dict] = []
    for claim, verdict in secondary_verdicts:
        if verdict["support"] != UNSUPPORTED:
            if verdict["support"] == PARTIAL:
                for warning in _reason_warnings(verdict["reasons"]):
                    _push(warnings, warning)
            continue
        if claim.is_interpretation:
            # Still labelled as an interpretation; it is not shown as fact.
            continue
        remove_spans.append((claim.start, claim.end))
        for warning in _reason_warnings(verdict["reasons"]):
            _push(warnings, warning)
        _push(warnings, "claim_removed_unsupported")
        removed_report.append(_claim_report(_SECONDARY_SECTION, claim,
                                            verdict, removed=True))

    if remove_spans:
        sections["application"] = _remove_spans(
            sections.get("application") or "", remove_spans)

    # A partially supported EXPLANATION also needs the visible qualification,
    # not just a warning code. This keeps the caveat below the answer.
    existing = (sections.get("limitation") or "").strip()
    if (any(v["support"] == PARTIAL and not c.is_interpretation
            for c, v in secondary_verdicts)
            and _QUALIFICATION not in existing):
        _push(warnings, "claim_partially_supported")
        if existing and existing.upper() != "NONE":
            sections["limitation"] = f"{existing}\n\n{_QUALIFICATION}"
        else:
            sections["limitation"] = _QUALIFICATION
        existing = sections["limitation"]

    # Derived/scenario numbers and standard abbreviations are allowed (they are
    # audited as soft reasons), but the user is told that they were not matched
    # verbatim. This is a quiet qualification, never an abstention.
    soft_details = [
        reason
        for _, verdict in core_verdicts + secondary_verdicts
        if verdict["support"] != UNSUPPORTED
        for reason in verdict.get("soft_reasons") or []
        if reason.startswith(("number_mismatch", "date_mismatch",
                              "unit_mismatch", "acronym_not_in_source",
                              "negation_unverified"))
    ]
    if soft_details and _QUALIFICATION not in existing:
        _push(warnings, "answer_contains_unverified_details")
        if existing and existing.upper() != "NONE":
            sections["limitation"] = f"{existing}\n\n{_SOFT_QUALIFICATION}"
        else:
            sections["limitation"] = _SOFT_QUALIFICATION

    # --------------------------------------------------------- final citations
    # Prefer the passages each claim was actually assessed against. A claim
    # whose marker was missing/off-topic may have been tied to the best
    # retrieved passage during assessment; that reassignment is authoritative.
    resolved: set[int] = set()
    for _, verdict in core_verdicts + secondary_verdicts:
        resolved.update(verdict.get("resolved_ids") or [])
    used = sorted(resolved & set(passages))
    if not used:
        used = _used_ids(sections, set(passages))
    # Keep the visible markers consistent with the citations we return.
    used_set = set(used)
    for name in ("situation", "application", "instruction"):
        body = sections.get(name) or ""
        sections[name] = MARKER_RE.sub(
            lambda m: m.group(0) if int(m.group(1)) in used_set else "",
            body)
    if not used:
        _push(warnings, "no_citations_in_answer")
        return _abstain(
            sections,
            "The generated answer could not be tied to any of the retrieved "
            "passages, so no answer is shown. Please consult the manual or "
            "your supervisor.",
            warnings, claims_report, removed_report)

    qualified = any(w in ("claim_partially_supported",
                          "claim_removed_unsupported",
                          "citation_mismatch")
                    for w in warnings)
    report = {
        "version": VALIDATION_VERSION,
        "status": "qualified" if qualified else "ok",
        "claims": claims_report,
        "removed_claims": removed_report,
        "used_citation_ids": used,
    }
    return ValidationOutcome(
        status="answered",
        sections=sections,
        warnings=warnings,
        report=report,
        used_citation_ids=used,
    )
