"""Test-set schema, loading, and validation.

The dataset is a JSONL file (data/evaluation/test_set.jsonl) where each item
records the question an investigator might ask, the chunk id(s) that contain
the authoritative answer (retrieval ground truth), and whether the assistant
is expected to answer at all (false = must abstain: off-topic or
wrong-survey questions). Questions and notes are original phrasings — the
repository never carries verbatim manual text (PRD data-handling constraint).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

CATEGORIES = {
    "direct",        # explicit in the manual
    "paraphrase",    # same rule, investigator's own wording
    "scenario",      # practical fieldwork situation
    "multi_passage", # answer spans several sections
    "conditional",   # rules with conditions/exceptions
    # Stage 2 slices. The existing categories above remain valid; these make
    # the new evidence behaviours visible in the report.
    "multi_part",    # several independent subquestions in one prompt
    "exception",     # answer depends on an exception/exclusion clause
    "eligibility_scope",  # who/what is covered, eligible or outside scope
    "neighbor",      # requires the passage adjacent to the primary rule
    "duplicate",     # the same passage is relevant to several subquestions
    "negative",      # outside both manuals; must abstain
    "cross_survey",  # question from another survey; must abstain (FR-05)
    "ambiguous",     # underspecified / asks for data the KB does not hold;
                     # expected to abstain, but every outcome is flagged for
                     # human review (evaluation plan §1 "Flagged")
    # Hard CPI scenario set (docs/demo-evaluation.md). Kept separate from the
    # 56-item baseline so the two runs stay comparable.
    "shop_item_change",   # outlet/item substitution, reserve shops, relocation
    "specification_change",  # pack size, composition, shrinkflation
    "discount_offer",     # conditional vs general discounts, BOGO, bundles
    "availability",       # temporary, seasonal and permanent non-availability
    "ecommerce",          # online scope, frequency, platform changes
    "special_codes",      # code 0/1/2/3 selection
    "index_calculation",  # Jevons/Young aggregation and arithmetic
}

REQUIRED_FIELDS = {"id", "survey_id", "category", "question",
                   "expected_chunks", "should_answer"}


class DatasetError(ValueError):
    """Raised when the test set fails schema or consistency validation."""


@dataclass(frozen=True)
class TestItem:
    id: str
    survey_id: str
    category: str
    question: str
    expected_chunks: tuple[str, ...]
    should_answer: bool
    notes: str = ""
    critical_unanswerable: bool = False
    # Optional scoring checkpoints in the project's own words (never manual
    # text). Used by the expert review sheet for the hard scenario set; the
    # automated metrics ignore them.
    expected_points: tuple[str, ...] = ()
    # Optional, for the 20-question complex CPI benchmark: the citation ids
    # that must support the answer, and the rule for when the assistant must
    # abstain. Both are review metadata, not manual text.
    required_citations: tuple[str, ...] = ()
    abstention_criteria: str = ""
    # Optional marker for a named benchmark slice. The 20-question complex CPI
    # set uses "complex20"; it must carry scoring checkpoints, required
    # citations and (for abstain items) an abstention rule.
    benchmark_set: str = ""
    # Stage 2 retrieval slices: the subset of expected_chunks that carries the
    # condition or the exception/exclusion. Both must be subsets of
    # expected_chunks so the report can score them independently.
    expected_condition_chunks: tuple[str, ...] = ()
    expected_exception_chunks: tuple[str, ...] = ()
    # Human-readable page references checked alongside the chunk ids.
    expected_pages: tuple[str, ...] = ()
    # Whether a person inspected the chunk body/page against the question.
    # Unverified examples stay explicitly labelled in the dataset.
    verified: bool = False
    verification_note: str = ""

    @property
    def answerable(self) -> bool:
        return self.should_answer


def load_dataset(path: str | Path) -> list[TestItem]:
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"dataset not found: {path}")
    items: list[TestItem] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError as e:
            raise DatasetError(f"line {lineno}: invalid JSON: {e}") from e
        missing = REQUIRED_FIELDS - rec.keys()
        if missing:
            raise DatasetError(f"line {lineno}: missing fields {sorted(missing)}")
        if rec["category"] not in CATEGORIES:
            raise DatasetError(
                f"line {lineno}: unknown category {rec['category']!r}; "
                f"expected one of {sorted(CATEGORIES)}")
        if rec["id"] in seen:
            raise DatasetError(f"line {lineno}: duplicate id {rec['id']!r}")
        seen.add(rec["id"])
        expected = tuple(rec["expected_chunks"])
        if rec["should_answer"] and not expected:
            raise DatasetError(
                f"line {lineno} ({rec['id']}): answerable item must list "
                "expected_chunks")
        if not rec["should_answer"] and expected:
            raise DatasetError(
                f"line {lineno} ({rec['id']}): abstain item must not list "
                "expected_chunks")
        required = tuple(rec.get("required_citations") or ())
        if required and not rec["should_answer"]:
            raise DatasetError(
                f"line {lineno} ({rec['id']}): abstain item must not list "
                "required_citations")
        if required and not set(required).issubset(set(expected)):
            raise DatasetError(
                f"line {lineno} ({rec['id']}): required_citations must be a "
                "subset of expected_chunks")
        abstention = str(rec.get("abstention_criteria") or "").strip()
        benchmark_set = str(rec.get("benchmark_set") or "").strip()
        if benchmark_set == "complex20":
            if not rec.get("expected_points"):
                raise DatasetError(
                    f"line {lineno} ({rec['id']}): complex20 item must list "
                    "expected_points")
            if rec["should_answer"] and not required:
                raise DatasetError(
                    f"line {lineno} ({rec['id']}): complex20 answerable item "
                    "must list required_citations")
            if not rec["should_answer"] and not abstention:
                raise DatasetError(
                    f"line {lineno} ({rec['id']}): complex20 abstain item must "
                    "describe abstention_criteria")
        critical = bool(rec.get("critical_unanswerable", False))
        if critical and rec["should_answer"]:
            raise DatasetError(
                f"line {lineno} ({rec['id']}): critical_unanswerable requires "
                "should_answer = false")
        condition_chunks = tuple(rec.get("expected_condition_chunks") or ())
        exception_chunks = tuple(rec.get("expected_exception_chunks") or ())
        for label, subset in (("expected_condition_chunks", condition_chunks),
                              ("expected_exception_chunks", exception_chunks)):
            if subset and not rec["should_answer"]:
                raise DatasetError(
                    f"line {lineno} ({rec['id']}): abstain item must not list "
                    f"{label}")
            if subset and not set(subset).issubset(set(expected)):
                raise DatasetError(
                    f"line {lineno} ({rec['id']}): {label} must be a subset "
                    "of expected_chunks")
        expected_pages = tuple(str(p) for p in rec.get("expected_pages") or ())
        if expected_pages and len(expected_pages) != len(expected):
            raise DatasetError(
                f"line {lineno} ({rec['id']}): expected_pages must match "
                "expected_chunks length")
        if not str(rec["question"]).strip():
            raise DatasetError(f"line {lineno} ({rec['id']}): empty question")
        items.append(TestItem(
            id=rec["id"], survey_id=rec["survey_id"], category=rec["category"],
            question=rec["question"].strip(), expected_chunks=expected,
            should_answer=bool(rec["should_answer"]),
            notes=rec.get("notes", ""),
            critical_unanswerable=critical,
            expected_points=tuple(rec.get("expected_points") or ()),
            required_citations=required,
            abstention_criteria=abstention,
            benchmark_set=benchmark_set,
            expected_condition_chunks=condition_chunks,
            expected_exception_chunks=exception_chunks,
            expected_pages=expected_pages,
            verified=bool(rec.get("verified", False)),
            verification_note=str(rec.get("verification_note") or ""),
        ))
    if not items:
        raise DatasetError(f"dataset is empty: {path}")
    return items


def validate_against_index(items: list[TestItem], rows: list[dict]) -> list[str]:
    """Cross-check expected chunk ids against the ingested corpus.

    Returns a list of human-readable problems (empty = consistent). Guards
    against test-set drift after re-ingestion: an evaluation that scores
    against chunk ids that no longer exist is meaningless.
    """
    by_id = {r["chunk_id"]: r for r in rows}
    problems: list[str] = []
    for item in items:
        for label, chunk_ids in (
                ("expected", item.expected_chunks),
                ("required", item.required_citations),
                ("condition", item.expected_condition_chunks),
                ("exception", item.expected_exception_chunks)):
            for cid in chunk_ids:
                row = by_id.get(cid)
                if row is None:
                    problems.append(
                        f"{item.id}: {label} chunk {cid} not in index")
                elif row["survey_id"] != item.survey_id:
                    problems.append(
                        f"{item.id}: chunk {cid} belongs to survey "
                        f"{row['survey_id']!r}, item says {item.survey_id!r}")
    return problems


def dataset_hash(path: str | Path) -> str:
    """SHA-256 of the dataset file — stamped into reports for reproducibility."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
