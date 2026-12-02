"""Metric functions — pure and unit-testable, no I/O.

Retrieval (docs/evaluation.md §2): hit/recall@k and MRR over answerable
items, overall and per category. Generation: status correctness (answer when
answerable, abstain when not), abstention precision/recall, citation
coverage, and latency percentiles (PRD §8.2 hardware baseline).
"""

from __future__ import annotations


# ---------------------------------------------------------------- retrieval

def hit_at_k(retrieved_ids: list[str], expected: tuple[str, ...] | list[str],
             k: int) -> bool:
    """True if any expected chunk appears in the top-k retrieved ids."""
    if not expected:
        raise ValueError("hit_at_k requires a non-empty expected list")
    top = retrieved_ids[:k]
    return any(cid in top for cid in expected)


def reciprocal_rank(retrieved_ids: list[str],
                    expected: tuple[str, ...] | list[str]) -> float:
    """1/rank of the first expected chunk (1-based); 0.0 if never retrieved."""
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in expected:
            return 1.0 / rank
    return 0.0


def expected_coverage(retrieved_ids: list[str],
                      expected: tuple[str, ...] | list[str],
                      k: int) -> float:
    """Share of the expected evidence set present in the top-k results.

    Unlike hit@k, this rewards retrieving *all* passages a multi-part answer
    needs, not just one of them.
    """
    if not expected:
        return 0.0
    return len(set(retrieved_ids[:k]) & set(expected)) / len(set(expected))


def subset_recall(retrieved_ids: list[str],
                  subset: tuple[str, ...] | list[str],
                  k: int) -> float | None:
    """Recall of a condition/exception subset; None when the item has none."""
    if not subset:
        return None
    return len(set(retrieved_ids[:k]) & set(subset)) / len(set(subset))


def _mean_or_none(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def aggregate_retrieval(item_results: list[dict],
                        ks: tuple[int, ...] = (1, 3, 5),
                        coverage_k: int | None = None) -> dict:
    """Macro-average retrieval metrics over answerable items.

    Each item_result needs: category, expected (tuple), retrieved (list of
    chunk ids in fused rank order).  Stage 2 adds expected coverage,
    condition/exception recall and duplicate rate; all are optional so
    existing callers keep working.
    """
    answerable = [r for r in item_results if r["expected"]]
    coverage_at = coverage_k if coverage_k is not None else max(ks)

    def block(rows: list[dict]) -> dict:
        condition_rows = [r for r in rows if r.get("expected_conditions")]
        exception_rows = [r for r in rows if r.get("expected_exceptions")]
        return {
            "n": len(rows),
            "hit_at": {f"hit@{k}": _mean(
                [1.0 if hit_at_k(r["retrieved"], r["expected"], k) else 0.0
                 for r in rows]) for k in ks},
            "mrr": _mean([reciprocal_rank(r["retrieved"], r["expected"])
                          for r in rows]),
            "expected_coverage": _mean(
                [expected_coverage(r["retrieved"], r["expected"], coverage_at)
                 for r in rows]),
            "condition_recall": _mean_or_none(
                [subset_recall(r["retrieved"], r["expected_conditions"],
                               coverage_at)
                 for r in condition_rows]),
            "exception_recall": _mean_or_none(
                [subset_recall(r["retrieved"], r["expected_exceptions"],
                               coverage_at)
                 for r in exception_rows]),
            "n_condition_items": len(condition_rows),
            "n_exception_items": len(exception_rows),
            "duplicate_rate": _mean(
                [float(r.get("duplicate_rate", 0.0) or 0.0) for r in rows]),
        }

    overall = block(answerable)
    by_category: dict[str, dict] = {}
    for cat in sorted({r["category"] for r in answerable}):
        by_category[cat] = block([r for r in answerable
                                  if r["category"] == cat])
    return {"overall": overall, "by_category": by_category}


# ---------------------------------------------------------------- generation

def status_correct(should_answer: bool, status: str) -> bool:
    """Answered when answerable; abstained (insufficient_evidence) when not.

    conflicting_evidence is never "correct" for a test item: no seeded item
    has two conflicting authoritative passages, so a conflict verdict counts
    as a miss either way (it must at least not be a silent wrong answer).
    """
    if should_answer:
        return status == "answered"
    return status == "insufficient_evidence"


def citation_coverage(answered_results: list[dict]) -> float:
    """Share of answered items whose text carries at least one valid [n]
    marker (i.e. the no_citations_in_answer warning did not fire)."""
    if not answered_results:
        return 0.0
    ok = [1.0 if "no_citations_in_answer" not in r["warnings"] else 0.0
          for r in answered_results]
    return _mean(ok)


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile (pct in 0..100); deterministic."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, int(round(pct / 100 * len(ordered))) - 1))
    return round(ordered[idx], 1)


def score_generation(item_results: list[dict]) -> dict:
    """Aggregate generation-mode outcomes.

    Each item_result needs: should_answer, status, warnings,
    retrieval_ms, generation_ms (generation_ms may be None when the LLM was
    skipped by the relevance floor), plus category and — for the critical
    abstention gate — critical_unanswerable.
    """
    n = len(item_results)
    # Infra errors (LLM timeout, connection failure) are reported separately
    # and excluded from the judgement-quality math — a timeout is not a
    # model verdict. A resume retries them. `evidence_only` is the same kind
    # of event: every free provider was unavailable, so the item was never
    # judged by the model. Counting it as a wrong answer would turn a quota
    # outage into a fake accuracy regression.
    errors = [r for r in item_results if r["status"] == "error"]
    degraded = [r for r in item_results if r["status"] == "evidence_only"]
    scored = [r for r in item_results
              if r["status"] not in ("error", "evidence_only")]
    abstain_expected = [r for r in scored if not r["should_answer"]]
    predicted_abstain = [r for r in scored
                         if r["status"] == "insufficient_evidence"]
    answered = [r for r in scored if r["status"] == "answered"]

    # Abstention quality: precision = of the abstentions, how many were due;
    # recall = of the due abstentions, how many happened.
    tp = len([r for r in predicted_abstain if not r["should_answer"]])
    precision = _mean([tp / len(predicted_abstain)]) if predicted_abstain else 1.0
    recall = _mean([tp / len(abstain_expected)]) if abstain_expected else 1.0

    # Critical abstention gate (evaluation plan §1): items where a fabricated
    # answer would cause real procedural harm — target 100% abstention.
    critical = [r for r in scored if r.get("critical_unanswerable")]
    critical_abstained = [r for r in critical
                          if r["status"] == "insufficient_evidence"]
    critical_rate = (round(len(critical_abstained) / len(critical), 4)
                     if critical else None)

    # Flagged for human review (plan §1 "Flagged" column): ambiguous items —
    # plus any critical item that did NOT abstain (individual review, §6).
    flagged = [
        {"id": r["id"], "category": r.get("category", ""), "status": r["status"],
         "critical": bool(r.get("critical_unanswerable")),
         "question": r.get("question", "")}
        for r in item_results
        if r.get("category") == "ambiguous"
        or (r.get("critical_unanswerable")
            and r["status"] != "insufficient_evidence")
    ]

    gen_lat = [r["generation_ms"] for r in scored
               if r.get("generation_ms") is not None]
    ret_lat = [r["retrieval_ms"] for r in item_results
               if r.get("retrieval_ms") is not None]
    return {
        "n": n,
        "errors": len(errors),
        "evidence_only": len(degraded),
        "status_correct_rate": _mean(
            [1.0 if status_correct(r["should_answer"], r["status"]) else 0.0
             for r in scored]),
        "answered": len(answered),
        "insufficient_evidence": len(predicted_abstain),
        "conflicting_evidence": len(
            [r for r in scored if r["status"] == "conflicting_evidence"]),
        "abstention_precision": precision,
        "abstention_recall": recall,
        "critical_abstention_rate": critical_rate,
        "n_critical": len(critical),
        "flagged": flagged,
        "citation_coverage": citation_coverage(answered),
        "latency_ms": {
            "retrieval_p50": percentile(ret_lat, 50),
            "retrieval_p95": percentile(ret_lat, 95),
            "generation_p50": percentile(gen_lat, 50),
            "generation_p95": percentile(gen_lat, 95),
        },
    }
