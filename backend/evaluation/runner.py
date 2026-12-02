"""Evaluation runner: executes the test set against retrieval and/or the
full RAG pipeline and renders the markdown/JSON reports from
docs/evaluation.md §3.

Retrieval mode is fast (no LLM). Generation mode additionally calls the
local Ollama model per answerable item and scores answer status, abstention
discipline, and citation coverage; items that trigger the relevance floor
return immediately without an LLM call.
"""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass
from pathlib import Path

from .. import config
from .dataset import TestItem
from .metrics import (aggregate_retrieval, percentile, score_generation,
                      status_correct)


class CheckpointMismatch(RuntimeError):
    """Checkpoint on disk was produced with a different dataset/config —
    refusing to mix results from incompatible runs."""


def _load_checkpoint(path: Path, run_meta: dict) -> dict[str, dict]:
    """Read completed item results from a checkpoint file.

    The first line must carry a header matching run_meta exactly; a trailing
    corrupt line (process killed mid-write) is silently dropped.
    """
    done: dict[str, dict] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            if lineno == 0:
                raise CheckpointMismatch(f"corrupt checkpoint header: {path}")
            continue          # partial line from a killed run — drop it
        if lineno == 0:
            if rec.get("_meta") != run_meta:
                raise CheckpointMismatch(
                    f"checkpoint {path} was made with a different "
                    f"dataset/config:\n  on disk: {rec.get('_meta')}\n"
                    f"  requested: {run_meta}\n"
                    "Delete the checkpoint (or rerun with matching options) "
                    "to start fresh.")
            continue
        if "id" in rec:
            if rec.get("status") in ("error", "evidence_only"):
                # transient infra failure (timeout, provider quota/outage) — a
                # resume retries it instead of treating the degradation as final
                done.pop(rec["id"], None)
            else:
                done[rec["id"]] = rec
    return done


def _append_checkpoint(path: Path, result: dict, run_meta: dict) -> None:
    """Append one completed item (header line first); flushed immediately so
    a killed run loses at most the in-flight item."""
    fresh = not path.exists()
    with path.open("a", encoding="utf-8") as fh:
        if fresh:
            fh.write(json.dumps({"_meta": run_meta}, ensure_ascii=False) + "\n")
        fh.write(json.dumps(result, ensure_ascii=False) + "\n")
        fh.flush()

# Provisional development targets from docs/evaluation.md §3 (PRD §8.1):
# development targets, not guarantees — the report always shows actuals.
TARGET_RECALL_AT_5 = 0.90
TARGET_CITATION_COVERAGE = 0.90
TARGET_ANSWER_CORRECTNESS = 0.85      # expert rating — not machine-measurable
TARGET_CRITICAL_ABSTENTION = 1.00


@dataclass
class RunConfig:
    mode: str = "retrieval"                 # "retrieval" | "generation"
    retrieval_mode: str = "baseline"        # "baseline" | "plan"
    top_k: int = 6                          # must match pipeline default for gen mode
    candidate_k: int = 40
    semantic_weight: float = 0.5
    ks: tuple[int, ...] = (1, 3, 5, 10)
    limit: int | None = None
    survey: str | None = None


def _select(items: list[TestItem], config: RunConfig) -> list[TestItem]:
    selected = [i for i in items if config.survey is None or i.survey_id == config.survey]
    if config.limit is not None:
        selected = selected[:config.limit]
    return selected


def _retrieve(retriever, item: TestItem, run: RunConfig):
    """Run the configured retrieval path for one item.

    Returns ``(results, timings, plan)``.  Baseline is the unchanged
    ``search()`` path; plan is only used when requested and supported, so the
    existing evaluation harness and fakes keep working.
    """
    if run.retrieval_mode == "plan" and hasattr(retriever, "search_plan"):
        plan = retriever.search_plan(
            item.question, survey_id=item.survey_id, top_k=run.top_k,
            candidate_k=run.candidate_k, semantic_weight=run.semantic_weight,
            evidence_budget=config.PLAN_EVIDENCE_BUDGET,
            max_subquestions=config.PLAN_MAX_SUBQUESTIONS,
            max_queries=config.PLAN_MAX_QUERIES,
            variant_weight=config.PLAN_VARIANT_WEIGHT,
            neighbor_limit=config.PLAN_NEIGHBOR_LIMIT,
            neighbor_anchors=config.PLAN_NEIGHBOR_ANCHORS,
            neighbor_factor=config.PLAN_NEIGHBOR_FACTOR,
            max_tokens=config.PLAN_MAX_TOKENS,
        )
        return plan.results, plan.timings, plan
    results = retriever.search(
        item.question, survey_id=item.survey_id, top_k=run.top_k,
        candidate_k=run.candidate_k, semantic_weight=run.semantic_weight)
    return results, {}, None


def run_retrieval(items: list[TestItem], retriever, config: RunConfig,
                  progress: bool = False) -> list[dict]:
    """Score hybrid retrieval only — fast, no LLM involved."""
    out = []
    selected = _select(items, config)
    for i, item in enumerate(selected, 1):
        if progress:
            print(f"[{i}/{len(selected)}] {item.id}", flush=True)
        t0 = time.perf_counter()
        results, retrieval_timings, plan = _retrieve(retriever, item, config)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        out.append({
            "id": item.id, "category": item.category, "survey_id": item.survey_id,
            "question": item.question, "expected": item.expected_chunks,
            "expected_conditions": item.expected_condition_chunks,
            "expected_exceptions": item.expected_exception_chunks,
            "expected_pages": item.expected_pages,
            "verified": item.verified,
            "should_answer": item.should_answer,
            "critical_unanswerable": item.critical_unanswerable,
            "retrieval_mode": config.retrieval_mode,
            "retrieved": [r.chunk["chunk_id"] for r in results],
            "retrieved_sections": [
                " > ".join(x for x in (r.chunk["chapter"], r.chunk["section"]) if x)
                or "(front matter)" for r in results],
            "retrieval_ms": elapsed_ms,
            "duplicate_rate": retrieval_timings.get("duplicate_rate", 0.0),
            "plan_queries": retrieval_timings.get("plan_queries"),
            "neighbors": retrieval_timings.get("neighbors", 0),
            "subquestions": (len(plan.analysis.subquestions)
                             if plan is not None else 0),
        })
    return out


def run_generation(items: list[TestItem], pipeline, config: RunConfig,
                   progress: bool = False,
                   checkpoint_path: str | Path | None = None,
                   run_meta: dict | None = None) -> list[dict]:
    """Full RAG run: retrieval metrics + answer status via the real pipeline.

    When checkpoint_path is given, each completed item is appended to it and
    items already present (for a matching run_meta) are skipped — a killed
    run resumes instead of restarting (~30-60 s/item on CPU is too costly
    to lose). Returns results in dataset order.
    """
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else None
    done: dict[str, dict] = {}
    if ckpt is not None and run_meta is not None and ckpt.exists():
        done = _load_checkpoint(ckpt, run_meta)
    out = list(done.values())
    selected = _select(items, config)
    pending = [i for i in selected if i.id not in done]
    if hasattr(pipeline, "use_plan"):
        # Keep the generation run and its retrieval metrics on the same path.
        pipeline.use_plan = config.retrieval_mode == "plan"
    if done and progress:
        print(f"resuming from checkpoint: {len(done)} done, "
              f"{len(pending)} to go", flush=True)
    for i, item in enumerate(pending, 1):
        if progress:
            print(f"[{i}/{len(pending)}] {item.id}", flush=True)
        t0 = time.perf_counter()
        results = None
        retrieval_timings = {}
        plan = None
        retrieval_ms = None
        try:
            results, retrieval_timings, plan = _retrieve(
                pipeline.retriever, item, config)
            retrieval_ms = int((time.perf_counter() - t0) * 1000)
            answer = pipeline.ask(item.question, survey_id=item.survey_id,
                                  top_k=config.top_k)
        except Exception as e:      # one slow/failed item must not kill a
            # ~45-min run: record it as status=error; resume retries errors.
            # retrieval_ms stays None if the search itself failed, and keeps the
            # measured value if retrieval succeeded but generation timed out —
            # never the wall time of the failed LLM call.
            if progress:
                print(f"    ! {type(e).__name__}: {e}", flush=True)
            results = results or []
            answer = {"status": "error",
                      "warnings": [f"error:{type(e).__name__}"],
                      "answer": {}, "citations": [],
                      "provenance": {"latency_ms": {"generation": None}}}
        gen_ms = answer["provenance"]["latency_ms"]["generation"]
        result = {
            "id": item.id, "category": item.category, "survey_id": item.survey_id,
            "question": item.question, "expected": item.expected_chunks,
            "expected_conditions": item.expected_condition_chunks,
            "expected_exceptions": item.expected_exception_chunks,
            "expected_pages": item.expected_pages,
            "verified": item.verified,
            "should_answer": item.should_answer,
            "critical_unanswerable": item.critical_unanswerable,
            "retrieval_mode": config.retrieval_mode,
            "retrieved": [r.chunk["chunk_id"] for r in results],
            "retrieved_sections": [
                " > ".join(x for x in (r.chunk["chapter"], r.chunk["section"]) if x)
                or "(front matter)" for r in results],
            "retrieval_ms": retrieval_ms,
            "duplicate_rate": retrieval_timings.get("duplicate_rate", 0.0),
            "plan_queries": retrieval_timings.get("plan_queries"),
            "neighbors": retrieval_timings.get("neighbors", 0),
            "subquestions": (len(plan.analysis.subquestions)
                             if plan is not None else 0),
            "status": answer["status"],
            "warnings": answer["warnings"],
            "generation_ms": gen_ms,
            "answer_head": (answer["answer"].get("instruction")
                            or answer["answer"].get("limitation") or "")[:200],
            "answer": answer["answer"],       # full five-part text for blind
            "citation_chunk_ids": [c["chunk_id"] for c in answer["citations"]],  # expert review
        }
        out.append(result)
        if ckpt is not None and run_meta is not None:
            _append_checkpoint(ckpt, result, run_meta)
    order = {item.id: n for n, item in enumerate(selected)}
    out.sort(key=lambda r: order[r["id"]])
    return out


# ------------------------------------------------------------------- report

def build_report(item_results: list[dict], config: RunConfig, meta: dict) -> dict:
    retrieval = aggregate_retrieval(item_results, ks=config.ks)
    report = {
        "mode": config.mode,
        "meta": meta,
        "config": {
            "top_k": config.top_k, "candidate_k": config.candidate_k,
            "semantic_weight": config.semantic_weight, "ks": list(config.ks),
            "survey": config.survey, "n_items": len(item_results),
            "retrieval_mode": config.retrieval_mode,
        },
        "retrieval": retrieval,
    }
    if config.mode == "generation":
        report["generation"] = score_generation(item_results)
    report["latency_retrieval_ms"] = {
        "p50": percentile([r["retrieval_ms"] for r in item_results], 50),
        "p95": percentile([r["retrieval_ms"] for r in item_results], 95),
    }
    report["failures"] = _failures(item_results, config)
    return report


def _failures(item_results: list[dict], config: RunConfig) -> list[dict]:
    """Error-analysis table rows: anything not cleanly right."""
    rows = []
    # Error analysis uses the widest reported cut-off (usually 10) so it agrees
    # with the coverage metric.  hit@1/3/5 still show the narrower ranks; an
    # item whose continuation is reached at rank 7 by neighbour expansion is
    # not a retrieval miss when the plan budget includes it.
    coverage_k = max(config.ks) if config.ks else config.top_k
    for r in item_results:
        problems = []
        if r["expected"]:
            top = r["retrieved"][:coverage_k]
            if not any(cid in top for cid in r["expected"]):
                problems.append("retrieval_miss")
            elif len(set(top) & set(r["expected"])) < len(set(r["expected"])):
                problems.append("partial_coverage")
        if config.mode == "generation":
            if not status_correct(r["should_answer"], r["status"]):
                problems.append(f"status:{r['status']}")
            if r["status"] == "answered" and "no_citations_in_answer" in r["warnings"]:
                problems.append("no_inline_citations")
        if problems:
            # Deliberately no answer text here: the failures table feeds the
            # committed report, and answers are manual-derived. Full answers
            # live in the (local-only) per-item dump for expert review.
            rows.append({
                "id": r["id"], "category": r["category"],
                "question": r["question"],
                "expected": ", ".join(r["expected"]) or "(abstain)",
                "top_retrieved": "; ".join(r["retrieved_sections"][:3]),
                "problems": ", ".join(problems),
                **({"status": r["status"]}
                   if config.mode == "generation" else {}),
            })
    return rows


def _write_targets(buf: io.StringIO, report: dict) -> None:
    """§6 target-vs-actual table; every metric shows the measured value."""
    buf.write("## Targets vs actual (docs/evaluation.md §3)\n\n")
    buf.write("| Metric | Target | Actual | Basis |\n|---|---|---|---|\n")
    ret = report["retrieval"]["overall"]
    hit5 = ret["hit_at"].get("hit@5")
    if hit5 is not None:
        buf.write(f"| Recall@5 (answerable items) | ≥ {TARGET_RECALL_AT_5:.2f} "
                  f"| {hit5:.2f} over {ret['n']} items | automated |\n")
    hit10 = ret["hit_at"].get("hit@10")
    if hit10 is not None:
        buf.write(f"| Recall@10 (answerable items) | report "
                  f"| {hit10:.2f} over {ret['n']} items | automated |\n")
    buf.write(f"| Expected evidence coverage | report "
              f"| {ret.get('expected_coverage', 0.0):.2f} | automated "
              f"(all expected passages in top-k) |\n")
    cond = ret.get("condition_recall")
    buf.write(f"| Condition evidence recall | report | "
              f"{'n/a' if cond is None else f'{cond:.2f}'} "
              f"({ret.get('n_condition_items', 0)} items) | automated |\n")
    exc = ret.get("exception_recall")
    buf.write(f"| Exception/exclusion evidence recall | report | "
              f"{'n/a' if exc is None else f'{exc:.2f}'} "
              f"({ret.get('n_exception_items', 0)} items) | automated |\n")
    buf.write(f"| Duplicate retrieval rate | report "
              f"| {ret.get('duplicate_rate', 0.0):.2f} | automated "
              "(merged plan queries) |\n")
    lat = report["latency_retrieval_ms"]
    buf.write(f"| Retrieval latency p50 / p95 (ms) | report "
              f"| {lat['p50']:.0f} / {lat['p95']:.0f} | automated |\n")
    if "generation" in report:
        gen = report["generation"]
        buf.write(f"| Citation coverage (answered items) | "
                  f"≥ {TARGET_CITATION_COVERAGE:.2f} | "
                  f"{gen['citation_coverage']:.2f} | automated proxy — per-citation "
                  "content check pending expert |\n")
        crit = gen.get("critical_abstention_rate")
        crit_cell = (f"{crit:.2f} ({gen['n_critical']} items)"
                     if crit is not None else "n/a (no critical items in scope)")
        buf.write(f"| Critical abstention | {TARGET_CRITICAL_ABSTENTION:.2f} "
                  f"| {crit_cell} | automated gate |\n")
        buf.write(f"| Answer correctness (expert rating) | "
                  f"≥ {TARGET_ANSWER_CORRECTNESS:.2f} | not assessed | expert "
                  "review pending (PRD §15) |\n")
        buf.write(f"| Status correct (all items) | report | "
                  f"{gen['status_correct_rate']:.2f} | automated |\n")
        gl = gen["latency_ms"]
        buf.write(f"| Generation latency p50 / p95 (ms) | report "
                  f"| {gl['generation_p50']:.0f} / {gl['generation_p95']:.0f} "
                  "| automated |\n")
    else:
        buf.write("| Answer correctness / status / citation content | "
                  "see §3 targets | not assessed | generation mode not run "
                  "in this pass |\n")
    buf.write("\n")


def render_markdown(report: dict) -> str:
    buf = io.StringIO()
    meta = report["meta"]
    cfg = report["config"]
    buf.write(f"# Evaluation report — {report['mode']} mode\n\n")
    buf.write("| Run property | Value |\n|---|---|\n")
    for key, value in meta.items():
        buf.write(f"| {key} | {value} |\n")
    buf.write("\n")

    _write_targets(buf, report)

    ret = report["retrieval"]
    buf.write("## Retrieval quality\n\n")
    buf.write("Answerable items only. `hit@k` = share where an expected chunk "
              "appears in the top k; MRR = mean 1/rank of the first expected chunk.\n\n")
    buf.write("| Category | n | " + " | ".join(f"hit@{k}" for k in cfg["ks"])
              + " | MRR | Coverage |\n")
    buf.write("|---" * (len(cfg["ks"]) + 4) + "|\n")

    def row(name: str, d: dict) -> str:
        cells = " | ".join(f"{d['hit_at'][f'hit@{k}']:.2f}" for k in cfg["ks"])
        coverage = d.get("expected_coverage", 0.0)
        return (f"| {name} | {d['n']} | {cells} | {d['mrr']:.2f} "
                f"| {coverage:.2f} |\n")

    for cat, d in ret["by_category"].items():
        buf.write(row(cat, d))
    buf.write(row("**overall**", ret["overall"]))
    buf.write("\n")

    if "generation" in report:
        gen = report["generation"]
        buf.write("## Answer status & discipline\n\n")
        buf.write("| Metric | Value |\n|---|---|\n")
        buf.write(f"| Items | {gen['n']} |\n")
        if gen.get("errors"):
            buf.write(f"| Infra errors (LLM timeout etc.; excluded from rates, "
                      f"retried on resume) | {gen['errors']} |\n")
        if gen.get("evidence_only"):
            buf.write(f"| Evidence-only (provider quota/outage; excluded from "
                      f"rates, retried on resume) | {gen['evidence_only']} |\n")
        buf.write(f"| Status correct | {gen['status_correct_rate']:.2f} |\n")
        buf.write(f"| Answered / abstained / conflict | {gen['answered']} / "
                  f"{gen['insufficient_evidence']} / {gen['conflicting_evidence']} |\n")
        buf.write(f"| Abstention precision / recall | {gen['abstention_precision']:.2f} / "
                  f"{gen['abstention_recall']:.2f} |\n")
        buf.write(f"| Citation coverage (answered items) | {gen['citation_coverage']:.2f} |\n")
        lat = gen["latency_ms"]
        buf.write(f"| Retrieval p50 / p95 (ms) | {lat['retrieval_p50']:.0f} / "
                  f"{lat['retrieval_p95']:.0f} |\n")
        buf.write(f"| Generation p50 / p95 (ms) | {lat['generation_p50']:.0f} / "
                  f"{lat['generation_p95']:.0f} |\n")
        buf.write("\n")

        flagged = gen["flagged"]
        buf.write("## Flagged for expert review\n\n")
        if not flagged:
            buf.write("None.\n\n")
        else:
            buf.write("Ambiguous items (evaluation plan §1, \"Flagged\" column) "
                      "plus any critical item whose outcome requires individual "
                      "review (§6).\n\n")
            buf.write("| Id | Category | Status | Critical | Question |\n")
            buf.write("|---|---|---|---|---|\n")
            for fl in flagged:
                q = fl["question"][:70].replace("|", "\\|")
                buf.write(f"| {fl['id']} | {fl['category']} | {fl['status']} | "
                          f"{'yes' if fl['critical'] else 'no'} | {q} |\n")
            buf.write("\n")

    failures = report["failures"]
    buf.write("## Failures / error analysis\n\n")
    if not failures:
        buf.write("None — every item met its expectation.\n")
    else:
        buf.write("| Id | Category | Problem | Question | Expected | Top retrieved |\n")
        buf.write("|---|---|---|---|---|---|\n")
        for f in failures:
            q = f["question"][:70].replace("|", "\\|")
            exp = f["expected"][:60].replace("|", "\\|")
            top = f["top_retrieved"][:90].replace("|", "\\|")
            buf.write(f"| {f['id']} | {f['category']} | {f['problems']} | {q} "
                      f"| {exp} | {top} |\n")
    buf.write("\n---\n*Expert review pending (PRD §11): ground truth was derived "
              "from the ingested manuals by the project, not yet independently "
              "validated by a survey subject-matter expert. No seeded "
              "conflicting-document items exist — each survey has exactly one "
              "approved manual version in the corpus — so FR-09 conflict "
              "detection is covered by unit tests and becomes live-testable "
              "when a second version is ingested.*\n")
    return buf.getvalue()


def write_reports(report: dict, out_dir: str | Path, mode: str,
                  item_results: list[dict] | None = None) -> dict[str, Path]:
    """Write markdown + JSON reports and (when given) the raw per-item dump.

    The items file preserves every question's retrieval ranks, status, and
    full five-part answer — the input the expert-review layer (plan §4.3)
    and regression comparisons (§4.5) work from.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "markdown": out / f"evaluation_{mode}.md",
        "json": out / f"evaluation_{mode}.json",
    }
    paths["markdown"].write_text(render_markdown(report), encoding="utf-8")
    paths["json"].write_text(json.dumps(report, indent=2, ensure_ascii=False),
                             encoding="utf-8")
    if item_results is not None:
        paths["items"] = out / f"evaluation_{mode}_items.jsonl"
        with paths["items"].open("w", encoding="utf-8") as fh:
            for r in item_results:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return paths
