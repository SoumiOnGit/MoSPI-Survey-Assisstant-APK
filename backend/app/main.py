"""FastAPI backend (M4) — implements docs/api.md v1 contract.

Run:  uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
Serves the local demonstration network only (PRD §8.4); no auth in MVP.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager

import yaml
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .. import config
from ..generation.ollama_client import GenerationTimeout, ModelUnavailable
from ..generation.pipeline import RagPipeline
from ..generation.prompts import PROMPT_VERSION
from ..generation.providers import (build_llm_client, reset_request_id,
                                    set_request_id)
from .cache import AnswerCache, make_key
from .queue import (GenerationQueue, QueueFull, QueueTimeout, RequestConflict)

# One line per request: timings and token counts, never question/answer text.
_ask_log = logging.getLogger("mospi.ask")
if not _ask_log.handlers:
    _ask_handler = logging.StreamHandler()
    _ask_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    _ask_log.addHandler(_ask_handler)
    _ask_log.setLevel(logging.INFO)
    _ask_log.propagate = False


# --------------------------------------------------------------------- errors

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")


def request_id_from(request: Request) -> str:
    """Echo a sane client id or mint one; never log an attacker-controlled blob."""
    supplied = (request.headers.get("X-Request-ID") or "").strip()
    if supplied and _REQUEST_ID_RE.match(supplied):
        return supplied
    return uuid.uuid4().hex


def error_response(status_code: int, code: str, message: str, retryable: bool,
                   headers: dict | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "retryable": retryable}},
        headers=headers or None,
    )


class _UnavailableClient:
    """Health placeholder when the configured provider cannot be built.

    Keeps ``/health`` answerable (so the operator can see ``index_error``)
    without pretending that Ollama is the active provider.
    """

    model = "unavailable"

    def is_alive(self) -> bool:
        return False

    def has_model(self) -> bool:
        return False

    def warmup(self) -> None:
        return None

    def chat(self, messages):
        raise ModelUnavailable("no LLM provider is configured")

    def chat_with_meta(self, messages):
        raise ModelUnavailable("no LLM provider is configured")


def _fallback_client():
    try:
        return build_llm_client()
    except Exception as exc:
        logging.getLogger("mospi.app").warning(
            "LLM provider configuration failed: %s", exc)
        return _UnavailableClient()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.started = time.time()
    app.state.pipeline = None
    app.state.pipeline_error = None
    app.state.answer_cache = (
        AnswerCache(config.CACHE_MAX_ENTRIES, ttl_s=config.CACHE_TTL_S)
        if config.CACHE_ENABLED else None)
    app.state.response_counts = {}
    app.state.evidence_only_count = 0
    app.state.metrics_lock = threading.Lock()
    # The queue is the admission mechanism for this single uvicorn worker.
    # It replaces the old semaphore; keep generation_slots at None so the
    # legacy branch is only reachable when a test sets it explicitly.
    app.state.generation_slots = None
    app.state.generation_queue = (
        GenerationQueue(
            max_active=config.GENERATION_MAX_ACTIVE,
            max_queue=config.GENERATION_QUEUE_SIZE,
            max_wait_s=config.GENERATION_MAX_WAIT_S,
            registry_size=config.REQUEST_REGISTRY_SIZE,
            hard_timeout_s=config.GENERATION_HARD_TIMEOUT_S,
        ) if config.GENERATION_QUEUE_ENABLED else None)
    try:
        app.state.pipeline = RagPipeline.from_index()
    except Exception as e:  # missing index -> degraded, /health reports it
        app.state.pipeline_error = str(e)
    if app.state.pipeline is not None:
        # Best-effort warm-up: load the embedding model now so the first user
        # query doesn't pay the load cost. Failures leave it lazy (first query
        # will retry) and never take the server down.
        try:
            app.state.pipeline.retriever.embedder.encode(
                ["MoSPI survey assistant startup warm-up"]
            )
            app.state.warmup_warning = None
        except Exception as e:  # pragma: no cover - environment dependent
            app.state.warmup_warning = f"embedder warm-up deferred: {e}"
        # Optional LLM warm-up: loads the 1.9 GB model and its prompt cache at
        # startup instead of on the first field question. Off by default here;
        # MOSPI_LLM_WARMUP=1 enables it for field deployments.
        if config.LLM_WARMUP:
            try:
                app.state.pipeline.client.warmup()
            except Exception as e:  # pragma: no cover - environment dependent
                app.state.llm_warmup_warning = f"LLM warm-up deferred: {e}"
    app.state.client = (app.state.pipeline.client if app.state.pipeline
                        else _fallback_client())
    try:
        yield
    finally:
        queue = getattr(app.state, "generation_queue", None)
        if queue is not None:
            queue.shutdown()

app = FastAPI(title="MoSPI Survey-Specific AI Expert Assistant",
              version="0.5.0", lifespan=lifespan)

# The Flutter UI can also be run in a browser (web build) for demonstrations;
# browsers enforce CORS, so local origins are allowed explicitly. The Android
# APK is not a browser origin and does not rely on this. Nothing outside the
# machine's own loopback is exposed (PRD 8.4: LAN-scoped service, no auth).
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_timing_middleware(request: Request, call_next):
    """Record when the request entered the server, for the ask trace.

    This measures the whole server-side request (including FastAPI routing and
    response serialisation) and exposes it as an additive response header. It
    also assigns/echoes ``X-Request-ID`` for every response, including errors,
    so a client can poll ``GET /api/v1/requests/{id}`` while it waits.
    """
    request.state.received_at = time.perf_counter()
    request.state.request_id = request_id_from(request)
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    if request.url.path == "/api/v1/ask":
        server_ms = int((time.perf_counter() - request.state.received_at) * 1000)
        response.headers["X-MoSPI-Server-Ms"] = str(server_ms)
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return error_response(422, "validation_error", str(exc.errors()), retryable=False)


@app.exception_handler(ModelUnavailable)
async def model_unavailable_handler(request: Request, exc: ModelUnavailable):
    return error_response(503, "model_unavailable", str(exc), retryable=True)


@app.exception_handler(GenerationTimeout)
async def generation_timeout_handler(request: Request, exc: GenerationTimeout):
    return error_response(504, "generation_timeout", str(exc), retryable=True)


@app.exception_handler(Exception)
async def internal_error_handler(request: Request, exc: Exception):
    # docs/api.md §5: unexpected failures return the envelope, details only
    # in the server log — never leak internals to clients.
    import logging
    logging.getLogger("mospi.app").exception("unhandled error on %s", request.url.path)
    return error_response(500, "internal_error", "unexpected server failure",
                          retryable=True)


# ------------------------------------------------------------------- schemas

class AskRequest(BaseModel):
    # Length is checked in the endpoint so >2000 chars maps to the
    # contract's 413 question_too_long (not a generic 422 schema error).
    question: str = Field(min_length=1)
    survey_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=config.MAX_TOP_K)
    language: str = "auto"


# ----------------------------------------------------------------- endpoints

def _translation_status(pipeline: RagPipeline | None) -> dict:
    """Hindi bridge status for /health. Checks the files, loads nothing."""
    translator = pipeline.translator if pipeline else None
    if translator is None:
        return {"enabled": False, "backend": None, "installed": False,
                "loaded": {}}
    models = [getattr(translator, "hi_en_model", None),
              getattr(translator, "en_hi_model", None)]
    return {
        "enabled": bool(translator.enabled),
        "backend": getattr(translator, "backend", "nllb"),
        "models": [m for m in models if m],
        "installed": bool(translator.enabled and translator.models_present),
        "loaded": translator.loaded,
    }


@app.get("/health")
def health() -> dict:
    """Safe operational status. Never returns keys, prompts or questions."""
    pipeline: RagPipeline | None = app.state.pipeline
    client = app.state.client
    index_ready = pipeline is not None
    llm_alive = client.is_alive()
    surveys = pipeline.retriever.surveys if pipeline else []
    degraded = not (index_ready and llm_alive)
    warmup = getattr(app.state, "warmup_warning", None)
    llm_warmup = getattr(app.state, "llm_warmup_warning", None)
    cache = getattr(app.state, "answer_cache", None)
    queue = getattr(app.state, "generation_queue", None)
    counts = dict(getattr(app.state, "response_counts", {}) or {})
    providers = client.status() if hasattr(client, "status") else None
    chain_stats = (client.chain_stats()
                   if hasattr(client, "chain_stats") else None)
    return {
        "status": "degraded" if degraded else "ok",
        "index_ready": index_ready,
        "index_version": pipeline.index_version if pipeline else None,
        "retrieval_ready": index_ready and bool(surveys),
        "llm": client.model,
        "llm_provider": getattr(config, "LLM_PROVIDER", None),
        "llm_loaded": llm_alive,
        "embedding_backend": (
            getattr(getattr(pipeline.retriever, "embedder", None),
                    "backend", "torch") if pipeline else None),
        **({"llm_providers": providers} if providers else {}),
        **({"provider_chain": chain_stats} if chain_stats else {}),
        "embeddings": (pipeline.retriever.vindex.model_name if pipeline
                       else config.EMBEDDINGS_MODEL),
        "surveys_indexed": surveys,
        "translation": _translation_status(pipeline),
        "uptime_s": round(time.time() - app.state.started, 1),
        "generation_queue": (queue.stats() if queue is not None
                             else {"enabled": False}),
        **({"answer_cache": cache.stats()} if cache else {}),
        "responses": counts,
        "evidence_only_count": int(counts.get("evidence_only", 0)),
        **({"index_error": app.state.pipeline_error} if app.state.pipeline_error else {}),
        **({"embedder_warning": warmup} if warmup else {}),
        **({"llm_warmup_warning": llm_warmup} if llm_warmup else {}),
    }


@app.get("/api/v1/surveys")
def list_surveys() -> dict:
    """Survey picker data (FR-10). Title/version come from the manifest (the
    metadata authority), page counts from the build record — joined by
    document_id."""
    import json

    surveys = []
    for chunks_file in sorted(config.PROCESSED_DIR.glob("*/chunks.jsonl")):
        survey_id = chunks_file.parent.name
        manifest_path = config.PROCESSED_DIR.parent / "raw" / survey_id / "manifest.yaml"
        manifest = {}
        if manifest_path.is_file():
            manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        build_meta_path = config.PROCESSED_DIR / survey_id / "build_meta.json"
        pages_by_doc: dict[str, int] = {}
        if build_meta_path.is_file():
            meta = json.loads(build_meta_path.read_text(encoding="utf-8"))
            pages_by_doc = {d["document_id"]: d.get("n_pages", 0)
                            for d in meta.get("documents", [])}
        documents = [{
            "document_id": d.get("document_id", ""),
            "title": d.get("title", ""),
            "version": d.get("version", ""),
            "effective_date": str(d.get("effective_date", "")),
            "pages_indexed": pages_by_doc.get(d.get("document_id"), 0),
        } for d in (manifest.get("documents") or [])]
        surveys.append({
            "survey_id": survey_id,
            "name": manifest.get("survey_name", survey_id),
            "round": manifest.get("round", ""),
            "documents": documents,
            "pages_total": sum(d["pages_indexed"] for d in documents),
        })
    return {"surveys": surveys}


def _request_key(pipeline: RagPipeline, survey_id: str, language: str,
                 top_k: int, question: str) -> tuple:
    """Every input that can change the answer, including version markers."""
    context = (
        config.CACHE_KEY_VERSION,
        config.SEMANTIC_WEIGHT,
        config.CANDIDATE_K,
        config.RELEVANCE_FLOOR,
        getattr(pipeline.client, "model", ""),
        PROMPT_VERSION,
        # Stage 2 planning changes the evidence set, so its knobs belong in
        # the key even though the cache policy itself is unchanged.
        config.RETRIEVAL_PLAN_ENABLED,
        config.PLAN_EVIDENCE_BUDGET,
        config.PLAN_MAX_SUBQUESTIONS,
        config.PLAN_MAX_QUERIES,
        config.PLAN_VARIANT_WEIGHT,
        config.PLAN_NEIGHBOR_LIMIT,
        config.PLAN_NEIGHBOR_ANCHORS,
        config.PLAN_NEIGHBOR_FACTOR,
        config.PLAN_MAX_TOKENS,
    )
    if config.RULE_ENGINE_ENABLED:
        # Only when the engine can change the answer. Disabled requests keep
        # exactly the previous key, so their cache entries remain valid.
        context = context + (
            config.RULE_CACHE_KEY_VERSION,
            getattr(pipeline, "rule_registry_version", None),
            config.RULE_ENGINE_APPROVED_ONLY,
        )
    return make_key(
        getattr(pipeline, "index_version", None), survey_id, language,
        top_k, question,
        context=context,
    )


def _count_response(status: str | None) -> None:
    counts = getattr(app.state, "response_counts", None)
    if counts is None:
        return
    key = status or "unknown"
    lock = getattr(app.state, "metrics_lock", None)
    if lock is None:
        counts[key] = counts.get(key, 0) + 1
        app.state.evidence_only_count = counts.get("evidence_only", 0)
        return
    with lock:
        counts[key] = counts.get(key, 0) + 1
        app.state.evidence_only_count = counts.get("evidence_only", 0)


@app.post("/api/v1/ask", response_model=None)
def ask(req: AskRequest, request: Request):
    """Returns the ask payload on success, or the docs/api.md error envelope."""
    request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex
    token = set_request_id(request_id)
    try:
        return _ask(req, request, request_id)
    finally:
        reset_request_id(token)


def _ask(req: AskRequest, request: Request, request_id: str):
    handler_started = time.perf_counter()
    received_at = getattr(request.state, "received_at", handler_started)
    t_preprocess = time.perf_counter()
    pipeline: RagPipeline | None = app.state.pipeline
    if pipeline is None:
        return error_response(503, "index_not_ready",
                              "knowledge base unavailable — run ingestion "
                              f"and build_index.py ({app.state.pipeline_error})",
                              retryable=True)

    question = req.question.strip()
    if not question:
        return error_response(400, "bad_request", "question is blank", retryable=False)
    if len(question) > config.MAX_QUESTION_CHARS:
        return error_response(413, "question_too_long",
                              f"question exceeds {config.MAX_QUESTION_CHARS} characters",
                              retryable=False)

    survey_id = req.survey_id
    known = pipeline.retriever.surveys
    if survey_id is None:
        if len(known) == 1:
            survey_id = known[0]
        else:
            return error_response(400, "bad_request",
                                  f"survey_id is required; indexed surveys: {known}",
                                  retryable=False)
    elif survey_id not in known:
        return error_response(404, "survey_not_found",
                              f"survey {survey_id!r} is not indexed; indexed: {known}",
                              retryable=False)

    top_k = min(req.top_k or config.DEFAULT_TOP_K, config.MAX_TOP_K)
    language = (req.language or "auto").strip().lower()
    if language not in ("auto", "en", "hi"):
        return error_response(400, "bad_request",
                              "language must be one of: auto, en, hi",
                              retryable=False)
    preprocess_ms = round((time.perf_counter() - t_preprocess) * 1000, 1)
    started = time.perf_counter()
    cache = getattr(app.state, "answer_cache", None)
    queue = getattr(app.state, "generation_queue", None)
    request_key = _request_key(pipeline, survey_id, language, top_k, question)
    t_cache = time.perf_counter()
    if cache is not None:
        cached = cache.get(request_key)
        if cached is not None:
            cache_lookup_ms = round((time.perf_counter() - t_cache) * 1000, 1)
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            provenance = cached.setdefault("provenance", {})
            provenance["cache"] = "hit"
            provenance["request_id"] = request_id
            provenance["queue"] = {"wait_ms": 0.0, "processing_ms": 0.0,
                                   "position_at_submit": 0,
                                   "deduplicated": False}
            # The answer is reused, so retrieval/generation took no time now.
            provenance["latency_ms"] = {"retrieval": 0, "generation": 0,
                                        "checks": 0, "total": elapsed_ms}
            provenance["timings_ms"] = {
                "cache_hit": True,
                "http_preprocess_ms": preprocess_ms,
                "cache_lookup_ms": cache_lookup_ms,
                "pipeline_call_ms": 0.0,
                "request_to_handler_ms": round(
                    (handler_started - received_at) * 1000, 1),
                "handler_total_ms": round(
                    (time.perf_counter() - handler_started) * 1000, 1),
                "backend_total_ms": round(
                    (time.perf_counter() - received_at) * 1000, 1),
            }
            _count_response(cached.get("status"))
            if queue is not None:
                queue.record_result(request_id, request_key,
                                    cached.get("status"))
            _log_ask(survey_id, provenance, cached.get("status"), elapsed_ms,
                     cache_state="hit", request_id=request_id,
                     queue_wait_ms=0.0, deduplicated=False)
            return cached

    cache_lookup_ms = round((time.perf_counter() - t_cache) * 1000, 1)
    slots = getattr(app.state, "generation_slots", None)
    t_pipeline = time.perf_counter()
    queue_wait_ms = 0.0
    processing_ms = None
    position_at_submit = 0
    deduplicated = False
    if slots is not None:
        # Legacy explicit semaphore: kept so a caller/test can opt out of the
        # queue without changing the endpoint.
        if not slots.acquire(timeout=config.GENERATION_QUEUE_TIMEOUT_S):
            return error_response(
                503, "server_busy",
                "all answer slots are busy; please retry shortly",
                retryable=True)
        try:
            response = pipeline.ask(question, survey_id=survey_id,
                                    top_k=top_k, language=language)
        finally:
            slots.release()
    elif queue is not None:
        try:
            job, deduplicated = queue.submit(
                request_key, request_id,
                lambda: pipeline.ask(question, survey_id=survey_id,
                                     top_k=top_k, language=language))
        except QueueFull:
            return error_response(
                429, "queue_full",
                "The assistant is handling the maximum number of questions. "
                "Please try again in a few seconds.",
                retryable=True,
                headers={"Retry-After": str(config.GENERATION_RETRY_AFTER_S)})
        except RequestConflict:
            return error_response(
                409, "request_id_conflict",
                "This request id was already used for a different question.",
                retryable=False)
        try:
            response = queue.wait(job)
        except QueueTimeout as exc:
            code = ("queue_timeout" if exc.phase == "queued"
                    else "generation_timeout")
            return error_response(
                504, code, str(exc), retryable=True,
                headers={"Retry-After": str(config.GENERATION_RETRY_AFTER_S)})
        queue_wait_ms = job.queue_wait_ms or 0.0
        processing_ms = job.processing_ms
        position_at_submit = job.queue_position
    else:
        # Queue disabled (or no lifespan): run directly, exactly as before.
        response = pipeline.ask(question, survey_id=survey_id, top_k=top_k,
                                language=language)
        position_at_submit = 0
    pipeline_call_ms = round((time.perf_counter() - t_pipeline) * 1000, 1)

    # Cache only a validated, cited answer. evidence_only, abstentions,
    # conflicts, weak/citation-less answers and provider errors never enter.
    if cache is not None:
        cache.put_if_cacheable(request_key, response)

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    provenance = response.setdefault("provenance", {})
    provenance["request_id"] = request_id
    provenance["cache"] = "miss" if cache is not None else "off"
    provenance["queue"] = {
        "wait_ms": round(queue_wait_ms, 1),
        "processing_ms": processing_ms,
        "position_at_submit": position_at_submit,
        "deduplicated": deduplicated,
    }
    timings = provenance.setdefault("timings_ms", {})
    timings.update({
        "http_preprocess_ms": preprocess_ms,
        "cache_lookup_ms": cache_lookup_ms,
        "pipeline_call_ms": pipeline_call_ms,
        "queue_wait_ms": round(queue_wait_ms, 1),
        "request_to_handler_ms": round(
            (handler_started - received_at) * 1000, 1),
        "handler_total_ms": round(
            (time.perf_counter() - handler_started) * 1000, 1),
        "backend_total_ms": round(
            (time.perf_counter() - received_at) * 1000, 1),
    })
    _count_response(response.get("status"))
    _log_ask(survey_id, provenance, response.get("status"), elapsed_ms,
             cache_state="miss" if cache is not None else "off",
             request_id=request_id, queue_wait_ms=queue_wait_ms,
             deduplicated=deduplicated)
    return response


@app.get("/api/v1/requests/{request_id}")
def request_status(request_id: str):
    """Lifecycle status only — never the question, answer or citations."""
    queue = getattr(app.state, "generation_queue", None)
    if queue is None:
        return error_response(404, "request_not_found",
                              "request tracking is disabled", retryable=False)
    status = queue.status(request_id)
    if status is None:
        return error_response(
            404, "request_not_found",
            "unknown or expired request id", retryable=False)
    return status


def _log_ask(survey_id: str | None, provenance: dict, status: str | None,
             wall_ms: int, cache_state: str, request_id: str = "-",
             queue_wait_ms: float = 0.0, deduplicated: bool = False) -> None:
    """Timings and token counts only — never the question or answer text."""
    latency = provenance.get("latency_ms") or {}
    metrics = provenance.get("llm_metrics") or {}
    timings = provenance.get("timings_ms") or {}
    retrieval = timings.get("retrieval") or {}
    calls = timings.get("llm_calls") or []
    call = calls[0] if calls else {}
    _ask_log.info(
        "ask request_id=%s survey=%s q_lang=%s a_lang=%s status=%s cache=%s "
        "wall_ms=%d queue_wait_ms=%.1f deduplicated=%s "
        "retrieval_ms=%s embedding_ms=%s faiss_ms=%s bm25_ms=%s rrf_ms=%s "
        "generation_ms=%s prompt_build_ms=%s checks_ms=%s total_ms=%s "
        "llm_calls=%d provider=%s http_status=%s prompt_tokens=%s "
        "completion_tokens=%s prompt_ms=%s eval_ms=%s ttft_ms=%s",
        request_id, survey_id, provenance.get("question_language"),
        provenance.get("answer_language"), status, cache_state, wall_ms,
        queue_wait_ms, deduplicated,
        latency.get("retrieval"), retrieval.get("query_embedding_ms"),
        retrieval.get("faiss_ms"), retrieval.get("bm25_ms"),
        retrieval.get("rrf_ms"), latency.get("generation"),
        timings.get("prompt_build_ms"), latency.get("checks"),
        latency.get("total"), len(calls), call.get("provider"),
        call.get("http_status"),
        metrics.get("prompt_tokens"), metrics.get("completion_tokens"),
        metrics.get("prompt_ms"), metrics.get("eval_ms"),
        metrics.get("ttft_ms"),
    )
