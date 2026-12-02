"""Central configuration for the MoSPI RAG backend (PRD §8.5: config-driven).

Everything the deployment may need to swap — models, paths, limits — lives
here, not hard-coded in modules. Defaults target the reference hardware:
8 GB RAM laptop, CPU-only, local Ollama, rupee-0 budget.
"""

from __future__ import annotations

import os
from pathlib import Path

# The assistant must work with no public internet (PRD §9): never contact the
# Hugging Face Hub at runtime — the embedding model comes from the local cache
# (docs/setup.md step 2). Set before any transformers/sentence_transformers import.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]

# --- knowledge base -----------------------------------------------------------
INDEX_DIR = Path(os.environ.get("MOSPI_INDEX_DIR", REPO_ROOT / "data" / "index" / "hybrid_v1"))
PROCESSED_DIR = Path(os.environ.get("MOSPI_PROCESSED_DIR", REPO_ROOT / "data" / "processed"))

# --- retrieval ----------------------------------------------------------------
EMBEDDINGS_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Passages handed to the LLM. 5 keeps the same hit@5 on the 56-item retrieval
# set as 6 (0.87) while dropping one passage; 4 loses two expected passages
# (0.83). See docs/performance.md.
DEFAULT_TOP_K = int(os.environ.get("MOSPI_TOP_K", "5"))
MAX_TOP_K = 20               # API clamp (docs/api.md)
CANDIDATE_K = 40             # per-retriever pool before RRF fusion
SEMANTIC_WEIGHT = 0.5        # 0=keyword only, 1=semantic only
# Relevance floor for abstention (FR-08): MiniLM cosine between a genuine
# paraphrase and its passage is typically >= ~0.40; unrelated text sits
# below ~0.30. If the best passage is under the floor AND BM25 found no
# term overlap, the documentation does not support an answer — abstain.
RELEVANCE_FLOOR = 0.30

# --- Stage 2 retrieval planning ------------------------------------------------
# The plan path is additive: search() is unchanged, and the pipeline falls back
# to it for test doubles. Disable with MOSPI_RETRIEVAL_PLAN=0.
RETRIEVAL_PLAN_ENABLED = os.environ.get(
    "MOSPI_RETRIEVAL_PLAN", "1") == "1"
# Upper bound on evidence passages after merge (direct + neighbours). It is
# only exceeded when the caller's top_k is larger; top_k is never reduced.
PLAN_EVIDENCE_BUDGET = int(os.environ.get(
    "MOSPI_PLAN_EVIDENCE_BUDGET", "8"))
PLAN_MAX_SUBQUESTIONS = int(os.environ.get(
    "MOSPI_PLAN_MAX_SUBQUESTIONS", "3"))
# Total search queries including abbreviation expansions. Keeps CPU latency
# bounded on the 8 GB reference laptop.
PLAN_MAX_QUERIES = int(os.environ.get(
    "MOSPI_PLAN_MAX_QUERIES", "6"))
# Variants are retrieval aids, not user intent; their weight must stay below
# the original (1.0) and subquestions (0.8).
PLAN_VARIANT_WEIGHT = float(os.environ.get(
    "MOSPI_PLAN_VARIANT_WEIGHT", "0.35"))
# Neighbour expansion: at most two adjacent chunks, from the first two direct
# anchors, discounted so they cannot outrank their anchor.
PLAN_NEIGHBOR_LIMIT = int(os.environ.get(
    "MOSPI_PLAN_NEIGHBOR_LIMIT", "2"))
PLAN_NEIGHBOR_ANCHORS = int(os.environ.get(
    "MOSPI_PLAN_NEIGHBOR_ANCHORS", "2"))
PLAN_NEIGHBOR_FACTOR = float(os.environ.get(
    "MOSPI_PLAN_NEIGHBOR_FACTOR", "0.35"))
# Soft prompt budget (characters/4). top_k direct passages are always kept;
# the default leaves room for two neighbours on top of ~6 direct passages
# (the corpus median chunk is ~1 KB, so 4000 tokens ≈ 16 KB of prompt).
PLAN_MAX_TOKENS = int(os.environ.get(
    "MOSPI_PLAN_MAX_TOKENS", "4000"))

# --- generation (local Ollama by default — no paid APIs, PRD §9) ---------------
OLLAMA_URL = os.environ.get("MOSPI_OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.environ.get("MOSPI_LLM_MODEL", "qwen2.5:3b")
LLM_TEMPERATURE = 0.1        # low: procedural answers must be deterministic-ish
# 3B Q4 on the reference CPU: ~20-40 s warm, up to ~90 s on cold model load
# (first request after Ollama evicts an idle model). 120 s covers both.
LLM_TIMEOUT_S = float(os.environ.get("MOSPI_LLM_TIMEOUT_S", "120"))
# Upper bound on generated tokens. The observed answers on the evaluation set
# are 130-290 tokens; a cap protects the 120 s deadline if the 3B model starts
# to ramble. -1 keeps Ollama's unbounded default (used by the baseline).
LLM_NUM_PREDICT = int(os.environ.get("MOSPI_LLM_NUM_PREDICT", "320"))
# Keep the model (and Ollama's prompt cache) resident between field questions.
LLM_KEEP_ALIVE = os.environ.get("MOSPI_LLM_KEEP_ALIVE", "30m")
# Load the model during startup instead of on the first user request.
LLM_WARMUP = os.environ.get("MOSPI_LLM_WARMUP", "1") == "1"
# 0 = let Ollama choose; the performance report measures a physical-core value.
LLM_NUM_THREAD = int(os.environ.get("MOSPI_LLM_NUM_THREAD", "0"))
# PROMPT_VERSION lives in backend.generation.prompts (single source of truth).

# --- hosted free-tier providers (demo) ----------------------------------------
# "ollama" (default) keeps the fully local path. "groq", "cloudflare" or
# "chain" use free-tier endpoints; there is no paid fallback. Keys come from
# the environment and are never written to the repository or a response.
LLM_PROVIDER = os.environ.get("MOSPI_LLM_PROVIDER", "ollama").strip().lower()

GROQ_API_KEY = os.environ.get("MOSPI_GROQ_API_KEY", "").strip()
GROQ_BASE_URL = os.environ.get(
    "MOSPI_GROQ_BASE_URL", "https://api.groq.com/openai/v1")
GROQ_MODEL = os.environ.get("MOSPI_GROQ_MODEL", "openai/gpt-oss-120b")
# GPT-OSS reasons before answering. "low" keeps the demo inside the 5-10 s
# target and preserves completion-token quota; raise it only for hard cases.
GROQ_REASONING_EFFORT = os.environ.get(
    "MOSPI_GROQ_REASONING_EFFORT", "low").strip().lower() or None

CLOUDFLARE_API_TOKEN = os.environ.get("MOSPI_CLOUDFLARE_API_TOKEN", "").strip()
CLOUDFLARE_ACCOUNT_ID = os.environ.get("MOSPI_CLOUDFLARE_ACCOUNT_ID", "").strip()
CLOUDFLARE_MODEL = os.environ.get(
    "MOSPI_CLOUDFLARE_MODEL", "@cf/openai/gpt-oss-120b")
# Workers AI can queue a synchronous request when capacity is short. The demo
# must fail over instead of making the user wait, so ask it to reject busy.
CLOUDFLARE_REJECT_IF_BUSY = os.environ.get(
    "MOSPI_CLOUDFLARE_REJECT_IF_BUSY", "1").strip().lower() not in ("0", "false", "no")

# 15 s is long enough for a 600-token answer on a warm free-tier endpoint and
# short enough that a stuck provider cannot make the user wait minutes. With
# two providers the worst case is bounded at ~30 s, then evidence_only.
HOSTED_LLM_TIMEOUT_S = float(
    os.environ.get("MOSPI_HOSTED_LLM_TIMEOUT_S", "15"))
# Four-section answers run 300-450 tokens; 600 leaves headroom without inviting
# rambling. Token quota is the binding free-tier constraint.
HOSTED_LLM_MAX_TOKENS = int(
    os.environ.get("MOSPI_HOSTED_LLM_MAX_TOKENS", "600"))

# Circuit breaker: stop calling a provider after N consecutive failures and
# retry it after the cool-down. A 429 opens the circuit immediately for the
# advertised Retry-After window (or the cool-down if none is given), so the
# same exhausted quota window is never retried. Failover is only to another
# free provider.
CIRCUIT_FAILURE_THRESHOLD = int(
    os.environ.get("MOSPI_CIRCUIT_FAILURES", "3"))
CIRCUIT_COOLDOWN_S = float(
    os.environ.get("MOSPI_CIRCUIT_COOLDOWN_S", "120"))
# Total wall-clock budget for one Groq -> Cloudflare attempt sequence. A slow
# fallback is cut off at the remaining budget instead of blocking the queue.
# Never increase this merely to raise answer counts.
PROVIDER_CHAIN_BUDGET_S = float(
    os.environ.get("MOSPI_PROVIDER_CHAIN_BUDGET_S", "20"))
# Recent per-provider latency samples exposed (p50/p95) by /health.
PROVIDER_LATENCY_WINDOW = int(
    os.environ.get("MOSPI_PROVIDER_LATENCY_WINDOW", "50"))

# --- generation admission (bounded, single-instance queue) --------------------
# One laptop runs one uvicorn worker, so an in-process queue is the only
# correct admission mechanism: it is shared by every HTTP connection that
# process serves. The queue is NOT distributed. Running --workers 2+ or a
# multi-instance host would give each process its own limits; do not do that.
#
# One active external generation is the safe default for the free Groq tier:
# a complex request is ~1.5-2K tokens and the free tier allows ~8K TPM.
# MOSPI_GENERATION_MAX_ACTIVE raises it only if measurements justify it.
GENERATION_QUEUE_ENABLED = os.environ.get(
    "MOSPI_GENERATION_QUEUE", "1") == "1"
_LEGACY_CONCURRENCY = int(
    os.environ.get("MOSPI_MAX_CONCURRENT_GENERATIONS", "0") or "0")
GENERATION_MAX_ACTIVE = max(1, int(os.environ.get(
    "MOSPI_GENERATION_MAX_ACTIVE",
    str(_LEGACY_CONCURRENCY if _LEGACY_CONCURRENCY > 0 else 1))))
# Waiting requests beyond the active slot. 14 + 1 active = 15 clients, which
# matches the demonstration. The 16th concurrent unique question is rejected
# with 429 queue_full rather than joining an unbounded queue.
GENERATION_QUEUE_SIZE = max(0, int(
    os.environ.get("MOSPI_GENERATION_QUEUE_SIZE", "14")))
GENERATION_QUEUE_TIMEOUT_S = float(
    os.environ.get("MOSPI_GENERATION_QUEUE_TIMEOUT_S", "30"))
# Maximum time a request may wait for a worker to start it. After this the
# request gets 504 queue_timeout and its queued job is cancelled.
GENERATION_MAX_WAIT_S = float(os.environ.get(
    "MOSPI_GENERATION_MAX_WAIT_S", str(GENERATION_QUEUE_TIMEOUT_S)))
# Absolute bound on one accepted request once processing starts. The provider
# chain has its own smaller budget; this is the last-resort guard so a wedged
# provider can never hold a web request open forever.
GENERATION_HARD_TIMEOUT_S = float(
    os.environ.get("MOSPI_GENERATION_HARD_TIMEOUT_S", "120"))
GENERATION_RETRY_AFTER_S = max(1, int(
    os.environ.get("MOSPI_GENERATION_RETRY_AFTER_S", "5")))
# Completed request status is kept in memory for polling clients.
REQUEST_REGISTRY_SIZE = max(16, int(
    os.environ.get("MOSPI_REQUEST_REGISTRY_SIZE", "200")))

# Retained for compatibility with the pre-queue admission control. The queue
# supersedes it; 0 still means "no semaphore" on the legacy path.
MAX_CONCURRENT_GENERATIONS = _LEGACY_CONCURRENCY

# --- Stage 3 deterministic rule engine ----------------------------------------
# Disabled by default.  When disabled the pipeline does no rule work at all and
# behaves exactly as before.  Enable with MOSPI_RULE_ENGINE=1.
RULE_ENGINE_ENABLED = os.environ.get("MOSPI_RULE_ENGINE", "0") == "1"
RULE_REGISTRY_DIR = Path(os.environ.get(
    "MOSPI_RULE_REGISTRY", REPO_ROOT / "data" / "rules" / "pilot"))
# Runtime loads non-strictly: one bad rule is excluded, not fatal.  Authoring
# tools and tests use strict validation.
RULE_REGISTRY_STRICT = os.environ.get(
    "MOSPI_RULE_REGISTRY_STRICT", "0") == "1"
# Only verification.status == "approved" may produce a conclusive outcome.
RULE_ENGINE_APPROVED_ONLY = True
# Included in the cache key only when the engine is enabled.
RULE_CACHE_KEY_VERSION = "1"

# --- response cache -----------------------------------------------------------
# Exact-repeat cache at the API boundary; keyed by index version, survey,
# language, top_k, retrieval configuration, prompt version and normalised
# question. In-memory and per-process: cold after restart, which is safe
# because every key component is versioned. Disabled during latency benchmarks.
CACHE_ENABLED = os.environ.get("MOSPI_CACHE", "1") == "1"
CACHE_MAX_ENTRIES = int(os.environ.get("MOSPI_CACHE_SIZE", "256"))
CACHE_TTL_S = float(os.environ.get("MOSPI_CACHE_TTL_S", "3600"))
# Bump when the cache key shape or the cacheability policy changes.
CACHE_KEY_VERSION = os.environ.get("MOSPI_CACHE_KEY_VERSION", "3")

# --- Hindi bridge (language support) -------------------------------------------
# Hindi questions are bridged to the English index with a dedicated translation
# model, and the grounded English answer is rendered in Hindi. The generator
# itself (3B) cannot write reliable Hindi on this hardware, so it is never
# asked to: see docs/hindi.md.
#
# Default: NLLB-200-distilled-600M, one multilingual model for both directions.
# Measured on this corpus it is far better than the opus-mt pair ("किरायेदार"
# -> "tenant", "मैनुअल" -> "manual", fluent Hindi prose), at ~5 s per sentence
# and ~2.4 GB RAM. The lighter opus-mt pair (~300 MB each, ~1 s) stays supported:
#   MOSPI_MT_HI_EN=Helsinki-NLP/opus-mt-hi-en MOSPI_MT_EN_HI=Helsinki-NLP/opus-mt-en-hi
# MOSPI_TRANSLATION selects the bridge:
#   "1" / "true" / "nllb" -> local NLLB (default, unchanged)
#   "0" / "false"         -> disabled (Hindi fails closed)
#   "groq"                -> cloud translation through the Groq client (no local model)
_TRANSLATION_SETTING = os.environ.get("MOSPI_TRANSLATION", "1").strip().lower()
TRANSLATION_BACKEND = _TRANSLATION_SETTING
TRANSLATION_ENABLED = _TRANSLATION_SETTING not in ("0", "false", "off", "no", "")
MT_MODEL_HI_EN = os.environ.get(
    "MOSPI_MT_HI_EN", "facebook/nllb-200-distilled-600M")
MT_MODEL_EN_HI = os.environ.get(
    "MOSPI_MT_EN_HI", "facebook/nllb-200-distilled-600M")
# Beam width for both translation directions. Greedy (1) cut a measured
# Hindi answer pass from 46.5 s to 28.6 s with comparable prose; set 2 to
# restore the older, slightly slower NLLB output.
MT_NUM_BEAMS = int(os.environ.get("MOSPI_MT_BEAMS", "1"))

# --- API ----------------------------------------------------------------------
API_HOST = os.environ.get("MOSPI_API_HOST", "0.0.0.0")  # phone must reach it on local Wi-Fi
API_PORT = int(os.environ.get("MOSPI_API_PORT", "8000"))
MAX_QUESTION_CHARS = 2000
