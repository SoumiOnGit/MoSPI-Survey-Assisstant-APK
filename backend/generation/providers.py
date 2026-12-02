"""LLM provider clients for the demo: local Ollama, Groq, Cloudflare.

The pipeline talks to one object with ``chat`` / ``chat_with_meta`` and a
``model`` attribute. This module supplies three implementations:

* :class:`~backend.generation.ollama_client.OllamaClient` - the existing local
  path (unchanged, imported here for the factory).
* :class:`OpenAICompatClient` - any OpenAI-compatible chat-completions
  endpoint. Groq and Cloudflare Workers AI both expose one, so the same client
  serves both; only the base URL, key and model differ.
* :class:`ProviderChain` - tries the free providers in order, skips a provider
  whose circuit is open, and raises :class:`GenerationUnavailable` when none
  can answer. The pipeline turns that into a labelled ``evidence_only``
  response instead of an error or an invented answer.

No paid fallback exists by design: the chain is built only from providers that
were explicitly configured, and a quota/auth/transport failure never escalates
to a paid tier.

Environment (all optional; ``MOSPI_LLM_PROVIDER`` defaults to ``ollama``):

    MOSPI_LLM_PROVIDER=groq|cloudflare|chain
    MOSPI_GROQ_API_KEY=...
    MOSPI_GROQ_MODEL=openai/gpt-oss-120b
    MOSPI_CLOUDFLARE_API_TOKEN=...
    MOSPI_CLOUDFLARE_ACCOUNT_ID=...
    MOSPI_CLOUDFLARE_MODEL=@cf/openai/gpt-oss-120b
    MOSPI_HOSTED_LLM_TIMEOUT_S=25
    MOSPI_HOSTED_LLM_MAX_TOKENS=600
    MOSPI_CIRCUIT_FAILURES=3
    MOSPI_CIRCUIT_COOLDOWN_S=120

Keys belong in the process environment (or a git-ignored local file loaded by
the shell). They are never written to the repository or to response payloads.
"""

from __future__ import annotations

import contextvars
import datetime
import logging
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Protocol

import httpx

from .. import config
from .ollama_client import OllamaClient

log = logging.getLogger(__name__)

_BEARER_RE = re.compile(r"(?i)(bearer\s+)[^\s\"']+")
_GROQ_KEY_RE = re.compile(r"\bgsk_[A-Za-z0-9_-]{10,}\b")
# Groq echoes its organization id in 429 bodies. It is not a credential, but it
# is an account identifier and the health endpoint must not publish one.
_GROQ_ORG_RE = re.compile(r"\borg_[A-Za-z0-9]{6,}\b")
_RETRY_IN_RE = re.compile(
    r"try again in\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|s|m|sec|secs|second|seconds|min|mins|minute|minutes)?",
    re.IGNORECASE)

# The API layer sets this before a generation is queued; the queue copies the
# context into its worker so every provider log line carries the same id.
_request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "mospi_request_id", default="-")


def set_request_id(value: str | None):
    """Set the request id for the current context (returns a reset token)."""
    return _request_id_var.set(value or "-")


def reset_request_id(token) -> None:
    try:
        _request_id_var.reset(token)
    except (ValueError, LookupError):  # pragma: no cover - defensive
        _request_id_var.set("-")


def current_request_id() -> str:
    return _request_id_var.get()


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 1)
    pos = (len(ordered) - 1) * q / 100.0
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    frac = pos - low
    return round(ordered[low] + (ordered[high] - ordered[low]) * frac, 1)


def parse_retry_after(headers, detail: str = "") -> float | None:
    """Seconds to wait, from ``Retry-After`` or Groq's body text.

    Accepts the header's seconds or HTTP-date form and messages such as
    "Please try again in 12.3s". Returns ``None`` when the provider did not
    advertise a window, in which case the circuit uses its normal cool-down.
    """
    raw = None
    if headers:
        try:
            raw = headers.get("retry-after") or headers.get("Retry-After")
        except (AttributeError, TypeError):
            raw = None
    if raw:
        text = str(raw).strip()
        try:
            return max(0.0, float(text))
        except ValueError:
            try:
                when = parsedate_to_datetime(text)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=datetime.timezone.utc)
                now = datetime.datetime.now(datetime.timezone.utc)
                return max(0.0, (when - now).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    match = _RETRY_IN_RE.search(detail or "")
    if match:
        value = float(match.group(1))
        unit = (match.group(2) or "s").lower()
        if unit.startswith("ms"):
            return value / 1000.0
        if unit.startswith("m"):
            return value * 60.0
        return value
    return None


def _category_for_status(status: int | None) -> str:
    if status == 429:
        return "quota"
    if status in (401, 403):
        return "auth"
    if status == 408:
        return "timeout"
    if status is not None and status >= 500:
        return "server"
    return "http_error"


def redact_secrets(text: object) -> str:
    """Remove configured credentials from an error string before it is logged.

    Provider error bodies are normally short JSON messages, but a proxy or a
    future provider could echo request headers. Defence in depth: replace the
    exact configured secrets plus common bearer/key shapes.
    """
    value = str(text)
    for secret in (config.GROQ_API_KEY, config.CLOUDFLARE_API_TOKEN,
                   config.CLOUDFLARE_ACCOUNT_ID):
        if secret and len(secret) >= 6:
            value = value.replace(secret, "***")
    value = _BEARER_RE.sub(r"\1***", value)
    value = _GROQ_KEY_RE.sub("gsk_***", value)
    value = _GROQ_ORG_RE.sub("org_***", value)
    return value


class ProviderError(RuntimeError):
    """One provider could not answer; another provider may still try."""

    def __init__(self, provider: str, message: str,
                 status: int | None = None, retryable: bool = True,
                 category: str = "provider_error",
                 retry_after_s: float | None = None):
        super().__init__(redact_secrets(f"{provider}: {message}"))
        self.provider = provider
        self.status = status
        self.retryable = retryable
        self.category = category
        self.retry_after_s = retry_after_s


class GenerationUnavailable(RuntimeError):
    """No configured provider could answer. The pipeline serves evidence only."""


class LLMClient(Protocol):
    """The surface the pipeline needs; Ollama and hosted clients both provide it."""

    model: str

    def chat(self, messages: list[dict]) -> str: ...

    def chat_with_meta(self, messages: list[dict]) -> tuple[str, dict]: ...

    def is_alive(self) -> bool: ...

    def has_model(self) -> bool: ...

    def warmup(self) -> None: ...


@dataclass
class CircuitBreaker:
    """Stop calling a failing provider for a cool-down period.

    Three consecutive failures open the circuit; after ``cooldown_s`` one trial
    request is allowed (half-open). A success closes it; another failure
    re-opens it for a fresh cool-down.

    A 429 opens the circuit immediately for the advertised ``Retry-After``
    window. The exhausted quota window is therefore never retried by this
    process; the request fails over to the next free provider (or returns
    ``evidence_only``).
    """

    threshold: int = 3
    cooldown_s: float = 120.0
    failures: int = 0
    opened_at: float | None = None
    open_for_s: float | None = None
    last_error: str = ""
    clock: object = time.monotonic

    @property
    def effective_cooldown(self) -> float:
        return self.open_for_s if self.open_for_s is not None else self.cooldown_s

    def available(self) -> bool:
        if self.opened_at is None:
            return True
        return (self.clock() - self.opened_at) >= self.effective_cooldown

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half-open" if self.available() else "open"

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None
        self.open_for_s = None
        self.last_error = ""

    def record_failure(self, error: str, *,
                       retry_after_s: float | None = None,
                       open_immediately: bool = False) -> None:
        self.failures += 1
        self.last_error = error[:300]
        if open_immediately:
            self.opened_at = self.clock()
            self.open_for_s = (max(1.0, float(retry_after_s))
                               if retry_after_s else self.cooldown_s)
        elif self.failures >= self.threshold:
            self.opened_at = self.clock()
            self.open_for_s = None

    def snapshot(self) -> dict:
        return {
            "state": self.state,
            "consecutive_failures": self.failures,
            "cooldown_s": self.cooldown_s,
            "open_for_s": self.open_for_s,
            "last_error": self.last_error,
        }


class ProviderStats:
    """Small thread-safe counter/latency window for /health."""

    def __init__(self, window: int = 50):
        self._lock = threading.Lock()
        self.requests = 0
        self.successes = 0
        self.failures = 0
        self.categories: dict[str, int] = {}
        self._latencies: deque[float] = deque(maxlen=max(1, int(window)))

    def record_request(self) -> None:
        with self._lock:
            self.requests += 1

    def record_success(self, latency_ms: float | None = None) -> None:
        with self._lock:
            self.successes += 1
            if latency_ms is not None:
                self._latencies.append(float(latency_ms))

    def record_failure(self, category: str,
                       latency_ms: float | None = None) -> None:
        with self._lock:
            self.failures += 1
            self.categories[category] = self.categories.get(category, 0) + 1
            if latency_ms is not None:
                self._latencies.append(float(latency_ms))

    def snapshot(self) -> dict:
        with self._lock:
            values = list(self._latencies)
            return {
                "requests": self.requests,
                "successes": self.successes,
                "failures": self.failures,
                "failure_categories": dict(self.categories),
                "latency_ms": {
                    "p50": _percentile(values, 50),
                    "p95": _percentile(values, 95),
                    "max": round(max(values), 1) if values else None,
                },
            }


class OpenAICompatClient:
    """Chat-completions client for Groq / Cloudflare Workers AI.

    One request per question; no internal retry loop. The provider chain is the
    retry mechanism, and it only moves to another *free* provider.
    """

    def __init__(self, *, provider: str, base_url: str, api_key: str,
                 model: str, timeout_s: float = 25.0,
                 temperature: float = 0.1, max_tokens: int = 600,
                 token_param: str = "max_tokens",
                 reasoning_effort: str | None = None,
                 include_reasoning: bool | None = None,
                 merge_system: bool = False,
                 extra_body: dict | None = None,
                 circuit_enforced: bool = False,
                 breaker_threshold: int | None = None,
                 breaker_cooldown_s: float | None = None,
                 stats_window: int | None = None):
        if not api_key:
            raise ValueError(f"{provider}: API key is not configured")
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.token_param = token_param
        self.reasoning_effort = reasoning_effort
        self.include_reasoning = include_reasoning
        self.merge_system = merge_system
        self.extra_body = extra_body or {}
        self._http = httpx.Client(timeout=timeout_s)
        # A single configured provider is wrapped by the factory with
        # circuit_enforced=True so it gets the same protection as the chain.
        # In a chain the chain owns the breaker, avoiding double counting.
        self.circuit_enforced = circuit_enforced
        self.breaker = CircuitBreaker(
            threshold=(config.CIRCUIT_FAILURE_THRESHOLD
                       if breaker_threshold is None else breaker_threshold),
            cooldown_s=(config.CIRCUIT_COOLDOWN_S
                        if breaker_cooldown_s is None else breaker_cooldown_s))
        self.stats = ProviderStats(
            window=(config.PROVIDER_LATENCY_WINDOW
                    if stats_window is None else stats_window))

    # -- health -----------------------------------------------------------
    def is_alive(self) -> bool:
        """Configured is the only claim we make without spending quota."""
        return bool(self.api_key)

    def has_model(self) -> bool:
        return bool(self.api_key)

    def warmup(self) -> None:
        """Hosted models are always loaded; do not spend quota on a warm-up."""
        return None

    # -- generation -------------------------------------------------------
    def _messages(self, messages: list[dict]) -> list[dict]:
        """GPT-OSS is trained without a system role; fold it into the user turn.

        Groq's own guidance for the gpt-oss family is to put all instructions in
        the user message. Local Ollama keeps the system/user split, so this is
        opt-in per provider.
        """
        if not self.merge_system:
            return messages
        system = "\n\n".join(
            str(m.get("content") or "") for m in messages
            if m.get("role") == "system").strip()
        rest = [m for m in messages if m.get("role") != "system"]
        if not system:
            return rest
        if rest and rest[0].get("role") == "user":
            first = dict(rest[0])
            first["content"] = f"{system}\n\n{first.get('content') or ''}"
            return [first] + rest[1:]
        return [{"role": "user", "content": system}] + rest

    def chat(self, messages: list[dict]) -> str:
        text, _ = self.chat_with_meta(messages)
        return text

    def chat_with_meta(self, messages: list[dict],
                       num_predict: int | None = None,
                       timeout_s: float | None = None) -> tuple[str, dict]:
        request_id = current_request_id()
        if self.circuit_enforced and not self.breaker.available():
            raise ProviderError(
                self.provider,
                f"circuit open after {self.breaker.failures} failure(s); "
                "not called",
                retryable=False, category="circuit_open")
        cap = self.max_tokens if num_predict is None else num_predict
        payload = {
            "model": self.model,
            "messages": self._messages(messages),
            "temperature": self.temperature,
            self.token_param: cap,
            "stream": False,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.include_reasoning is not None:
            payload["include_reasoning"] = self.include_reasoning
        if self.extra_body:
            payload.update(self.extra_body)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        # The chain may pass a shorter timeout when its overall budget is
        # nearly exhausted. Never lengthen the configured per-provider timeout.
        effective_timeout = self.timeout_s
        if timeout_s is not None:
            effective_timeout = max(0.1, min(self.timeout_s, float(timeout_s)))
        self.stats.record_request()
        started = time.perf_counter()
        try:
            response = self._http.post(
                f"{self.base_url}/chat/completions",
                json=payload, headers=headers, timeout=effective_timeout)
        except httpx.TimeoutException as exc:
            wall_ms = int((time.perf_counter() - started) * 1000)
            self._record_failure("timeout", wall_ms, request_id)
            raise ProviderError(
                self.provider,
                f"no response within {effective_timeout:.1f} s",
                retryable=True, category="timeout") from exc
        except httpx.HTTPError as exc:
            wall_ms = int((time.perf_counter() - started) * 1000)
            self._record_failure("transport", wall_ms, request_id)
            raise ProviderError(
                self.provider, f"transport error: {type(exc).__name__}",
                retryable=True, category="transport") from exc
        wall_ms = int((time.perf_counter() - started) * 1000)

        if response.status_code != 200:
            detail = self._error_detail(response)
            retryable = response.status_code in (408, 409, 425, 429) \
                or response.status_code >= 500
            category = _category_for_status(response.status_code)
            retry_after = parse_retry_after(
                getattr(response, "headers", None), detail)
            self._record_failure(category, wall_ms, request_id,
                                 retry_after_s=retry_after)
            raise ProviderError(
                self.provider,
                f"HTTP {response.status_code}: {detail}",
                status=response.status_code, retryable=retryable,
                category=category, retry_after_s=retry_after)

        try:
            data = response.json()
            text = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            self._record_failure("bad_response", wall_ms, request_id)
            raise ProviderError(
                self.provider, "unexpected response shape",
                status=response.status_code, retryable=True,
                category="bad_response") from exc
        if not isinstance(text, str) or not text.strip():
            self._record_failure("bad_response", wall_ms, request_id)
            raise ProviderError(
                self.provider, "empty completion",
                status=response.status_code, retryable=True,
                category="bad_response")

        usage = data.get("usage") or {}
        finish = (data["choices"][0].get("finish_reason")
                  if data.get("choices") else None)
        self.stats.record_success(wall_ms)
        if self.circuit_enforced:
            self.breaker.record_success()
        log.info(
            "provider_ok provider=%s request_id=%s model=%s latency_ms=%d "
            "http_status=%d prompt_tokens=%s completion_tokens=%s",
            self.provider, request_id, self.model, wall_ms,
            response.status_code, usage.get("prompt_tokens"),
            usage.get("completion_tokens"))
        meta = {
            "provider": self.provider,
            "model": self.model,
            "http_status": response.status_code,
            "retries": 0,
            "ttft_ms": None,          # non-streaming
            "wall_ms": wall_ms,
            "request_id": request_id,
            "latency_ms": wall_ms,
            "failure_category": None,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "prompt_ms": None,
            "eval_ms": None,
            "load_ms": None,
            "server_total_ms": wall_ms,
            "done_reason": finish,
        }
        return text, meta

    def _record_failure(self, category: str, wall_ms: int, request_id: str,
                        retry_after_s: float | None = None) -> None:
        """Count, log and (for a single provider) open the breaker."""
        self.stats.record_failure(category, wall_ms)
        if self.circuit_enforced:
            self.breaker.record_failure(
                f"{self.provider}: {category}",
                retry_after_s=retry_after_s,
                open_immediately=(category == "quota"))
        log.warning(
            "provider_fail provider=%s request_id=%s category=%s "
            "latency_ms=%d retry_after_s=%s circuit=%s",
            self.provider, request_id, category, wall_ms,
            retry_after_s, self.breaker.state)

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        """Short, key-free error text for logs (never includes headers)."""
        try:
            body = response.json()
        except ValueError:
            return redact_secrets(response.text[:200])
        error = body.get("error") if isinstance(body, dict) else None
        if isinstance(error, dict):
            detail = str(error.get("message") or error)[:200]
        elif error:
            detail = str(error)[:200]
        else:
            detail = str(body)[:200]
        return redact_secrets(detail)

    def status(self) -> dict:
        return {
            "provider": self.provider,
            "model": self.model,
            "configured": True,
            "circuit": self.breaker.snapshot(),
            "circuit_enforced": self.circuit_enforced,
            "stats": self.stats.snapshot(),
        }


class ProviderChain:
    """Ordered free providers with per-provider circuit breakers.

    ``budget_s`` bounds the whole attempt sequence. When the remaining budget
    is smaller than a provider's configured timeout, that provider gets the
    remaining time instead; once the budget is exhausted the chain stops and
    the pipeline serves ``evidence_only``. It never waits for a rate-limit
    window inside a request.
    """

    def __init__(self, clients: list, threshold: int = 3,
                 cooldown_s: float = 120.0, budget_s: float | None = None,
                 stats_window: int | None = None):
        if not clients:
            raise ValueError("provider chain needs at least one client")
        self.clients = clients
        self.budget_s = (config.PROVIDER_CHAIN_BUDGET_S
                         if budget_s is None else max(0.0, float(budget_s)))
        self.breakers = {
            id(client): CircuitBreaker(threshold=threshold, cooldown_s=cooldown_s)
            for client in clients
        }
        self._fallback_stats = {
            id(client): ProviderStats(
                window=(config.PROVIDER_LATENCY_WINDOW
                        if stats_window is None else stats_window))
            for client in clients if not hasattr(client, "stats")
        }
        self.failover_count = 0
        self.attempts = 0
        self.skipped_open = 0

    @property
    def model(self) -> str:
        return "|".join(getattr(c, "model", "?") for c in self.clients)

    def is_alive(self) -> bool:
        return any(c.is_alive() for c in self.clients)

    def has_model(self) -> bool:
        return any(c.has_model() for c in self.clients)

    def warmup(self) -> None:
        return None

    def chat(self, messages: list[dict]) -> str:
        text, _ = self.chat_with_meta(messages)
        return text

    def chat_with_meta(self, messages: list[dict],
                       num_predict: int | None = None) -> tuple[str, dict]:
        errors: list[str] = []
        skipped: list[str] = []
        request_id = current_request_id()
        started = time.monotonic()
        for client in self.clients:
            name = getattr(client, "provider", getattr(client, "model", "provider"))
            breaker = self.breakers[id(client)]
            elapsed = time.monotonic() - started
            remaining = self.budget_s - elapsed if self.budget_s > 0 else None
            # The first provider always gets its configured timeout; the
            # budget only prevents a *later* fallback from running long.
            if (remaining is not None and remaining <= 0.1
                    and self.attempts > 0):
                errors.append(
                    f"provider chain budget of {self.budget_s:.0f} s exhausted")
                log.warning(
                    "provider_budget_exhausted request_id=%s budget_s=%.1f "
                    "elapsed_ms=%d skipped=%s",
                    request_id, self.budget_s, int(elapsed * 1000), skipped)
                break
            if not breaker.available():
                self.skipped_open += 1
                skipped.append(name)
                log.info(
                    "provider_skipped provider=%s request_id=%s reason=circuit_open "
                    "state=%s retry_in_s=%s",
                    name, request_id, breaker.state,
                    round(breaker.effective_cooldown
                          - (breaker.clock() - breaker.opened_at), 1)
                    if breaker.opened_at is not None else None)
                continue
            self.attempts += 1
            fallback_stats = (self._fallback_stats.get(id(client))
                              if getattr(client, "stats", None) is None
                              else None)
            if fallback_stats is not None:
                fallback_stats.record_request()
            try:
                text, meta = self._invoke(client, messages, num_predict, remaining)
            except ProviderError as exc:
                breaker.record_failure(
                    str(exc), retry_after_s=exc.retry_after_s,
                    open_immediately=(exc.status == 429))
                self._record_failure(client, exc.category)
                errors.append(str(exc))
                log.warning(
                    "provider_failed provider=%s request_id=%s category=%s "
                    "status=%s retry_after_s=%s circuit=%s",
                    name, request_id, exc.category, exc.status,
                    exc.retry_after_s, breaker.state)
                continue
            breaker.record_success()
            if fallback_stats is not None:
                fallback_stats.record_success(meta.get("latency_ms"))
            if errors or skipped:
                self.failover_count += 1
                meta = dict(meta)
                meta["failover_from"] = errors + [
                    f"{s} (circuit open)" for s in skipped]
                log.info(
                    "provider_failover request_id=%s to=%s failures=%d "
                    "skipped=%s",
                    request_id, name, len(errors), skipped)
            return text, meta

        detail = "; ".join(errors) if errors else "all provider circuits are open"
        raise GenerationUnavailable(detail)

    def _invoke(self, client, messages: list[dict],
                num_predict: int | None,
                remaining_s: float | None) -> tuple[str, dict]:
        """Call a client, passing the remaining chain budget when supported."""
        if isinstance(client, OpenAICompatClient) and remaining_s is not None:
            return client.chat_with_meta(
                messages, num_predict=num_predict, timeout_s=remaining_s)
        return client.chat_with_meta(messages, num_predict=num_predict)

    def _record_failure(self, client, category: str,
                        latency_ms: float | None = None) -> None:
        # Real clients record their own stats inside chat_with_meta; only test
        # doubles and other clients without stats need the chain-level counter.
        if getattr(client, "stats", None) is None:
            stats = self._fallback_stats.get(id(client))
            if stats is not None:
                stats.record_failure(category, latency_ms)

    def status(self) -> list[dict]:
        out = []
        for client in self.clients:
            info = client.status() if hasattr(client, "status") else {
                "provider": getattr(client, "provider", "ollama"),
                "model": getattr(client, "model", ""),
            }
            info = dict(info)
            info["circuit"] = self.breakers[id(client)].snapshot()
            if "stats" not in info:
                stats = self._fallback_stats.get(id(client))
                if stats is not None:
                    info["stats"] = stats.snapshot()
            out.append(info)
        return out

    def chain_stats(self) -> dict:
        return {
            "attempts": self.attempts,
            "failovers": self.failover_count,
            "skipped_open_circuit": self.skipped_open,
            "budget_s": self.budget_s,
        }


def _groq_client() -> OpenAICompatClient | None:
    if not config.GROQ_API_KEY:
        return None
    return OpenAICompatClient(
        provider="groq",
        base_url=config.GROQ_BASE_URL,
        api_key=config.GROQ_API_KEY,
        model=config.GROQ_MODEL,
        timeout_s=config.HOSTED_LLM_TIMEOUT_S,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=config.HOSTED_LLM_MAX_TOKENS,
        # Groq's GPT-OSS docs: use max_completion_tokens, keep reasoning short,
        # and put instructions in the user turn rather than a system prompt.
        token_param="max_completion_tokens",
        reasoning_effort=config.GROQ_REASONING_EFFORT,
        include_reasoning=False,
        merge_system=True,
    )


def _cloudflare_client() -> OpenAICompatClient | None:
    if not config.CLOUDFLARE_API_TOKEN or not config.CLOUDFLARE_ACCOUNT_ID:
        return None
    base_url = (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{config.CLOUDFLARE_ACCOUNT_ID}/ai/v1"
    )
    return OpenAICompatClient(
        provider="cloudflare",
        base_url=base_url,
        api_key=config.CLOUDFLARE_API_TOKEN,
        model=config.CLOUDFLARE_MODEL,
        timeout_s=config.HOSTED_LLM_TIMEOUT_S,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=config.HOSTED_LLM_MAX_TOKENS,
        merge_system=True,
        # Fail fast instead of sitting in Workers AI's capacity queue.
        extra_body=({"options": {"rejectIfBusy": True}}
                    if config.CLOUDFLARE_REJECT_IF_BUSY else None),
    )


def build_llm_client(provider: str | None = None):
    """Build a client without ever adding a paid fallback.

    ``provider`` is an optional override for the key smoke test
    (``scripts/check_providers.py``), so Groq, Cloudflare and the chain can be
    checked independently without restarting the process. The backend passes
    no override and uses ``MOSPI_LLM_PROVIDER``.
    """
    provider = (provider or config.LLM_PROVIDER or "ollama").strip().lower()
    if provider not in ("ollama", "groq", "cloudflare", "chain"):
        raise ValueError(
            f"unknown provider {provider!r}; expected ollama, groq, "
            "cloudflare or chain")
    if provider == "ollama":
        return OllamaClient(
            config.OLLAMA_URL, config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
            timeout_s=config.LLM_TIMEOUT_S,
            num_predict=config.LLM_NUM_PREDICT,
            keep_alive=config.LLM_KEEP_ALIVE,
            num_thread=config.LLM_NUM_THREAD,
        )

    clients = []
    if provider in ("groq", "chain"):
        client = _groq_client()
        if client:
            clients.append(client)
        else:
            log.warning("MOSPI_LLM_PROVIDER=%s but MOSPI_GROQ_API_KEY is unset",
                        provider)
    if provider in ("cloudflare", "chain"):
        client = _cloudflare_client()
        if client:
            clients.append(client)
        else:
            log.warning("MOSPI_LLM_PROVIDER=%s but Cloudflare credentials are "
                        "unset", provider)
    if not clients:
        raise ValueError(
            f"MOSPI_LLM_PROVIDER={provider!r} has no configured provider; set "
            "MOSPI_GROQ_API_KEY and/or MOSPI_CLOUDFLARE_API_TOKEN + "
            "MOSPI_CLOUDFLARE_ACCOUNT_ID")
    if len(clients) == 1:
        # A single provider gets the same breaker protection as the chain, so
        # a Groq-only demo does not hammer an exhausted 429 window.
        clients[0].circuit_enforced = True
        return clients[0]
    return ProviderChain(
        clients,
        threshold=config.CIRCUIT_FAILURE_THRESHOLD,
        cooldown_s=config.CIRCUIT_COOLDOWN_S,
        budget_s=config.PROVIDER_CHAIN_BUDGET_S,
    )
