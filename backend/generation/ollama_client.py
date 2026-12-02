"""Thin HTTP client for a LOCAL Ollama server (PRD §9: no paid APIs).

Endpoint: POST {url}/api/chat with stream=false. Failures map to the API
contract's error semantics: connection problems -> ModelUnavailable (503),
deadline exceeded -> GenerationTimeout (504).
"""

from __future__ import annotations

import time

import httpx


class OllamaError(RuntimeError):
    """Base class for Ollama transport/generation failures."""


class ModelUnavailable(OllamaError):
    """Server unreachable, model not pulled, or model crashed."""


class GenerationTimeout(OllamaError):
    """Inference exceeded the configured deadline."""


class OllamaClient:
    def __init__(self, base_url: str, model: str,
                 temperature: float = 0.1, timeout_s: float = 60.0,
                 num_predict: int = -1, keep_alive: str = "5m",
                 num_thread: int = 0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.num_predict = num_predict
        self.keep_alive = keep_alive
        self.num_thread = num_thread
        # One pooled client for the whole process: loopback TCP setup is cheap,
        # but reusing the connection is free and avoids a new pool per question.
        self._http = httpx.Client(timeout=timeout_s)

    def is_alive(self) -> bool:
        """Server reachable (model availability is checked on first use)."""
        try:
            r = self._http.get(f"{self.base_url}/api/tags", timeout=3.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def has_model(self) -> bool:
        try:
            r = self._http.get(f"{self.base_url}/api/tags", timeout=3.0)
            if r.status_code != 200:
                return False
            names = [m.get("name", "") for m in r.json().get("models", [])]
            return any(n == self.model or n.split(":")[0] == self.model for n in names)
        except (httpx.HTTPError, ValueError):
            return False

    def warmup(self) -> None:
        """Load the model and its prompt cache before the first field question."""
        self.chat_with_meta(
            [{"role": "user", "content": "Reply with one word."}],
            num_predict=1)

    def chat(self, messages: list[dict]) -> str:
        """One non-streaming chat completion; returns the assistant text."""
        text, _ = self.chat_with_meta(messages)
        return text

    def chat_with_meta(self, messages: list[dict],
                       num_predict: int | None = None) -> tuple[str, dict]:
        """Chat completion plus the server's own timing/token counters.

        Ollama reports durations in nanoseconds and token counts as
        ``prompt_eval_count`` / ``eval_count``. They are returned as plain
        integers so the pipeline can log and report them without changing the
        API contract.
        """
        cap = self.num_predict if num_predict is None else num_predict
        options: dict = {"temperature": self.temperature}
        if isinstance(cap, int) and cap > 0:
            options["num_predict"] = cap
        if self.num_thread > 0:
            options["num_thread"] = self.num_thread
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": options,
        }
        started = time.perf_counter()
        try:
            r = self._http.post(f"{self.base_url}/api/chat", json=payload,
                                timeout=self.timeout_s)
        except httpx.TimeoutException as e:
            raise GenerationTimeout(
                f"the language model did not respond within {self.timeout_s:.0f} s"
            ) from e
        except httpx.HTTPError as e:
            raise ModelUnavailable(
                f"cannot reach the language model server at {self.base_url}: {e}"
            ) from e
        wall_ms = int((time.perf_counter() - started) * 1000)

        if r.status_code != 200:
            detail = ""
            try:
                detail = r.json().get("error", "")
            except ValueError:
                detail = r.text[:200]
            if "not found" in detail.lower() or "pull" in detail.lower():
                raise ModelUnavailable(
                    f"model {self.model!r} is not available on the Ollama server: {detail}. "
                    f"Run: ollama pull {self.model}"
                )
            raise ModelUnavailable(f"Ollama returned {r.status_code}: {detail}")
        try:
            data = r.json()
            text = data["message"]["content"]
        except (ValueError, KeyError) as e:
            raise ModelUnavailable(f"unexpected Ollama response shape: {e}") from e

        def _ms(key: str) -> int | None:
            value = data.get(key)
            return int(value / 1_000_000) if isinstance(value, (int, float)) else None

        meta = {
            "provider": "ollama",
            "model": self.model,
            "http_status": r.status_code,
            "retries": 0,          # no retry loop: one request per user question
            "ttft_ms": None,       # non-streaming: first-token time not visible
            "wall_ms": wall_ms,
            "prompt_tokens": data.get("prompt_eval_count"),
            "completion_tokens": data.get("eval_count"),
            "prompt_ms": _ms("prompt_eval_duration"),
            "eval_ms": _ms("eval_duration"),
            "load_ms": _ms("load_duration"),
            "server_total_ms": _ms("total_duration"),
            "done_reason": data.get("done_reason"),
        }
        return text, meta
