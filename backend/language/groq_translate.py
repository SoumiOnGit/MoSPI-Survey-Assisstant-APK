"""Cloud Hindi <-> English translation through Groq.

The local NLLB bridge needs ~2.4 GB and a 2.4 GB model baked into the image,
which is impossible on the 512 MB cloud instance. When
``MOSPI_TRANSLATION=groq`` the same interface is served by the configured Groq
client instead. No local model, no torch, no Ollama.

The honesty rules are inherited unchanged from :mod:`backend.language.translate`:

* citation markers ``[n]`` are split out before the call and re-inserted at the
  same boundary, so a claim can never point at nothing;
* numbers are compared before/after; an acronym lost on the Hindi -> English
  question path is reported;
* a Hindi rendering that leaves running English behind is reported.

Only the prose is translated; the manual's verified quotation stays in English.
"""

from __future__ import annotations

import re
import threading

from .. import config
from .translate import (
    TranslationResult,
    TranslationUnavailable,
    _fidelity,
    _split,
    _split_on_citations,
    _tidy,
    restore_acronyms,
)

_DIRECTIONS = {"hi-en": ("Hindi", "English"), "en-hi": ("English", "Hindi")}

_PREFIX = re.compile(
    r"^(?:translation|translated text|output|answer)\s*[:\-\u2013]\s*",
    re.IGNORECASE,
)

# One user message, no system role: the Groq client folds system prompts into
# the user turn (gpt-oss guidance), and a model that sees "translate the user's
# text" followed by that instruction will translate the instruction itself.
# Explicit delimiters make the payload unambiguous on every provider.
_PROMPT = (
    "Translate the text between <source> and </source> from {src} to {tgt}. "
    "Preserve numbers, dates, acronyms, units and names exactly; do not add, "
    "omit or explain anything. Return only the {tgt} translation, with no "
    "preamble, notes, quotes or language labels.\n\n"
    "<source>\n{text}\n</source>"
)


class GroqTranslator:
    """Drop-in replacement for :class:`Translator` backed by Groq."""

    def __init__(self, client=None, enabled: bool | None = None):
        self._client = client
        self.enabled = config.TRANSLATION_ENABLED if enabled is None else enabled
        self.backend = "groq"
        # Reported by /health; there are no local model files.
        self.hi_en_model = config.GROQ_MODEL
        self.en_hi_model = config.GROQ_MODEL
        self._lock = threading.Lock()
        self._used: set[str] = set()
        self._unavailable: str | None = None

    # ------------------------------------------------------------- lifecycle
    def _get_client(self):
        if self._client is not None:
            return self._client
        with self._lock:
            if self._client is None:
                # Imported lazily so the language package does not import the
                # generation package at module load (circular import).
                from ..generation.providers import build_llm_client

                self._client = build_llm_client("groq")
        return self._client

    @property
    def available(self) -> bool:
        return bool(self.enabled)

    @property
    def unavailable_reason(self) -> str | None:
        return self._unavailable

    @property
    def models_present(self) -> bool:
        # Nothing is stored locally; the provider holds the model.
        return True

    @property
    def loaded(self) -> dict[str, bool]:
        return {d: d in self._used for d in ("hi-en", "en-hi")}

    # ------------------------------------------------------------ translation
    def _call(self, text: str, direction: str) -> str:
        src, tgt = _DIRECTIONS[direction]
        messages = [{
            "role": "user",
            "content": _PROMPT.format(src=src, tgt=tgt, text=text),
        }]
        client = self._get_client()
        try:
            if hasattr(client, "chat_with_meta"):
                raw, _ = client.chat_with_meta(messages, num_predict=512)
            else:
                raw = client.chat(messages)
        except Exception as exc:  # provider down, rate limited, ...
            self._unavailable = f"groq: {exc.__class__.__name__}: {exc}"
            raise TranslationUnavailable(self._unavailable) from exc
        cleaned = (raw or "").strip()
        cleaned = _PREFIX.sub("", cleaned).strip()
        # A model sometimes wraps the output in straight or curly quotes.
        for left, right in (('"', '"'), ("'", "'"), ("\u201c", "\u201d")):
            if cleaned.startswith(left) and cleaned.endswith(right) and len(cleaned) > 1:
                cleaned = cleaned[len(left):-len(right)].strip()
                break
        return cleaned

    def _generate(self, texts: list[str], direction: str) -> list[str]:
        self._used.add(direction)
        return [self._call(text, direction) for text in texts]

    def translate(self, text: str, direction: str) -> TranslationResult:
        return self.translate_many([text], direction)[0]

    def translate_many(self, texts: list[str],
                       direction: str) -> list[TranslationResult]:
        if not texts:
            return []
        if direction == "hi-en":
            texts = [restore_acronyms(text or "") for text in texts]

        plans: list[tuple[list[tuple[str, str]], list[list[str]]]] = []
        flat: list[str] = []
        for text in texts:
            chunks = _split_on_citations(text or "")
            batches = [_split(piece) for piece, _ in chunks]
            plans.append((chunks, batches))
            flat.extend(sentence for batch in batches for sentence in batch)

        produced = iter(self._generate(flat, direction)) if flat else iter(())
        results: list[TranslationResult] = []
        for text, (chunks, batches) in zip(texts, plans):
            if not (text or "").strip():
                results.append(TranslationResult("", []))
                continue
            rebuilt: list[str] = []
            for (piece, marker), batch in zip(chunks, batches):
                body = " ".join(next(produced) for _ in batch).strip() or piece.strip()
                rebuilt.append(f"{body} {marker}" if marker else body)
            rendered = _tidy(" ".join(part for part in rebuilt if part))
            results.append(TranslationResult(
                rendered, _fidelity(text, rendered, direction)))
        return results

    def to_english(self, text: str) -> TranslationResult:
        return self.translate(text, "hi-en")

    def to_hindi(self, text: str) -> TranslationResult:
        return self.translate(text, "en-hi")

    def to_hindi_many(self, texts: list[str]) -> list[TranslationResult]:
        return self.translate_many(texts, "en-hi")
