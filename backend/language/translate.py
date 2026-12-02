"""Machine-translation bridge between Hindi and English.

Why a separate model: the local generator (qwen2.5:3b, the ceiling on an
8 GB CPU-only laptop) does not write reliable Hindi — tested on this corpus it
invented a yearly collection cycle and garbled Devanagari even when the answer
was grounded. The English answer path is the evaluated one, so Hindi is
produced by translating that grounded answer with a dedicated translation
model (NLLB-200-distilled-600M by default, ~2.4 GB; the opus-mt pair is the
documented fallback).

Rules that keep the answer honest:

* **Citations survive.** ``[1]`` markers are never sent to the model; they are
  split out before translation and re-inserted at the same boundary. A claim
  can therefore never end up pointing at nothing.
* **Numbers are checked both ways; acronyms on the way in.** A translation that
  drops "6.3" is reported, not silently accepted. A Hindi question that loses
  "CPI" is reported too, because it changes what is searched for; Hindi prose
  that spells an acronym out is not, since the English quotation above it is
  authoritative.
* **No network at runtime.** Models come from the local Hugging Face cache
  (``HF_HUB_OFFLINE=1`` is set in config); a missing model makes the bridge
  report itself unavailable rather than reach out.

The manual's own wording is never translated in the citation path — only the
assistant's prose is. The quoted rule stays in the language of the approved
document.
"""

from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

# The runtime is offline (docs/setup.md); set before transformers is imported.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from .. import config  # noqa: E402  (after the offline flags)

_LOCAL_MODEL_ROOT = Path(__file__).resolve().parents[2] / "models"
_CITATION = re.compile(r"\[\d{1,2}\]")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9&]{1,9}\b")
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")

# Function words that only appear in running English. Metadata left as-is
# ("cpi_2024 | FAQs > 10 | printed p.71") contains none of these.
_ENGLISH_FUNCTION_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "of", "in",
    "on", "at", "to", "for", "with", "from", "by", "as", "and", "or", "not",
    "that", "this", "these", "those", "it", "its", "if", "when", "which",
    "who", "should", "must", "may", "will", "can", "has", "have", "had",
    "do", "does", "did", "than", "then", "there", "their", "under", "into",
}


class TranslationUnavailable(RuntimeError):
    """The translation model is not present on this machine."""


# Hindi speakers often type acronyms in Devanagari (सीपीआई). The translator
# then treats them as ordinary words — measured: "सीपीआई" came back as "CI",
# which is useless as a search term — so the known ones are restored to Latin
# before translation. Keys are the spellings actually used in the field.
_DEVANAGARI_ACRONYMS = {
    "सीपीआई": "CPI",
    "एनएचआईएस": "NHIS",
    "एनएचआई": "NHIS",
    "एनएसएस": "NSS",
    "एफएसयू": "FSU",
    "एमआरपी": "MRP",
    "जीएसटी": "GST",
    "एफएमसीजी": "FMCG",
}


def restore_acronyms(text: str) -> str:
    for devanagari, latin in _DEVANAGARI_ACRONYMS.items():
        text = text.replace(devanagari, latin)
    return text


def resolve_model(repo: str) -> str:
    """Return a local directory for ``repo`` when one is installed.

    The Hugging Face cache is the normal home for these models, but on a slow
    or flaky connection a plain resumed download into ``models/<name>/`` is the
    only thing that finishes. Both are local files; the runtime never needs the
    network. ``config.MT_MODEL_*`` may also be an explicit path.
    """
    directory = Path(repo)
    if (directory / "config.json").is_file():
        return str(directory)
    for name in (repo.replace("/", "--"), repo.rsplit("/", 1)[-1]):
        candidate = _LOCAL_MODEL_ROOT / name
        if (candidate / "config.json").is_file():
            return str(candidate)
    return repo


@dataclass
class TranslationResult:
    text: str
    warnings: list[str] = field(default_factory=list)


def _split(text: str, limit: int = 400) -> list[str]:
    """Split on sentence boundaries, then hard-wrap anything still too long.

    Marian truncates at its input limit; a five-part answer can be longer than
    one window, and truncation would silently drop the end of a sentence.
    """
    if len(text) <= limit:
        return [text] if text.strip() else []
    sentences = re.split(r"(?<=[.!?।])\s+", text)
    parts: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > limit:
            if current:
                parts.append(current)
                current = ""
            for start in range(0, len(sentence), limit):
                parts.append(sentence[start:start + limit])
            continue
        candidate = f"{current} {sentence}".strip()
        if len(candidate) > limit:
            parts.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


def _split_on_citations(text: str) -> list[tuple[str, str]]:
    """Split prose into ``(text, trailing citation marker)`` pairs.

    The markers are never sent to the translation model. Asking it to carry a
    ``[1]`` through is a request it can silently decline: measured on this
    model, ``ZXQ0Z`` came back as ``ZXQRZ`` and the citation vanished from a
    Hindi answer. Keeping the marker out of the model's input and re-inserting
    it at the same boundary makes preservation structural instead of
    probabilistic.
    """
    chunks: list[tuple[str, str]] = []
    position = 0
    for match in _CITATION.finditer(text):
        chunks.append((text[position:match.start()], match.group(0)))
        position = match.end()
    chunks.append((text[position:], ""))
    return chunks


def _tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?।])", r"\1", text)
    # Chunks are translated separately, so a chunk boundary can leave ".." or
    # "।।" where each side closed its own sentence.
    return re.sub(r"([.!?।])(?:[.!?।])+", r"\1", text)


def _left_in_english(rendered: str) -> bool:
    """True when a stretch of running English survived inside the Hindi field.

    Measured failure: a fragment such as "The instruction in " is echoed back
    verbatim by the model, so the Hindi field keeps an English clause. A run of
    at least three Latin words containing an English function word is treated as
    untranslated. Metadata is left as-is on purpose ("(cpi_2024 | FAQs > 10 |
    printed p.71)") and is not reported: no function words appear in it.
    """
    run: list[str] = []
    for token in rendered.split():
        if _DEVANAGARI.search(token):
            if _is_running_english(run):
                return True
            run = []
        else:
            run.append(token)
    return _is_running_english(run)


def _is_running_english(tokens: list[str]) -> bool:
    words = [w.lower() for token in tokens for w in _LATIN_WORD.findall(token)]
    return len(words) >= 3 and any(w in _ENGLISH_FUNCTION_WORDS for w in words)


def _fidelity(source: str, rendered: str, direction: str) -> list[str]:
    """Warnings for anything a translation may have dropped or altered."""
    warnings: list[str] = []
    if _CITATION.findall(source) != _CITATION.findall(rendered):
        # Defensive: markers are re-inserted verbatim, so this can only fire if
        # the re-assembly changes.
        warnings.append("translation_citation_lost")
    if sorted(_NUMBER.findall(source)) != sorted(_NUMBER.findall(rendered)):
        warnings.append("translation_number_changed")

    if direction == "hi-en":
        # The question must survive intact: an acronym lost on the way to English
        # changes what is searched for ("CPI" -> "consumer prices" is fine only
        # because the model usually keeps it; if it vanishes, say so).
        missing = {a for a in set(_ACRONYM.findall(source)) if a not in rendered}
        if missing:
            warnings.append("translation_acronym_changed")
    # en-hi is deliberately not checked for acronyms. Hindi prose may spell an
    # acronym out ("उपभोक्ता मूल्य सूचकांक") or transliterate it ("सीपीआई"); both
    # are legitimate, and the English sentence stays quoted above the Hindi
    # rendering, so a heuristic here would only produce noise.
    if direction == "en-hi" and _left_in_english(rendered):
        warnings.append("translation_left_in_english")
    return sorted(set(warnings))


class Translator:
    """Lazily-loaded Hindi <-> English translator.

    Two model families are supported, chosen by the model's own config:

    * **NLLB-200** (``m2m_100``, default) — one multilingual model for both
      directions, markedly better on this corpus ("किरायेदार" → *tenant*,
      "मैनुअल" → *manual*). ~2.4 GB RAM, ~5 s per sentence on this CPU.
    * **Marian / opus-mt** — one small model per direction (~300 MB each,
      ~1 s), the light fallback for a machine with less memory.
    """

    def __init__(self, hi_en_model: str | None = None,
                 en_hi_model: str | None = None,
                 enabled: bool | None = None):
        self.hi_en_model = hi_en_model or config.MT_MODEL_HI_EN
        self.en_hi_model = en_hi_model or config.MT_MODEL_EN_HI
        self.enabled = config.TRANSLATION_ENABLED if enabled is None else enabled
        # Keyed by the resolved model path: one NLLB model serves both
        # directions and must be loaded (and held in RAM) only once.
        self._models: dict[str, tuple] = {}
        self._directions: dict[str, str] = {}
        self._lock = threading.Lock()
        self._unavailable: str | None = None

    # ------------------------------------------------------------- lifecycle

    def _load(self, direction: str):
        """Return (tokenizer, model, family) for 'hi-en' or 'en-hi'."""
        repo = self.hi_en_model if direction == "hi-en" else self.en_hi_model
        source = resolve_model(repo)
        if source in self._models:
            loaded = self._models[source]
            self._directions[direction] = source
            return loaded
        if not self.enabled:
            raise TranslationUnavailable("translation is disabled")
        if self._unavailable:
            raise TranslationUnavailable(self._unavailable)
        try:
            import torch
            from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer

            torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2))))
            model_type = AutoConfig.from_pretrained(source).model_type
            family = "nllb" if model_type == "m2m_100" else "marian"
            tokenizer = AutoTokenizer.from_pretrained(source)
            model = AutoModelForSeq2SeqLM.from_pretrained(source)
            model.eval()
            # Ship-time default is max_length=512/200; we cap with max_new_tokens.
            model.generation_config.max_length = None
        except Exception as exc:  # missing cache, missing sentencepiece, ...
            self._unavailable = f"{repo}: {exc.__class__.__name__}: {exc}"
            raise TranslationUnavailable(self._unavailable) from exc
        self._models[source] = (tokenizer, model, family)
        self._directions[direction] = source
        return tokenizer, model, family

    @property
    def available(self) -> bool:
        try:
            self._load("hi-en")
            self._load("en-hi")
            return True
        except TranslationUnavailable:
            return False

    @property
    def unavailable_reason(self) -> str | None:
        return self._unavailable

    @property
    def models_present(self) -> bool:
        """True when both models are installed locally. Loads nothing."""
        return all(
            (Path(resolve_model(model)) / "config.json").is_file()
            for model in (self.hi_en_model, self.en_hi_model)
        )

    @property
    def loaded(self) -> dict[str, bool]:
        """Which directions are currently in memory (/health only)."""
        return {d: d in self._directions for d in ("hi-en", "en-hi")}

    # ------------------------------------------------------------ translation

    def _generate(self, texts: list[str], direction: str) -> list[str]:
        tokenizer, model, family = self._load(direction)
        import torch

        if family == "nllb":
            # NLLB takes the source language on the tokenizer and the target as
            # a forced first token; there is no direction-specific model.
            tokenizer.src_lang = "hin_Deva" if direction == "hi-en" else "eng_Latn"
            target = "eng_Latn" if direction == "hi-en" else "hin_Deva"
            batch = tokenizer(texts, return_tensors="pt", padding=True,
                              truncation=True, max_length=512)
            forced = tokenizer.convert_tokens_to_ids(target)
            with self._lock, torch.no_grad():
                generated = model.generate(**batch, forced_bos_token_id=forced,
                                           max_new_tokens=512,
                                           num_beams=config.MT_NUM_BEAMS)
        else:
            batch = tokenizer(texts, return_tensors="pt", padding=True,
                              truncation=True, max_length=512)
            with self._lock, torch.no_grad():
                generated = model.generate(**batch, max_new_tokens=512,
                                           num_beams=config.MT_NUM_BEAMS)
        return tokenizer.batch_decode(generated, skip_special_tokens=True)

    def translate(self, text: str, direction: str) -> TranslationResult:
        """Translate one field. Returns the text and fidelity warnings."""
        return self.translate_many([text], direction)[0]

    def translate_many(self, texts: list[str], direction: str) -> list[TranslationResult]:
        """Translate several fields in one model call.

        A five-part answer has three or four prose fields; batching them keeps
        the bridge to one generation pass instead of one per field (on this CPU
        that is ~10 s instead of ~20 s for an NLLB answer).
        """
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
