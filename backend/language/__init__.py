"""Hindi support: script detection, romanised transliteration, translation."""

from .detect import detect_language, is_hindi, is_romanised
from .groq_translate import GroqTranslator
from .transliterate import to_devanagari
from .translate import (TranslationResult, TranslationUnavailable, Translator)


def build_translator(client=None):
    """Select the translation bridge from ``MOSPI_TRANSLATION``.

    ``groq`` uses the Groq client (cloud only, no local model). Anything else
    keeps the existing NLLB/opus-mt behaviour; the flag is still honoured by
    ``Translator`` itself for the disabled case.
    """
    from .. import config

    if getattr(config, "TRANSLATION_BACKEND", "1") == "groq":
        return GroqTranslator(client=client)
    return Translator()


__all__ = [
    "detect_language",
    "is_hindi",
    "is_romanised",
    "to_devanagari",
    "Translator",
    "GroqTranslator",
    "TranslationResult",
    "TranslationUnavailable",
    "build_translator",
]
