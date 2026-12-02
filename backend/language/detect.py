"""Language and script detection for field questions.

The corpus and the index are English. A field officer may write in English,
Hindi (Devanagari) or romanised Hindi ("Hinglish": *kiraya kaise darj karein*).
Detection chooses the bridge to use, and is deliberately rule-based: instant,
deterministic, and testable without loading a model.

Two labels are produced:

  ``en``      English (the index language, no bridge needed)
  ``hi``      Devanagari Hindi (translation bridge to English)
  ``hi-Latn`` romanised Hindi (transliteration, then the same bridge)

Mixed input — Devanagari with English acronyms, the normal case in practice —
is ``hi``. A question with no Hindi signal at all stays ``en`` even if it
contains words that are also Hindi function words (``me``, ``to``, ``par``).
"""

from __future__ import annotations

import re

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_LATIN_WORD = re.compile(r"[A-Za-z]+")

# Unambiguous romanised-Hindi markers. Words that are also ordinary English
# ("me", "to", "hi", "par", "do", "main") are deliberately absent: they caused
# English questions to be misread as Hinglish in testing.
_STRONG_MARKERS = frozenset("""
    kya kaise kaisa kaisi kaun kab kahan kahaan kyun kyon
    kitna kitni kitne kitno
    hai hain hoga hogi honge hua hui hue
    nahi nahin chahiye chaiye
    karein karen karna karne karo kijiye kare
    dijiye batao bataiye bataye batana
    matlab hota hoti hote jata jati jaata jaati
    mein ke ki ka ko se aur wala wali liye
    kuch yeh vah iska uska inka unka
    aap mujhe hum sakta sakti sakte padega padegi
    bhai kripya dhanyavad namaste
""".split())

# Romanised domain terms. A single domain word ("kiraya") in an otherwise
# short question is enough evidence of Hinglish.
_ROMAN_DOMAIN = frozenset("""
    kiraya kiraaya keemat kimat mulya moolya suchakank soochakank
    aankde aankade dukan dukaan bhav bhaav dar makaan makan malik maalik
    gramin shahri nagar bazar bazaar dukandar vyapari upbhokta upabhokta
    suchi sankhya ankda ankh data
    sardar sardaron sardar
""".split())

_LATIN_LANGUAGE = "en"
_DEVANAGARI_LANGUAGE = "hi"
_ROMAN_LANGUAGE = "hi-Latn"


def detect_language(text: str) -> str:
    """Return ``en``, ``hi`` or ``hi-Latn`` for a question.

    >>> detect_language("What is the reference period?")
    'en'
    >>> detect_language("संदर्भ अवधि क्या है?")
    'hi'
    >>> detect_language("reference period kya hai?")
    'hi-Latn'
    """
    if not text or not text.strip():
        return _LATIN_LANGUAGE

    if len(DEVANAGARI.findall(text)) >= 2:
        return _DEVANAGARI_LANGUAGE

    words = [w.lower() for w in _LATIN_WORD.findall(text)]
    if not words:
        return _LATIN_LANGUAGE

    markers = sum(1 for w in words if w in _STRONG_MARKERS)
    domain = sum(1 for w in words if w in _ROMAN_DOMAIN)

    if markers >= 2:
        return _ROMAN_LANGUAGE
    if markers >= 1 and domain >= 1:
        return _ROMAN_LANGUAGE
    if domain >= 1 and len(words) <= 3:
        return _ROMAN_LANGUAGE
    return _LATIN_LANGUAGE


def is_hindi(language: str) -> bool:
    return language in (_DEVANAGARI_LANGUAGE, _ROMAN_LANGUAGE)


def is_romanised(language: str) -> bool:
    return language == _ROMAN_LANGUAGE
