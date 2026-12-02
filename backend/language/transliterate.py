"""Romanised Hindi (Hinglish) to Devanagari.

The translation bridge expects Devanagari, but field officers type
"kiraya kaise darj karein". This module converts the common vocabulary with a
curated glossary (fast and exact for survey terms) and falls back to a
rule-based transliterator for anything else.

It is the same idea as the acronym index: the domain's own vocabulary is
authoritative, and a deterministic table beats a model that might guess.
Ambiguous words are left as-is — a wrong vowel is tolerable for the translator,
an invented word is not.
"""

from __future__ import annotations

import re

# Survey vocabulary and function words seen in real field questions. These
# take precedence over the generic rules because transliteration of Hindi
# vowels is genuinely ambiguous ("keemat" is कीमत, not केेमत).
_GLOSSARY: dict[str, str] = {
    # survey domain
    "kiraya": "किराया", "kiraaya": "किराया", "kirayaa": "किराया",
    "keemat": "कीमत", "kimat": "कीमत", "keemate": "कीमत", "qeemat": "कीमत",
    "mulya": "मूल्य", "moolya": "मूल्य", "moolay": "मूल्य",
    "suchakank": "सूचकांक", "soochakank": "सूचकांक", "suchkank": "सूचकांक",
    "aankde": "आंकड़े", "aankade": "आंकड़े", "ankde": "आंकड़े",
    "dukan": "दुकान", "dukaan": "दुकान", "dukaann": "दुकान",
    "dukandar": "दुकानदार", "vyapari": "व्यापारी", "vyapaari": "व्यापारी",
    "bhav": "भाव", "bhaav": "भाव", "bhaav": "भाव",
    "dar": "दर", "makaan": "मकान", "makan": "मकान", "makaans": "मकान",
    "malik": "मालिक", "maalik": "मालिक",
    "gramin": "ग्रामीण", "shahri": "शहरी", "shehri": "शहरी",
    "nagar": "नगर", "bazar": "बाज़ार", "bazaar": "बाज़ार",
    "upbhokta": "उपभोक्ता", "upabhokta": "उपभोक्ता",
    "sankhya": "संख्या", "sankhaya": "संख्या",
    "saman": "सामान", "samaan": "सामान", "vastu": "वस्तु",
    "seva": "सेवा", "sevaon": "सेवाओं",
    "kheti": "खेती", "fasal": "फसल", "vyay": "व्यय", "kharch": "खर्च",
    "aay": "आय", "aayam": "आयाम", "pariwar": "परिवार", "parivar": "परिवार",
    "jansankhya": "जनसंख्या",
    # question words and grammar
    "kya": "क्या", "kaise": "कैसे", "kaisa": "कैसा", "kaisi": "कैसी",
    "kaun": "कौन", "kab": "कब", "kahan": "कहाँ", "kahaan": "कहाँ",
    "kyun": "क्यों", "kyon": "क्यों", "kitna": "कितना", "kitni": "कितनी",
    "kitne": "कितने", "kitno": "कितनों",
    "hai": "है", "hain": "हैं", "hoga": "होगा", "hogi": "होगी",
    "nahi": "नहीं", "nahin": "नहीं", "chahiye": "चाहिए", "chaiye": "चाहिए",
    "karein": "करें", "karen": "करें", "karna": "करना", "karne": "करने",
    "karo": "करो", "kijiye": "कीजिए", "kare": "करें", "dijiye": "दीजिए",
    "batao": "बताओ", "bataiye": "बताइए", "bataye": "बताएं",
    "batana": "बताना", "matlab": "मतलब",
    "hota": "होता", "hoti": "होती", "hote": "होते",
    "jata": "जाता", "jati": "जाती", "jaata": "जाता", "jaati": "जाती",
    "mein": "में", "me": "में", "ke": "के", "ki": "की", "ka": "का",
    "ko": "को", "se": "से", "aur": "और", "wala": "वाला", "wali": "वाली",
    "liye": "लिए", "kuch": "कुछ", "yeh": "यह", "vah": "वह",
    "iska": "इसका", "uska": "उसका", "inka": "इनका", "unka": "उनका",
    "aap": "आप", "mujhe": "मुझे", "hum": "हम", "humara": "हमारा",
    "sakta": "सकता", "sakti": "सकती", "sakte": "सकते",
    "padega": "पड़ेगा", "padegi": "पड़ेगी",
    "kripya": "कृपया", "dhanyavad": "धन्यवाद", "namaste": "नमस्ते",
    "darj": "दर्ज", "likhna": "लिखना", "likhe": "लिखें", "bharna": "भरना",
    "bhare": "भरें", "chunan": "चुनन", "chunna": "चुनना",
    "hona": "होना", "honi": "होनी", "rakhna": "रखना", "rakhe": "रखें",
    "jay": "जाए", "jaye": "जाए", "jayen": "जाएं", "sakte": "सकते",
    # everyday words in field questions, where the generic rules get the
    # vowel length wrong often enough to hurt the translator
    "main": "मैं", "mai": "मैं", "tha": "था", "thi": "थी", "the": "थे",
    "raha": "रहा", "rahi": "रही", "rahe": "रहे", "gaya": "गया",
    "gayi": "गई", "gaye": "गए", "liya": "लिया", "diya": "दिया",
    "kiya": "किया", "hua": "हुआ", "hui": "हुई", "hue": "हुए",
    "bhi": "भी", "abhi": "अभी", "phir": "फिर", "dobara": "दोबारा",
    "ghar": "घर", "taala": "ताला", "chabi": "चाबी", "band": "बंद",
    "mahina": "महीना", "mahine": "महीने", "saal": "साल", "din": "दिन",
    "hafte": "हफ्ते", "samay": "समय", "avdhi": "अवधि", "tarikh": "तारीख",
    "nirdesh": "निर्देश", "niyam": "नियम", "prakriya": "प्रक्रिया",
    "salah": "सलाह", "jankari": "जानकारी", "samasya": "समस्या",
    "sahi": "सही", "galat": "गलत", "zyada": "ज़्यादा", "kam": "कम",
    "zaroori": "ज़रूरी", "adhikari": "अधिकारी", "karyalaya": "कार्यालय",
    "sangrah": "संग्रह", "sankalan": "संकलन", "pustika": "पुस्तिका",
    "prashna": "प्रश्न", "uttar": "उत्तर", "sthiti": "स्थिति",
    "jaise": "जैसे", "tarah": "तरह", "phal": "फल", "sabzi": "सब्ज़ी",
    "anaj": "अनाज", "doodh": "दूध", "kapda": "कपड़ा", "dawai": "दवाई",
    "kirayedar": "किरायेदार", "makanmalik": "मकान मालिक",
    "batao": "बताओ", "batayein": "बताएं", "samajh": "समझ",
    "puchhna": "पूछना", "dekhna": "देखना", "kholna": "खोलना",
    "gaon": "गाँव", "gav": "गाँव", "gaav": "गाँव",
    "chuna": "चुना", "chuni": "चुनी", "aage": "आगे", "lagega": "लगेगा",
    "rehta": "रहता", "rehte": "रहते", "koi": "कोई", "ugaya": "उगाया",
    "ugae": "उगाए", "khaata": "खाता",
}

_WORD = re.compile(r"[A-Za-z]+")

# English words that may appear inside a Hinglish question ("CPI mein price
# collect kaise karein?"). They are left in Latin script: transliterating them
# produces garbage ("collect" -> "cओल्लेcत"), and the translator handles a
# Latin word inside a Hindi sentence far better than a mangled Devanagari one.
_ENGLISH_WORDS = frozenset("""
    a an the and or but if then than that this these those there their they
    we you i he she it its our your my me us them him her his
    is are was were be been being am do does did done can could should must
    will would shall may might not no yes
    what how when where why which who whom whose
    of for with from to in on at by about after before during between under
    over up down out off into onto per as all any each every some more most
    less least other same such only also just very much many few
    price prices rent rents data item items shop shops outlet outlets
    unit units sample samples survey surveys round rounds schedule schedules
    form forms entry entries record records value values index indices
    officer officers supervisor supervisors manual manuals page pages
    section sections chapter chapters month months year years day days week
    weeks field fields collection collect collected collecting consumer
    cpi nhis fsu pds nso mospi base series weight weights basket market
    markets urban rural centre center state states district districts
    village villages town towns city cities report reports question questions
    answer answers guidance instruction instructions rule rules
    period periods date dates time times number numbers list lists
    name names type types part parts used use using given give
    new old first second third last next same different
    tenant owner household rented flat bill mrp gst
    visit visits visited visiting
""".split())

# Longest-match tables. Vowels carry their independent form and their matra.
_CONSONANTS = (
    ("chh", "छ"), ("kh", "ख"), ("gh", "घ"), ("jh", "झ"), ("th", "थ"),
    ("dh", "ध"), ("ph", "फ"), ("bh", "भ"), ("sh", "श"), ("ch", "च"),
    ("gn", "ज्ञ"), ("ks", "क्ष"),
    ("k", "क"), ("g", "ग"), ("j", "ज"), ("t", "त"), ("d", "द"),
    ("n", "न"), ("p", "प"), ("b", "ब"), ("m", "म"), ("y", "य"),
    ("r", "र"), ("l", "ल"), ("v", "व"), ("w", "व"), ("s", "स"),
    ("h", "ह"), ("f", "फ़"), ("z", "ज़"), ("q", "क़"), ("x", "क्स"),
)

_VOWELS = (
    ("aa", "आ", "ा"), ("ai", "ऐ", "ै"), ("au", "औ", "ौ"),
    ("ee", "ई", "ी"), ("ii", "ई", "ी"), ("oo", "ऊ", "ू"), ("uu", "ऊ", "ू"),
    ("a", "अ", ""), ("i", "इ", "ि"), ("u", "उ", "ु"),
    ("e", "ए", "े"), ("o", "ओ", "ो"),
)

_VIRAMA = "्"


def _match(table, word: str, i: int):
    for token, *rest in table:
        if word.startswith(token, i):
            return token, rest, i + len(token)
    return None


def _transliterate_word(word: str) -> str:
    lower = word.lower()
    if lower in _GLOSSARY:
        return _GLOSSARY[lower]

    out: list[str] = []
    pending: str | None = None      # consonant waiting for its vowel
    i = 0
    while i < len(lower):
        vowel = _match(_VOWELS, lower, i)
        if vowel is not None:
            token, (independent, matra), i = vowel
            final = i >= len(lower)
            if pending is None:
                out.append(independent)
            else:
                # A word-final vowel is written long in casual romanisation:
                # "tha" is था, "gaya" is गया, "bhi" is भी — not थ, गय, भि.
                if final and matra == "":
                    matra = "ा"
                elif final and matra in ("ि", "ु"):
                    matra = "ी" if matra == "ि" else "ू"
                out.append(pending + matra)
                pending = None
            continue

        consonant = _match(_CONSONANTS, lower, i)
        if consonant is not None:
            _, (devanagari,), i = consonant
            if pending is not None:
                out.append(pending + _VIRAMA)
            pending = devanagari
            continue

        # Unknown character: flush and keep it.
        if pending is not None:
            out.append(pending)
            pending = None
        out.append(lower[i])
        i += 1

    if pending is not None:
        # Word-final consonant carries the inherent "a" (no virama): "kam" -> कम.
        out.append(pending)
    return "".join(out)


def _convert(match: re.Match) -> str:
    token = match.group(0)
    # Single letters, acronyms (CPI, FSU, NHIS) and English words stay as-is.
    if len(token) < 2 or token.isupper() or token.lower() in _ENGLISH_WORDS:
        return token
    return _transliterate_word(token)


def to_devanagari(text: str) -> str:
    """Transliterate the Hinglish words in *text*; leave the rest untouched.

    Numbers, punctuation, acronyms, English words and existing Devanagari pass
    through unchanged, so a mixed question ("CPI mein kiraya kaise darj
    karein?") keeps its acronym and its English terms.
    """
    if not text:
        return text
    return _WORD.sub(_convert, text)


def glossary_hit(token: str) -> bool:
    return token.lower() in _GLOSSARY
