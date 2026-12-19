"""Multilingual query detection, Hindi/Hinglish normalization, and translation helpers."""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field

try:
    from deep_translator import GoogleTranslator
except Exception:  # pragma: no cover - optional runtime dependency
    GoogleTranslator = None  # type: ignore

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Hinglish function/content markers that distinguish Romanized Hindi from pure English
HINGLISH_MARKERS = {
    "kya",
    "hai",
    "hain",
    "kaise",
    "kaisa",
    "kaisi",
    "kitna",
    "kitni",
    "kitne",
    "kab",
    "kahan",
    "kaun",
    "kaunsa",
    "kaunsi",
    "kyu",
    "kyun",
    "chahiye",
    "chaahiye",
    "hota",
    "hoti",
    "hote",
    "hoga",
    "hogi",
    "mein",
    "me",
    "ke",
    "ki",
    "ka",
    "ko",
    "se",
    "par",
    "pe",
    "aur",
    "ya",
    "bhi",
    "nahi",
    "nahin",
    "batao",
    "bataiye",
    "bataye",
    "milega",
    "milegi",
    "milta",
    "milti",
    "lagta",
    "lagti",
    "karna",
    "karni",
    "karein",
    "kare",
    "sakta",
    "sakti",
    "sakte",
    "liye",
    "daakhila",
    "dakhila",
    "pravesh",
    "shulk",
    "patrata",
    "yogyata",
    "chhatravritti",
    "aarakshan",
    "wapsi",
    "pariksha",
    "ank",
    "namankan",
    "jaankari",
    "jankari",
    "dastavez",
    "kagaz",
    "antim",
    "tithi",
    "shuru",
    "khatam",
    "niyam",
    "padhai",
    "upasthiti",
}

# Stopwords excluded from keyword matching & BM25 noise
STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "am",
    "was",
    "were",
    "be",
    "been",
    "being",
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "and",
    "or",
    "with",
    "by",
    "from",
    "as",
    "into",
    "about",
    "what",
    "which",
    "who",
    "whom",
    "when",
    "where",
    "why",
    "how",
    "many",
    "much",
    "do",
    "does",
    "did",
    "can",
    "could",
    "will",
    "would",
    "should",
    "may",
    "might",
    "there",
    "this",
    "that",
    "these",
    "those",
    "i",
    "we",
    "you",
    "they",
    "it",
    "its",
    "tell",
    "please",
    "explain",
    "give",
    "me",
    "my",
    "any",
    "all",
    # Hinglish stopwords
    "kya",
    "hai",
    "hain",
    "ho",
    "hota",
    "hoti",
    "hote",
    "hoga",
    "hogi",
    "kaise",
    "kaisa",
    "kaisi",
    "kitna",
    "kitni",
    "kitne",
    "kab",
    "kahan",
    "kaun",
    "kaunsa",
    "kaunsi",
    "kyu",
    "kyun",
    "ke",
    "ki",
    "ka",
    "ko",
    "se",
    "mein",
    "par",
    "pe",
    "aur",
    "ya",
    "bhi",
    "liye",
    "batao",
    "bataiye",
    "bataye",
    "chahiye",
    "chaahiye",
    "milega",
    "milegi",
    "lagta",
    "lagti",
    "sakta",
    "sakti",
    "sakte",
    "karna",
    "karni",
    "kare",
    "karein",
    "wala",
    "wali",
    "wale",
    "tak",
}

# Offline Hindi (Devanagari) & Hinglish -> English prospectus glossary
DOMAIN_GLOSSARY: dict[str, str] = {
    # Hinglish academic & admission terms
    "daakhila": "admission",
    "dakhila": "admission",
    "pravesh": "admission entrance",
    "namankan": "enrolment registration admission",
    "panjikaran": "registration",
    "aavedan": "application",
    "shulk": "fee fees",
    "fees": "fee fees",
    "feese": "fee fees",
    "patrata": "eligibility criteria",
    "yogyata": "eligibility qualification",
    "aarakshan": "reservation quota",
    "chhatravritti": "scholarship financial aid",
    "wapsi": "refund withdrawal",
    "pariksha": "examination exam",
    "ank": "marks score",
    "pratishat": "percentage",
    "seetein": "seats",
    "seet": "seat",
    "seat": "seat seats",
    "dastavez": "documents certificates",
    "kagaz": "documents certificates",
    "kagazat": "documents certificates",
    "antim": "last final",
    "tithi": "date deadline",
    "tarikh": "date",
    "shuru": "begins start",
    "khatam": "closes end",
    "niyam": "rules regulations",
    "upasthiti": "attendance",
    "mulyankan": "evaluation assessment",
    "satra": "semester session",
    "rin": "loan",
    "karz": "loan",
    "vyaj": "interest",
    "chhatrawas": "hostel",
    "hostel": "hostel",
    "madhyam": "medium instruction",
    "bhasha": "language",
    "avdhi": "duration",
    "samay": "duration time",
    "nyuntam": "minimum",
    "adhiktam": "maximum",
    "kul": "total",
    "suvidha": "facility",
    "vriddhi": "upgrade",
    "sthir": "freeze",
    "mahavidyalaya": "college",
    "vishwavidyalaya": "university",
    "snatak": "undergraduate bachelor",
    "snatkottar": "postgraduate master",
    "kanoon": "law llb",
    "abhiyantriki": "engineering btech",
    "prabandhan": "management mba",
    "shiksha": "education",
    # Devanagari Hindi terms
    "डीयू": "du delhi university",
    "दिल्ली विश्वविद्यालय": "university of delhi du",
    "इग्नू": "ignou",
    "सीयूएपी": "cuap central university of andhra pradesh",
    "बीटेक": "btech",
    "बी.टेक": "btech",
    "एमबीए": "mba",
    "एलएलबी": "llb",
    "बीए एलएलबी": "ba llb",
    "बीबीए एलएलबी": "bba llb",
    "प्रवेश": "admission",
    "दाखिला": "admission",
    "नामांकन": "enrolment registration",
    "पंजीकरण": "registration",
    "आवेदन": "application",
    "शुल्क": "fee fees",
    "फीस": "fee fees",
    "पात्रता": "eligibility",
    "योग्यता": "eligibility qualification",
    "आरक्षण": "reservation quota",
    "छात्रवृत्ति": "scholarship financial aid",
    "वापसी": "refund withdrawal",
    "परीक्षा": "examination exam",
    "अंक": "marks score",
    "प्रतिशत": "percentage",
    "सीट": "seat",
    "सीटें": "seats",
    "सीटों": "seats",
    "दस्तावेज़": "documents certificates",
    "दस्तावेज": "documents certificates",
    "प्रमाणपत्र": "certificate certificates",
    "अंतिम तिथि": "last date deadline",
    "अंतिम": "last final",
    "तिथि": "date",
    "तारीख": "date",
    "शुरू": "begins start",
    "नियम": "rules regulations",
    "उपस्थिति": "attendance",
    "मूल्यांकन": "evaluation assessment",
    "सेमेस्टर": "semester",
    "सत्र": "session semester",
    "ऋण": "loan",
    "छात्रावास": "hostel",
    "माध्यम": "medium",
    "भाषा": "language",
    "अवधि": "duration",
    "न्यूनतम": "minimum",
    "अधिकतम": "maximum",
    "कुल": "total",
    "क्रेडिट": "credit credits",
    "विश्वविद्यालय": "university",
    "स्नातक": "undergraduate",
    "स्नातकोत्तर": "postgraduate",
    "ऑनलाइन": "online",
    "सुधार": "improvement",
    "आंतरिक": "internal",
    "निरस्त": "cancellation cancel",
    "रद्द": "cancel cancellation",
    "मेरिट": "merit",
    "टाई": "tie",
    "काउंसलिंग": "counselling allocation",
    "आवंटन": "allocation",
    "स्पॉट": "spot",
    "खेल": "sports",
    "पीडब्ल्यूबीडी": "pwbd",
    "सीएसएएस": "csas",
    "यूजी": "ug",
    "पीजी": "pg",
    "वन-ईयर": "one year",
    "वन": "one",
    "ईयर": "year",
    "प्रोग्राम": "programme",
    "कार्यक्रम": "programme",
    "एडमिशन": "admission",
    "वापस": "withdraw withdrawal",
    "निर्धारित": "prescribed applicable",
}


@dataclass
class QueryAnalysis:
    """Result of multilingual query analysis and search expansion."""

    original_query: str
    detected_language: str  # "en", "hi", or "hinglish"
    english_query: str
    translated_via_api: bool = False
    expanded_terms: list[str] = field(default_factory=list)
    content_tokens: list[str] = field(default_factory=list)


def normalize_academic_tokens(text: str) -> str:
    """Normalize common degree and exam acronyms for consistent indexing & search."""
    normalized = text.lower()
    replacements = [
        (r"\bb\.?\s*tech\.?\b", " btech "),
        (r"\bm\.?\s*tech\.?\b", " mtech "),
        (r"\bb\.?\s*a\.?\s*ll\.?\s*b\.?\b", " ba llb "),
        (r"\bb\.?\s*b\.?\s*a\.?\s*ll\.?\s*b\.?\b", " bba llb "),
        (r"\bll\.?\s*b\.?\b", " llb "),
        (r"\bm\.?\s*b\.?\s*a\.?\b", " mba "),
        (r"\bph\.?\s*d\.?\b", " phd "),
        (r"\bsc\s*/\s*st\b", " sc st "),
        (r"\bobc[\s\-]*ncl\b", " obc ncl "),
        (r"\bpwbd\b", " pwbd "),
        (r"\bcuet[\s\-]*\(?\s*ug\s*\)?\b", " cuet ug "),
        (r"\bjee\s*\(?\s*main\s*\)?\b", " jee main "),
        (r"\bclat[\s\-]*ug\b", " clat ug "),
        (r"\bpm[\s\-]*vidyalaxmi\b", " pm vidyalaxmi "),
        (r"\bmbaol\b", " mba online mbaol "),
        (r"\bcsas\s*\(?\s*ug\s*\)?\b", " csas ug "),
        (r"\buod\b", " university of delhi du uod "),
        (r"\bspecialis", " specializ"),
        (r"\bprogrammes?\b", " programme program "),
        (r"\borganis", " organiz"),
        (r"\bcounselling\b", " counseling counselling "),
    ]
    for pattern, repl in replacements:
        normalized = re.sub(pattern, repl, normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def detect_query_language(query: str) -> str:
    """Detect whether a user query is English ('en'), Hindi ('hi'), or Hinglish ('hinglish')."""
    if not query or not query.strip():
        return "en"

    if DEVANAGARI_RE.search(query):
        return "hi"

    tokens = set(re.findall(r"[a-zA-Z]+", query.lower()))
    hinglish_hits = tokens.intersection(HINGLISH_MARKERS)
    if hinglish_hits:
        return "hinglish"

    return "en"


@functools.lru_cache(maxsize=256)
def _cached_google_translate(text: str) -> str | None:
    """Translate text to English using free GoogleTranslator with safe offline fallback."""
    if GoogleTranslator is None:
        return None
    try:
        translated = GoogleTranslator(source="auto", target="en").translate(text)
        if translated and translated.strip():
            return translated.strip()
    except Exception:
        return None
    return None


def _apply_glossary(text: str) -> tuple[str, list[str]]:
    """Map Hindi and Hinglish academic terms in text into English search keywords."""
    lowered = text.lower()
    expanded: list[str] = []

    # Multi-word phrases first
    for src, tgt in sorted(DOMAIN_GLOSSARY.items(), key=lambda kv: -len(kv[0])):
        if " " in src and src in lowered:
            expanded.extend(tgt.split())

    # Token-level matching
    raw_tokens = re.findall(r"[\w\u0900-\u097F\.]+", lowered)
    mapped_tokens: list[str] = []
    for tok in raw_tokens:
        stripped = tok.strip(".")
        if stripped in DOMAIN_GLOSSARY:
            mapped = DOMAIN_GLOSSARY[stripped]
            mapped_tokens.append(mapped)
            expanded.extend(mapped.split())
        elif not DEVANAGARI_RE.search(stripped) and stripped not in STOPWORDS:
            mapped_tokens.append(stripped)

    # Deduplicate expanded terms preserving order
    seen: set[str] = set()
    unique_expanded: list[str] = []
    for term in expanded:
        if term not in seen:
            seen.add(term)
            unique_expanded.append(term)

    return " ".join(mapped_tokens).strip(), unique_expanded


def light_stem(token: str) -> str:
    """Apply conservative English suffix normalization for better recall on inflections."""
    if len(token) <= 4 or token.isdigit():
        return token
    if token.endswith("ies") and len(token) > 5:
        return token[:-3] + "y"
    if token.endswith("es") and len(token) > 5 and token[-3] in ("s", "x", "z", "h"):
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 4:
        return token[:-1]
    if token.endswith("ing") and len(token) > 6:
        return token[:-3]
    if token.endswith("ed") and len(token) > 5:
        return token[:-2]
    return token


def extract_content_tokens(text: str) -> list[str]:
    """Extract meaningful alphanumeric content tokens (excluding stopwords)."""
    norm = normalize_academic_tokens(text)
    tokens = re.findall(r"[a-z0-9]+", norm)
    return [light_stem(t) for t in tokens if len(t) >= 2 and t not in STOPWORDS]


def analyze_query(query: str, use_online_translator: bool = True) -> QueryAnalysis:
    """Analyze a query in English, Hindi, or Hinglish and build an English search representation."""
    cleaned_query = (query or "").strip()
    lang = detect_query_language(cleaned_query)

    glossary_text, expanded_terms = _apply_glossary(cleaned_query)
    lowered_q = cleaned_query.lower()
    if any(w in lowered_q for w in ("eligibility", "patrata", "yogyata", "eligible")):
        for t in ["eligibility", "qualification", "aggregate", "marks", "physics", "chemistry", "mathematics", "pcm", "class", "xii"]:
            if t not in expanded_terms:
                expanded_terms.append(t)
    if any(w in lowered_q for w in ("admission", "daakhila", "pravesh", "exam")):
        for t in ["admission", "exam", "crl", "rank", "jee", "clat"]:
            if t not in expanded_terms:
                expanded_terms.append(t)
    if any(w in lowered_q for w in ("specialization", "specialisation", "area", "electives", "areas")):
        for t in ["specialization", "specialisation", "financial", "human", "resource", "marketing", "operations", "management"]:
            if t not in expanded_terms:
                expanded_terms.append(t)
    if any(w in lowered_q for w in ("fee", "fees", "shulk", "registration", "panjikaran", "allocation")):
        for t in ["fee", "fees", "registration", "allocation", "non", "refundable"]:
            if t not in expanded_terms:
                expanded_terms.append(t)
    if any(w in lowered_q for w in ("backlog", "attendance", "upasthiti", "promotion", "semester")):
        for t in ["backlog", "attendance", "promotion", "semester", "courses"]:
            if t not in expanded_terms:
                expanded_terms.append(t)
    translated_via_api = False
    english_query = cleaned_query

    if lang in ("hi", "hinglish"):
        api_translation = None
        if use_online_translator:
            api_translation = _cached_google_translate(cleaned_query)

        if api_translation:
            translated_via_api = True
            combined = f"{api_translation} {glossary_text} {' '.join(expanded_terms)}"
            raw_eng = normalize_academic_tokens(combined)
        else:
            combined = f"{glossary_text} {' '.join(expanded_terms)}"
            raw_eng = normalize_academic_tokens(combined) or normalize_academic_tokens(
                cleaned_query
            )
    else:
        raw_eng = normalize_academic_tokens(
            f"{cleaned_query} {' '.join(expanded_terms)}"
        )

    # Deduplicate consecutive/duplicate words while preserving order
    eng_tokens = raw_eng.split()
    seen_eng: set[str] = set()
    english_query = " ".join(t for t in eng_tokens if not (t in seen_eng or seen_eng.add(t)))

    content_tokens = extract_content_tokens(english_query)
    # Deduplicate content tokens preserving order
    seen: set[str] = set()
    unique_tokens: list[str] = []
    for tok in content_tokens:
        if tok not in seen:
            seen.add(tok)
            unique_tokens.append(tok)

    return QueryAnalysis(
        original_query=cleaned_query,
        detected_language=lang,
        english_query=english_query,
        translated_via_api=translated_via_api,
        expanded_terms=expanded_terms,
        content_tokens=unique_tokens,
    )


def translate_answer_if_needed(text: str, target_language: str, use_online_translator: bool = True) -> str | None:
    """Optionally provide a Hindi summary alongside grounded English citations."""
    if not use_online_translator or target_language != "hi" or GoogleTranslator is None:
        return None
    try:
        # Keep within safe length for free translator
        snippet = text[:1800]
        translated = GoogleTranslator(source="en", target="hi").translate(snippet)
        return translated.strip() if translated else None
    except Exception:
        return None
