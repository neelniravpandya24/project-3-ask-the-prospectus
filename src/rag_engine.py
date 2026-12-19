"""Grounded RAG engine with strict evidence verification, refusal, and source citations."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from src.config import (
    DEFAULT_TOP_K,
    GEMINI_MODEL,
    MIN_COMBINED_CONFIDENCE,
    MIN_CONTENT_OVERLAP,
    MIN_TFIDF_SCORE,
    get_gemini_api_key,
)
from src.multilingual import (
    QueryAnalysis,
    analyze_query,
    extract_content_tokens,
    light_stem,
    normalize_academic_tokens,
    translate_answer_if_needed,
)
from src.retriever import HybridRetriever, RetrievedChunk
from src.safety import check_safety

try:
    from google import genai
except Exception:  # pragma: no cover - optional runtime dependency
    genai = None  # type: ignore

# Out-of-corpus anchor terms that often indicate a question about another institution/degree
ANCHOR_ENTITIES = {
    "aiims",
    "iit",
    "nit",
    "iim",
    "bits",
    "harvard",
    "stanford",
    "oxford",
    "cambridge",
    "mbbs",
    "bds",
    "bams",
    "bhms",
    "md",
    "neet",
    "gate",
    "upsc",
    "ssc",
    "bpharm",
    "mpharm",
    "barch",
    "mca",
    "bca",
    "jnu",
    "bhu",
    "amu",
    "jamia",
}


@dataclass
class SourceCitation:
    """Supporting source citation displayed with every grounded answer."""

    document_name: str
    document_title: str
    page_number: int
    score: float
    excerpt: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RAGResponse:
    """Complete RAG pipeline output including answer, status, citations, and diagnostics."""

    question: str
    detected_language: str
    english_query: str
    status: str  # "answered", "insufficient_evidence", "safety_refused"
    answer: str
    confidence: float
    sources: list[SourceCitation] = field(default_factory=list)
    checked_passages: list[SourceCitation] = field(default_factory=list)
    generation_mode: str = "extractive_local"
    safety_category: str | None = None
    refusal_reason: str = ""


def _build_excerpt(text: str, query_tokens: list[str], max_len: int = 360) -> str:
    """Extract the most relevant snippet from a chunk around matching query terms."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_len:
        return cleaned

    lowered = cleaned.lower()
    best_pos = 0
    for tok in query_tokens:
        idx = lowered.find(tok.lower())
        if idx != -1:
            best_pos = max(0, idx - 80)
            break

    snippet = cleaned[best_pos : best_pos + max_len].strip()
    if best_pos > 0:
        snippet = "..." + snippet
    if best_pos + max_len < len(cleaned):
        snippet = snippet + "..."
    return snippet


def _format_refusal(language: str, reason: str | None = None) -> str:
    """Return a polite refusal stating the indexed documents do not contain the answer."""
    detail = reason or (
        "The indexed prospectus documents do not contain enough verified information to answer this question."
    )
    if language == "hi":
        return (
            "क्षमा करें, उपलब्ध प्रॉस्पेक्टस दस्तावेज़ों में इस प्रश्न का उत्तर देने के लिए पर्याप्त "
            "प्रमाणित जानकारी नहीं मिली। मैं अनुमान लगाकर या बिना स्रोत के तथ्य नहीं बता सकता।\n\n"
            f"*(Details: {detail})*"
        )
    if language == "hinglish":
        return (
            "Maaf kijiye, indexed prospectus documents mein is sawaal ka pakka jawaab nahi mila. "
            "Main bina verified source ke koi jaankari invent nahi kar sakta.\n\n"
            f"*(Details: {detail})*"
        )
    return (
        "I am sorry, I could not find sufficient verified information in the indexed prospectus "
        "documents to answer this question. The documents do not appear to contain this detail, "
        "and I do not invent facts or sources.\n\n"
        f"*(Reason: {detail})*"
    )


def assess_evidence(
    query_analysis: QueryAnalysis,
    retrieved: list[RetrievedChunk],
) -> tuple[bool, float, str]:
    """Verify whether retrieved chunks provide enough reliable evidence to answer."""
    question = query_analysis.english_query.lower()

    if re.search(r"\b(wi[\s-]*fi|wireless network)\b", question) and re.search(
        r"\b(password|passcode|credentials|login)\b", question
    ):
        passages = " ".join(r.chunk.text for r in retrieved).lower()

        has_wifi_context = bool(
            re.search(r"\b(wi[\s-]*fi|wireless network|ssid)\b", passages)
        )
        has_actual_password = bool(
            re.search(r"\b(password|passcode)\s*(?:is|:|=)\s*\S+", passages)
        )

        if not (has_wifi_context and has_actual_password):
            return False, 0.0, "The Wi-Fi password is not available in the indexed documents."
    if not retrieved:
        return False, 0.0, "No matching passages were retrieved from the indexed documents."

    top = retrieved[0]
    max_tfidf = max(r.tfidf_score for r in retrieved)
    max_overlap = max(r.keyword_overlap for r in retrieved)
    top_combined = top.combined_score

    # Check if explicit out-of-corpus entity/degree anchors in the query appear in top passages
    combined_top_text = normalize_academic_tokens(" ".join(r.chunk.text for r in retrieved[:4]))
    top_text_tokens = set(extract_content_tokens(combined_top_text)) | set(
        re.findall(r"[a-z0-9]+", combined_top_text)
    )
    query_anchor_hits = [t for t in query_analysis.content_tokens if t in ANCHOR_ENTITIES]
    missing_anchors = [a for a in query_anchor_hits if a not in top_text_tokens]
    if missing_anchors:
        return (
            False,
            round(top_combined, 3),
            f"The query refers to specific term(s) ({', '.join(missing_anchors)}) not present in the indexed documents.",
        )

    # Check aggregated coverage of query content tokens across top-3 retrieved chunks
    if query_analysis.content_tokens:
        q_set = set(query_analysis.content_tokens)
        union_overlap = len(q_set.intersection(top_text_tokens)) / len(q_set)
    else:
        union_overlap = 0.0

    if max_tfidf < MIN_TFIDF_SCORE:
        return (
            False,
            round(top_combined, 3),
            f"Top lexical similarity ({max_tfidf:.3f}) is below the minimum evidence threshold ({MIN_TFIDF_SCORE}).",
        )

    if top_combined < MIN_COMBINED_CONFIDENCE:
        return (
            False,
            round(top_combined, 3),
            f"Retrieval confidence ({top_combined:.3f}) is below the minimum threshold ({MIN_COMBINED_CONFIDENCE}).",
        )

    if max_overlap < MIN_CONTENT_OVERLAP and union_overlap < 0.45:
        return (
            False,
            round(top_combined, 3),
            "Key query terms were not sufficiently matched in the retrieved passages.",
        )

    return True, round(min(1.0, top_combined * 1.45), 3), ""


_SENTENCE_BREAK_RE = re.compile(
    r"(?<!\bRs\.)(?<!\bNo\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bProf\.)"
    r"(?<!\bSr\.)(?<!\bJr\.)(?<!\bMrs\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\betc\.)(?<!\bvs\.)"
    r"(?<!\b[A-Z]\.)(?<=[.!?।])\s+"
)


def _split_candidate_units(chunk_text: str) -> list[str]:
    """Split a chunk into clean sentences and cohesive markdown table blocks."""
    units: list[str] = []
    prose_buffer: list[str] = []
    table_buffer: list[str] = []

    def _flush_prose() -> None:
        if not prose_buffer:
            return
        paragraph = " ".join(prose_buffer).strip()
        prose_buffer.clear()
        if not paragraph:
            return
        parts = _SENTENCE_BREAK_RE.split(paragraph)
        for p in parts:
            p_clean = p.strip()
            if p_clean.startswith(":") or p_clean.startswith(";") or p_clean.startswith("|"):
                p_clean = re.sub(r"^[:;\|\-\s]+", "", p_clean).strip()
            if len(p_clean) >= 25 and not re.match(r"^[:;\-\,\.\d%\s]+$", p_clean):
                units.append(p_clean)

    def _flush_table() -> None:
        if not table_buffer:
            return
        rows = [
            row
            for row in table_buffer
            if not (row.startswith("|") and set(row.replace("|", "").replace("-", "").strip()) == set())
        ]
        table_buffer.clear()
        if not rows:
            return
        # Group table rows into readable chunks (header + up to 6 rows) so values stay paired with headers
        block = " ; ".join(rows[:8])
        if len(block) > 650:
            block = block[:647] + "..."
        units.append(block)

    for raw_line in chunk_text.splitlines():
        line = raw_line.strip()
        if not line:
            _flush_prose()
            _flush_table()
            continue
        if line.startswith("[Extracted Table"):
            _flush_prose()
            _flush_table()
            continue
        if line.startswith("|"):
            _flush_prose()
            table_buffer.append(line)
        else:
            _flush_table()
            prose_buffer.append(line)

    _flush_prose()
    _flush_table()
    return units


def _intent_evidence_bonus(query_text: str, candidate_text: str) -> float:
    """Boost candidate sentences/tables that contain concrete values matching query intent."""
    q_low = query_text.lower()
    c_low = candidate_text.lower()
    bonus = 0.0

    # Fee / amount intent -> prefer lines/tables with currency or fee amounts
    if any(w in q_low for w in ("fee", "fees", "cost", "charge", "refund", "amount", "rs", "inr")):
        if re.search(r"(rs\.?|₹|inr)\s*\d", c_low):
            bonus += 2.0
        elif re.search(r"\b\d{3,5}\b", c_low):
            bonus += 0.8

    # Date / schedule intent -> prefer lines/tables with month names or explicit dates
    if any(w in q_low for w in ("when", "date", "begin", "start", "close", "deadline", "schedule", "shuru", "khatam", "kab")):
        if re.search(
            r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b",
            c_low,
        ):
            bonus += 1.8

    # Seat / percentage / duration / count intent -> prefer numeric tables/facts
    if any(w in q_low for w in ("seat", "many", "percentage", "marks", "duration", "ratio", "attendance", "backlog", "upasthiti")):
        if re.search(r"\d+%", c_low):
            bonus += 2.8
        elif re.search(r"\d+:\d+|\b\d{1,3}\b", c_low):
            bonus += 1.2

    # Specialization intent
    if any(w in q_low for w in ("specialization", "specialisation", "area", "electives", "areas")):
        if any(w in c_low for w in ("financial", "human", "marketing", "operations", "area")):
            bonus += 2.0

    return bonus


def _synthesize_extractive_answer(
    query_analysis: QueryAnalysis,
    retrieved: list[RetrievedChunk],
    use_online_translator: bool = True,
) -> str:
    """Build a strictly grounded, cited answer directly from top retrieved sentences & tables."""
    q_tokens = set(query_analysis.content_tokens)
    scored_units: list[tuple[float, str, RetrievedChunk]] = []
    seen_units: set[str] = set()

    for rank_idx, rc in enumerate(retrieved):
        rank_weight = 1.0 - (rank_idx * 0.08)
        for unit in _split_candidate_units(rc.chunk.text):
            u_tokens = set(extract_content_tokens(unit))
            if not u_tokens:
                continue
            hits = len(q_tokens.intersection(u_tokens))
            # Prefer informative sentences/rows with query term hits and concrete details (digits/dates)
            has_numbers = 0.25 if re.search(r"\d", unit) else 0.0
            length_bonus = 0.15 if 35 <= len(unit) <= 400 else 0.0
            intent_bonus = _intent_evidence_bonus(query_analysis.english_query, unit)
            unit_score = (
                (hits * 1.15 + has_numbers + length_bonus + intent_bonus) * rank_weight
                + rc.combined_score
            )
            dedup_key = re.sub(r"\W+", "", unit.lower())[:90]
            if hits > 0 and dedup_key not in seen_units:
                seen_units.add(dedup_key)
                scored_units.append((unit_score, unit, rc))

    scored_units.sort(key=lambda item: item[0], reverse=True)
    selected = scored_units[:8]

    if not selected:
        # Fall back to concise chunk excerpts if sentence splitter found no long sentences
        bullets = []
        for rc in retrieved[:3]:
            excerpt = _build_excerpt(rc.chunk.text, query_analysis.content_tokens, max_len=240)
            bullets.append(f"- {excerpt} **[{rc.chunk.document_name}, p. {rc.chunk.page_number}]**")
        english_body = "Based strictly on the retrieved prospectus documents:\n\n" + "\n".join(bullets)
    else:
        bullets = []
        for _, unit, rc in selected:
            clean_unit = re.sub(r"\s+", " ", unit).strip()
            bullets.append(f"- {clean_unit} **[{rc.chunk.document_name}, p. {rc.chunk.page_number}]**")
        english_body = "Based strictly on the retrieved prospectus documents:\n\n" + "\n".join(bullets)

    if query_analysis.detected_language == "hi":
        hindi_summary = translate_answer_if_needed(
            english_body, "hi", use_online_translator=use_online_translator
        )
        if hindi_summary:
            return (
                f"**संक्षेप (दस्तावेज़ों के आधार पर):**\n{hindi_summary}\n\n"
                f"**Verified English Prospectus Excerpts:**\n{english_body}"
            )
        return (
            "उपलब्ध प्रॉस्पेक्टस दस्तावेज़ों से प्राप्त प्रमाणित जानकारी:\n\n"
            f"{english_body}"
        )

    if query_analysis.detected_language == "hinglish":
        return (
            "Indexed prospectus documents ke hisaab se verified jaankari:\n\n"
            f"{english_body}"
        )

    return english_body


def _synthesize_with_gemini(
    query_analysis: QueryAnalysis,
    retrieved: list[RetrievedChunk],
) -> str | None:
    """Optionally synthesize a natural-language grounded answer using Gemini API."""
    api_key = get_gemini_api_key()
    if not api_key or genai is None:
        return None

    context_blocks = []
    for i, rc in enumerate(retrieved[:5], start=1):
        context_blocks.append(
            f"[Source {i}] Document: {rc.chunk.document_name} | Title: {rc.chunk.document_title} | Page: {rc.chunk.page_number}\n"
            f"{rc.chunk.text}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)

    lang_instruction = {
        "en": "Respond clearly in English.",
        "hi": "Respond in clear Hindi (Devanagari), keeping official program names/fees accurate.",
        "hinglish": "Respond in clear, polite Hinglish (or simple English + Hindi mix) matching the user's style.",
    }.get(query_analysis.detected_language, "Respond clearly in English.")

    prompt = (
        "You are 'Ask the Prospectus', a strict university admissions assistant.\n"
        "RULES:\n"
        "1. Answer ONLY using facts explicitly present in the provided Prospectus Excerpts.\n"
        "2. Every factual claim MUST include an inline citation like [document_name, p. X].\n"
        "3. If the excerpts do not contain enough information to answer the question, respond ONLY with:\n"
        "   INSUFFICIENT_EVIDENCE\n"
        "4. Never invent fees, dates, eligibility rules, or sources.\n"
        f"5. {lang_instruction}\n\n"
        f"USER QUESTION: {query_analysis.original_query}\n\n"
        f"PROSPECTUS EXCERPTS:\n{context_text}"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        text = (response.text or "").strip()
        return text if text else None
    except Exception:
        return None


def answer_question(
    question: str,
    retriever: HybridRetriever,
    top_k: int = DEFAULT_TOP_K,
    document_filter: list[str] | None = None,
    use_gemini: bool = True,
    use_online_translator: bool = True,
) -> RAGResponse:
    """Run the full Ask the Prospectus RAG pipeline with safety & grounding checks."""
    cleaned_q = (question or "").strip()
    safety = check_safety(cleaned_q)
    if safety.is_blocked:
        return RAGResponse(
            question=cleaned_q,
            detected_language="en",
            english_query="",
            status="safety_refused",
            answer=f"**Out of Scope ({safety.category}):** {safety.reason}\n\n{safety.guidance}",
            confidence=0.0,
            generation_mode="safety_guard",
            safety_category=safety.category,
            refusal_reason=safety.reason,
        )

    qa = analyze_query(cleaned_q, use_online_translator=use_online_translator)
    retrieved = retriever.search(qa, top_k=top_k, document_filter=document_filter)

    checked_citations = [
        SourceCitation(
            document_name=rc.chunk.document_name,
            document_title=rc.chunk.document_title,
            page_number=rc.chunk.page_number,
            score=rc.combined_score,
            excerpt=_build_excerpt(rc.chunk.text, qa.content_tokens),
        )
        for rc in retrieved[:3]
    ]

    is_sufficient, confidence, reason = assess_evidence(qa, retrieved)
    if not is_sufficient:
        return RAGResponse(
            question=cleaned_q,
            detected_language=qa.detected_language,
            english_query=qa.english_query,
            status="insufficient_evidence",
            answer=_format_refusal(qa.detected_language, reason),
            confidence=confidence,
            sources=[],
            checked_passages=checked_citations,
            generation_mode="strict_refusal",
            refusal_reason=reason,
        )

    # Deduplicate supporting citations by (document_name, page_number) while keeping top excerpts
    citations: list[SourceCitation] = []
    seen_pages: set[tuple[str, int]] = set()
    for rc in retrieved:
        key = (rc.chunk.document_name, rc.chunk.page_number)
        if key in seen_pages:
            continue
        seen_pages.add(key)
        citations.append(
            SourceCitation(
                document_name=rc.chunk.document_name,
                document_title=rc.chunk.document_title,
                page_number=rc.chunk.page_number,
                score=rc.combined_score,
                excerpt=_build_excerpt(rc.chunk.text, qa.content_tokens),
            )
        )
        if len(citations) >= 5:
            break

    generation_mode = "extractive_local"
    answer_text: str | None = None

    if use_gemini and get_gemini_api_key():
        gemini_out = _synthesize_with_gemini(qa, retrieved)
        if gemini_out:
            if "INSUFFICIENT_EVIDENCE" in gemini_out:
                return RAGResponse(
                    question=cleaned_q,
                    detected_language=qa.detected_language,
                    english_query=qa.english_query,
                    status="insufficient_evidence",
                    answer=_format_refusal(
                        qa.detected_language,
                        "Retrieved passages did not directly answer the question.",
                    ),
                    confidence=confidence,
                    sources=[],
                    checked_passages=checked_citations,
                    generation_mode="gemini_strict_refusal",
                    refusal_reason="LLM grounded check found insufficient evidence.",
                )
            answer_text = gemini_out
            generation_mode = f"gemini ({GEMINI_MODEL})"

    if not answer_text:
        answer_text = _synthesize_extractive_answer(
            qa, retrieved, use_online_translator=use_online_translator
        )

    return RAGResponse(
        question=cleaned_q,
        detected_language=qa.detected_language,
        english_query=qa.english_query,
        status="answered",
        answer=answer_text,
        confidence=confidence,
        sources=citations,
        checked_passages=checked_citations,
        generation_mode=generation_mode,
    )
