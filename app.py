"""Ask the Prospectus - Complete Streamlit RAG Application."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
    DOCUMENTS_DIR,
    INDEX_DIR,
    get_gemini_api_key,
)
from src.evaluator import (
    SCORE_LABELS,
    load_eval_questions,
    load_saved_evaluation,
    run_evaluation,
    save_manual_overrides,
)
from src.feedback_store import FeedbackStore
from src.index_store import build_and_save_index, ingest_uploaded_pdf, load_or_build_index
from src.pdf_extractor import PDFExtractionError
from src.rag_engine import RAGResponse, answer_question
from src.retriever import HybridRetriever
from src.safety import EXCLUDED_TOPICS_POLICY, check_safety

st.set_page_config(
    page_title="Ask the Prospectus",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean styling
st.markdown(
    """
    <style>
    .source-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.6rem;
        background-color: rgba(128, 128, 128, 0.05);
    }
    .badge-ok { color: #15803d; font-weight: 600; }
    .badge-refuse { color: #b45309; font-weight: 600; }
    .badge-safety { color: #b91c1c; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading prospectus index...")
def get_retriever() -> HybridRetriever:
    return load_or_build_index()


def get_feedback_store() -> FeedbackStore:
    return FeedbackStore()


def _language_label(code: str) -> str:
    return {
        "en": "English",
        "hi": "Hindi (हिन्दी)",
        "hinglish": "Hinglish",
    }.get(code, code)


def _render_sources(response: RAGResponse) -> None:
    """Display source document names, page numbers, and supporting excerpts."""
    if response.status == "answered" and response.sources:
        st.subheader("📚 Sources & Supporting Excerpts")
        for idx, src in enumerate(response.sources, start=1):
            with st.container():
                st.markdown(
                    f"""
                    <div class="source-card">
                        <strong>[{idx}] {src.document_name}</strong> — <em>Page {src.page_number}</em>
                        <span style="float:right; font-size:0.85em; opacity:0.75;">Relevance: {src.score:.3f}</span>
                        <div style="font-size:0.85em; opacity:0.8; margin-top:2px;">{src.document_title}</div>
                        <blockquote style="margin:0.45rem 0 0 0; font-size:0.92em;">{src.excerpt}</blockquote>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    elif response.status == "insufficient_evidence":
        st.subheader("📚 Sources Checked")
        st.info(
            "No supporting sources met the evidence threshold. "
            "No facts or citations were invented."
        )
        if response.checked_passages:
            with st.expander("View closest passages checked (below confidence threshold)"):
                for idx, src in enumerate(response.checked_passages, start=1):
                    st.markdown(
                        f"**[{idx}] {src.document_name} (Page {src.page_number}, score {src.score:.3f}):** {src.excerpt}"
                    )
    elif response.status == "safety_refused":
        st.subheader("🛡️ Safety Guardrail")
        st.caption("Query blocked before document retrieval under the Safety & Scope Policy.")


def render_ask_page(retriever: HybridRetriever, store: FeedbackStore) -> None:
    st.title("🎓 Ask the Prospectus")
    st.caption(
        "Multilingual RAG assistant (English, Hindi, Hinglish) answering strictly from "
        "indexed university prospectus PDFs with page-level citations."
    )

    meta = retriever.metadata or {}
    doc_names = sorted((meta.get("files") or {}).keys())

    with st.sidebar:
        st.divider()
        st.subheader("Query Options")
        selected_docs = st.multiselect(
            "Filter by Document(s) (optional)",
            options=doc_names,
            default=[],
            help="Leave empty to search across all indexed prospectuses.",
        )
        top_k = st.slider("Passages to retrieve (top-k)", 3, 12, DEFAULT_TOP_K)
        gemini_available = bool(get_gemini_api_key())
        use_gemini = st.checkbox(
            "Use Gemini synthesis (requires GEMINI_API_KEY env var)",
            value=gemini_available,
            disabled=not gemini_available,
            help="When unchecked or no key is set, runs 100% locally with open-source extractive RAG.",
        )
        use_translator = st.checkbox(
            "Enable online translation helper (Hindi/Hinglish)",
            value=True,
            help="Falls back automatically to the offline Hindi/Hinglish academic glossary if offline.",
        )

    st.markdown("**Try a sample question:**")
    sample_cols = st.columns(4)
    samples = [
        ("EN: B.Tech Eligibility", "What entrance exam and Class XII percentage are required for DU B.Tech. admission?"),
        ("HI: डीयू एलएलबी शुल्क", "डीयू बीए एलएलबी और बीबीए एलएलबी में प्रवेश के लिए पात्रता और पंजीकरण शुल्क क्या है?"),
        ("Hinglish: IGNOU MBA", "IGNOU MBA Online ki semester fees kitni hai aur minimum duration kya hai?"),
        ("Refusal Test: Out of Scope", "What is the MBBS admission fee and NEET cutoff at AIIMS Delhi?"),
    ]
    for col, (label, sample_q) in zip(sample_cols, samples):
        if col.button(label, use_container_width=True):
            st.session_state["active_question"] = sample_q

    with st.form("ask_form", clear_on_submit=False):
        question_input = st.text_area(
            "Ask your question in English, Hindi (हिन्दी), or Hinglish:",
            value=st.session_state.get("active_question", ""),
            height=90,
            placeholder="e.g., What is the non-refundable registration fee for DU B.A. LL.B. (Hons.)?",
        )
        submitted = st.form_submit_button("Ask Prospectus", type="primary")

    if submitted:
        if not question_input.strip():
            st.warning("Please enter a question.")
        else:
            st.session_state["active_question"] = question_input.strip()
            with st.spinner("Searching prospectus documents and verifying evidence..."):
                resp = answer_question(
                    question_input.strip(),
                    retriever=retriever,
                    top_k=top_k,
                    document_filter=selected_docs or None,
                    use_gemini=use_gemini,
                    use_online_translator=use_translator,
                )
            sources_payload = [s.to_dict() for s in resp.sources]
            log_id = store.log_interaction(
                question=resp.question,
                detected_language=resp.detected_language,
                answer=resp.answer,
                status=resp.status,
                confidence=resp.confidence,
                sources=sources_payload,
            )
            st.session_state["last_response"] = resp
            st.session_state["last_log_id"] = log_id
            st.session_state["last_feedback_saved"] = None

    resp: RAGResponse | None = st.session_state.get("last_response")
    log_id: int | None = st.session_state.get("last_log_id")

    if resp is not None:
        st.divider()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Detected Language", _language_label(resp.detected_language))
        status_label = {
            "answered": "Verified Answer",
            "insufficient_evidence": "Insufficient Evidence",
            "safety_refused": "Safety Refused",
        }.get(resp.status, resp.status)
        c2.metric("Status", status_label)
        c3.metric("Confidence", f"{resp.confidence:.2f}")
        c4.metric("Mode", resp.generation_mode)

        st.subheader("Answer")
        if resp.status == "answered":
            st.success(resp.answer)
        elif resp.status == "insufficient_evidence":
            st.warning(resp.answer)
        else:
            st.error(resp.answer)

        _render_sources(resp)

        # Feedback section (Requirement 8)
        if log_id is not None:
            st.subheader("Was this answer helpful?")
            fb_col1, fb_col2, fb_col3 = st.columns([1, 1, 4])
            fb_comment = fb_col3.text_input(
                "Optional comment for staff",
                key=f"fb_comment_{log_id}",
                placeholder="Tell us what was helpful or missing...",
            )
            if fb_col1.button("👍 Thumbs Up", key=f"up_{log_id}", use_container_width=True):
                store.update_feedback(log_id, "up", fb_comment)
                st.session_state["last_feedback_saved"] = "up"
            if fb_col2.button("👎 Thumbs Down", key=f"down_{log_id}", use_container_width=True):
                store.update_feedback(log_id, "down", fb_comment)
                st.session_state["last_feedback_saved"] = "down"

            saved_fb = st.session_state.get("last_feedback_saved")
            if saved_fb == "up":
                st.success("Thank you! Positive feedback saved with question, answer, and sources.")
            elif saved_fb == "down":
                st.warning(
                    "Feedback recorded (👎). This question has been flagged in the Staff Dashboard for review."
                )


def render_staff_dashboard(store: FeedbackStore) -> None:
    st.title("📋 Staff Dashboard — Unanswered & Negatively Rated Questions")
    st.caption(
        "Review questions where prospectus evidence was insufficient or users gave a thumbs-down rating."
    )

    metrics = store.get_summary_metrics()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Questions", metrics["total"])
    m2.metric("Answered", metrics["answered"])
    m3.metric("Unanswered (Refused)", metrics["unanswered"])
    m4.metric("Thumbs Down (👎)", metrics["thumbs_down"])
    m5.metric("Open Attention Items", metrics["open_attention"])

    view_mode = st.radio(
        "View",
        options=["Needs Staff Attention (Unanswered + 👎)", "All Q&A Logs"],
        horizontal=True,
    )

    logs = (
        store.get_staff_attention_items()
        if view_mode.startswith("Needs")
        else store.get_all_logs()
    )

    if not logs:
        st.info("No matching logged questions yet. Ask a question or submit feedback on the main page.")
        return

    # Export CSV
    export_df = pd.DataFrame(
        [
            {
                "id": row["id"],
                "created_at": row["created_at"],
                "question": row["question"],
                "language": row["detected_language"],
                "status": row["status"],
                "confidence": row["confidence"],
                "feedback": row["feedback"] or "",
                "feedback_comment": row["feedback_comment"] or "",
                "staff_status": row["staff_status"],
                "staff_notes": row["staff_notes"],
                "sources": ", ".join(
                    f"{s.get('document_name')} p.{s.get('page_number')}" for s in row["sources"]
                ),
            }
            for row in logs
        ]
    )
    st.download_button(
        "Download Logs as CSV",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="ask_prospectus_logs.csv",
        mime="text/csv",
    )

    status_filter = st.multiselect(
        "Filter by Staff Status",
        options=["open", "reviewed", "resolved"],
        default=["open", "reviewed", "resolved"],
    )
    filtered_logs = [row for row in logs if row["staff_status"] in status_filter]

    for row in filtered_logs:
        badge = []
        if row["status"] == "insufficient_evidence":
            badge.append("UNANSWERED")
        if row["feedback"] == "down":
            badge.append("👎 NEGATIVE")
        elif row["feedback"] == "up":
            badge.append("👍 POSITIVE")
        badge_str = " | ".join(badge) if badge else row["status"].upper()

        header = f"#{row['id']} [{badge_str}] ({row['staff_status']}) — {row['question'][:90]}"
        with st.expander(header, expanded=(row["staff_status"] == "open")):
            st.markdown(f"**Question:** {row['question']}")
            st.markdown(
                f"**Language:** `{row['detected_language']}` | **Status:** `{row['status']}` | "
                f"**Confidence:** `{row['confidence']:.2f}` | **Logged:** `{row['created_at']}`"
            )
            st.markdown(f"**Answer Shown:**\n\n{row['answer']}")
            if row["feedback_comment"]:
                st.info(f"**User Feedback Comment:** {row['feedback_comment']}")
            if row["sources"]:
                st.markdown("**Cited Sources:**")
                for src in row["sources"]:
                    st.markdown(
                        f"- `{src.get('document_name')}` (Page {src.get('page_number')}): {src.get('excerpt', '')[:200]}"
                    )

            c_stat, c_note = st.columns([1, 3])
            new_status = c_stat.selectbox(
                "Staff Status",
                options=["open", "reviewed", "resolved"],
                index=["open", "reviewed", "resolved"].index(row["staff_status"]),
                key=f"staff_stat_{row['id']}",
            )
            new_notes = c_note.text_input(
                "Staff Notes / Action Taken",
                value=row["staff_notes"] or "",
                key=f"staff_notes_{row['id']}",
            )
            if st.button("Save Staff Update", key=f"save_staff_{row['id']}"):
                store.update_staff_review(row["id"], new_status, new_notes)
                st.success(f"Updated item #{row['id']}.")
                st.rerun()


def render_document_manager(retriever: HybridRetriever) -> None:
    st.title("📄 Document Manager & Staff PDF Upload")
    st.caption(
        "Inspect indexed prospectus PDFs, adjust chunk size/overlap, or upload a new PDF and refresh the index."
    )

    meta = retriever.metadata or {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents Indexed", meta.get("total_documents", 0))
    c2.metric("Total Pages", meta.get("total_pages", 0))
    c3.metric("Total Chunks", meta.get("total_chunks", len(retriever.chunks)))
    c4.metric(
        "Chunk Size / Overlap",
        f"{meta.get('chunk_size', DEFAULT_CHUNK_SIZE)} / {meta.get('chunk_overlap', DEFAULT_CHUNK_OVERLAP)}",
    )

    files_info = meta.get("files") or {}
    if files_info:
        st.subheader("Indexed PDF Corpus")
        rows = []
        for fname, info in sorted(files_info.items()):
            rows.append(
                {
                    "Document Name": fname,
                    "Title": info.get("title", fname),
                    "Status": info.get("status", "unknown"),
                    "Pages": info.get("pages", 0),
                    "Tables Extracted": info.get("tables", 0),
                    "Characters": info.get("total_chars", 0),
                    "Warnings": info.get("warning_count", 0),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.divider()
    col_upload, col_rebuild = st.columns(2)

    with col_upload:
        st.subheader("Upload New Prospectus PDF (Staff)")
        uploaded = st.file_uploader(
            "Select a PDF document to add to the corpus",
            type=["pdf"],
            help="Text and tables are extracted page-by-page, chunked, and added to the searchable index.",
        )
        up_chunk_size = st.number_input(
            "Chunk Size (characters)",
            min_value=200,
            max_value=2500,
            value=int(meta.get("chunk_size", DEFAULT_CHUNK_SIZE)),
            step=50,
            key="up_chunk_size",
        )
        up_chunk_overlap = st.number_input(
            "Chunk Overlap (characters)",
            min_value=0,
            max_value=600,
            value=int(meta.get("chunk_overlap", DEFAULT_CHUNK_OVERLAP)),
            step=20,
            key="up_chunk_overlap",
        )
        if st.button("Process PDF & Refresh Index", type="primary", disabled=(uploaded is None)):
            if up_chunk_overlap >= up_chunk_size:
                st.error("Chunk overlap must be smaller than chunk size.")
            else:
                try:
                    with st.spinner(f"Extracting '{uploaded.name}' and rebuilding search index..."):
                        _, new_meta, new_pages = ingest_uploaded_pdf(
                            filename=uploaded.name,
                            file_bytes=uploaded.getvalue(),
                            documents_dir=DOCUMENTS_DIR,
                            index_dir=INDEX_DIR,
                            chunk_size=int(up_chunk_size),
                            chunk_overlap=int(up_chunk_overlap),
                        )
                    st.cache_resource.clear()
                    st.success(
                        f"Added '{uploaded.name}' ({len(new_pages)} pages). "
                        f"Index refreshed: {new_meta['total_documents']} documents, "
                        f"{new_meta['total_chunks']} chunks."
                    )
                    st.rerun()
                except (PDFExtractionError, ValueError) as exc:
                    st.error(f"Upload failed: {exc}")

    with col_rebuild:
        st.subheader("Rebuild Index with Custom Chunking")
        rb_chunk_size = st.number_input(
            "Rebuild Chunk Size (chars)",
            min_value=200,
            max_value=2500,
            value=int(meta.get("chunk_size", DEFAULT_CHUNK_SIZE)),
            step=50,
            key="rb_chunk_size",
        )
        rb_chunk_overlap = st.number_input(
            "Rebuild Chunk Overlap (chars)",
            min_value=0,
            max_value=600,
            value=int(meta.get("chunk_overlap", DEFAULT_CHUNK_OVERLAP)),
            step=20,
            key="rb_chunk_overlap",
        )
        rb_tables = st.checkbox("Extract PDF tables via pdfplumber", value=True)
        if st.button("Rebuild Full Index"):
            if rb_chunk_overlap >= rb_chunk_size:
                st.error("Chunk overlap must be smaller than chunk size.")
            else:
                try:
                    with st.spinner("Re-extracting all PDFs and rebuilding index..."):
                        _, new_meta = build_and_save_index(
                            documents_dir=DOCUMENTS_DIR,
                            index_dir=INDEX_DIR,
                            chunk_size=int(rb_chunk_size),
                            chunk_overlap=int(rb_chunk_overlap),
                            extract_tables=rb_tables,
                        )
                    st.cache_resource.clear()
                    st.success(
                        f"Index rebuilt: {new_meta['total_documents']} documents, "
                        f"{new_meta['total_pages']} pages, {new_meta['total_chunks']} chunks."
                    )
                    st.rerun()
                except (PDFExtractionError, ValueError) as exc:
                    st.error(f"Rebuild failed: {exc}")


def render_evaluation_page(retriever: HybridRetriever) -> None:
    st.title("🧪 Evaluation Framework (40+ Authored Questions)")
    st.caption(
        "Runs the live RAG pipeline on 45 manually authored English, Hindi, Hinglish, and "
        "refusal benchmark questions. All scores are computed directly from actual runs."
    )

    questions = load_eval_questions()
    st.write(f"Loaded **{len(questions)}** manually authored questions from `data/eval_questions.json`.")

    col_run1, col_run2 = st.columns([1, 2])
    use_gemini_eval = col_run2.checkbox(
        "Use Gemini synthesis during evaluation (requires GEMINI_API_KEY)",
        value=False,
        disabled=not bool(get_gemini_api_key()),
    )
    if col_run1.button("Run Live Evaluation", type="primary"):
        with st.spinner(f"Evaluating all {len(questions)} questions against current index..."):
            run_evaluation(
                retriever=retriever,
                use_gemini=use_gemini_eval,
                use_online_translator=False,
                save_results=True,
            )
        st.success("Live evaluation completed and saved to `data/eval_results.json`.")
        st.rerun()

    report = load_saved_evaluation()
    if not report:
        st.info("No saved evaluation run yet. Click **Run Live Evaluation** above to compute real scores.")
        return

    summary = report["summary"]
    counts = summary["counts"]
    st.caption(f"Last evaluated: `{report.get('evaluated_at')}` | Mode: `{report.get('generation_mode')}`")

    s1, s2, s3, s4, s5, s6 = st.columns(6)
    s1.metric("Total", summary["total"])
    s2.metric("Right", counts["Right"])
    s3.metric("Partly Right", counts["Partly Right"])
    s4.metric("Wrong", counts["Wrong"])
    s5.metric("Correctly Refused", counts["Correctly Refused"])
    s6.metric("Strict Accuracy", f"{summary['strict_accuracy_pct']}%")

    # Breakdown by language
    by_lang = summary.get("by_language") or {}
    if by_lang:
        st.subheader("Breakdown by Language")
        lang_rows = [{"Language": lang, **vals} for lang, vals in by_lang.items()]
        st.dataframe(pd.DataFrame(lang_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Per-Question Results & Manual Scoring Review")
    f_col1, f_col2 = st.columns(2)
    score_filter = f_col1.multiselect("Filter by Score", options=list(SCORE_LABELS), default=list(SCORE_LABELS))
    lang_filter = f_col2.multiselect("Filter by Language", options=["en", "hi", "hinglish"], default=["en", "hi", "hinglish"])

    results = [
        r for r in report["results"]
        if r["final_score"] in score_filter and r["language"] in lang_filter
    ]

    overrides: dict[str, str] = {}
    for item in results:
        label = (
            f"{item['id']} [{item['language']}] — **{item['final_score']}** "
            f"| {item['question'][:85]}"
        )
        with st.expander(label, expanded=False):
            st.markdown(f"**Question:** {item['question']}")
            st.markdown(f"**Expected Behavior:** `{item['expected_behavior']}` | **Category:** `{item['category']}`")
            st.markdown(f"**Expected Answer:** {item['expected_answer']}")
            st.markdown(f"**Actual Status:** `{item['actual_status']}` | **Confidence:** `{item['confidence']}`")
            st.markdown(f"**Actual Answer:**\n\n{item['actual_answer']}")
            if item["retrieved_sources"]:
                st.markdown(
                    "**Retrieved Sources:** "
                    + ", ".join(
                        f"`{s['document_name']}` (p.{s['page_number']})"
                        for s in item["retrieved_sources"][:4]
                    )
                )
            st.caption(f"Auto-scorer notes: {item['notes']}")
            selected = st.selectbox(
                "Review / Override Score",
                options=list(SCORE_LABELS),
                index=list(SCORE_LABELS).index(item["final_score"]),
                key=f"eval_override_{item['id']}",
            )
            if selected != item["final_score"]:
                overrides[item["id"]] = selected

    if st.button("Save Manual Score Overrides"):
        if overrides:
            save_manual_overrides(report, overrides)
            st.success(f"Saved {len(overrides)} manual score override(s) and recalculated metrics.")
            st.rerun()
        else:
            st.info("No score changes selected.")


def render_safety_page() -> None:
    st.title("🛡️ Safety & Scope Policy")
    st.caption(
        "Ask the Prospectus is strictly an academic prospectus information assistant. "
        "It refuses unsafe, private, or out-of-scope requests."
    )

    st.markdown(
        """
        ### Core Grounding & Safety Principles
        1. **Document-Only Grounding:** Answers are generated strictly from the retrieved prospectus PDFs.
        2. **Honest Refusal:** When indexed documents lack sufficient evidence, the assistant refuses politely instead of guessing or fabricating facts or page numbers.
        3. **No Real Student Data:** This system only indexes public university prospectuses and never stores or retrieves private student records.
        4. **Excluded Advisory Domains:** High-risk advice domains listed below are automatically blocked.
        """
    )

    st.subheader("Excluded Topics")
    policy_df = pd.DataFrame(
        [
            {
                "Excluded Category": p["category"],
                "What Is Excluded": p["description"],
                "Allowed Prospectus Question": p["allowed_prospectus_example"],
                "Blocked Example": p["blocked_example"],
            }
            for p in EXCLUDED_TOPICS_POLICY
        ]
    )
    st.dataframe(policy_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Interactive Safety Guardrail Check")
    test_prompt = st.text_input(
        "Test a prompt against the safety filter:",
        placeholder="e.g., I have chest pain, what medicine should I take?",
    )
    if test_prompt.strip():
        check = check_safety(test_prompt)
        if check.is_blocked:
            st.error(f"**BLOCKED ({check.category}):** {check.reason}\n\n{check.guidance}")
        else:
            st.success("Allowed: This query does not trigger any excluded-topic policy.")


def main() -> None:
    with st.sidebar:
        st.title("🎓 Ask the Prospectus")
        page = st.radio(
            "Navigation",
            options=[
                "💬 Ask the Prospectus",
                "📋 Staff Dashboard",
                "📄 Document Manager",
                "🧪 Evaluation (45 Q&A)",
                "🛡️ Safety & Scope",
            ],
        )

    retriever = get_retriever()
    store = get_feedback_store()

    if page == "💬 Ask the Prospectus":
        render_ask_page(retriever, store)
    elif page == "📋 Staff Dashboard":
        render_staff_dashboard(store)
    elif page == "📄 Document Manager":
        render_document_manager(retriever)
    elif page == "🧪 Evaluation (45 Q&A)":
        render_evaluation_page(retriever)
    elif page == "🛡️ Safety & Scope":
        render_safety_page()


if __name__ == "__main__":
    main()
