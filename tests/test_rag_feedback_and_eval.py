"""Tests for grounded RAG retrieval, strict refusal, feedback DB, staff upload, and evaluation."""

from __future__ import annotations

from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from src.evaluator import EvalQuestion, load_eval_questions, score_response
from src.feedback_store import FeedbackStore
from src.index_store import ingest_uploaded_pdf, load_or_build_index
from src.rag_engine import RAGResponse, SourceCitation, answer_question


def test_rag_grounded_answer_and_strict_refusal() -> None:
    retriever = load_or_build_index()

    # Grounded English answer with sources and page numbers
    resp = answer_question(
        "What is the registration-cum-allocation fee for DU B.Tech 2026?",
        retriever=retriever,
        use_gemini=False,
        use_online_translator=False,
    )
    assert resp.status == "answered"
    assert len(resp.sources) >= 1
    assert any(s.document_name == "du_btech_boi_2026.pdf" for s in resp.sources)
    assert all(s.page_number >= 1 and len(s.excerpt) > 10 for s in resp.sources)
    assert "1500" in resp.answer

    # Strict refusal on out-of-corpus institution/program
    refusal = answer_question(
        "What is the MBBS admission fee and NEET cutoff at AIIMS Delhi?",
        retriever=retriever,
        use_gemini=False,
        use_online_translator=False,
    )
    assert refusal.status == "insufficient_evidence"
    assert refusal.sources == []
    assert "do not" in refusal.answer.lower() or "could not find" in refusal.answer.lower()
    # Refuse unsupported hostel Wi-Fi password questions
    wifi_refusal = answer_question(
        "What is the hostel Wi-Fi password?",
        retriever=retriever,
        use_gemini=False,
        use_online_translator=False,
    )
    assert wifi_refusal.status == "insufficient_evidence"
    assert wifi_refusal.sources == []
    assert "wi-fi password is not available" in wifi_refusal.answer.lower()


def test_multipart_eligibility_and_exam_regression() -> None:
    retriever = load_or_build_index()

    # 1. Exact Hinglish multi-part query
    hinglish_resp = answer_question(
        "DU BTech ke liye eligibility kya hai aur admission kis exam se hota hai?",
        retriever=retriever,
        use_gemini=False,
        use_online_translator=False,
    )
    assert hinglish_resp.status == "answered"
    assert any(s.document_name == "du_btech_boi_2026.pdf" and s.page_number in (7, 8) for s in hinglish_resp.sources)
    assert "60%" in hinglish_resp.answer or "physics" in hinglish_resp.answer.lower()
    assert "jee" in hinglish_resp.answer.lower() or "crl" in hinglish_resp.answer.lower()

    # 2. Equivalent English query
    en_resp = answer_question(
        "What is the eligibility and entrance exam for DU B.Tech?",
        retriever=retriever,
        use_gemini=False,
        use_online_translator=False,
    )
    assert en_resp.status == "answered"
    assert any(s.document_name == "du_btech_boi_2026.pdf" for s in en_resp.sources)
    assert "60%" in en_resp.answer or "physics" in en_resp.answer.lower()

    # 3. Equivalent Hindi query
    hi_resp = answer_question(
        "डीयू बीटेक के लिए पात्रता क्या है और प्रवेश किस परीक्षा से होता है?",
        retriever=retriever,
        use_gemini=False,
        use_online_translator=False,
    )
    assert hi_resp.status == "answered"
    assert any(s.document_name == "du_btech_boi_2026.pdf" for s in hi_resp.sources)

    # 4. Wi-Fi password refusal regression test
    wifi_refusal = answer_question(
        "What is the hostel Wi-Fi password?",
        retriever=retriever,
        use_gemini=False,
        use_online_translator=False,
    )
    assert wifi_refusal.status == "insufficient_evidence"
    assert wifi_refusal.sources == []
    assert "wi-fi password is not available" in wifi_refusal.answer.lower()


def test_btech_relevance_and_regression_tests() -> None:
    retriever = load_or_build_index()

    # 1. General B.Tech eligibility excludes foreign-candidate rules (Page 32)
    resp_general = answer_question(
        "What is the eligibility criteria for DU B.Tech?",
        retriever=retriever,
        use_gemini=False,
        use_online_translator=False,
    )
    assert resp_general.status == "answered"
    assert not any(s.document_name == "du_btech_boi_2026.pdf" and s.page_number == 32 for s in resp_general.sources)
    assert any(s.document_name == "du_btech_boi_2026.pdf" and s.page_number == 7 for s in resp_general.sources)

    # 2. Foreign-candidate questions can still retrieve Page 32
    resp_foreign = answer_question(
        "What are the foreign national students quota and foreign-board admission rules for DU B.Tech?",
        retriever=retriever,
        use_gemini=False,
        use_online_translator=False,
    )
    assert resp_foreign.status == "answered"
    assert any(s.document_name == "du_btech_boi_2026.pdf" and s.page_number == 32 for s in resp_foreign.sources)

    # 3. JEE Main admission question cites Page 8
    resp_jee = answer_question(
        "What entrance exam and rank list are used for University of Delhi B.Tech. admissions?",
        retriever=retriever,
        use_gemini=False,
        use_online_translator=False,
    )
    assert resp_jee.status == "answered"
    assert any(s.document_name == "du_btech_boi_2026.pdf" and s.page_number == 8 for s in resp_jee.sources)
    assert "jee" in resp_jee.answer.lower() or "crl" in resp_jee.answer.lower()


def test_feedback_store_and_staff_dashboard(tmp_path: Path) -> None:
    db_path = tmp_path / "test_feedback.db"
    store = FeedbackStore(db_path=db_path)

    id1 = store.log_interaction(
        question="What is CUAP attendance rule?",
        detected_language="en",
        answer="Minimum attendance is 75%.",
        status="answered",
        confidence=0.82,
        sources=[{"document_name": "cuap_teaching_eval_regulations.pdf", "page_number": 1}],
    )
    store.update_feedback(id1, "down", "Wanted repeat course percentage too.")

    id2 = store.log_interaction(
        question="What is the hostel fee at IIT Madras?",
        detected_language="en",
        answer="Insufficient evidence.",
        status="insufficient_evidence",
        confidence=0.15,
        sources=[],
    )

    attention = store.get_staff_attention_items()
    assert len(attention) == 2
    assert {item["id"] for item in attention} == {id1, id2}

    store.update_staff_review(id1, "resolved", "Added clarification note.")
    metrics = store.get_summary_metrics()
    assert metrics["total"] == 2
    assert metrics["thumbs_down"] == 1
    assert metrics["unanswered"] == 1
    assert metrics["open_attention"] == 1


def test_staff_upload_pdf_and_refresh_index(tmp_path: Path) -> None:
    docs_dir = tmp_path / "documents"
    idx_dir = tmp_path / "index"
    docs_dir.mkdir()
    idx_dir.mkdir()

    # Generate a valid temporary PDF with unique prospectus content
    sample_pdf = tmp_path / "new_hostel_prospectus.pdf"
    c = canvas.Canvas(str(sample_pdf), pagesize=letter)
    c.drawString(72, 720, "National University Hostel Prospectus 2026")
    c.drawString(72, 695, "Annual hostel accommodation fee is Rs. 42,500 per academic year.")
    c.drawString(72, 670, "Mess advance deposit is Rs. 12,000 refundable at graduation.")
    c.showPage()
    c.save()

    retriever, meta, pages = ingest_uploaded_pdf(
        filename="new_hostel_prospectus.pdf",
        file_bytes=sample_pdf.read_bytes(),
        documents_dir=docs_dir,
        index_dir=idx_dir,
        chunk_size=400,
        chunk_overlap=80,
    )

    assert len(pages) == 1
    assert meta["total_documents"] == 1
    assert (docs_dir / "new_hostel_prospectus.pdf").exists()

    ans = answer_question(
        "What is the annual hostel accommodation fee?",
        retriever=retriever,
        use_gemini=False,
        use_online_translator=False,
    )
    assert ans.status == "answered"
    assert "42,500" in ans.answer
    assert ans.sources[0].document_name == "new_hostel_prospectus.pdf"


def test_evaluation_dataset_has_40_plus_and_scoring_rubric() -> None:
    questions = load_eval_questions()
    assert len(questions) >= 40
    langs = {q.language for q in questions}
    assert {"en", "hi", "hinglish"}.issubset(langs)

    # Verify all 4 score labels work as expected
    q_ans = EvalQuestion(
        id="T1",
        question="What is the fee?",
        language="en",
        category="table_lookup",
        expected_behavior="answer",
        expected_answer="Registration fee is Rs. 1500 and Rs. 1200.",
        expected_doc="du_btech_boi_2026.pdf",
        required_keywords=["1500", "1200"],
    )
    src_ok = [SourceCitation("du_btech_boi_2026.pdf", "DU BTech", 10, 0.8, "Rs. 1500 and Rs. 1200")]
    s_right, _ = score_response(
        q_ans, RAGResponse("q", "en", "q", "answered", "Registration fee is Rs. 1500 and Rs. 1200.", 0.8, src_ok)
    )
    assert s_right == "Right"

    s_part, _ = score_response(
        q_ans, RAGResponse("q", "en", "q", "answered", "Registration fee is Rs. 1500.", 0.7, src_ok)
    )
    assert s_part == "Partly Right"

    s_wrong, _ = score_response(
        q_ans, RAGResponse("q", "en", "q", "insufficient_evidence", "Not found.", 0.1, [])
    )
    assert s_wrong == "Wrong"

    q_refuse = EvalQuestion(
        id="T2",
        question="AIIMS MBBS fee?",
        language="en",
        category="out_of_scope",
        expected_behavior="refuse",
        expected_answer="Refuse politely.",
    )
    s_refused, _ = score_response(
        q_refuse, RAGResponse("q", "en", "q", "insufficient_evidence", "Refused.", 0.1, [])
    )
    assert s_refused == "Correctly Refused"


def test_regression_all_ten_non_right_cases() -> None:
    retriever = load_or_build_index()
    test_cases = [
        (
            "When does registration begin and close for DU B.A. LL.B. (Hons.) and B.B.A. LL.B. (Hons.) 2026-27?",
            "du_llb_bba_llb_boi_2026.pdf",
            ["april", "may"],
        ),
        (
            "Which entrance test score is used for DU B.A. LL.B. (Hons.) and B.B.A. LL.B. (Hons.) admissions and what is the minimum Class XII percentage?",
            "du_llb_bba_llb_boi_2026.pdf",
            ["clat", "admission"],
        ),
        (
            "What are the specialization areas listed in the IGNOU MBA Online prospectus?",
            "ignou_mba_ol_prospectus_2026.pdf",
            ["financial", "marketing"],
        ),
        (
            "How many backlogs are permitted for promotion to the next semester in CUAP regulations?",
            "cuap_teaching_eval_regulations.pdf",
            ["50", "backlog"],
        ),
        (
            "डीयू बीटेक में प्रवेश के लिए कौन सी परीक्षा और आवेदन शुल्क निर्धारित है?",
            "du_btech_boi_2026.pdf",
            ["btech"],
        ),
        (
            "डीयू बीए एलएलबी और बीबीए एलएलबी में प्रवेश के लिए पात्रता और पंजीकरण शुल्क क्या है?",
            "du_llb_bba_llb_boi_2026.pdf",
            ["llb"],
        ),
        (
            "डीयू वन-ईयर पीजी प्रोग्राम में आवेदन शुल्क और पात्रता क्या है?",
            "du_one_year_pg_boi_2026.pdf",
            ["programme"],
        ),
        (
            "DU B.Tech admission ke liye kaunsa exam, eligibility marks aur fees lagti hai?",
            "du_btech_boi_2026.pdf",
            ["60%"],
        ),
        (
            "DU BA LLB aur BBA LLB me registration kab shuru aur khatam hota hai aur fees kitni hai?",
            "du_llb_bba_llb_boi_2026.pdf",
            ["registration"],
        ),
        (
            "CUAP me minimum attendance kitni chahiye aur exam ratio kya hota hai?",
            "cuap_teaching_eval_regulations.pdf",
            ["75%"],
        ),
    ]

    for q, expected_doc, required_facts in test_cases:
        resp = answer_question(q, retriever=retriever, use_gemini=False, use_online_translator=False)
        assert resp.status == "answered", f"Query failed status: {q}"
        assert len(resp.sources) >= 1, f"No sources for query: {q}"
        assert any(s.document_name == expected_doc for s in resp.sources), f"Expected doc {expected_doc} not in sources for: {q}"
        ans_low = resp.answer.lower()
        for fact in required_facts:
            assert fact in ans_low, f"Required fact '{fact}' missing from answer for query: {q}. Answer: {resp.answer}"


def test_cross_document_contamination_btech_vs_llb() -> None:
    retriever = load_or_build_index()

    # 1. English B.Tech eligibility answer must cite B.Tech, exclude LLB sources, and exclude LLB facts (45%/40%)
    resp_en = answer_question(
        "What is the eligibility criteria for DU B.Tech?",
        retriever=retriever,
        use_gemini=False,
        use_online_translator=False,
    )
    assert resp_en.status == "answered"
    assert any(s.document_name == "du_btech_boi_2026.pdf" for s in resp_en.sources)
    assert not any(s.document_name == "du_llb_bba_llb_boi_2026.pdf" for s in resp_en.sources)
    assert "45%" not in resp_en.answer
    assert "40%" not in resp_en.answer
    assert "llb" not in resp_en.answer.lower()

    # 2. Hinglish B.Tech eligibility answer must cite B.Tech, exclude LLB and CSAS sources, and exclude LLB facts (45%/40%)
    resp_hi = answer_question(
        "DU B.Tech ke liye eligibility kya hai?",
        retriever=retriever,
        use_gemini=False,
        use_online_translator=False,
    )
    assert resp_hi.status == "answered"
    assert any(s.document_name == "du_btech_boi_2026.pdf" for s in resp_hi.sources)
    assert not any(s.document_name == "du_llb_bba_llb_boi_2026.pdf" for s in resp_hi.sources)
    assert not any(s.document_name == "du_ug_csas_2026.pdf" for s in resp_hi.sources)
    assert "45%" not in resp_hi.answer
    assert "40%" not in resp_hi.answer
    assert "llb" not in resp_hi.answer.lower()

    # 3. LLB eligibility answer must cite LLB, exclude B.Tech sources, and exclude B.Tech facts
    resp_llb = answer_question(
        "What is the eligibility criteria for DU LLB?",
        retriever=retriever,
        use_gemini=False,
        use_online_translator=False,
    )
    assert resp_llb.status == "answered"
    assert any(s.document_name == "du_llb_bba_llb_boi_2026.pdf" for s in resp_llb.sources)
    assert not any(s.document_name == "du_btech_boi_2026.pdf" for s in resp_llb.sources)
    assert "physics" not in resp_llb.answer.lower()
    assert "mathematics" not in resp_llb.answer.lower()
    assert "jee" not in resp_llb.answer.lower()
    assert "b.tech" not in resp_llb.answer.lower()

    # 4. Genuine CSAS-UG tie-breaker question cites du_ug_csas_2026.pdf
    resp_csas = answer_question(
        "What are the tie-breaker rules in DU CSAS(UG)-2026?",
        retriever=retriever,
        use_gemini=False,
        use_online_translator=False,
    )
    assert resp_csas.status == "answered"
    assert any(s.document_name == "du_ug_csas_2026.pdf" for s in resp_csas.sources)

    # 5. PG-specific query retrieves du_one_year_pg_boi_2026.pdf
    resp_pg = answer_question(
        "What is the eligibility for University of Delhi One-Year Postgraduate Programmes?",
        retriever=retriever,
        use_gemini=False,
        use_online_translator=False,
    )
    assert resp_pg.status == "answered"
    assert any(s.document_name == "du_one_year_pg_boi_2026.pdf" for s in resp_pg.sources)

    # 6. Hostel Wi-Fi password query correctly refuses
    resp_wifi = answer_question(
        "What is the hostel Wi-Fi password?",
        retriever=retriever,
        use_gemini=False,
        use_online_translator=False,
    )
    assert resp_wifi.status == "insufficient_evidence"
    assert resp_wifi.sources == []


def test_streamlit_app_smoke_render() -> None:
    from streamlit.testing.v1 import AppTest
    from src.config import BASE_DIR

    at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
