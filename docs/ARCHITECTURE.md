# Architecture — Ask the Prospectus

## High-Level Pipeline

```text
User Query (English / Hindi / Hinglish)
   │
   ▼
[1. Safety Guardrail] (src/safety.py)
   ├── Blocked (Medical / Legal / Financial / Private Data / Forgery) ──► Polite Policy Refusal
   │
   ▼ Allowed
[2. Multilingual Query Analyzer] (src/multilingual.py)
   ├── Detects language: en / hi / hinglish
   ├── Normalizes degree/exam abbreviations (B.Tech -> btech, LL.B -> llb, CSAS, CUET, CLAT)
   └── Translates / expands Hindi & Hinglish via offline glossary (+ optional GoogleTranslator)
   │
   ▼
[3. Hybrid Retriever] (src/retriever.py)
   ├── BM25Okapi over stemmed tokens + document title context
   ├── Word n-gram (1,2) + Char_wb n-gram (3,5) TF-IDF cosine similarity
   └── Reciprocal Rank Fusion + Keyword Overlap scoring
   │
   ▼
[4. Evidence Verification & Grounded Generation] (src/rag_engine.py)
   ├── Checks TF-IDF floor, combined confidence, token overlap, and out-of-corpus anchors
   ├── Insufficient Evidence ──► Honest Refusal (no invented facts or sources)
   └── Sufficient Evidence ──► Extractive Grounded Synthesis (default, 100% local)
                               OR Gemini Synthesis (optional if GEMINI_API_KEY is set)
   │
   ▼
[5. UI, Citations & Feedback Loop] (app.py + src/feedback_store.py)
   ├── Displays document name, page number, and supporting excerpt for every answer
   └── Saves Q&A, sources, and 👍/👎 feedback to SQLite (data/feedback.db) for Staff Dashboard
```

## Module Responsibilities

| File | Responsibility |
| --- | --- |
| `src/config.py` | Paths, chunking/retrieval thresholds, `.env` loading (`GEMINI_API_KEY`). |
| `src/pdf_extractor.py` | Page-by-page extraction via `pymupdf` and table parsing via `pdfplumber`, preserving `document_name`, `page_number`, and `source_path`. |
| `src/chunker.py` | Sentence/line-aware overlapping chunker with strict page isolation. |
| `src/multilingual.py` | Language detection (`en`, `hi`, `hinglish`), Hindi/Hinglish academic glossary, light stemming, optional `deep-translator` integration. |
| `src/retriever.py` | Hybrid BM25 + Word/Char TF-IDF retriever with `chunks.json`, `metadata.json`, and `retriever.pkl` persistence. |
| `src/index_store.py` | Index lifecycle management (`build_and_save_index`, `load_or_build_index`, `ingest_uploaded_pdf`). |
| `src/safety.py` | Excluded-topic screening and policy definitions. |
| `src/rag_engine.py` | Evidence sufficiency gate, polite refusal formatting, extractive and optional Gemini synthesis, citation builder. |
| `src/feedback_store.py` | SQLite storage for Q&A logs, thumbs-up/down feedback, unanswered queue, and staff triage notes. |
| `src/evaluator.py` | 45-question benchmark runner and 4-class scorer (`Right`, `Partly Right`, `Wrong`, `Correctly Refused`) with manual review override support. |
