# Ask the Prospectus 🎓

A modular, open-source Python + Streamlit **Retrieval-Augmented Generation (RAG)** application for answering university admission and academic regulation questions strictly from indexed prospectus PDFs—supporting **English**, **Hindi (हिन्दी)**, and **Hinglish** queries with page-level citations, strict refusal when evidence is insufficient, staff feedback triage, PDF upload/re-indexing, and a 45-question evaluation suite.

---

## Key Features

- **6 Real Public University PDFs (362 Pages, 357 Extracted Tables):**
  - `du_btech_boi_2026.pdf` — University of Delhi B.Tech. Bulletin of Information (2026–27)
  - `du_llb_bba_llb_boi_2026.pdf` — University of Delhi B.A. LL.B. & B.B.A. LL.B. Bulletin of Information (2026–27)
  - `du_one_year_pg_boi_2026.pdf` — University of Delhi One-Year PG Programmes Bulletin of Information (2026–27)
  - `du_ug_csas_2026.pdf` — University of Delhi CSAS (UG) 2026–27
  - `ignou_mba_ol_prospectus_2026.pdf` — IGNOU MBA (Online) Student Handbook and Prospectus (Jan 2026)
  - `cuap_teaching_eval_regulations.pdf` — Central University of Andhra Pradesh Teaching & Evaluation Regulations
- **Page-by-Page Text & Table Extraction:** Uses `pymupdf` + `pdfplumber` while preserving `document_name`, `page_number`, and `source_path`.
- **Configurable Overlapping Chunking:** Sentence-boundary-aware chunking with configurable `chunk_size` and `chunk_overlap` inside the UI and CLI.
- **Multilingual Retrieval (English, Hindi, Hinglish):** Automatic language detection, academic abbreviation normalization, an offline Hindi/Hinglish domain glossary, and optional free translation support (`deep-translator`).
- **Strict Grounding & Honest Refusal:** Answers strictly from retrieved document passages. If evidence is insufficient or an out-of-corpus institution/program is asked, the system politely refuses and never invents facts or citations.
- **Sources & Supporting Excerpts:** Every answer displays document names, page numbers, relevance scores, and supporting excerpts.
- **User Feedback & Staff Dashboard:** Thumbs-up / thumbs-down ratings save question, answer, sources, and feedback to SQLite (`data/feedback.db`). Staff can review unanswered and negatively rated questions, add notes, mark items resolved, and export CSV.
- **Staff PDF Upload & Index Refresh:** Upload a new PDF directly in the Document Manager page, extract pages/tables, and refresh the persisted search index.
- **45-Question Evaluation Framework:** Manually authored English, Hindi, Hinglish, out-of-scope, and safety benchmark questions in `data/eval_questions.json` scored as `Right`, `Partly Right`, `Wrong`, or `Correctly Refused`, with manual review overrides.
- **Safety & Scope Page:** Blocks and explains excluded topics (medical advice, personal legal advice, financial/tax advice, private student records, and document forgery).

---

## Project Structure

```text
Project_3_Ask_the_Prospectus/
├── app.py                        # Multi-page Streamlit application
├── requirements.txt              # Python dependencies
├── pytest.ini                    # Pytest configuration
├── .env.example                  # Optional environment variable template
├── README.md
├── src/
│   ├── __init__.py
│   ├── config.py                 # Paths, thresholds, env loading
│   ├── pdf_extractor.py          # Page-by-page text & table extraction
│   ├── chunker.py                # Configurable chunking with overlap
│   ├── multilingual.py           # EN / HI / Hinglish detection & expansion
│   ├── safety.py                 # Excluded-topic guardrails
│   ├── retriever.py              # Hybrid BM25 + Word/Char TF-IDF retriever
│   ├── index_store.py            # Index build, load, and PDF upload ingestion
│   ├── rag_engine.py             # Evidence check, refusal, grounded synthesis
│   ├── feedback_store.py         # SQLite feedback & staff triage store
│   └── evaluator.py              # 45-question evaluation runner & scorer
├── documents/                    # Public prospectus PDFs + sources_manifest.json
├── data/
│   ├── eval_questions.json       # 45 manually authored benchmark questions
│   ├── eval_results.json         # Latest real evaluation output
│   └── index/                    # Persisted chunks, metadata, and index
├── tests/                        # Pytest unit & integration tests
└── docs/
    ├── ARCHITECTURE.md
    ├── SAFETY_POLICY.md
    └── LIMITATIONS_AND_REBUILD.md
```

---

## Quick Start (Beginner-Friendly)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Recommended: use a Python 3.11+ virtual environment.)*

### 2. (Optional) Configure Environment Variables
By default, **Ask the Prospectus** runs **100% locally with free/open-source components** (no API key required).  
If you want optional Gemini natural-language synthesis over the retrieved excerpts, copy `.env.example` to `.env` and set your key:
```bash
copy .env.example .env
# Edit .env and set GEMINI_API_KEY=your_key_here
```
Never commit `.env` or hardcode API keys in source files.

### 3. Build or Refresh the Document Index (Optional — Pre-built in `data/index/`)
```bash
python -m src.index_store
```

### 4. Run Tests & Evaluation
```bash
pytest -v
python -m src.evaluator
```

### 5. Start the Streamlit App
```bash
streamlit run app.py
```

---

## Latest Verified Evaluation Run (Offline Local Extractive Mode)

From `python -m src.evaluator` across the 45 manually authored questions in `data/eval_questions.json` (run locally without any external LLM API key):

- **Total Questions:** 45
- **Right:** 29
- **Partly Right:** 6
- **Wrong:** 3
- **Correctly Refused:** 7
- **Strict Accuracy (`Right + Correctly Refused`):** 80.0%
- **Weighted Score (`Partly Right = 0.5`):** 86.7%

---

## Documentation

- [Architecture Overview](docs/ARCHITECTURE.md)
- [Safety & Scope Policy](docs/SAFETY_POLICY.md)
- [Honest Limitations & Rebuilding Guide](docs/LIMITATIONS_AND_REBUILD.md)
- [Public PDF Sources Manifest](documents/sources_manifest.json)
