# Honest Limitations & Rebuilding Guide

## Honest Limitations

1. **No OCR for Scanned / Image-Only PDFs**
   - `pymupdf` and `pdfplumber` extract embedded text and vector tables. If a PDF is a scanned image without an embedded text layer, 0 characters are extracted, a warning is logged, and `ingest_uploaded_pdf` rejects image-only uploads instead of silently indexing blank pages.
   - *Mitigation:* Run an OCR preprocessor (e.g., `ocrmypdf` / Tesseract) on scanned PDFs before uploading.
2. **Lexical + Glossary Retrieval (No Heavy Local Neural Embedding Model by Default)**
   - To keep installation lightweight, free, and 100% offline-ready on CPU-only machines, the default retriever uses `BM25Okapi` + dual Word/Char TF-IDF + an academic Hindi/Hinglish glossary (plus optional `deep-translator`).
   - Paraphrased Hindi/Hinglish queries that use uncommon words outside the glossary rely on `deep-translator` (when online) or may score lower than exact-term queries.
3. **Extractive Local Synthesis vs. LLM Synthesis**
   - With no `GEMINI_API_KEY` set, answers are composed from the highest-scoring sentences and Markdown table blocks directly from the retrieved pages. While strictly grounded and zero-hallucination, extractive bullets can occasionally feel less conversational than an LLM summary.
   - Setting `GEMINI_API_KEY` in `.env` enables optional Gemini natural-language synthesis while keeping the same strict document-only grounding prompt and refusal behavior.
4. **Complex Multi-Page or Merged-Cell PDF Tables**
   - `pdfplumber` handles most fee and seat-matrix tables well, but unusually formatted merged cells or rotated tables can split columns across lines.
5. **Static Document Snapshot**
   - The 6 included public PDFs represent a snapshot downloaded from official university portals (`uod.ac.in`, `ignou.ac.in`, `cuap.ac.in`). Always verify live admission notices on official university websites before making admission decisions.
6. **Automated Evaluation Scoring Is Approximate**
   - The automated evaluator checks expected document matches, required keywords, and token recall. Subtle paraphrases may be marked `Partly Right` or `Wrong` automatically, which is why the Evaluation UI provides manual staff review overrides (`Right`, `Partly Right`, `Wrong`, `Correctly Refused`).

---

## Step-by-Step Guide to Rebuilding the Project from Scratch

### 1. Create Project Structure
```text
Project_3_Ask_the_Prospectus/
├── app.py
├── requirements.txt
├── pytest.ini
├── .env.example
├── README.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── pdf_extractor.py
│   ├── chunker.py
│   ├── multilingual.py
│   ├── safety.py
│   ├── retriever.py
│   ├── index_store.py
│   ├── rag_engine.py
│   ├── feedback_store.py
│   └── evaluator.py
├── documents/         # Place 5+ public PDFs here + sources_manifest.json
├── data/
│   ├── eval_questions.json
│   ├── eval_results.json
│   ├── feedback.db    # Created automatically at runtime
│   └── index/         # chunks.json, metadata.json, retriever.pkl
├── tests/
└── docs/
```

### 2. Set Up Python Environment
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Add Public Prospectus PDFs
Place 5 or more text-selectable `.pdf` prospectus files into `documents/` (see `documents/sources_manifest.json` for the exact public URLs used in this build).

### 4. Build the Index
```bash
python -m src.index_store
```
This extracts every page and table, chunks with overlap (`chunk_size=900`, `chunk_overlap=180`), and writes `data/index/chunks.json`, `data/index/metadata.json`, and `data/index/retriever.pkl`.

### 5. Optional: Configure Gemini API Key
Copy `.env.example` to `.env` and set `GEMINI_API_KEY` if you want LLM-synthesized natural-language answers in addition to local extractive RAG:
```env
GEMINI_API_KEY=your_api_key_here
```

### 6. Run Tests & Evaluation
```bash
pytest -v
python -m src.evaluator
```

### 7. Launch Streamlit Locally
```bash
streamlit run app.py
```
