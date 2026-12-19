"""Central configuration for Ask the Prospectus."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DOCUMENTS_DIR = BASE_DIR / "documents"
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = DATA_DIR / "index"
DOCS_DIR = BASE_DIR / "docs"

FEEDBACK_DB_PATH = DATA_DIR / "feedback.db"
EVAL_QUESTIONS_PATH = DATA_DIR / "eval_questions.json"
EVAL_RESULTS_PATH = DATA_DIR / "eval_results.json"
SOURCES_MANIFEST_PATH = DOCUMENTS_DIR / "sources_manifest.json"

# Chunking defaults
DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 180
MIN_CHUNK_SIZE = 200
MAX_CHUNK_SIZE = 3000

# Retrieval & grounding defaults
DEFAULT_TOP_K = 6
MIN_TFIDF_SCORE = 0.085
MIN_COMBINED_CONFIDENCE = 0.20
MIN_CONTENT_OVERLAP = 0.25

# Optional LLM synthesis (never hardcoded; read from environment)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def get_gemini_api_key() -> str | None:
    """Return GEMINI_API_KEY or GOOGLE_API_KEY from environment, if configured."""
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if key and key.strip():
        return key.strip()
    return None


def ensure_directories() -> None:
    """Ensure required runtime directories exist."""
    for path in (DOCUMENTS_DIR, DATA_DIR, INDEX_DIR, DOCS_DIR):
        path.mkdir(parents=True, exist_ok=True)
