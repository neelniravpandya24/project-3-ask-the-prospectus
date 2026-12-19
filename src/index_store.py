"""Index building, caching, and incremental PDF ingestion helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from src.chunker import ChunkRecord, chunk_pages, validate_chunk_params
from src.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DOCUMENTS_DIR,
    INDEX_DIR,
    ensure_directories,
)
from src.pdf_extractor import PDFExtractionError, PageRecord, extract_directory_pdfs, extract_pdf_pages
from src.retriever import HybridRetriever


def build_and_save_index(
    documents_dir: str | Path = DOCUMENTS_DIR,
    index_dir: str | Path = INDEX_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    extract_tables: bool = True,
) -> tuple[HybridRetriever, dict]:
    """Extract all PDFs in documents_dir, chunk pages, build hybrid index, and save to disk."""
    ensure_directories()
    validate_chunk_params(chunk_size, chunk_overlap)

    pages, file_reports = extract_directory_pdfs(documents_dir, extract_tables=extract_tables)
    if not pages:
        raise PDFExtractionError(
            f"No readable PDF pages found in {documents_dir}. Please upload at least one valid PDF."
        )

    chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        raise PDFExtractionError(
            "Extracted PDFs contained no indexable text chunks (all pages may be image-only scans)."
        )

    metadata = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "extract_tables": extract_tables,
        "total_documents": sum(1 for r in file_reports.values() if r.get("status") == "ok"),
        "total_pages": len(pages),
        "total_chunks": len(chunks),
        "files": file_reports,
    }

    retriever = HybridRetriever(chunks, metadata=metadata)
    retriever.save(index_dir)
    return retriever, metadata


def load_or_build_index(
    documents_dir: str | Path = DOCUMENTS_DIR,
    index_dir: str | Path = INDEX_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> HybridRetriever:
    """Load persisted index if available; otherwise build from documents_dir."""
    ensure_directories()
    try:
        return HybridRetriever.load(index_dir)
    except FileNotFoundError:
        retriever, _ = build_and_save_index(
            documents_dir=documents_dir,
            index_dir=index_dir,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return retriever


def ingest_uploaded_pdf(
    filename: str,
    file_bytes: bytes,
    documents_dir: str | Path = DOCUMENTS_DIR,
    index_dir: str | Path = INDEX_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[HybridRetriever, dict, list[PageRecord]]:
    """Save an uploaded PDF, validate extraction, and refresh the persisted document index."""
    ensure_directories()
    validate_chunk_params(chunk_size, chunk_overlap)

    safe_name = Path(filename).name
    if not safe_name.lower().endswith(".pdf"):
        raise PDFExtractionError("Only .pdf files are supported.")
    if not file_bytes or len(file_bytes) < 10:
        raise PDFExtractionError("Uploaded file is empty.")
    if not file_bytes.lstrip().startswith(b"%PDF-"):
        raise PDFExtractionError(f"'{safe_name}' does not have a valid PDF file header.")

    target_path = Path(documents_dir) / safe_name
    target_path.write_bytes(file_bytes)

    try:
        new_pages = extract_pdf_pages(
            target_path,
            extract_tables=True,
            progress_callback=progress_callback,
        )
    except Exception:
        # Roll back corrupt upload
        if target_path.exists():
            target_path.unlink()
        raise

    non_empty = sum(1 for p in new_pages if p.char_count > 0)
    if non_empty == 0:
        if target_path.exists():
            target_path.unlink()
        raise PDFExtractionError(
            f"'{safe_name}' has 0 pages with extractable text (it appears to be an image-only scan)."
        )

    retriever, metadata = build_and_save_index(
        documents_dir=documents_dir,
        index_dir=index_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        extract_tables=True,
    )
    return retriever, metadata, new_pages


if __name__ == "__main__":
    _, meta = build_and_save_index()
    print(
        f"Indexed {meta['total_documents']} documents, "
        f"{meta['total_pages']} pages, {meta['total_chunks']} chunks."
    )
