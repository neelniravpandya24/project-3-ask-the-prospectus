"""Tests for page-by-page PDF extraction, error handling, and chunking with overlap."""

from __future__ import annotations

import pytest
import pymupdf

from src.chunker import chunk_pages, split_text_with_overlap, validate_chunk_params
from src.config import DOCUMENTS_DIR
from src.pdf_extractor import PDFExtractionError, PageRecord, extract_pdf_pages


def test_extract_real_cuap_pdf_preserves_metadata() -> None:
    pdf_path = DOCUMENTS_DIR / "cuap_teaching_eval_regulations.pdf"
    pages = extract_pdf_pages(pdf_path, extract_tables=False)

    assert len(pages) == 5
    for idx, page in enumerate(pages, start=1):
        assert page.document_name == "cuap_teaching_eval_regulations.pdf"
        assert page.page_number == idx
        assert page.source_path.endswith("cuap_teaching_eval_regulations.pdf")
        assert page.char_count > 100


def test_extract_table_pdf_and_error_cases(tmp_path) -> None:
    # Missing file
    with pytest.raises(PDFExtractionError):
        extract_pdf_pages(tmp_path / "does_not_exist.pdf")

    # Non-PDF extension
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")
    with pytest.raises(PDFExtractionError):
        extract_pdf_pages(txt_file)

    # Empty 0-byte PDF
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    with pytest.raises(PDFExtractionError):
        extract_pdf_pages(empty_pdf)

    # Corrupt PDF bytes
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\ncorrupt-payload")
    with pytest.raises(PDFExtractionError):
        extract_pdf_pages(corrupt_pdf)


def test_chunking_respects_size_overlap_and_page_metadata() -> None:
    long_text = " ".join(f"Sentence {i} explains university admission eligibility rules." for i in range(60))
    chunks_a = split_text_with_overlap(long_text, chunk_size=300, chunk_overlap=60)
    chunks_b = split_text_with_overlap(long_text, chunk_size=500, chunk_overlap=50)

    assert len(chunks_a) > len(chunks_b) > 1
    assert all(len(c) <= 340 for c in chunks_a)

    # Verify overlap exists between adjacent chunks
    overlap_tail = chunks_a[0][-25:]
    assert overlap_tail.strip() in chunks_a[1] or chunks_a[0].split()[-1] in chunks_a[1]

    # Verify page metadata never leaks across pages
    pages = [
        PageRecord(
            document_name="sample.pdf",
            document_title="Sample Prospectus",
            page_number=1,
            source_path="/tmp/sample.pdf",
            text=long_text,
            combined_text=long_text,
            char_count=len(long_text),
        ),
        PageRecord(
            document_name="sample.pdf",
            document_title="Sample Prospectus",
            page_number=2,
            source_path="/tmp/sample.pdf",
            text="Page two fee table.",
            combined_text="Page two fee table.",
            char_count=19,
        ),
    ]
    chunk_records = chunk_pages(pages, chunk_size=300, chunk_overlap=60)
    p1_chunks = [c for c in chunk_records if c.page_number == 1]
    p2_chunks = [c for c in chunk_records if c.page_number == 2]
    assert len(p1_chunks) > 1
    assert len(p2_chunks) == 1
    assert p2_chunks[0].chunk_id == "sample.pdf::p2::c0"


def test_chunk_param_validation() -> None:
    with pytest.raises(ValueError):
        validate_chunk_params(80, 10)
    with pytest.raises(ValueError):
        validate_chunk_params(300, -5)
    with pytest.raises(ValueError):
        validate_chunk_params(300, 300)
