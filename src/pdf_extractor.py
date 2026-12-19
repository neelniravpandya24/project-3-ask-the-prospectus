"""Page-by-page PDF text and table extraction preserving source metadata."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import pdfplumber
import pymupdf

from src.config import SOURCES_MANIFEST_PATH


class PDFExtractionError(Exception):
    """Raised when a PDF cannot be opened or parsed."""


@dataclass
class PageRecord:
    """Extracted text, tables, and source metadata for a single PDF page."""

    document_name: str
    document_title: str
    page_number: int
    source_path: str
    text: str
    tables_markdown: list[str] = field(default_factory=list)
    combined_text: str = ""
    char_count: int = 0
    table_count: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PageRecord":
        return cls(**data)


def _clean_text(text: str) -> str:
    """Normalize whitespace while preserving meaningful line breaks and label:value lines."""
    if not text:
        return ""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned_lines: list[str] = []
    blank_streak = 0
    for line in lines:
        if not line:
            blank_streak += 1
            if blank_streak <= 1:
                cleaned_lines.append("")
        else:
            # Join orphan colon-value lines (e.g. ": 60%") back to their preceding label line
            if line.startswith(":") and len(line) > 1:
                while cleaned_lines and cleaned_lines[-1] == "":
                    cleaned_lines.pop()
                if cleaned_lines and not cleaned_lines[-1].endswith((".", "?", "!", "।", ":")):
                    cleaned_lines[-1] = f"{cleaned_lines[-1]} {line}".strip()
                    blank_streak = 0
                    continue
            blank_streak = 0
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def _format_table_markdown(table: list[list[str | None]]) -> str:
    """Convert a pdfplumber 2D table array into a clean, column-aligned Markdown table."""
    if not table:
        return ""
    cleaned_rows: list[list[str]] = []
    for row in table:
        if not row:
            continue
        cells = [
            re.sub(r"\s+", " ", str(cell or "")).strip().replace("|", "/")
            for cell in row
        ]
        if any(cells):
            cleaned_rows.append(cells)

    if len(cleaned_rows) < 2:
        # Single-row or trivial artifact: join non-empty cells cleanly
        if len(cleaned_rows) == 1:
            joined = " | ".join(c for c in cleaned_rows[0] if c)
            return joined if len(joined) > 5 else ""
        return ""

    max_cols = max(len(r) for r in cleaned_rows)
    if max_cols == 0:
        return ""

    normalized = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
    # Drop spacer columns that are completely empty across all rows
    active_cols = [c for c in range(max_cols) if any(r[c] for r in normalized)]
    if not active_cols:
        return ""
    compact = [[r[c] for c in active_cols] for r in normalized]

    num_cols = len(active_cols)
    header = compact[0]
    separator = ["---"] * num_cols
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in compact[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def load_manifest_titles() -> dict[str, str]:
    """Load human-readable document titles from sources_manifest.json if present."""
    if not SOURCES_MANIFEST_PATH.exists():
        return {}
    try:
        data = json.loads(SOURCES_MANIFEST_PATH.read_text(encoding="utf-8"))
        return {
            item["filename"]: item["title"]
            for item in data
            if isinstance(item, dict) and "filename" in item and "title" in item
        }
    except Exception:
        return {}


def derive_document_title(pdf_path: Path, pdf_metadata: dict | None = None) -> str:
    """Derive a clean human-readable document title."""
    manifest_titles = load_manifest_titles()
    if pdf_path.name in manifest_titles:
        return manifest_titles[pdf_path.name]
    if pdf_metadata:
        meta_title = (pdf_metadata.get("title") or "").strip()
        if meta_title and len(meta_title) > 4 and not meta_title.lower().startswith("microsoft"):
            return meta_title
    stem = pdf_path.stem.replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", stem).strip().title()


def extract_pdf_pages(
    pdf_path: str | Path,
    extract_tables: bool = True,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[PageRecord]:
    """Extract text and tables page-by-page from a single PDF file."""
    path = Path(pdf_path)
    if not path.exists():
        raise PDFExtractionError(f"PDF file not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise PDFExtractionError(f"Expected a .pdf file, got: {path.name}")
    if path.stat().st_size == 0:
        raise PDFExtractionError(f"PDF file is empty (0 bytes): {path.name}")

    try:
        fitz_doc = pymupdf.open(str(path))
    except Exception as exc:
        raise PDFExtractionError(f"Failed to open PDF '{path.name}': {exc}") from exc

    if fitz_doc.needs_pass:
        fitz_doc.close()
        raise PDFExtractionError(f"PDF '{path.name}' is password-protected.")

    total_pages = len(fitz_doc)
    if total_pages == 0:
        fitz_doc.close()
        raise PDFExtractionError(f"PDF '{path.name}' contains 0 pages.")

    doc_title = derive_document_title(path, fitz_doc.metadata)
    plumber_doc = None
    if extract_tables:
        try:
            plumber_doc = pdfplumber.open(str(path))
        except Exception:
            plumber_doc = None

    records: list[PageRecord] = []
    try:
        for idx in range(total_pages):
            page_num = idx + 1
            warnings: list[str] = []
            raw_text = ""
            try:
                raw_text = fitz_doc[idx].get_text("text") or ""
            except Exception as exc:
                warnings.append(f"Text extraction warning on page {page_num}: {exc}")

            cleaned_text = _clean_text(raw_text)
            tables_md: list[str] = []

            if plumber_doc is not None and idx < len(plumber_doc.pages):
                try:
                    raw_tables = plumber_doc.pages[idx].extract_tables() or []
                    for tbl in raw_tables:
                        md = _format_table_markdown(tbl)
                        if md:
                            tables_md.append(md)
                except Exception as exc:
                    warnings.append(f"Table extraction skipped on page {page_num}: {exc}")

            if not cleaned_text and not tables_md:
                warnings.append(
                    f"Page {page_num} has no extractable text (possibly a scanned image or blank cover)."
                )

            combined_parts = []
            if cleaned_text:
                combined_parts.append(cleaned_text)
            if tables_md:
                table_section = "\n\n".join(
                    f"[Extracted Table {t_i + 1} - Page {page_num}]\n{t_md}"
                    for t_i, t_md in enumerate(tables_md)
                )
                combined_parts.append(table_section)

            combined_text = "\n\n".join(combined_parts).strip()

            records.append(
                PageRecord(
                    document_name=path.name,
                    document_title=doc_title,
                    page_number=page_num,
                    source_path=str(path.resolve()),
                    text=cleaned_text,
                    tables_markdown=tables_md,
                    combined_text=combined_text,
                    char_count=len(combined_text),
                    table_count=len(tables_md),
                    warnings=warnings,
                )
            )
            if progress_callback:
                progress_callback(page_num, total_pages)
    finally:
        fitz_doc.close()
        if plumber_doc is not None:
            plumber_doc.close()

    return records


def extract_directory_pdfs(
    documents_dir: str | Path,
    extract_tables: bool = True,
) -> tuple[list[PageRecord], dict[str, dict]]:
    """Extract all PDFs in a directory and return pages + per-file summary/errors."""
    directory = Path(documents_dir)
    if not directory.exists():
        raise PDFExtractionError(f"Documents directory not found: {directory}")

    pdf_files = sorted(directory.glob("*.pdf"))
    all_pages: list[PageRecord] = []
    file_reports: dict[str, dict] = {}

    for pdf_file in pdf_files:
        try:
            pages = extract_pdf_pages(pdf_file, extract_tables=extract_tables)
            all_pages.extend(pages)
            warnings = [w for p in pages for w in p.warnings]
            file_reports[pdf_file.name] = {
                "status": "ok",
                "title": pages[0].document_title if pages else pdf_file.name,
                "pages": len(pages),
                "non_empty_pages": sum(1 for p in pages if p.char_count > 0),
                "tables": sum(p.table_count for p in pages),
                "total_chars": sum(p.char_count for p in pages),
                "warnings": warnings[:10],
                "warning_count": len(warnings),
            }
        except PDFExtractionError as exc:
            file_reports[pdf_file.name] = {
                "status": "error",
                "error": str(exc),
                "pages": 0,
                "tables": 0,
            }

    return all_pages, file_reports
