"""Configurable text chunking with overlap and strict page-level metadata preservation."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from src.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from src.pdf_extractor import PageRecord

_TABLE_MARKER_RE = re.compile(r"(?m)^\[Extracted Table \d+ - Page \d+\]")
_WORD_RE = re.compile(r"[a-zA-Z0-9]{3,}")
_LEADIN_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "will", "have",
    "only", "candidate", "candidates", "following", "below", "table", "page",
}


@dataclass
class ChunkRecord:
    """A single indexed text chunk tied to one document page."""

    chunk_id: str
    document_name: str
    document_title: str
    page_number: int
    source_path: str
    chunk_index: int
    text: str
    has_table: bool
    char_count: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ChunkRecord":
        return cls(**data)


def validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    """Validate chunk_size and chunk_overlap parameters."""
    if chunk_size < 100:
        raise ValueError(f"chunk_size must be at least 100 characters (got {chunk_size}).")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap cannot be negative (got {chunk_overlap}).")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be strictly smaller than chunk_size ({chunk_size})."
        )


def _find_split_end(text: str, start: int, max_end: int) -> int:
    """Choose a clean boundary near max_end (newline, sentence end, or space)."""
    if max_end >= len(text):
        return len(text)

    window = text[start:max_end]
    min_acceptable = max(int(len(window) * 0.55), 40)

    # Prefer paragraph/line boundary, then sentence punctuation, then space
    for sep in ("\n\n", "\n", ". ", "। ", "? ", "! ", " "):
        pos = window.rfind(sep)
        if pos >= min_acceptable:
            return start + pos + len(sep)
    return max_end


def _find_overlap_start(text: str, prev_end: int, chunk_overlap: int, prev_start: int) -> int:
    """Step back by chunk_overlap from prev_end, snapping forward to word boundary."""
    if chunk_overlap == 0:
        return prev_end
    raw_start = max(prev_start + 1, prev_end - chunk_overlap)
    # Snap forward slightly to avoid starting mid-word
    while raw_start < prev_end and text[raw_start - 1] not in (" ", "\n", "\t"):
        raw_start += 1
    if raw_start >= prev_end:
        return max(prev_start + 1, prev_end - chunk_overlap)
    return raw_start


def split_text_with_overlap(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split a single string into overlapping chunks respecting boundaries."""
    validate_chunk_params(chunk_size, chunk_overlap)
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    n = len(cleaned)

    while start < n:
        max_end = min(start + chunk_size, n)
        end = _find_split_end(cleaned, start, max_end)
        if end <= start:
            end = max_end

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= n:
            break

        next_start = _find_overlap_start(cleaned, end, chunk_overlap, start)
        if next_start <= start:
            next_start = max(start + 1, end - chunk_overlap)
        start = next_start

    return chunks


def _find_table_leadin(prose_text: str, table_block: str) -> str:
    """Find the most relevant lead-in sentence or section header on the page for a table."""
    if not prose_text.strip():
        return ""

    table_tokens = {w.lower() for w in _WORD_RE.findall(table_block)} - _LEADIN_STOPWORDS
    if not table_tokens:
        return ""

    # Skip generic ADVICE boxes
    first_data = table_block.lower()
    if "| advice |" in first_data or "| chapter " in first_data:
        return ""

    # Build candidate lines/paragraphs from prose (especially those ending with ':' or headings)
    lines = [ln.strip() for ln in prose_text.splitlines() if ln.strip()]
    best_leadin = ""
    best_score = 0

    for idx, line in enumerate(lines):
        # Consider multi-line sentence ending in ':' by looking back up to 2 lines
        if line.endswith(":"):
            start_i = max(0, idx - 2)
            joined_parts = []
            for k in range(start_i, idx + 1):
                if k > start_i and lines[k - 1].endswith((".", "?", "!")):
                    joined_parts = [lines[k]]
                else:
                    joined_parts.append(lines[k])
            cand = " ".join(joined_parts).strip()
        elif line.isupper() and 4 <= len(line) <= 60:
            cand = line
        else:
            continue

        cand_tokens = {w.lower() for w in _WORD_RE.findall(cand)} - _LEADIN_STOPWORDS
        overlap = len(cand_tokens & table_tokens)
        # Prefer lines ending with ':' that share meaningful terms with the table
        score = overlap * 2 + (1 if line.endswith(":") else 0)
        if overlap >= 1 and score > best_score and len(cand) <= 280:
            best_score = score
            best_leadin = cand

    return best_leadin


def _split_table_preserving_rows(
    table_block: str,
    max_table_chars: int,
    leadin: str = "",
) -> list[str]:
    """Split a Markdown table strictly at row boundaries while repeating header rows."""
    lines = [ln for ln in table_block.splitlines() if ln.strip()]
    if not lines:
        return []

    marker = lines[0] if lines[0].startswith("[Extracted Table") else ""
    body_lines = lines[1:] if marker else lines

    header_lines: list[str] = []
    data_lines: list[str] = body_lines
    if len(body_lines) >= 2 and body_lines[0].startswith("|") and "---" in body_lines[1]:
        header_lines = body_lines[:2]
        data_lines = body_lines[2:]

    prefix_parts: list[str] = []
    if leadin:
        prefix_parts.append(leadin)
    if marker:
        prefix_parts.append(marker)
    prefix_parts.extend(header_lines)
    prefix = "\n".join(prefix_parts).strip()

    full_block = "\n".join(([leadin] if leadin else []) + lines).strip()
    if len(full_block) <= max_table_chars or not data_lines:
        return [full_block]

    chunks: list[str] = []
    current_rows: list[str] = []
    base_len = len(prefix) + 1

    for row in data_lines:
        projected = base_len + sum(len(r) + 1 for r in current_rows) + len(row)
        if current_rows and projected > max_table_chars:
            piece = "\n".join(([prefix] if prefix else []) + current_rows).strip()
            chunks.append(piece)
            current_rows = [row]
        else:
            current_rows.append(row)

    if current_rows:
        piece = "\n".join(([prefix] if prefix else []) + current_rows).strip()
        chunks.append(piece)

    return chunks


def _split_page_content_preserving_tables(
    content: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Chunk prose with overlap while keeping table rows and headers intact."""
    matches = list(_TABLE_MARKER_RE.finditer(content))
    if not matches:
        return split_text_with_overlap(content, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    first_table_pos = matches[0].start()
    prose_part = content[:first_table_pos].strip()
    tables_part = content[first_table_pos:].strip()

    pieces: list[str] = []
    if prose_part:
        pieces.extend(
            split_text_with_overlap(prose_part, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        )

    # Split into individual [Extracted Table ...] blocks
    table_blocks = re.split(r"(?m)(?=^\[Extracted Table \d+ - Page \d+\])", tables_part)
    table_budget = max(chunk_size, 1400)
    for blk in table_blocks:
        blk_clean = blk.strip()
        if not blk_clean:
            continue
        leadin = _find_table_leadin(prose_part, blk_clean)
        pieces.extend(
            _split_table_preserving_rows(
                blk_clean,
                max_table_chars=table_budget,
                leadin=leadin,
            )
        )

    return pieces


def chunk_pages(
    pages: list[PageRecord],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[ChunkRecord]:
    """Chunk extracted PageRecord objects while preserving exact source & page metadata."""
    validate_chunk_params(chunk_size, chunk_overlap)
    all_chunks: list[ChunkRecord] = []

    for page in pages:
        content = page.combined_text or page.text
        if not content or not content.strip():
            continue

        pieces = _split_page_content_preserving_tables(
            content,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for idx, piece in enumerate(pieces):
            has_table = "[Extracted Table" in piece or ("|" in piece and "---" in piece)
            chunk_id = f"{page.document_name}::p{page.page_number}::c{idx}"
            all_chunks.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    document_name=page.document_name,
                    document_title=page.document_title,
                    page_number=page.page_number,
                    source_path=page.source_path,
                    chunk_index=idx,
                    text=piece,
                    has_table=has_table,
                    char_count=len(piece),
                )
            )

    return all_chunks
