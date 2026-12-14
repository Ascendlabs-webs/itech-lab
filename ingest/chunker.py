"""Chunking with 120-word windows, 30-word overlap, intact tables, headers, and quality checks."""

from __future__ import annotations

import re

from rag.store import Chunk

REVIEW_NOTE = "needs a person to check"


def check_title_quality(title: str) -> tuple[bool, str]:
    """Flag any chunk whose title is only a number or has fewer than 3 letters.

    Returns (needs_review, review_note). Chunks are flagged, never hidden.
    """
    cleaned = title.strip()
    letter_count = sum(1 for ch in cleaned if ch.isalpha())
    if not cleaned or cleaned.isdigit() or letter_count < 3:
        return True, REVIEW_NOTE
    return False, ""


def infer_section_title(text: str, fallback: str = "") -> str:
    """Extract the first non-empty heading-like line from a text block."""
    for line in text.splitlines():
        candidate = line.strip().lstrip("#").strip("*").strip()
        if candidate:
            # Keep short heading lines as section titles
            if len(candidate) <= 100:
                return candidate
            return " ".join(candidate.split()[:8])
    return fallback


def make_header(source: str, section: str, page: int) -> str:
    return f"Document: {source} | Section: {section or 'Untitled'} | Page: {page}"


def chunk_words(
    text: str,
    chunk_size: int = 120,
    overlap: int = 30,
) -> list[str]:
    """Split text into ~120-word chunks with 30-word overlap."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    step = max(1, chunk_size - overlap)
    pieces: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        pieces.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return pieces


def build_chunks_for_page(
    *,
    source: str,
    page: int,
    page_type: str,
    text: str = "",
    tables: list[str] | None = None,
    section: str = "",
    chunk_size: int = 120,
    overlap: int = 30,
) -> list[Chunk]:
    """Build chunks for a single parsed page.

    - Plain text and scanned pages are split into ~120-word chunks with 30-word overlap.
    - Each table is kept whole as ONE single chunk (never split in the middle).
    - Every chunk gets a header (document, section, page) and a title quality check.
    """
    chunks: list[Chunk] = []
    tables = tables or []
    clean_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", source)
    seq = 0

    resolved_section = section.strip() or infer_section_title(text)
    needs_review, review_note = check_title_quality(resolved_section)

    if text.strip():
        text_chunk_type = "scan" if page_type == "scan" else "text"
        for piece in chunk_words(text, chunk_size=chunk_size, overlap=overlap):
            seq += 1
            header = make_header(source, resolved_section, page)
            chunks.append(
                Chunk(
                    id=f"{clean_stem}_p{page}_{text_chunk_type}_{seq}",
                    source=source,
                    page=page,
                    section=resolved_section,
                    chunk_type=text_chunk_type,
                    text=piece,
                    header=header,
                    needs_review=needs_review,
                    review_note=review_note,
                )
            )

    for t_idx, table_md in enumerate(tables, start=1):
        table_clean = table_md.strip()
        if not table_clean:
            continue
        seq += 1
        table_section = resolved_section or f"Table {t_idx}"
        t_review, t_note = check_title_quality(table_section)
        header = make_header(source, table_section, page)
        chunks.append(
            Chunk(
                id=f"{clean_stem}_p{page}_table_{t_idx}",
                source=source,
                page=page,
                section=table_section,
                chunk_type="table",
                text=table_clean,
                header=header,
                needs_review=t_review,
                review_note=t_note,
            )
        )

    return chunks
