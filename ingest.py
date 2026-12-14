"""Laptop ingestion entrypoint: parse PDFs, chunk, quality-check, reset store, embed and save.

Usage:
    python ingest.py docs/
    python ingest.py path/to/syllabus.pdf
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from ingest.chunker import build_chunks_for_page
from ingest.parser import parse_pdf
from llm.config import load_settings
from rag.embeddings import Embedder
from rag.store import Chunk, load_store


def collect_pdfs(target: Path) -> list[Path]:
    if target.is_file() and target.suffix.lower() == ".pdf":
        return [target]
    if target.is_dir():
        return sorted(target.glob("*.pdf"))
    raise FileNotFoundError(f"No PDF file or directory found at: {target}")


async def run_ingest(target: Path, chunk_size: int = 120, overlap: int = 30) -> None:
    settings = load_settings()
    pdfs = collect_pdfs(target)
    if not pdfs:
        raise SystemExit(f"No .pdf files found in {target}")

    all_chunks: list[Chunk] = []
    for pdf_path in pdfs:
        print(f"Parsing {pdf_path.name}...")
        parsed_pages = parse_pdf(pdf_path, settings)
        for page in parsed_pages:
            print(
                f"  Page {page.page}: type={page.page_type}, "
                f"tool={page.tool_used}, tables={len(page.tables)}"
            )
            page_chunks = build_chunks_for_page(
                source=page.source,
                page=page.page,
                page_type=page.page_type,
                text=page.text,
                tables=page.tables,
                chunk_size=chunk_size,
                overlap=overlap,
            )
            all_chunks.extend(page_chunks)

    flagged = [c for c in all_chunks if c.needs_review]
    print(f"\nTotal chunks created: {len(all_chunks)}")
    if flagged:
        print(
            f"Quality check flagged {len(flagged)} chunk(s) ('needs a person to check' — kept in index):"
        )
        for chunk in flagged[:10]:
            print(
                f"  - {chunk.id} (p.{chunk.page}, title='{chunk.section}'): {chunk.review_note}"
            )

    store = load_store(settings)
    print("\nDeleting old vectors from store before re-embedding...")
    store.reset()

    embedder = Embedder(settings)
    print(f"Embedding {len(all_chunks)} chunks with {settings.embed_model}...")
    texts = [chunk.full_text for chunk in all_chunks]
    vectors = await embedder.embed_texts(texts, input_type="passage")

    store.save(all_chunks, vectors)
    print(
        f"Saved {len(all_chunks)} chunks and vectors (shape={vectors.shape}) successfully."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse, chunk, and embed PDFs for Lab 2 RAG."
    )
    parser.add_argument(
        "target",
        type=Path,
        default=Path("docs"),
        nargs="?",
        help="PDF file or directory containing PDFs (default: docs/)",
    )
    parser.add_argument("--chunk-size", type=int, default=120)
    parser.add_argument("--overlap", type=int, default=30)
    args = parser.parse_args()
    asyncio.run(run_ingest(args.target, args.chunk_size, args.overlap))


if __name__ == "__main__":
    main()
