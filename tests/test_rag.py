import numpy as np

from ingest.chunker import (
    REVIEW_NOTE,
    build_chunks_for_page,
    check_title_quality,
    chunk_words,
)
from rag.search import BM25Index, HybridRetriever, ScoredChunk, rrf_fuse
from rag.store import Chunk, LocalVectorStore


def test_chunk_words_size_and_overlap():
    words = [f"word{i}" for i in range(250)]
    pieces = chunk_words(" ".join(words), chunk_size=120, overlap=30)
    assert len(pieces) == 3
    first_words = pieces[0].split()
    second_words = pieces[1].split()
    assert len(first_words) == 120
    # 30-word overlap between chunk 1 and chunk 2
    assert first_words[-30:] == second_words[:30]


def test_table_is_kept_as_single_intact_chunk():
    big_table = "\n".join(
        ["| Code | Course | Credits |", "| --- | --- | --- |"]
        + [f"| CS{i:03d} | Course Topic Number {i} With Long Description Words | 4 |" for i in range(40)]
    )
    chunks = build_chunks_for_page(
        source="syllabus.pdf",
        page=5,
        page_type="table",
        text="Course List",
        tables=[big_table],
        section="Semester 3 Courses",
    )
    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    assert len(table_chunks) == 1
    assert table_chunks[0].text == big_table
    assert "Document: syllabus.pdf" in table_chunks[0].header
    assert "Page: 5" in table_chunks[0].header


def test_quality_check_flags_numeric_or_short_titles_without_hiding():
    assert check_title_quality("5") == (True, REVIEW_NOTE)
    assert check_title_quality("AB") == (True, REVIEW_NOTE)
    assert check_title_quality("12345") == (True, REVIEW_NOTE)
    assert check_title_quality("Linear Algebra") == (False, "")

    chunks = build_chunks_for_page(
        source="syllabus.pdf",
        page=2,
        page_type="scan",
        text="5\nThis course covers matrices and eigenvalues.",
    )
    assert len(chunks) == 1
    assert chunks[0].needs_review is True
    assert chunks[0].review_note == REVIEW_NOTE


def test_local_store_save_reload_and_reset(tmp_path):
    store = LocalVectorStore(tmp_path)
    chunks = [
        Chunk(
            id="c1",
            source="doc.pdf",
            page=1,
            section="Intro",
            chunk_type="text",
            text="Python FastAPI server",
            header="Document: doc.pdf | Section: Intro | Page: 1",
        ),
        Chunk(
            id="c2",
            source="doc.pdf",
            page=2,
            section="Math",
            chunk_type="text",
            text="24BSMA201 has 4 credits",
            header="Document: doc.pdf | Section: Math | Page: 2",
        ),
    ]
    vectors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    store.save(chunks, vectors)

    reloaded = LocalVectorStore(tmp_path)
    assert reloaded.count() == 2
    hits = reloaded.vector_search(np.array([0.0, 1.0, 0.0], dtype=np.float32), top_k=1)
    assert hits[0][0].id == "c2"

    reloaded.reset()
    assert reloaded.count() == 0
    assert not (tmp_path / "chunks.json").exists()
    assert not (tmp_path / "vectors.npy").exists()


def test_bm25_and_rrf_hybrid_fusion(tmp_path):
    store = LocalVectorStore(tmp_path)
    chunks = [
        Chunk(id="c1", source="doc.pdf", page=1, section="Intro", chunk_type="text", text="General overview of engineering."),
        Chunk(id="c2", source="doc.pdf", page=12, section="Maths", chunk_type="text", text="Course 24BSMA201 is Linear Algebra with 4 credits."),
        Chunk(id="c3", source="doc.pdf", page=15, section="Physics", chunk_type="text", text="Quantum mechanics and optics lab."),
    ]
    vectors = np.array(
        [[0.9, 0.1, 0.0], [0.2, 0.9, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    store.save(chunks, vectors)

    bm25 = BM25Index(chunks)
    bm25_hits = bm25.search("24BSMA201 credits", top_k=3)
    assert bm25_hits[0].chunk.id == "c2"

    retriever = HybridRetriever(store)
    hybrid_hits = retriever.hybrid(
        "24BSMA201 credits",
        np.array([0.2, 0.9, 0.0], dtype=np.float32),
        top_k=3,
    )
    assert hybrid_hits[0].chunk.id == "c2"

    # RRF promotes items appearing high in both lists
    fused = rrf_fuse(
        [
            [ScoredChunk(chunks[0], 1.0), ScoredChunk(chunks[1], 0.8)],
            [ScoredChunk(chunks[1], 0.9), ScoredChunk(chunks[2], 0.5)],
        ],
        k=60,
        top_n=3,
    )
    assert fused[0].chunk.id == "c2"
