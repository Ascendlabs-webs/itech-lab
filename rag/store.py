"""Chunk and vector storage: local chunks.json + vectors.npy, or Postgres + pgvector."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from llm.config import ROOT_DIR, Settings


@dataclass
class Chunk:
    id: str
    source: str
    page: int
    section: str
    chunk_type: str  # "text" | "table" | "scan"
    text: str
    header: str = ""
    needs_review: bool = False
    review_note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Chunk:
        return cls(
            id=str(data.get("id", "")),
            source=str(data.get("source", "document.pdf")),
            page=int(data.get("page", 0)),
            section=str(data.get("section", "")),
            chunk_type=str(data.get("chunk_type", "text")),
            text=str(data.get("text", "")),
            header=str(data.get("header", "")),
            needs_review=bool(data.get("needs_review", False)),
            review_note=str(data.get("review_note", "")),
        )

    @property
    def full_text(self) -> str:
        if self.header:
            return f"{self.header}\n{self.text}".strip()
        return self.text


class VectorStore(Protocol):
    def count(self) -> int: ...
    def all_chunks(self) -> list[Chunk]: ...
    def reset(self) -> None: ...
    def save(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def vector_search(
        self, query_vector: np.ndarray, top_k: int = 20
    ) -> list[tuple[Chunk, float]]: ...


class LocalVectorStore:
    """Stores chunks in chunks.json and normalized float32 embeddings in vectors.npy."""

    def __init__(self, data_dir: str | Path = "data"):
        path = Path(data_dir)
        self.data_dir = path if path.is_absolute() else ROOT_DIR / path
        self.chunks_path = self.data_dir / "chunks.json"
        self.vectors_path = self.data_dir / "vectors.npy"
        self._chunks: list[Chunk] = []
        self._vectors: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.reload()

    def reload(self) -> None:
        if self.chunks_path.exists():
            raw = json.loads(self.chunks_path.read_text(encoding="utf-8"))
            self._chunks = [Chunk.from_dict(item) for item in raw]
        else:
            self._chunks = []

        if self.vectors_path.exists():
            self._vectors = np.load(self.vectors_path).astype(np.float32)
        else:
            self._vectors = np.zeros((0, 0), dtype=np.float32)

    def count(self) -> int:
        return len(self._chunks)

    def all_chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def reset(self) -> None:
        """Delete old chunks and vectors before re-embedding with a new model or parse."""
        self._chunks = []
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        for path in (self.chunks_path, self.vectors_path):
            if path.exists():
                path.unlink()

    def save(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(vectors, dtype=np.float32)
        if len(chunks) != len(arr):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match vector count ({len(arr)})."
            )
        if arr.ndim == 2 and len(arr) > 0:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms > 0, norms, 1.0)
            arr = arr / norms

        self.chunks_path.write_text(
            json.dumps(
                [chunk.to_dict() for chunk in chunks],
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        np.save(self.vectors_path, arr)
        self._chunks = list(chunks)
        self._vectors = arr

    def vector_search(
        self, query_vector: np.ndarray, top_k: int = 20
    ) -> list[tuple[Chunk, float]]:
        if not self._chunks or self._vectors.size == 0:
            return []
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q = q / norm
        if self._vectors.shape[1] != q.shape[0]:
            raise ValueError(
                f"Vector dimension mismatch: store has {self._vectors.shape[1]}, "
                f"query has {q.shape[0]}. Delete old vectors and re-run ingest.py."
            )
        scores = self._vectors @ q
        limit = min(top_k, len(self._chunks))
        top_indices = np.argsort(scores)[::-1][:limit]
        return [
            (self._chunks[int(idx)], float(scores[int(idx)]))
            for idx in top_indices
        ]


class PgVectorStore:
    """Optional Postgres + pgvector store (Neon or Supabase).

    Uses an unindexed vector column (or halfvec if preferred) so 2,048-dim
    NVIDIA embeddings work without hitting pgvector's 2,000-dim index limit.
    """

    def __init__(self, database_url: str):
        self.database_url = database_url
        self._chunks_cache: list[Chunk] | None = None

    def _connect(self):
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError(
                "psycopg[binary] is required when DATABASE_URL is set. "
                "Add 'psycopg[binary]>=3.1' to requirements.txt."
            ) from exc
        return psycopg.connect(self.database_url)

    def _ensure_table(self, conn, dims: int | None = None) -> None:
        vec_type = f"vector({dims})" if dims else "vector"
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    section TEXT NOT NULL,
                    chunk_type TEXT NOT NULL,
                    header TEXT NOT NULL,
                    text TEXT NOT NULL,
                    needs_review BOOLEAN NOT NULL DEFAULT FALSE,
                    review_note TEXT NOT NULL DEFAULT '',
                    embedding {vec_type}
                );
                """
            )
        conn.commit()

    def reset(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("DROP TABLE IF EXISTS rag_chunks;")
            conn.commit()
        self._chunks_cache = []

    def save(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        arr = np.asarray(vectors, dtype=np.float32)
        dims = int(arr.shape[1]) if arr.ndim == 2 and len(arr) > 0 else None
        with self._connect() as conn:
            self._ensure_table(conn, dims=dims)
            with conn.cursor() as cur:
                for chunk, vec in zip(chunks, arr):
                    vec_literal = "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"
                    cur.execute(
                        """
                        INSERT INTO rag_chunks
                        (id, source, page, section, chunk_type, header, text,
                         needs_review, review_note, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (id) DO UPDATE SET
                            source = EXCLUDED.source,
                            page = EXCLUDED.page,
                            section = EXCLUDED.section,
                            chunk_type = EXCLUDED.chunk_type,
                            header = EXCLUDED.header,
                            text = EXCLUDED.text,
                            needs_review = EXCLUDED.needs_review,
                            review_note = EXCLUDED.review_note,
                            embedding = EXCLUDED.embedding;
                        """,
                        (
                            chunk.id,
                            chunk.source,
                            chunk.page,
                            chunk.section,
                            chunk.chunk_type,
                            chunk.header,
                            chunk.text,
                            chunk.needs_review,
                            chunk.review_note,
                            vec_literal,
                        ),
                    )
            conn.commit()
        self._chunks_cache = list(chunks)

    def all_chunks(self) -> list[Chunk]:
        if self._chunks_cache is not None:
            return list(self._chunks_cache)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, source, page, section, chunk_type, header, text,
                           needs_review, review_note
                    FROM rag_chunks
                    ORDER BY source, page, id;
                    """
                )
                rows = cur.fetchall()
        self._chunks_cache = [
            Chunk(
                id=r[0],
                source=r[1],
                page=r[2],
                section=r[3],
                chunk_type=r[4],
                header=r[5],
                text=r[6],
                needs_review=r[7],
                review_note=r[8],
            )
            for r in rows
        ]
        return list(self._chunks_cache)

    def count(self) -> int:
        return len(self.all_chunks())

    def vector_search(
        self, query_vector: np.ndarray, top_k: int = 20
    ) -> list[tuple[Chunk, float]]:
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        vec_literal = "[" + ",".join(f"{float(x):.6f}" for x in q) + "]"
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, source, page, section, chunk_type, header, text,
                           needs_review, review_note,
                           1 - (embedding <=> %s::vector) AS score
                    FROM rag_chunks
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s;
                    """,
                    (vec_literal, vec_literal, top_k),
                )
                rows = cur.fetchall()
        return [
            (
                Chunk(
                    id=r[0],
                    source=r[1],
                    page=r[2],
                    section=r[3],
                    chunk_type=r[4],
                    header=r[5],
                    text=r[6],
                    needs_review=r[7],
                    review_note=r[8],
                ),
                float(r[9]),
            )
            for r in rows
        ]


def load_store(settings: Settings) -> VectorStore:
    if settings.database_url:
        return PgVectorStore(settings.database_url)
    return LocalVectorStore(settings.rag_data_dir)
