"""Hybrid retrieval: pure-Python BM25 + vector cosine search joined with RRF."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .store import Chunk, VectorStore

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


class BM25Index:
    """Lightweight Okapi BM25 index (zero external dependencies)."""

    def __init__(
        self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75
    ):
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._doc_tokens: list[list[str]] = [
            tokenize(chunk.full_text) for chunk in self.chunks
        ]
        self._doc_freqs: list[Counter[str]] = [
            Counter(tokens) for tokens in self._doc_tokens
        ]
        self._doc_lens: list[int] = [len(tokens) for tokens in self._doc_tokens]
        self._avgdl: float = (
            sum(self._doc_lens) / len(self._doc_lens) if self._doc_lens else 0.0
        )

        df: Counter[str] = Counter()
        for freq in self._doc_freqs:
            for term in freq:
                df[term] += 1

        n_docs = len(self.chunks)
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def search(self, query: str, top_k: int = 20) -> list[ScoredChunk]:
        if not self.chunks:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        scored: list[tuple[int, float]] = []
        for idx, doc_freq in enumerate(self._doc_freqs):
            score = 0.0
            dl = self._doc_lens[idx]
            norm = 1.0 - self.b + self.b * (dl / self._avgdl if self._avgdl else 0.0)
            for term in q_tokens:
                tf = doc_freq.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                score += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
            if score > 0:
                scored.append((idx, score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [
            ScoredChunk(chunk=self.chunks[idx], score=score)
            for idx, score in scored[:top_k]
        ]


def rrf_fuse(
    ranked_lists: list[list[ScoredChunk]],
    k: int = 60,
    top_n: int = 20,
) -> list[ScoredChunk]:
    """Combine multiple ranked lists with Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    chunks_by_id: dict[str, Chunk] = {}

    for results in ranked_lists:
        for rank, item in enumerate(results, start=1):
            cid = item.chunk.id
            chunks_by_id[cid] = item.chunk
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)

    ordered = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    return [
        ScoredChunk(chunk=chunks_by_id[cid], score=score)
        for cid, score in ordered[:top_n]
    ]


class HybridRetriever:
    """Runs BM25 + vector search joined with RRF, or vector-only for baseline."""

    def __init__(self, store: VectorStore):
        self.store = store
        self._bm25: BM25Index | None = None
        self._bm25_count: int = -1

    def _get_bm25(self) -> BM25Index:
        current_count = self.store.count()
        if self._bm25 is None or self._bm25_count != current_count:
            self._bm25 = BM25Index(self.store.all_chunks())
            self._bm25_count = current_count
        return self._bm25

    def vector_only(
        self, query_vector: np.ndarray, top_k: int = 5
    ) -> list[ScoredChunk]:
        raw = self.store.vector_search(query_vector, top_k=top_k)
        return [ScoredChunk(chunk=chunk, score=score) for chunk, score in raw]

    def hybrid(
        self,
        query: str,
        query_vector: np.ndarray | None,
        top_k: int = 20,
        rrf_k: int = 60,
    ) -> list[ScoredChunk]:
        lists: list[list[ScoredChunk]] = []
        bm25_hits = self._get_bm25().search(query, top_k=top_k)
        if bm25_hits:
            lists.append(bm25_hits)
        if query_vector is not None:
            vec_hits = self.vector_only(query_vector, top_k=top_k)
            if vec_hits:
                lists.append(vec_hits)
        if not lists:
            return []
        return rrf_fuse(lists, k=rrf_k, top_n=top_k)
