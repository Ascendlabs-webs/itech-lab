"""Reranker: scores query against top candidate chunks and keeps the best 5."""

from __future__ import annotations

import math

import httpx

from llm.config import Settings

from .search import ScoredChunk, tokenize


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class Reranker:
    """Calls NVIDIA Rerank API and falls back to lexical overlap if no NVIDIA key is set."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = settings.rerank_model
        self.url = settings.rerank_url

    async def rerank(
        self,
        query: str,
        candidates: list[ScoredChunk],
        top_k: int = 5,
    ) -> list[ScoredChunk]:
        if not candidates:
            return []

        if self.settings.nvidia_api_key:
            try:
                return await self._nvidia_rerank(query, candidates, top_k=top_k)
            except Exception:
                # Fall back gracefully if the rerank endpoint is temporarily unavailable.
                pass

        return self._lexical_fallback(query, candidates, top_k=top_k)

    async def _nvidia_rerank(
        self,
        query: str,
        candidates: list[ScoredChunk],
        top_k: int,
    ) -> list[ScoredChunk]:
        payload = {
            "model": self.model,
            "query": {"text": query},
            "passages": [{"text": item.chunk.full_text} for item in candidates],
            "truncate": "END",
        }
        headers = {
            "Authorization": f"Bearer {self.settings.nvidia_api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(self.settings.provider_timeout, connect=10.0)
        ) as client:
            response = await client.post(self.url, headers=headers, json=payload)
            if response.status_code == 410:
                raise RuntimeError(
                    f"HTTP 410 Gone for rerank model '{self.model}'. "
                    "Update RERANK_MODEL / RERANK_URL in llm/config.py or .env."
                )
            response.raise_for_status()
            body = response.json()

        rankings = body.get("rankings", [])
        reranked: list[ScoredChunk] = []
        for entry in rankings:
            idx = int(entry["index"])
            raw_logit = float(entry["logit"])
            score = _sigmoid(raw_logit)
            if 0 <= idx < len(candidates):
                reranked.append(
                    ScoredChunk(chunk=candidates[idx].chunk, score=score)
                )

        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_k]

    @staticmethod
    def _lexical_fallback(
        query: str,
        candidates: list[ScoredChunk],
        top_k: int,
    ) -> list[ScoredChunk]:
        q_terms = set(tokenize(query))
        rescored: list[ScoredChunk] = []
        for item in candidates:
            c_terms = set(tokenize(item.chunk.full_text))
            overlap = len(q_terms & c_terms) / len(q_terms) if q_terms else 0.0
            # Blend lexical overlap with prior retrieval score into [0, 1]
            blended = min(1.0, 0.75 * overlap + 0.25 * min(1.0, item.score * 10.0))
            rescored.append(ScoredChunk(chunk=item.chunk, score=blended))
        rescored.sort(key=lambda item: item.score, reverse=True)
        return rescored[:top_k]
