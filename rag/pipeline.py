"""End-to-end RAG answer pipeline: rewrite, retrieve, rerank, gate, answer, cite, cache."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from llm.cache import Cache
from llm.config import Settings
from llm.prompts import build_rag_messages, build_rewrite_messages
from llm.router import Router

from .embeddings import Embedder
from .rerank import Reranker
from .search import HybridRetriever, ScoredChunk
from .store import Chunk, VectorStore

IDK_ANSWER = "I don't know. I could not find this in the document."

_PAGE_CITE_RE = re.compile(r"\[(?:p\.?\s*|page\s*)(\d+)\]", re.IGNORECASE)
_IDK_PATTERNS = (
    "i don't know",
    "i do not know",
    "could not find this in the document",
    "not mentioned in the provided",
    "not in the provided chunks",
    "does not contain the answer",
    "cannot be determined from the provided",
)


@dataclass
class RAGResult:
    answer: str
    found: bool
    citations: list[dict]
    rewritten_question: str
    retrieved_pages: list[int] = field(default_factory=list)
    top_score: float = 0.0
    latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    provider: str = ""
    model: str = ""
    cached: bool = False
    gated: bool = False

    def to_api_response(self) -> dict:
        """Exact Lab 2 /answer response schema."""
        return {
            "answer": self.answer,
            "found": self.found,
            "citations": self.citations,
        }


def is_idk_answer(text: str) -> bool:
    lowered = text.strip().lower()
    return any(pattern in lowered for pattern in _IDK_PATTERNS)


def extract_cited_pages(text: str) -> list[int]:
    seen: set[int] = set()
    pages: list[int] = []
    for match in _PAGE_CITE_RE.finditer(text):
        page = int(match.group(1))
        if page not in seen:
            seen.add(page)
            pages.append(page)
    return pages


def build_grounded_citations(
    answer_text: str, sent_chunks: list[Chunk]
) -> tuple[str, list[dict]]:
    """Build citations strictly from the chunks sent to the model.

    Drops any page number that the model invented (not present in sent_chunks).
    """
    chunks_by_page: dict[int, Chunk] = {}
    for chunk in sent_chunks:
        chunks_by_page.setdefault(chunk.page, chunk)

    allowed_pages = set(chunks_by_page.keys())

    # Remove hallucinated [p.X] tags from the answer text if X wasn't sent.
    def _filter_tag(match: re.Match) -> str:
        page = int(match.group(1))
        return match.group(0) if page in allowed_pages else ""

    cleaned_answer = _PAGE_CITE_RE.sub(_filter_tag, answer_text)
    cleaned_answer = re.sub(r"\s{2,}", " ", cleaned_answer).strip()

    cited_pages = extract_cited_pages(cleaned_answer)
    # If the model gave a grounded answer without explicit [p.N], cite the top chunk.
    if not cited_pages and sent_chunks:
        cited_pages = [sent_chunks[0].page]

    citations: list[dict] = []
    for page in cited_pages:
        chunk = chunks_by_page.get(page)
        if chunk is None:
            continue
        excerpt = " ".join(chunk.text.split())[:180]
        if len(chunk.text.strip()) > 180:
            excerpt = excerpt.rstrip() + "..."
        citations.append(
            {
                "source": chunk.source,
                "page": chunk.page,
                "quote": excerpt,
            }
        )
    return cleaned_answer, citations


class RAGPipeline:
    """Orchestrates Lab 2 RAG answering, supporting both improved and baseline modes."""

    def __init__(
        self,
        settings: Settings,
        router: Router,
        cache: Cache,
        store: VectorStore,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ):
        self.settings = settings
        self.router = router
        self.cache = cache
        self.store = store
        self.retriever = HybridRetriever(store)
        self.embedder = embedder or Embedder(settings)
        self.reranker = reranker or Reranker(settings)

    async def rewrite_question(
        self, question: str, history: list[dict]
    ) -> tuple[str, int, int]:
        if not history:
            return question, 0, 0
        messages = build_rewrite_messages(question, history)
        completion = await self.router.complete(messages, temperature=0.0)
        rewritten = completion.text.strip().strip('"').strip("'")
        return (
            rewritten or question,
            completion.prompt_tokens,
            completion.completion_tokens,
        )

    async def answer(
        self,
        question: str,
        history: list[dict] | None = None,
        *,
        use_hybrid: bool = True,
        use_rerank: bool = True,
        use_gate: bool = True,
        use_rewrite: bool = True,
        use_cache: bool = True,
        rerank_threshold: float | None = None,
    ) -> RAGResult:
        started = time.perf_counter()
        history = history or []
        threshold = (
            self.settings.rerank_threshold
            if rerank_threshold is None
            else rerank_threshold
        )

        prompt_tokens = 0
        completion_tokens = 0

        # 1. Rewrite follow-up question when history is present
        rewritten = question.strip()
        if use_rewrite and history:
            rewritten, r_in, r_out = await self.rewrite_question(
                rewritten, history
            )
            prompt_tokens += r_in
            completion_tokens += r_out

        # 2. Check Lab 1 cache keyed by the rewritten question
        cache_key = self.cache.make_key(
            "answer",
            {
                "question": rewritten,
                "hybrid": use_hybrid,
                "rerank": use_rerank,
                "gate": use_gate,
            },
        )
        if use_cache:
            cached = self.cache.get(cache_key)
            if cached:
                return RAGResult(
                    answer=cached["answer"],
                    found=cached["found"],
                    citations=cached["citations"],
                    rewritten_question=rewritten,
                    retrieved_pages=cached.get("retrieved_pages", []),
                    top_score=cached.get("top_score", 0.0),
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    provider=cached.get("provider", ""),
                    model=cached.get("model", ""),
                    cached=True,
                    gated=cached.get("gated", False),
                )

        # If store is empty, return "I don't know" cleanly without calling LLM
        if self.store.count() == 0:
            return RAGResult(
                answer=IDK_ANSWER,
                found=False,
                citations=[],
                rewritten_question=rewritten,
                latency_ms=int((time.perf_counter() - started) * 1000),
                gated=True,
            )

        # 3. Retrieve (hybrid top-20 -> rerank top-5, OR baseline vector-only top-5)
        query_vector = None
        try:
            query_vector = await self.embedder.embed_query(rewritten)
        except Exception:
            if not use_hybrid:
                raise

        if use_hybrid:
            candidates = self.retriever.hybrid(
                rewritten,
                query_vector,
                top_k=self.settings.retrieval_top_k,
            )
        else:
            candidates = (
                self.retriever.vector_only(
                    query_vector, top_k=self.settings.rerank_top_k
                )
                if query_vector is not None
                else []
            )

        if use_rerank and candidates:
            top_scored: list[ScoredChunk] = await self.reranker.rerank(
                rewritten, candidates, top_k=self.settings.rerank_top_k
            )
        else:
            top_scored = candidates[: self.settings.rerank_top_k]

        retrieved_pages = [item.chunk.page for item in top_scored]
        top_score = top_scored[0].score if top_scored else 0.0

        # 4. Gate: if best rerank score is below threshold, stop without calling LLM
        if use_gate and (not top_scored or top_score < threshold):
            result = RAGResult(
                answer=IDK_ANSWER,
                found=False,
                citations=[],
                rewritten_question=rewritten,
                retrieved_pages=retrieved_pages,
                top_score=top_score,
                latency_ms=int((time.perf_counter() - started) * 1000),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                gated=True,
            )
            if use_cache:
                self.cache.set(
                    cache_key,
                    {
                        **result.to_api_response(),
                        "retrieved_pages": retrieved_pages,
                        "top_score": top_score,
                        "gated": True,
                    },
                )
            return result

        # 5. Prompt model through Lab 1 fallback router
        sent_chunks = [item.chunk for item in top_scored]
        messages = build_rag_messages(
            rewritten, [chunk.to_dict() for chunk in sent_chunks]
        )
        completion = await self.router.complete(messages, temperature=0.0)
        prompt_tokens += completion.prompt_tokens
        completion_tokens += completion.completion_tokens

        # 6. Build grounded citations strictly from sent chunks
        if is_idk_answer(completion.text):
            answer_text = IDK_ANSWER
            found = False
            citations: list[dict] = []
        else:
            answer_text, citations = build_grounded_citations(
                completion.text, sent_chunks
            )
            found = True

        result = RAGResult(
            answer=answer_text,
            found=found,
            citations=citations,
            rewritten_question=rewritten,
            retrieved_pages=retrieved_pages,
            top_score=top_score,
            latency_ms=int((time.perf_counter() - started) * 1000),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            provider=completion.provider,
            model=completion.model,
            cached=False,
            gated=False,
        )

        # 7. Cache by rewritten question
        if use_cache:
            self.cache.set(
                cache_key,
                {
                    **result.to_api_response(),
                    "retrieved_pages": retrieved_pages,
                    "top_score": top_score,
                    "provider": completion.provider,
                    "model": completion.model,
                    "gated": False,
                },
            )
        return result
