import numpy as np
import pytest
from fastapi.testclient import TestClient

import main
from llm.cache import Cache
from llm.config import load_settings
from llm.router import Completion
from rag.pipeline import IDK_ANSWER, RAGPipeline, build_grounded_citations
from rag.search import ScoredChunk
from rag.store import Chunk, LocalVectorStore


class FakeAnswerRouter:
    def __init__(self, answer_text="It has 4 credits [p.12].", rewrite_text="How many credits does 24BSMA201 have?"):
        self.providers = [object()]
        self.answer_text = answer_text
        self.rewrite_text = rewrite_text
        self.calls = []

    async def complete(self, messages, temperature=0.0):
        self.calls.append(messages)
        system = messages[0]["content"]
        if "Rewrite" in system:
            return Completion(
                text=self.rewrite_text,
                provider="fake",
                model="fake-1",
                latency_ms=5,
                prompt_tokens=20,
                completion_tokens=10,
            )
        return Completion(
            text=self.answer_text,
            provider="fake",
            model="fake-1",
            latency_ms=10,
            prompt_tokens=100,
            completion_tokens=15,
        )


class FakeEmbedder:
    async def embed_query(self, text: str) -> np.ndarray:
        if "24bsma201" in text.lower() or "credits" in text.lower():
            return np.array([1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0], dtype=np.float32)


class FakeReranker:
    def __init__(self, top_score: float = 0.85):
        self.top_score = top_score

    async def rerank(self, query, candidates, top_k=5):
        return [
            ScoredChunk(chunk=c.chunk, score=self.top_score - i * 0.1)
            for i, c in enumerate(candidates[:top_k])
        ]


def _make_store(tmp_path):
    store = LocalVectorStore(tmp_path)
    chunks = [
        Chunk(
            id="c1",
            source="syllabus.pdf",
            page=12,
            section="24BSMA201",
            chunk_type="table",
            text="24BSMA201 Linear Algebra has 4 credits.",
            header="Document: syllabus.pdf | Section: 24BSMA201 | Page: 12",
        ),
        Chunk(
            id="c2",
            source="syllabus.pdf",
            page=3,
            section="Attendance",
            chunk_type="text",
            text="Minimum attendance requirement is 75 percent.",
            header="Document: syllabus.pdf | Section: Attendance | Page: 3",
        ),
    ]
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    store.save(chunks, vectors)
    return store


def test_answer_endpoint_schema_rewrite_and_cache(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    fake_router = FakeAnswerRouter()
    cache = Cache(ttl_seconds=60, max_entries=20, path=None)
    pipeline = RAGPipeline(
        settings=load_settings(),
        router=fake_router,
        cache=cache,
        store=store,
        embedder=FakeEmbedder(),
        reranker=FakeReranker(top_score=0.9),
    )
    monkeypatch.setattr(main, "rag_pipeline", pipeline)
    client = TestClient(main.app)

    resp = client.post(
        "/answer",
        json={
            "question": "What about its credits?",
            "history": [
                {"role": "user", "content": "What is 24BSMA201 about?"},
                {"role": "assistant", "content": "It is a maths course [p.12]"},
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {"answer", "found", "citations"}
    assert body["found"] is True
    assert "[p.12]" in body["answer"]
    assert body["citations"][0]["source"] == "syllabus.pdf"
    assert body["citations"][0]["page"] == 12
    assert len(fake_router.calls) == 2  # 1 rewrite + 1 answer

    # Calling with the standalone rewritten question hits the cache without another LLM answer call
    resp2 = client.post(
        "/answer",
        json={"question": "How many credits does 24BSMA201 have?", "history": []},
    )
    assert resp2.status_code == 200
    assert resp2.json() == body
    assert len(fake_router.calls) == 2


def test_gate_stops_before_calling_llm(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    fake_router = FakeAnswerRouter()
    pipeline = RAGPipeline(
        settings=load_settings(),
        router=fake_router,
        cache=Cache(ttl_seconds=60, max_entries=20, path=None),
        store=store,
        embedder=FakeEmbedder(),
        reranker=FakeReranker(top_score=0.05),  # Below 0.25 threshold
    )
    monkeypatch.setattr(main, "rag_pipeline", pipeline)
    client = TestClient(main.app)

    resp = client.post("/answer", json={"question": "What is the Wi-Fi password?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body == {
        "answer": IDK_ANSWER,
        "found": False,
        "citations": [],
    }
    assert len(fake_router.calls) == 0  # LLM was NOT called


def test_hallucinated_citations_are_dropped():
    sent = [
        Chunk(
            id="c1",
            source="file.pdf",
            page=12,
            section="Credits",
            chunk_type="text",
            text="It has 4 credits.",
        )
    ]
    cleaned, citations = build_grounded_citations(
        "It has 4 credits [p.12] and is mandatory [p.99].",
        sent,
    )
    assert "[p.12]" in cleaned
    assert "[p.99]" not in cleaned
    assert [c["page"] for c in citations] == [12]


def test_model_idk_returns_found_false(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    fake_router = FakeAnswerRouter(answer_text="I don't know. I could not find this in the document.")
    pipeline = RAGPipeline(
        settings=load_settings(),
        router=fake_router,
        cache=Cache(ttl_seconds=60, max_entries=20, path=None),
        store=store,
        embedder=FakeEmbedder(),
        reranker=FakeReranker(top_score=0.8),
    )
    monkeypatch.setattr(main, "rag_pipeline", pipeline)
    client = TestClient(main.app)

    resp = client.post("/answer", json={"question": "Who designed the building?"})
    assert resp.status_code == 200
    assert resp.json() == {
        "answer": IDK_ANSWER,
        "found": False,
        "citations": [],
    }
