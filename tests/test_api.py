import json

import pytest
from fastapi.testclient import TestClient

import main
from llm.cache import Cache
from llm.router import AllProvidersFailed, Completion


class FakeRouter:
    def __init__(self):
        self.providers = [object()]
        self.fail = False
        self.bad_extract = False
        self.stream_calls = 0
        self.complete_calls = 0

    async def stream_chat(self, messages):
        self.stream_calls += 1
        if self.fail:
            raise AllProvidersFailed(["fake: down"])
        yield {
            "type": "meta",
            "provider": "fake",
            "model": "fake-1",
            "cached": False,
        }
        yield {"type": "delta", "text": "Hello"}
        yield {"type": "delta", "text": " world"}
        yield {
            "type": "done",
            "text": "Hello world",
            "provider": "fake",
            "model": "fake-1",
            "latency_ms": 12,
        }

    async def complete(self, messages, temperature=0.0):
        self.complete_calls += 1
        if self.bad_extract:
            return Completion(
                text="not json",
                provider="fake",
                model="fake-1",
                latency_ms=9,
            )
        return Completion(
            text=(
                '{"name": "Rahul", "amount": 500, '
                '"date": "2026-12-03", "currency": "INR"}'
            ),
            provider="fake",
            model="fake-1",
            latency_ms=9,
        )


def parse_sse(text):
    events = []
    for block in text.split("\n\n"):
        for line in block.split("\n"):
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


@pytest.fixture
def fake_client(monkeypatch):
    fake = FakeRouter()
    monkeypatch.setattr(main, "router", fake)
    monkeypatch.setattr(
        main, "cache", Cache(ttl_seconds=60, max_entries=10, path=None)
    )
    return TestClient(main.app), fake


def test_health(fake_client):
    client, _ = fake_client
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_chat_streams_and_uses_cache(fake_client):
    client, fake = fake_client

    first = client.post("/chat", json={"message": "hello"})
    assert first.status_code == 200
    assert first.headers["content-type"].startswith("text/event-stream")
    assert first.headers["x-cache"] == "MISS"

    events = parse_sse(first.text)
    assert events[0]["type"] == "meta"
    assert events[0]["provider"] == "fake"
    assert (
        "".join(event["text"] for event in events if event["type"] == "delta")
        == "Hello world"
    )
    assert events[-1]["type"] == "done"
    assert events[-1]["text"] == "Hello world"

    second = client.post("/chat", json={"message": "  HELLO  "})
    assert second.headers["x-cache"] == "HIT"
    cached_events = parse_sse(second.text)
    assert cached_events[0]["cached"] is True
    assert cached_events[-1]["cached"] is True
    assert fake.stream_calls == 1


def test_chat_reports_provider_failure(fake_client):
    client, fake = fake_client
    fake.fail = True

    response = client.post("/chat", json={"message": "hello"})
    events = parse_sse(response.text)
    assert events[-1]["type"] == "error"
    assert "All providers failed" in events[-1]["message"]


def test_extract_returns_clean_data_and_cache(fake_client):
    client, _ = fake_client

    response = client.post(
        "/extract", json={"text": "Rahul paid 500 rupees on 3 Dec"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"] == {
        "name": "Rahul",
        "amount": 500.0,
        "date": "2026-12-03",
        "currency": "INR",
    }
    assert body["cached"] is False

    again = client.post(
        "/extract", json={"text": "Rahul paid 500 rupees on 3 Dec"}
    )
    assert again.json()["cached"] is True


def test_extract_reports_invalid_model_output(fake_client):
    client, fake = fake_client
    fake.bad_extract = True

    response = client.post("/extract", json={"text": "some messy text"})
    assert response.status_code == 502
