import asyncio

import pytest

from llm.router import (
    AllProvidersFailed,
    Router,
    StreamInterrupted,
)


class FakeProvider:
    def __init__(self, name, chunks=None, error=None, delay=0.0):
        self.name = name
        self.model = f"{name}-model"
        self.chunks = chunks or []
        self.error = error
        self.delay = delay
        self.calls = 0

    async def stream_chat(self, messages, temperature=0.7):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise RuntimeError(self.error)
        for chunk in self.chunks:
            yield chunk

    async def complete(self, messages, temperature=0.0):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise RuntimeError(self.error)
        return "".join(self.chunks)

    async def aclose(self):
        return None


class MidStreamProvider(FakeProvider):
    async def stream_chat(self, messages, temperature=0.7):
        self.calls += 1
        yield "partial"
        raise RuntimeError("connection dropped")


def collect(router, messages=None):
    async def scenario():
        return [
            event
            async for event in router.stream_chat(
                messages or [{"role": "user", "content": "hi"}]
            )
        ]

    return asyncio.run(scenario())


def test_falls_back_to_next_provider():
    broken = FakeProvider("broken", error="429 rate limited")
    healthy = FakeProvider("healthy", chunks=["hello", " world"])
    router = Router(
        [broken, healthy], first_token_timeout=1, chunk_timeout=1
    )

    events = collect(router)

    assert events[0]["type"] == "meta"
    assert events[0]["provider"] == "healthy"
    assert events[-1]["type"] == "done"
    assert events[-1]["text"] == "hello world"
    assert broken.calls == 1


def test_all_providers_fail():
    router = Router(
        [
            FakeProvider("first", error="down"),
            FakeProvider("second", error="also down"),
        ],
        first_token_timeout=1,
        chunk_timeout=1,
    )

    with pytest.raises(AllProvidersFailed):
        collect(router)


def test_first_token_timeout_triggers_fallback():
    slow = FakeProvider("slow", chunks=["late"], delay=0.4)
    fast = FakeProvider("fast", chunks=["quick"])
    router = Router(
        [slow, fast], first_token_timeout=0.05, chunk_timeout=1
    )

    events = collect(router)

    assert events[0]["provider"] == "fast"
    assert events[-1]["text"] == "quick"


def test_midstream_failure_is_not_retried():
    router = Router(
        [
            MidStreamProvider("cut"),
            FakeProvider("unused", chunks=["replacement"]),
        ],
        first_token_timeout=1,
        chunk_timeout=1,
    )

    async def scenario():
        events = []
        with pytest.raises(StreamInterrupted):
            async for event in router.stream_chat(
                [{"role": "user", "content": "hi"}]
            ):
                events.append(event)
        return events

    events = asyncio.run(scenario())
    assert events[-1] == {"type": "delta", "text": "partial"}


def test_complete_falls_back():
    async def scenario():
        router = Router(
            [
                FakeProvider("broken", error="boom"),
                FakeProvider("healthy", chunks=["answer"]),
            ],
            first_token_timeout=1,
            chunk_timeout=1,
        )
        return await router.complete([{"role": "user", "content": "hi"}])

    completion = asyncio.run(scenario())
    assert completion.provider == "healthy"
    assert completion.text == "answer"
