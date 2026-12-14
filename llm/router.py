"""Fallback router: try each provider in order until one answers."""

import asyncio
import time
from dataclasses import dataclass
from typing import AsyncIterator

from .providers import Provider


class AllProvidersFailed(Exception):
    def __init__(self, errors: list[str]):
        self.errors = errors
        message = "; ".join(errors) if errors else "no providers configured"
        super().__init__(f"All providers failed: {message}")


class StreamInterrupted(Exception):
    pass


@dataclass
class Completion:
    text: str
    provider: str
    model: str
    latency_ms: int
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


class Router:
    def __init__(
        self,
        providers: list[Provider],
        first_token_timeout: float = 25.0,
        chunk_timeout: float = 60.0,
        temperature: float = 0.7,
    ):
        self.providers = providers
        self.first_token_timeout = first_token_timeout
        self.chunk_timeout = chunk_timeout
        self.temperature = temperature

    async def _first_text(self, iterator) -> str:
        deadline = time.monotonic() + self.first_token_timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"no first token within {self.first_token_timeout:.1f}s"
                )
            try:
                text = await asyncio.wait_for(
                    iterator.__anext__(), timeout=remaining
                )
            except StopAsyncIteration as exc:
                raise RuntimeError("provider returned an empty stream") from exc
            if text:
                return text

    async def stream_chat(
        self, messages: list[dict], temperature: float | None = None
    ) -> AsyncIterator[dict]:
        errors: list[str] = []
        temperature = (
            self.temperature if temperature is None else temperature
        )

        for provider in self.providers:
            started = time.perf_counter()
            emitted = False
            iterator = None
            try:
                iterator = provider.stream_chat(messages, temperature).__aiter__()
                first = await self._first_text(iterator)

                yield {
                    "type": "meta",
                    "provider": provider.name,
                    "model": provider.model,
                    "cached": False,
                }
                emitted = True
                full = [first]
                yield {"type": "delta", "text": first}

                while True:
                    try:
                        text = await asyncio.wait_for(
                            iterator.__anext__(), timeout=self.chunk_timeout
                        )
                    except StopAsyncIteration:
                        break
                    if text:
                        full.append(text)
                        yield {"type": "delta", "text": text}

                yield {
                    "type": "done",
                    "text": "".join(full),
                    "provider": provider.name,
                    "model": provider.model,
                    "latency_ms": int(
                        (time.perf_counter() - started) * 1000
                    ),
                }
                return
            except Exception as exc:
                if iterator is not None:
                    try:
                        await iterator.aclose()
                    except Exception:
                        pass
                if emitted:
                    raise StreamInterrupted(
                        f"{provider.name} stream failed mid-answer: {exc}"
                    ) from exc
                errors.append(f"{provider.name}: {str(exc)[:200]}")
                continue

        raise AllProvidersFailed(errors)

    async def complete(
        self, messages: list[dict], temperature: float = 0.0
    ) -> Completion:
        errors: list[str] = []

        for provider in self.providers:
            started = time.perf_counter()
            try:
                text = await asyncio.wait_for(
                    provider.complete(messages, temperature),
                    timeout=self.chunk_timeout,
                )
                if not text:
                    raise RuntimeError("provider returned an empty response")
                usage = getattr(provider, "last_usage", None) or {}
                prompt_tokens = usage.get("prompt_tokens") or _estimate_tokens(
                    " ".join(str(m.get("content", "")) for m in messages)
                )
                completion_tokens = usage.get(
                    "completion_tokens"
                ) or _estimate_tokens(text)
                return Completion(
                    text=text,
                    provider=provider.name,
                    model=provider.model,
                    latency_ms=int(
                        (time.perf_counter() - started) * 1000
                    ),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
            except Exception as exc:
                errors.append(f"{provider.name}: {str(exc)[:200]}")
                continue

        raise AllProvidersFailed(errors)
