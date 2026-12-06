"""OpenAI-compatible provider clients for Gemini, Groq and NVIDIA."""

from dataclasses import dataclass, field
from typing import AsyncIterator

import httpx
from openai import AsyncOpenAI

from .config import Settings


@dataclass
class Provider:
    name: str
    model: str
    client: AsyncOpenAI = field(repr=False)

    async def stream_chat(
        self, messages: list[dict], temperature: float
    ) -> AsyncIterator[str]:
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            stream=True,
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            text = getattr(delta, "content", None)
            if text:
                yield text

    async def complete(self, messages: list[dict], temperature: float) -> str:
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )
        if not response.choices:
            return ""
        return (response.choices[0].message.content or "").strip()

    async def aclose(self) -> None:
        await self.client.close()


def build_providers(settings: Settings) -> list[Provider]:
    specs = {
        "gemini": (
            settings.gemini_api_key,
            settings.gemini_base_url,
            settings.gemini_model,
        ),
        "groq": (
            settings.groq_api_key,
            settings.groq_base_url,
            settings.groq_model,
        ),
        "openrouter": (
            settings.openrouter_api_key,
            settings.openrouter_base_url,
            settings.openrouter_model,
        ),
        "nvidia": (
            settings.nvidia_api_key,
            settings.nvidia_base_url,
            settings.nvidia_model,
        ),
    }

    providers: list[Provider] = []
    for name in settings.provider_order:
        spec = specs.get(name)
        if not spec or not spec[0]:
            continue
        api_key, base_url, model = spec
        client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=httpx.Timeout(settings.provider_timeout, connect=10.0),
            max_retries=0,
        )
        providers.append(Provider(name=name, model=model, client=client))
    return providers
