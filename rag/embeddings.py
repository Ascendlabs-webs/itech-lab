"""Embedding clients for NVIDIA NIM (default) and Gemini."""

from __future__ import annotations

import httpx
import numpy as np

from llm.config import Settings


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return arr / norms


class Embedder:
    """Embed passages (for ingestion) and queries (for retrieval)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.provider = settings.embed_provider
        self.model = settings.embed_model

    def _headers_and_url(self) -> tuple[str, dict[str, str]]:
        if self.provider == "gemini" or (
            not self.settings.nvidia_api_key and self.settings.gemini_api_key
        ):
            if not self.settings.gemini_api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is required when EMBED_PROVIDER=gemini"
                )
            url = f"{self.settings.gemini_base_url}/embeddings"
            headers = {
                "Authorization": f"Bearer {self.settings.gemini_api_key}",
                "Content-Type": "application/json",
            }
            return url, headers

        if not self.settings.nvidia_api_key:
            raise RuntimeError(
                "NVIDIA_API_KEY is required for embeddings (or set EMBED_PROVIDER=gemini with GEMINI_API_KEY)."
            )
        url = f"{self.settings.nvidia_base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.settings.nvidia_api_key}",
            "Content-Type": "application/json",
        }
        return url, headers

    def _build_payload(
        self, texts: list[str], input_type: str
    ) -> dict:
        use_gemini = self.provider == "gemini" or (
            not self.settings.nvidia_api_key and self.settings.gemini_api_key
        )
        if use_gemini:
            model = (
                self.model
                if not self.model.startswith("nvidia/")
                else "text-embedding-004"
            )
            return {
                "model": model,
                "input": texts,
            }
        return {
            "model": self.model,
            "input": texts,
            "input_type": input_type,
            "encoding_format": "float",
            "truncate": "END",
        }

    async def embed_query(self, text: str) -> np.ndarray:
        vectors = await self.embed_texts([text], input_type="query")
        return vectors[0]

    async def embed_texts(
        self,
        texts: list[str],
        input_type: str = "passage",
        batch_size: int = 32,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        url, headers = self._headers_and_url()
        all_vectors: list[list[float]] = []

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(self.settings.provider_timeout, connect=10.0)
        ) as client:
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                payload = self._build_payload(batch, input_type=input_type)
                response = await client.post(url, headers=headers, json=payload)
                if response.status_code == 410:
                    raise RuntimeError(
                        f"HTTP 410 Gone for embedding model '{self.model}'. "
                        "Update EMBED_MODEL in llm/config.py or .env."
                    )
                response.raise_for_status()
                body = response.json()
                data = sorted(body["data"], key=lambda item: item["index"])
                all_vectors.extend(item["embedding"] for item in data)

        return _l2_normalize(np.asarray(all_vectors, dtype=np.float32))
