"""Environment-driven settings and centralized model registry for the LLM + RAG service."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# Centralized default model IDs — update here if any provider retires a model (e.g. HTTP 410).
DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash-lite",
    "groq": "openai/gpt-oss-120b",
    "openrouter": "nvidia/nemotron-3.5-lightning:free",
    "nvidia": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "embed": "nvidia/llama-3.2-nv-embedqa-1b-v2",
    "gemini_embed": "text-embedding-004",
    "rerank": "nvidia/llama-3.2-nv-rerankqa-1b-v2",
    "vision": "gemini-2.5-flash",
    "judge": "nvidia/nemotron-3.5-lightning-30b-a3b",
}


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _env_list(name: str, default: str) -> list[str]:
    raw = _env(name, default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    provider_order: list[str]
    gemini_api_key: str
    gemini_base_url: str
    gemini_model: str
    groq_api_key: str
    groq_base_url: str
    groq_model: str
    openrouter_api_key: str
    openrouter_base_url: str
    openrouter_model: str
    nvidia_api_key: str
    nvidia_base_url: str
    nvidia_model: str
    provider_timeout: float
    first_token_timeout: float
    chat_temperature: float
    cache_ttl_seconds: int
    cache_max_entries: int
    cache_file: str | None
    allowed_origins: list[str]
    # Lab 2 RAG & Eval settings
    embed_provider: str = "nvidia"
    embed_model: str = DEFAULT_MODELS["embed"]
    rerank_model: str = DEFAULT_MODELS["rerank"]
    rerank_url: str = (
        "https://ai.api.nvidia.com/v1/retrieval/nvidia/"
        "llama-3_2-nv-rerankqa-1b-v2/reranking"
    )
    vision_model: str = DEFAULT_MODELS["vision"]
    judge_provider: str = "nvidia"
    judge_model: str = DEFAULT_MODELS["judge"]
    rag_data_dir: str = "data"
    database_url: str = ""
    rerank_threshold: float = 0.25
    retrieval_top_k: int = 20
    rerank_top_k: int = 5


def load_settings() -> Settings:
    cache_file = _env("CACHE_FILE", "cache.json")
    return Settings(
        provider_order=[
            name.lower()
            for name in _env_list(
                "PROVIDER_ORDER", "gemini,openrouter,nvidia"
            )
        ],
        gemini_api_key=_env("GEMINI_API_KEY"),
        gemini_base_url=_env(
            "GEMINI_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai",
        ).rstrip("/"),
        gemini_model=_env("GEMINI_MODEL", DEFAULT_MODELS["gemini"]),
        groq_api_key=_env("GROQ_API_KEY"),
        groq_base_url=_env(
            "GROQ_BASE_URL", "https://api.groq.com/openai/v1"
        ).rstrip("/"),
        groq_model=_env("GROQ_MODEL", DEFAULT_MODELS["groq"]),
        openrouter_api_key=_env("OPENROUTER_API_KEY"),
        openrouter_base_url=_env(
            "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
        ).rstrip("/"),
        openrouter_model=_env("OPENROUTER_MODEL", DEFAULT_MODELS["openrouter"]),
        nvidia_api_key=_env("NVIDIA_API_KEY"),
        nvidia_base_url=_env(
            "NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"
        ).rstrip("/"),
        nvidia_model=_env("NVIDIA_MODEL", DEFAULT_MODELS["nvidia"]),
        provider_timeout=_env_float("PROVIDER_TIMEOUT_SECONDS", 60.0),
        first_token_timeout=_env_float("FIRST_TOKEN_TIMEOUT_SECONDS", 25.0),
        chat_temperature=_env_float("CHAT_TEMPERATURE", 0.7),
        cache_ttl_seconds=_env_int("CACHE_TTL_SECONDS", 3600),
        cache_max_entries=_env_int("CACHE_MAX_ENTRIES", 500),
        cache_file=cache_file or None,
        allowed_origins=[
            origin.rstrip("/")
            for origin in _env_list(
                "ALLOWED_ORIGINS",
                "http://localhost:8000,http://127.0.0.1:8000",
            )
        ],
        embed_provider=_env("EMBED_PROVIDER", "nvidia").lower(),
        embed_model=_env("EMBED_MODEL", DEFAULT_MODELS["embed"]),
        rerank_model=_env("RERANK_MODEL", DEFAULT_MODELS["rerank"]),
        rerank_url=_env(
            "RERANK_URL",
            "https://ai.api.nvidia.com/v1/retrieval/nvidia/"
            "llama-3_2-nv-rerankqa-1b-v2/reranking",
        ),
        vision_model=_env("VISION_MODEL", DEFAULT_MODELS["vision"]),
        judge_provider=_env("JUDGE_PROVIDER", "nvidia").lower(),
        judge_model=_env("JUDGE_MODEL", DEFAULT_MODELS["judge"]),
        rag_data_dir=_env("RAG_DATA_DIR", "data"),
        database_url=_env("DATABASE_URL", ""),
        rerank_threshold=_env_float("RERANK_THRESHOLD", 0.25),
        retrieval_top_k=_env_int("RETRIEVAL_TOP_K", 20),
        rerank_top_k=_env_int("RERANK_TOP_K", 5),
    )
