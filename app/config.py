"""Configuration module — all settings from env vars with sensible defaults."""

import os
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application-wide settings with env-var override support."""

    # ── LLM for Deep Agent (main model) ──
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "sk-placeholder")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")

    # ── Small model for RAG Judge ──
    SMALL_LLM_BASE_URL: str = os.getenv("SMALL_LLM_BASE_URL", "")
    SMALL_LLM_API_KEY: str = os.getenv("SMALL_LLM_API_KEY", "")
    SMALL_LLM_MODEL: str = os.getenv("SMALL_LLM_MODEL", "gpt-5-nano")

    # ── Embedding model ──
    EMBED_BASE_URL: str = os.getenv("EMBED_BASE_URL", "")
    EMBED_API_KEY: str = os.getenv("EMBED_API_KEY", "")
    EMBED_MODEL: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-zh-v1.5")

    # ── Vector Store ──
    VECTOR_STORE_PATH: str = os.getenv(
        "VECTOR_STORE_PATH", "/home/rag-platform/data/chroma"
    )

    # ── Rerank (API-based, no local PyTorch) ──
    RERANK_BASE_URL: str = os.getenv("RERANK_BASE_URL", "")
    RERANK_API_KEY: str = os.getenv("RERANK_API_KEY", "")
    RERANK_MODEL: str = os.getenv("RERANK_MODEL", "gpt-5-nano")
    RERANK_TOP_N: int = int(os.getenv("RERANK_TOP_N", "3"))

    # ── Retrieval ──
    RAG_TOP_K: int = int(os.getenv("RAG_TOP_K", "10"))
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1024"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))

    # ── Retry ──
    RETRY_MAX_ATTEMPTS: int = int(os.getenv("RETRY_MAX_ATTEMPTS", "3"))
    RETRY_BACKOFF_BASE: float = float(os.getenv("RETRY_BACKOFF_BASE", "2.0"))
    RETRY_MAX_DELAY: float = float(os.getenv("RETRY_MAX_DELAY", "60.0"))

    # ── Agent ──
    AGENT_SYSTEM_PROMPT: str = (
        "You are an intelligent RAG assistant backed by a knowledge base. "
        "When the user asks a question, first use the rag_judge tool to decide "
        "if retrieval is needed. If yes, use rag_retrieve_and_answer. "
        "If no, answer directly from your knowledge. "
        "Always cite sources when using retrieved context."
    )

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Singleton
settings = Settings()


def get_model_kwargs(
    base_url: str = "",
    api_key: str = "",
    model: str = "",
) -> dict:
    """Build kwargs dict for ChatOpenAI with full base_url support.

    Falls back to Settings defaults when arguments are empty.
    """
    _base = base_url or settings.LLM_BASE_URL
    _key = api_key or settings.LLM_API_KEY
    _model = model or settings.LLM_MODEL

    return {
        "model": _model,
        "openai_api_key": _key,
        "openai_api_base": _base,
    }


def get_embed_kwargs() -> dict:
    """Build kwargs for embedding model with base_url support."""
    kwargs = {"model_name": settings.EMBED_MODEL}
    if settings.EMBED_API_KEY:
        kwargs["api_key"] = settings.EMBED_API_KEY
    if settings.EMBED_BASE_URL:
        kwargs["openai_api_base"] = settings.EMBED_BASE_URL
    return kwargs
