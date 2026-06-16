"""配置模块 — 所有设置从环境变量读取，提供合理默认值。"""

import os
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """应用全局设置，支持环境变量覆盖。"""

    # ── 主模型（DeepAgent 对话用） ──
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "sk-placeholder")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")

    # ── RAG 判断器小模型 ──
    SMALL_LLM_BASE_URL: str = os.getenv("SMALL_LLM_BASE_URL", "")
    SMALL_LLM_API_KEY: str = os.getenv("SMALL_LLM_API_KEY", "")
    SMALL_LLM_MODEL: str = os.getenv("SMALL_LLM_MODEL", "gpt-5-nano")

    # ── 嵌入模型 ──
    EMBED_BASE_URL: str = os.getenv("EMBED_BASE_URL", "")
    EMBED_API_KEY: str = os.getenv("EMBED_API_KEY", "")
    EMBED_MODEL: str = os.getenv("EMBED_MODEL", "text-embedding-3-small")

    # ── 向量存储 ──
    VECTOR_STORE_PATH: str = os.getenv(
        "VECTOR_STORE_PATH", "/home/rag-platform/data/chroma"
    )

    # ── 重排序（API 调用，无需本地模型） ──
    RERANK_BASE_URL: str = os.getenv("RERANK_BASE_URL", "")
    RERANK_API_KEY: str = os.getenv("RERANK_API_KEY", "")
    RERANK_MODEL: str = os.getenv("RERANK_MODEL", "gpt-5-nano")
    RERANK_TOP_N: int = int(os.getenv("RERANK_TOP_N", "3"))

    # ── 检索参数 ──
    RAG_TOP_K: int = int(os.getenv("RAG_TOP_K", "10"))
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1024"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))

    # ── 重试中间件参数 ──
    RETRY_MAX_ATTEMPTS: int = int(os.getenv("RETRY_MAX_ATTEMPTS", "3"))
    RETRY_BACKOFF_BASE: float = float(os.getenv("RETRY_BACKOFF_BASE", "2.0"))
    RETRY_MAX_DELAY: float = float(os.getenv("RETRY_MAX_DELAY", "60.0"))

    # ── Agent 系统提示词 ──
    AGENT_SYSTEM_PROMPT: str = (
        "你是一个基于知识库的智能 RAG 助手。"
        "当用户提问时，首先使用 rag_retrieve_and_answer 工具判断是否需要检索文档。"
        "如果需要，自动检索、重排序并基于上下文生成答案。"
        "如果不需要，直接根据你的知识回答。"
        "使用检索内容时请标注来源。"
    )

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# 全局单例
settings = Settings()


def get_model_kwargs(
    base_url: str = "",
    api_key: str = "",
    model: str = "",
) -> dict:
    """构建 ChatOpenAI 初始化参数，支持自定义 base_url。

    参数为空时自动回退到 Settings 中的默认值。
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
    """构建嵌入模型初始化参数，支持自定义 base_url。"""
    kwargs = {"model_name": settings.EMBED_MODEL}
    if settings.EMBED_API_KEY:
        kwargs["api_key"] = settings.EMBED_API_KEY
    if settings.EMBED_BASE_URL:
        kwargs["openai_api_base"] = settings.EMBED_BASE_URL
    return kwargs
