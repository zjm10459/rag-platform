"""FastAPI 入口 — 智能 RAG 平台 REST API。

端点：
    POST /ingest   — 文档录入
    POST /query    — RAG 查询
    GET  /health   — 健康检查
"""

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from loguru import logger

from app.config import settings
from app.models.schemas import (
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    HealthResponse,
    Source,
)
from app.rag.pipeline import rag_pipeline
from app.agent.deep_agent import rag_agent


# ── 生命周期 ────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """服务启动/关闭钩子。"""
    logger.info("正在启动 RAG 平台...")
    logger.info(f"  主模型: {settings.LLM_MODEL} @ {settings.LLM_BASE_URL}")
    logger.info(f"  判断器: {settings.SMALL_LLM_MODEL}")
    logger.info(f"  嵌入模型: {settings.EMBED_MODEL}")
    logger.info(f"  向量存储: {settings.VECTOR_STORE_PATH}")
    logger.info(f"  重排序: {settings.RERANK_MODEL} (top_n={settings.RERANK_TOP_N})")
    logger.info(f"  重试配置: 最大{settings.RETRY_MAX_ATTEMPTS}次, "
                f"退避基数={settings.RETRY_BACKOFF_BASE}, "
                f"最大延迟={settings.RETRY_MAX_DELAY}s")
    yield
    logger.info("正在关闭 RAG 平台")


# ── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="智能 RAG 平台",
    description=(
        "基于 DeepAgent + LlamaIndex 的生产级 RAG 平台。"
        "功能：文档录入、语义检索+重排序、RAG 判断器门控、重试中间件、自定义 base_url。"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── 端点 ────────────────────────────────────────────────────────────────────


@app.post("/ingest", response_model=IngestResponse)
async def ingest(request: IngestRequest) -> dict[str, Any]:
    """录入文档到知识库。

    加载文件 → 文本分块 → 生成嵌入向量 → 存入 ChromaDB。
    """
    try:
        result = rag_pipeline.ingest_documents(
            file_paths=request.file_paths,
            collection_name=request.collection_name,
        )
        return IngestResponse(
            status="success",
            collection_name=result["collection_name"],
            document_count=result["document_count"],
            chunk_count=result["chunk_count"],
            message=(
                f"已录入 {result['document_count']} 个文档 "
                f"→ {result['chunk_count']} 个文本块"
            ),
        )
    except Exception as e:
        logger.exception("文档录入失败")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """RAG 查询接口。

    DeepAgent 会：
    1. 用 RAG 判断器决定是否需要检索
    2. 若需要：检索 → 重排序 → 生成带引用来源的答案
    3. 若不需要：直接回答
    """
    try:
        result = await rag_agent.ainvoke(
            question=request.question,
            collection_name=request.collection_name,
        )

        sources = [
            Source(content=s["content"], metadata=s.get("metadata", {}), score=s.get("score"))
            for s in result.get("sources", [])
        ]

        return QueryResponse(
            answer=result["answer"],
            rag_used=result["rag_used"],
            judge_reason=result.get("judge_reason", ""),
            sources=sources,
            retrieval_count=result["retrieval_count"],
            collection_name=request.collection_name,
        )
    except Exception as e:
        logger.exception("查询失败")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """健康检查 — 返回各组件状态。"""
    components = {
        "agent": "healthy",
        "vector_store": "healthy",
        "embed_model": settings.EMBED_MODEL,
        "llm_model": settings.LLM_MODEL,
        "rerank_model": settings.RERANK_MODEL,
        "retry_config": {
            "max_attempts": settings.RETRY_MAX_ATTEMPTS,
            "backoff_base": settings.RETRY_BACKOFF_BASE,
        },
    }
    return HealthResponse(status="healthy", components=components)


# ── 入口 ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
