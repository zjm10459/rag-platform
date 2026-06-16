"""Pydantic 请求/响应数据模型。"""

from pydantic import BaseModel, Field
from typing import Optional, List


# ── 文档录入 ──

class IngestRequest(BaseModel):
    """文档录入请求。"""
    file_paths: List[str] = Field(
        ..., description="要录入的文件绝对路径列表"
    )
    collection_name: str = Field(
        default="default", description="向量存储集合名称"
    )


class IngestResponse(BaseModel):
    """文档录入响应。"""
    status: str = Field(..., description="success 或 error")
    collection_name: str
    document_count: int = 0
    chunk_count: int = 0
    message: str = ""


# ── 查询 ──

class Source(BaseModel):
    """答案引用的单个来源文档。"""
    content: str = Field(..., description="来源文本片段")
    metadata: dict = Field(default_factory=dict)
    score: Optional[float] = None


class QueryRequest(BaseModel):
    """RAG 查询请求。"""
    question: str = Field(..., description="用户问题")
    collection_name: str = Field(default="default")
    force_rag: Optional[bool] = Field(
        default=None, description="强制开启/关闭 RAG，None 表示自动判断"
    )


class QueryResponse(BaseModel):
    """RAG 查询响应。"""
    answer: str = Field(..., description="LLM 生成的答案")
    rag_used: bool = Field(default=False, description="是否触发了 RAG 检索")
    judge_reason: Optional[str] = Field(default="", description="RAG 判断器给出的理由")
    sources: List[Source] = Field(default_factory=list)
    retrieval_count: int = 0
    collection_name: str = "default"


# ── 健康检查 ──

class HealthResponse(BaseModel):
    """健康检查响应。"""
    status: str  # "healthy" | "degraded" | "unhealthy"
    components: dict = Field(default_factory=dict)
    version: str = "1.0.0"
