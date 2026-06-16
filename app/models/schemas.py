"""Pydantic schemas for API request/response models."""

from pydantic import BaseModel, Field
from typing import Optional, List


# ── Ingestion ──

class IngestRequest(BaseModel):
    """Request to ingest documents into the knowledge base."""
    file_paths: List[str] = Field(
        ..., description="List of absolute file paths to ingest"
    )
    collection_name: str = Field(
        default="default", description="Vector store collection name"
    )


class IngestResponse(BaseModel):
    """Response after document ingestion."""
    status: str = Field(..., description="success or error")
    collection_name: str
    document_count: int = 0
    chunk_count: int = 0
    message: str = ""


# ── Query ──

class Source(BaseModel):
    """A single source document used in the answer."""
    content: str = Field(..., description="Snippet of source text")
    metadata: dict = Field(default_factory=dict)
    score: Optional[float] = None


class QueryRequest(BaseModel):
    """Request to query the RAG system."""
    question: str = Field(..., description="User question")
    collection_name: str = Field(default="default")
    force_rag: Optional[bool] = Field(
        default=None, description="Force RAG on/off, None = auto judge"
    )


class QueryResponse(BaseModel):
    """Response from the RAG system."""
    answer: str = Field(..., description="LLM answer")
    rag_used: bool = Field(default=False, description="Whether RAG was triggered")
    judge_reason: Optional[str] = Field(default="", description="RAG judge reason")
    sources: List[Source] = Field(default_factory=list)
    retrieval_count: int = 0
    collection_name: str = "default"


# ── Health ──

class HealthResponse(BaseModel):
    """Health check response."""
    status: str  # "healthy" | "degraded" | "unhealthy"
    components: dict = Field(default_factory=dict)
    version: str = "1.0.0"
