"""RAG Retriever with API-based re-ranking — no local PyTorch needed.

Re-ranking is done by a small LLM via API with structured output.
All model calls support custom base_url.
"""

from typing import List

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import NodeWithScore
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from loguru import logger

from app.config import settings
from app.rag.pipeline import rag_pipeline


class RankedDoc(BaseModel):
    """A single re-ranked document with relevance score."""
    index: int = Field(description="Original position (0-based)")
    score: float = Field(description="Relevance score 0.0-1.0")


class RerankResult(BaseModel):
    """Structured reranking output."""
    ranked: list[RankedDoc] = Field(description="Documents ordered by relevance, best first")


RERANK_PROMPT = """You are a document relevance judge. Given a user query and {n} candidate documents,
score each document's relevance to the query on a scale of 0.0 (irrelevant) to 1.0 (perfect match).

Rank them from most relevant to least relevant. Only include documents with score > 0.1.

Query: {query}

Documents:
{documents}"""


class RAGRetriever:
    """Retrieves top-K documents and re-ranks them via API-based LLM."""

    def __init__(self):
        self._rerank_model = self._build_rerank_model()

    def _build_rerank_model(self) -> ChatOpenAI:
        """Build a small LLM for API-based re-ranking."""
        base_url = settings.RERANK_BASE_URL or settings.SMALL_LLM_BASE_URL or settings.LLM_BASE_URL
        api_key = settings.RERANK_API_KEY or settings.SMALL_LLM_API_KEY or settings.LLM_API_KEY
        model = settings.RERANK_MODEL or settings.SMALL_LLM_MODEL

        return ChatOpenAI(
            model=model,
            openai_api_key=api_key,
            openai_api_base=base_url,
            temperature=0,
        )

    def _rerank_with_llm(self, query: str, nodes: List[NodeWithScore]) -> List[NodeWithScore]:
        """Use a small LLM to re-rank documents by relevance."""
        if len(nodes) <= 1:
            return nodes

        # Build document list
        docs_text = []
        for i, node in enumerate(nodes):
            text = node.text if hasattr(node, "text") else str(node)
            docs_text.append(f"[{i}]: {text[:300]}")

        docs_str = "\n\n".join(docs_text)
        prompt = RERANK_PROMPT.format(n=len(nodes), query=query, documents=docs_str)

        try:
            structured = self._rerank_model.with_structured_output(RerankResult)
            result: RerankResult = structured.invoke(prompt)

            # Reorder nodes according to LLM ranking
            ranked = []
            for rd in result.ranked:
                if rd.index < len(nodes):
                    node = nodes[rd.index]
                    node.score = rd.score
                    ranked.append(node)

            logger.info(f"API rerank: {len(nodes)} → {len(ranked)} nodes")
            return ranked[:settings.RERANK_TOP_N]

        except Exception as e:
            logger.warning(f"API rerank failed, returning top-K as-is: {e}")
            return nodes[:settings.RERANK_TOP_N]

    def retrieve(
        self,
        query: str,
        collection_name: str = "default",
    ) -> List[NodeWithScore]:
        """Retrieve and re-rank relevant documents.

        Steps:
        1. Load vector store index for the collection
        2. Retrieve top-K via similarity search
        3. Re-rank via API-based LLM
        4. Return re-ranked nodes with scores
        """
        logger.info(
            f"Retrieving for query (collection='{collection_name}'): {query[:100]}..."
        )

        index: VectorStoreIndex = rag_pipeline.get_index(collection_name)
        retriever = index.as_retriever(similarity_top_k=settings.RAG_TOP_K)

        # Retrieve initial candidates
        nodes = retriever.retrieve(query)
        logger.debug(f"Initial retrieval: {len(nodes)} nodes")

        # API-based re-rank
        reranked = self._rerank_with_llm(query, nodes)

        return reranked

    def retrieve_as_context(
        self,
        query: str,
        collection_name: str = "default",
    ) -> tuple[str, list[dict]]:
        """Retrieve and format as context string + source list.

        Returns:
            tuple of (context_string, sources_list)
        """
        nodes = self.retrieve(query, collection_name)

        contexts = []
        sources = []
        for node in nodes:
            score = node.score if hasattr(node, "score") else None
            text = node.text if hasattr(node, "text") else str(node)
            meta = node.metadata if hasattr(node, "metadata") else {}

            contexts.append(text)
            sources.append({
                "content": text[:500],
                "metadata": meta,
                "score": score,
            })

        context_str = "\n\n---\n\n".join(contexts)
        return context_str, sources


# Singleton
rag_retriever = RAGRetriever()
