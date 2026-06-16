"""RAG 检索器 — 基于 API 的重排序，零本地模型依赖。

重排序由小模型通过 API 调用完成，所有模型调用均支持自定义 base_url。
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
    """单个重排序文档及其相关度分数。"""
    index: int = Field(description="原始位置（从 0 开始）")
    score: float = Field(description="相关度分数 0.0-1.0")


class RerankResult(BaseModel):
    """结构化重排序输出。"""
    ranked: list[RankedDoc] = Field(description="按相关度从高到低排序的文档列表")


RERANK_PROMPT = """你是一个文档相关性评判专家。给定用户查询和 {n} 篇候选文档，
请对每篇文档与查询的相关度打分（0.0 = 完全不相关，1.0 = 完全匹配）。

按相关度从高到低排序，只保留分数 > 0.1 的文档。

查询：{query}

候选文档：
{documents}"""


class RAGRetriever:
    """检索 top-K 文档并通过 API 重排序。

    流程：向量检索 → API 小模型重排序 → 返回 Top-N
    """

    def __init__(self):
        self._rerank_model = self._build_rerank_model()

    def _build_rerank_model(self) -> ChatOpenAI:
        """构建用于 API 重排序的小模型。

        API 端点优先级: RERANK_BASE_URL > SMALL_LLM_BASE_URL > LLM_BASE_URL
        """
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
        """用小模型通过 API 对文档按相关度重新排序。"""
        if len(nodes) <= 1:
            return nodes

        # 构建候选文档列表
        docs_text = []
        for i, node in enumerate(nodes):
            text = node.text if hasattr(node, "text") else str(node)
            docs_text.append(f"[{i}]: {text[:300]}")

        docs_str = "\n\n".join(docs_text)
        prompt = RERANK_PROMPT.format(n=len(nodes), query=query, documents=docs_str)

        try:
            structured = self._rerank_model.with_structured_output(RerankResult)
            result: RerankResult = structured.invoke(prompt)

            # 按 LLM 评分重新排序
            ranked = []
            for rd in result.ranked:
                if rd.index < len(nodes):
                    node = nodes[rd.index]
                    node.score = rd.score
                    ranked.append(node)

            logger.info(f"API 重排序: {len(nodes)} → {len(ranked)} 篇")
            return ranked[:settings.RERANK_TOP_N]

        except Exception as e:
            logger.warning(f"API 重排序失败，回退到原始排序: {e}")
            return nodes[:settings.RERANK_TOP_N]

    def retrieve(
        self,
        query: str,
        collection_name: str = "default",
    ) -> List[NodeWithScore]:
        """检索并重排序相关文档。

        步骤：
        1. 加载目标集合的向量存储索引
        2. 通过相似度检索 top-K 候选文档
        3. 通过 API 小模型重排序
        4. 返回带分数的 Top-N 文档
        """
        logger.info(
            f"检索中 (集合='{collection_name}'): {query[:100]}..."
        )

        index: VectorStoreIndex = rag_pipeline.get_index(collection_name)
        retriever = index.as_retriever(similarity_top_k=settings.RAG_TOP_K)

        # 初始检索
        nodes = retriever.retrieve(query)
        logger.debug(f"初始检索: {len(nodes)} 篇")

        # API 重排序
        reranked = self._rerank_with_llm(query, nodes)

        return reranked

    def retrieve_as_context(
        self,
        query: str,
        collection_name: str = "default",
    ) -> tuple[str, list[dict]]:
        """检索并将结果格式化为上下文字符串 + 来源列表。

        返回：
            tuple: (上下文字符串, 来源信息列表)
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


# 全局单例
rag_retriever = RAGRetriever()
