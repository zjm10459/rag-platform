"""LlamaIndex 文档摄入管线 — 文档加载、分块、向量化与 ChromaDB 持久化。

集成 ChromaDB 持久化存储，所有模型通过 API 调用，无需本地 GPU。
"""

import os
from pathlib import Path
from typing import List

from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    Settings as LlamaSettings,
)
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from loguru import logger
import chromadb

from app.config import settings


def _build_embedding():
    """构建嵌入模型（API 调用，支持自定义 base_url）。"""
    kwargs = {"model_name": settings.EMBED_MODEL}
    if settings.EMBED_API_KEY:
        kwargs["api_key"] = settings.EMBED_API_KEY
    if settings.EMBED_BASE_URL:
        kwargs["openai_api_base"] = settings.EMBED_BASE_URL
    return OpenAIEmbedding(**kwargs)


class RAGPipeline:
    """基于 LlamaIndex 的文档摄入管线。

    流程：文件 → SentenceSplitter（分块） → Embeddings（向量化） → ChromaDB（持久化）
    """

    def __init__(self):
        self._embed_model = _build_embedding()
        LlamaSettings.embed_model = self._embed_model

    def _get_or_create_collection(
        self, collection_name: str
    ) -> chromadb.Collection:
        """获取或创建 ChromaDB 集合。"""
        os.makedirs(settings.VECTOR_STORE_PATH, exist_ok=True)
        client = chromadb.PersistentClient(path=settings.VECTOR_STORE_PATH)
        return client.get_or_create_collection(collection_name)

    def ingest_documents(
        self,
        file_paths: List[str],
        collection_name: str = "default",
    ) -> dict:
        """将文件录入向量存储。

        参数：
            file_paths: 文件绝对路径列表。
            collection_name: 目标集合名称。

        返回：
            dict: 包含 document_count（文档数）、chunk_count（分块数）、collection_name。
        """
        logger.info(
            f"正在录入 {len(file_paths)} 个文件至集合 '{collection_name}'"
        )

        # 第一步：加载文档
        documents: List[Document] = []
        for fp in file_paths:
            path = Path(fp)
            if not path.exists():
                logger.warning(f"文件不存在，跳过: {fp}")
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                documents.append(
                    Document(text=text, metadata={"source": str(path.resolve())})
                )
                logger.debug(f"已加载: {path.name}")
            except Exception as e:
                logger.error(f"加载失败 {fp}: {e}")

        if not documents:
            logger.warning("没有有效的文档可供录入")
            return {"document_count": 0, "chunk_count": 0, "collection_name": collection_name}

        # 第二步：构建摄入管线（分块 + 向量化）
        pipeline = IngestionPipeline(
            transformations=[
                SentenceSplitter(
                    chunk_size=settings.CHUNK_SIZE,
                    chunk_overlap=settings.CHUNK_OVERLAP,
                ),
                self._embed_model,
            ],
        )

        # 第三步：执行管线 → 分块并向量化
        nodes = pipeline.run(documents=documents)
        logger.info(f"管线产出 {len(nodes)} 个节点")

        # 第四步：存入 ChromaDB
        chroma_collection = self._get_or_create_collection(collection_name)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        VectorStoreIndex(
            nodes=nodes,
            storage_context=storage_context,
            embed_model=self._embed_model,
        )

        logger.info(
            f"录入完成: {len(documents)} 个文档 → {len(nodes)} 个分块 "
            f"→ 集合 '{collection_name}'"
        )

        return {
            "document_count": len(documents),
            "chunk_count": len(nodes),
            "collection_name": collection_name,
        }

    def get_index(self, collection_name: str = "default") -> VectorStoreIndex:
        """按集合名称加载已有的向量存储索引。"""
        chroma_collection = self._get_or_create_collection(collection_name)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        return VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=self._embed_model,
        )


# 全局单例
rag_pipeline = RAGPipeline()
