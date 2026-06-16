"""LlamaIndex ingestion pipeline — document loading, splitting, embedding, and
vector-store persistence.

Integrates with ChromaDB for persistent storage and supports custom embedding
base_url via the app config.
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
    """Build embedding model with custom base_url support."""
    kwargs = {"model_name": settings.EMBED_MODEL}
    if settings.EMBED_API_KEY:
        kwargs["api_key"] = settings.EMBED_API_KEY
    if settings.EMBED_BASE_URL:
        kwargs["openai_api_base"] = settings.EMBED_BASE_URL
    return OpenAIEmbedding(**kwargs)


class RAGPipeline:
    """LlamaIndex-based document ingestion pipeline.

    Flow: files → SimpleDirectoryReader → SentenceSplitter → Embeddings → ChromaDB
    """

    def __init__(self):
        self._embed_model = _build_embedding()
        LlamaSettings.embed_model = self._embed_model

    def _get_or_create_collection(
        self, collection_name: str
    ) -> chromadb.Collection:
        """Get or create a ChromaDB collection."""
        os.makedirs(settings.VECTOR_STORE_PATH, exist_ok=True)
        client = chromadb.PersistentClient(path=settings.VECTOR_STORE_PATH)
        return client.get_or_create_collection(collection_name)

    def ingest_documents(
        self,
        file_paths: List[str],
        collection_name: str = "default",
    ) -> dict:
        """Ingest documents from files into the vector store.

        Args:
            file_paths: List of absolute file paths.
            collection_name: Target collection name.

        Returns:
            dict with document_count, chunk_count, collection_name.
        """
        logger.info(
            f"Ingesting {len(file_paths)} files into collection '{collection_name}'"
        )

        # 1. Load documents from files
        documents: List[Document] = []
        for fp in file_paths:
            path = Path(fp)
            if not path.exists():
                logger.warning(f"File not found, skipping: {fp}")
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                documents.append(
                    Document(text=text, metadata={"source": str(path.resolve())})
                )
                logger.debug(f"Loaded: {path.name}")
            except Exception as e:
                logger.error(f"Failed to load {fp}: {e}")

        if not documents:
            logger.warning("No valid documents to ingest")
            return {"document_count": 0, "chunk_count": 0, "collection_name": collection_name}

        # 2. Build ingestion pipeline with SentenceSplitter
        pipeline = IngestionPipeline(
            transformations=[
                SentenceSplitter(
                    chunk_size=settings.CHUNK_SIZE,
                    chunk_overlap=settings.CHUNK_OVERLAP,
                ),
                self._embed_model,
            ],
        )

        # 3. Run pipeline → chunked + embedded nodes
        nodes = pipeline.run(documents=documents)
        logger.info(f"Pipeline produced {len(nodes)} nodes")

        # 4. Persist to ChromaDB
        chroma_collection = self._get_or_create_collection(collection_name)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        VectorStoreIndex(
            nodes=nodes,
            storage_context=storage_context,
            embed_model=self._embed_model,
        )

        logger.info(
            f"Ingestion complete: {len(documents)} docs → {len(nodes)} chunks "
            f"in collection '{collection_name}'"
        )

        return {
            "document_count": len(documents),
            "chunk_count": len(nodes),
            "collection_name": collection_name,
        }

    def get_index(self, collection_name: str = "default") -> VectorStoreIndex:
        """Load an existing vector store index by collection name."""
        chroma_collection = self._get_or_create_collection(collection_name)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        return VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=self._embed_model,
        )


# Singleton
rag_pipeline = RAGPipeline()
