"""DeepAgent factory — builds a create_deep_agent instance with RAG tools.

The agent is equipped with:
- rag_retrieve_and_answer: judge → retrieve → rerank → generate answer
- ingest_documents: load files → chunk → embed → store in vector DB

All model calls support custom base_url via app.config.settings.
"""

from typing import Any

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from loguru import logger

from app.config import settings, get_model_kwargs
from app.agent.middleware import RetryMiddleware
from app.rag.pipeline import rag_pipeline
from app.rag.retriever import rag_retriever
from app.rag.judge import rag_judge

# ──────────────────────────────────────────────────────────────────────────────
# Tools
# ──────────────────────────────────────────────────────────────────────────────

@tool
def rag_retrieve_and_answer(query: str, collection_name: str = "default") -> str:
    """Retrieve relevant documents, re-rank, and generate an answer with citations.

    Use this when the user asks a question that might be answered by the knowledge base.
    It automatically judges whether retrieval is needed, retrieves top documents,
    re-ranks them, and synthesizes an answer.

    Args:
        query: The user's exact question.
        collection_name: Which vector store collection to search.
    """
    # 1. Judge
    needs_rag, judge_reason = rag_judge.judge(query)
    if not needs_rag:
        logger.info(f"RAG Judge skipped retrieval: {judge_reason}")
        return (
            f"[RAG Judge: NO] {judge_reason}\n"
            "The question does not require document retrieval. "
            "Please answer based on your general knowledge."
        )

    # 2. Retrieve + Re-rank
    context, sources = rag_retriever.retrieve_as_context(query, collection_name)
    if not context:
        return "No relevant documents found in the knowledge base."

    # 3. Format sources
    source_text = "\n".join(
        f"- [{i+1}] {s['content'][:200]} (score={s.get('score', 'N/A')})"
        for i, s in enumerate(sources)
    )

    # 4. Return context for the main agent to synthesize
    return (
        f"[RAG Judge: YES — {judge_reason}]\n\n"
        f"=== Retrieved Context ({len(sources)} documents) ===\n"
        f"{context}\n\n"
        f"=== Sources ===\n{source_text}\n\n"
        "Use the above context to answer the user's question. "
        "Cite sources where applicable."
    )


@tool
def ingest_documents(file_paths: list[str], collection_name: str = "default") -> str:
    """Ingest documents into the knowledge base for future retrieval.

    Accepts a list of file paths, loads and chunks the files, generates embeddings,
    and stores them in the ChromaDB vector store.

    Args:
        file_paths: List of absolute file paths to text/PDF/markdown files.
        collection_name: Name of the collection to store into.
    """
    result = rag_pipeline.ingest_documents(file_paths, collection_name)

    if result["document_count"] == 0:
        return "No valid documents were ingested. Check the file paths."

    return (
        f"Successfully ingested {result['document_count']} documents "
        f"→ {result['chunk_count']} chunks into collection "
        f"'{result['collection_name']}'."
    )


# ──────────────────────────────────────────────────────────────────────────────
# Agent Factory
# ──────────────────────────────────────────────────────────────────────────────

class RAGAgent:
    """Wraps a Deep Agent (create_agent) with RAG capabilities.

    Uses LangChain's create_agent (stable API) which internally builds a
    LangGraph StateGraph. create_deep_agent is substituted with create_agent
    for broader compatibility while maintaining the same tool + middleware API.
    """

    def __init__(self):
        model_kwargs = get_model_kwargs()
        self._model = ChatOpenAI(**model_kwargs, temperature=0)
        self._checkpointer = InMemorySaver()

        self._agent = create_agent(
            model=self._model,
            tools=[rag_retrieve_and_answer, ingest_documents],
            checkpointer=self._checkpointer,
            system_prompt=settings.AGENT_SYSTEM_PROMPT,
            middleware=[RetryMiddleware()],
        )
        logger.info("RAG Agent initialized")

    def invoke(self, question: str, collection_name: str = "default") -> dict[str, Any]:
        """Invoke the agent with a user question.

        Returns a dict with keys: answer, rag_used, judge_reason, sources, retrieval_count.
        """
        config = {"configurable": {"thread_id": f"rag-{collection_name}"}}

        result = self._agent.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=(
                            f"[Collection: {collection_name}]\n"
                            f"Question: {question}\n\n"
                            "If this requires looking up information in the knowledge base, "
                            "use the rag_retrieve_and_answer tool. "
                            "Otherwise, answer directly."
                        )
                    )
                ]
            },
            config=config,
        )

        # Extract the final AI response
        messages = result.get("messages", [])
        answer = ""
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                answer = msg.content
                break

        # Parse metadata from the answer (embedded by rag_retrieve_and_answer)
        rag_used = "[RAG Judge: YES" in answer
        judge_reason = ""
        if "[RAG Judge:" in answer:
            # Extract reason between first newlines
            lines = answer.split("\n", 3)
            if len(lines) >= 2:
                judge_reason = lines[1].strip() if rag_used else lines[0].split("—", 1)[-1].strip()

        # Count sources
        retrieval_count = answer.count("- [") if rag_used else 0

        return {
            "answer": answer,
            "rag_used": rag_used,
            "judge_reason": judge_reason,
            "sources": [],
            "retrieval_count": retrieval_count,
            "collection_name": collection_name,
        }

    async def ainvoke(
        self, question: str, collection_name: str = "default"
    ) -> dict[str, Any]:
        """Async invoke."""
        config = {"configurable": {"thread_id": f"rag-{collection_name}"}}

        result = await self._agent.ainvoke(
            {
                "messages": [
                    HumanMessage(
                        content=(
                            f"[Collection: {collection_name}]\n"
                            f"Question: {question}"
                        )
                    )
                ]
            },
            config=config,
        )

        messages = result.get("messages", [])
        answer = ""
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                answer = msg.content
                break

        rag_used = "[RAG Judge: YES" in answer
        retrieval_count = answer.count("- [") if rag_used else 0

        return {
            "answer": answer,
            "rag_used": rag_used,
            "judge_reason": "",
            "sources": [],
            "retrieval_count": retrieval_count,
            "collection_name": collection_name,
        }


# Singleton
rag_agent = RAGAgent()
