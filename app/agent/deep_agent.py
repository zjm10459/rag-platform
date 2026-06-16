"""DeepAgent 工厂 — 基于 create_deep_agent 构建带 RAG 工具的智能体。

Agent 配备以下工具：
- rag_retrieve_and_answer: 判断 → 检索 → 重排序 → 生成答案
- ingest_documents: 加载文件 → 分块 → 向量化 → 存入 ChromaDB

所有模型调用均通过 app.config.settings 支持自定义 base_url。

优先级: deepagents.create_deep_agent > langchain.agents.create_agent（自动回退）
"""

from typing import Any

from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from loguru import logger

# 优先使用 create_deep_agent，不可用时回退到 create_agent
try:
    from deepagents import create_deep_agent as _create_agent_base
    _AGENT_TYPE = "deepagents.create_deep_agent"
except ImportError:
    from langchain.agents import create_agent as _create_agent_base
    _AGENT_TYPE = "langchain.agents.create_agent（回退模式）"

from app.config import settings, get_model_kwargs
from app.agent.middleware import RetryMiddleware
from app.rag.pipeline import rag_pipeline
from app.rag.retriever import rag_retriever
from app.rag.judge import rag_judge

# ──────────────────────────────────────────────────────────────────────────────
# 工具定义
# ──────────────────────────────────────────────────────────────────────────────

@tool
def rag_retrieve_and_answer(query: str, collection_name: str = "default") -> str:
    """检索相关文档、重排序并生成带引用的答案。

    当用户提出可能需要从知识库中查询的问题时使用此工具。
    它会自动判断是否需要检索，检索并重排序最相关的文档，然后综合生成答案。

    参数：
        query: 用户的具体问题。
        collection_name: 要查询的向量存储集合名称。
    """
    # 第一步：判断是否需要 RAG
    needs_rag, judge_reason = rag_judge.judge(query)
    if not needs_rag:
        logger.info(f"RAG 判断器跳过检索: {judge_reason}")
        return (
            f"[RAG 判断: 不需要] {judge_reason}\n"
            "该问题不需要文档检索，请根据你的通用知识直接回答。"
        )

    # 第二步：检索 + 重排序
    context, sources = rag_retriever.retrieve_as_context(query, collection_name)
    if not context:
        return "知识库中未找到相关文档。"

    # 第三步：格式化来源信息
    source_text = "\n".join(
        f"- [{i+1}] {s['content'][:200]} (相关度={s.get('score', 'N/A')})"
        for i, s in enumerate(sources)
    )

    # 第四步：返回上下文供主 Agent 综合生成答案
    return (
        f"[RAG 判断: 需要 — {judge_reason}]\n\n"
        f"=== 检索到的上下文（共 {len(sources)} 篇文档） ===\n"
        f"{context}\n\n"
        f"=== 来源 ===\n{source_text}\n\n"
        "请基于以上上下文回答用户的问题，并在适用时标注来源。"
    )


@tool
def ingest_documents(file_paths: list[str], collection_name: str = "default") -> str:
    """将文档录入知识库以供后续检索。

    接收文件路径列表，加载并分块文件，生成向量嵌入，
    然后存入 ChromaDB 向量存储。

    参数：
        file_paths: 要录入的文件绝对路径列表（支持 txt/pdf/markdown 等）。
        collection_name: 要存入的集合名称。
    """
    result = rag_pipeline.ingest_documents(file_paths, collection_name)

    if result["document_count"] == 0:
        return "没有成功录入任何文档，请检查文件路径。"

    return (
        f"成功录入 {result['document_count']} 个文档 "
        f"→ {result['chunk_count']} 个文本块，"
        f"存入集合 '{result['collection_name']}'。"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Agent 工厂
# ──────────────────────────────────────────────────────────────────────────────

class RAGAgent:
    """封装了 create_deep_agent 的 RAG 智能体。

    使用 LangChain 的 create_deep_agent 构建，具备：
    - 虚拟文件系统中间件（上下文工程）
    - 任务规划中间件（TodoListMiddleware）
    - 对话摘要中间件（SummarizationMiddleware）
    - 自定义轮询重试中间件（RetryMiddleware）
    - RAG 检索与文档录入工具
    """

    def __init__(self):
        model_kwargs = get_model_kwargs()
        self._model = ChatOpenAI(**model_kwargs, temperature=0)
        self._checkpointer = InMemorySaver()

        self._agent = _create_agent_base(
            model=self._model,
            tools=[rag_retrieve_and_answer, ingest_documents],
            checkpointer=self._checkpointer,
            system_prompt=settings.AGENT_SYSTEM_PROMPT,
            middleware=[RetryMiddleware()],
        )
        logger.info(f"RAG DeepAgent 已初始化 ({_AGENT_TYPE})")

    def invoke(self, question: str, collection_name: str = "default") -> dict[str, Any]:
        """同步调用 Agent 处理用户问题。

        返回值字典包含以下键：
            answer, rag_used, judge_reason, sources, retrieval_count
        """
        config = {"configurable": {"thread_id": f"rag-{collection_name}"}}

        result = self._agent.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=(
                            f"[集合: {collection_name}]\n"
                            f"问题: {question}\n\n"
                            "如果需要从知识库中查询信息，请使用 rag_retrieve_and_answer 工具。"
                            "否则请直接回答。"
                        )
                    )
                ]
            },
            config=config,
        )

        # 提取最终的 AI 回复
        messages = result.get("messages", [])
        answer = ""
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                answer = msg.content
                break

        # 从回复中解析元数据（由 rag_retrieve_and_answer 嵌入）
        rag_used = "[RAG 判断: 需要" in answer
        judge_reason = ""
        if "[RAG 判断:" in answer:
            lines = answer.split("\n", 3)
            if rag_used and len(lines) >= 2:
                judge_reason = lines[1].strip()
            elif not rag_used:
                judge_reason = lines[0].split("—", 1)[-1].strip() if "—" in lines[0] else ""

        # 统计来源数量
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
        """异步调用 Agent 处理用户问题。"""
        config = {"configurable": {"thread_id": f"rag-{collection_name}"}}

        result = await self._agent.ainvoke(
            {
                "messages": [
                    HumanMessage(
                        content=(
                            f"[集合: {collection_name}]\n"
                            f"问题: {question}"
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

        rag_used = "[RAG 判断: 需要" in answer
        retrieval_count = answer.count("- [") if rag_used else 0

        return {
            "answer": answer,
            "rag_used": rag_used,
            "judge_reason": "",
            "sources": [],
            "retrieval_count": retrieval_count,
            "collection_name": collection_name,
        }


# 全局单例
rag_agent = RAGAgent()
