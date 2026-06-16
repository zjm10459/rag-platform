"""RAG 判断器 — 用小型快速模型判断是否需要触发检索。

在启动昂贵的完整 RAG 管线之前，先用小模型做一次"预判"：
- YES → 触发检索 + 重排序 + 生成
- NO  → 直接回答，跳过检索
"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from loguru import logger

from app.config import settings

# 判断器系统提示词
JUDGE_SYSTEM_PROMPT = """你是一个查询分类器。判断用户的问题是否需要从知识库（文档、PDF、内部数据）中检索。

第一行只回复一个词：需要 或 不需要。
第二行给出简短理由（≤10 个字）。

判断规则：
- 需要：事实查询、数据检索、文档特定内容、"文档里怎么说的"、"查一下 XXX 相关的"
- 不需要：闲聊、寒暄、通用常识、观点询问、不涉及存储文档的代码生成"""

JUDGE_USER_TEMPLATE = "问题：{question}"


class RAGJudge:
    """判断用户查询是否应触发 RAG 检索管线。

    使用小模型（默认 gpt-5-nano）快速做出决定，
    API 端点可通过 SMALL_LLM_BASE_URL 自定义。
    """

    def __init__(self):
        _base = settings.SMALL_LLM_BASE_URL or settings.LLM_BASE_URL
        _key = settings.SMALL_LLM_API_KEY or settings.LLM_API_KEY
        _model = settings.SMALL_LLM_MODEL

        self._model = ChatOpenAI(
            model=_model,
            openai_api_key=_key,
            openai_api_base=_base,
            temperature=0,  # 确定性输出，保证判断一致
        )
        self._prompt = ChatPromptTemplate.from_messages([
            ("system", JUDGE_SYSTEM_PROMPT),
            ("human", JUDGE_USER_TEMPLATE),
        ])
        self._chain = self._prompt | self._model

    def judge(self, question: str) -> tuple[bool, str]:
        """判断是否需要 RAG 检索。

        参数：
            question: 用户问题。

        返回：
            (需要检索: bool, 判断理由: str)
        """
        logger.debug(f"RAG 判断器评估: {question[:100]}...")
        response = self._chain.invoke({"question": question})
        text = response.content.strip()

        # 解析结果：第一行 = 需要/不需要，第二行 = 理由
        lines = text.split("\n", 1)
        decision = lines[0].strip()
        reason = lines[1].strip() if len(lines) > 1 else ""

        needs_rag = "需要" in decision
        logger.info(f"RAG 判断器 → {'需要' if needs_rag else '不需要'}: {reason}")
        return needs_rag, reason


# 全局单例
rag_judge = RAGJudge()
