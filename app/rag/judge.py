"""RAG Judge — small-model gate to decide whether retrieval is needed.

Uses a fast & cheap model to answer "is this a RAG question?" before firing
the full (expensive) retrieval pipeline.

The small model's base_url can differ from the main model's — set
SMALL_LLM_BASE_URL / SMALL_LLM_MODEL to configure.
"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from loguru import logger

from app.config import settings

# Prompt for the judge
JUDGE_SYSTEM_PROMPT = """You are a query classifier. Determine whether the user's question
requires searching through a knowledge base (documents, PDFs, internal data).

Reply with ONLY one word on the first line: YES or NO.
On the second line, give a brief (≤10 words) reason.

Rules:
- YES: factual lookup, data retrieval, document-specific, "what does the doc say about X"
- NO:  casual chat, general knowledge, opinions, greetings, code generation unrelated to stored docs"""

JUDGE_USER_TEMPLATE = "Question: {question}"


class RAGJudge:
    """Determines whether a query should trigger RAG."""

    def __init__(self):
        _base = settings.SMALL_LLM_BASE_URL or settings.LLM_BASE_URL
        _key = settings.SMALL_LLM_API_KEY or settings.LLM_API_KEY
        _model = settings.SMALL_LLM_MODEL

        self._model = ChatOpenAI(
            model=_model,
            openai_api_key=_key,
            openai_api_base=_base,
            temperature=0,  # deterministic
        )
        self._prompt = ChatPromptTemplate.from_messages([
            ("system", JUDGE_SYSTEM_PROMPT),
            ("human", JUDGE_USER_TEMPLATE),
        ])
        self._chain = self._prompt | self._model

    def judge(self, question: str) -> tuple[bool, str]:
        """Decide if RAG is needed.

        Args:
            question: User's query.

        Returns:
            (needs_rag: bool, reason: str)
        """
        logger.debug(f"RAG Judge evaluating: {question[:100]}...")
        response = self._chain.invoke({"question": question})
        text = response.content.strip()

        # Parse: first line = YES/NO, second line = reason
        lines = text.split("\n", 1)
        decision = lines[0].strip().upper()
        reason = lines[1].strip() if len(lines) > 1 else ""

        needs_rag = "YES" in decision
        logger.info(f"RAG Judge → {decision}: {reason}")
        return needs_rag, reason


# Singleton
rag_judge = RAGJudge()
