"""RetryMiddleware for DeepAgent — exponential-backoff retry on tool-call failures.

Injects retry logic into every tool call via wrap_tool_call.
"""

import asyncio
import time
import random
from typing import Any

from langchain.agents.middleware import wrap_tool_call, AgentMiddleware
from loguru import logger

from app.config import settings


class RetryMiddleware(AgentMiddleware):
    """Retry tool calls with exponential backoff + jitter.

    Config (from app.config.settings):
        - RETRY_MAX_ATTEMPTS (default 3)
        - RETRY_BACKOFF_BASE  (default 2.0) → delay = base^attempt seconds
        - RETRY_MAX_DELAY     (default 60.0) → cap
    """

    def __init__(
        self,
        max_retries: int | None = None,
        backoff_base: float | None = None,
        max_delay: float | None = None,
    ):
        super().__init__()
        self.max_retries = max_retries if max_retries is not None else settings.RETRY_MAX_ATTEMPTS
        self.backoff_base = backoff_base if backoff_base is not None else settings.RETRY_BACKOFF_BASE
        self.max_delay = max_delay if max_delay is not None else settings.RETRY_MAX_DELAY

    def _compute_delay(self, attempt: int) -> float:
        """Exponential backoff + jitter."""
        delay = self.backoff_base ** attempt
        delay = min(delay, self.max_delay)
        jitter = random.uniform(0, delay * 0.3)
        return delay + jitter

    def before_agent(self, state: dict, runtime: Any) -> dict | None:
        """Inject retry count into state."""
        state["_retry_counts"] = {}
        return None  # state mutated in place via dict key

    def wrap_tool_call(
        self,
        request: Any,
        handler: callable,
    ) -> Any:
        """Wrap every tool call with retry logic."""
        tool_name = getattr(request, "name", "unknown")

        for attempt in range(1, self.max_retries + 1):
            try:
                start_time = time.monotonic()
                result = handler(request)
                elapsed = time.monotonic() - start_time
                if attempt > 1:
                    logger.info(
                        f"[Retry] Tool '{tool_name}' succeeded on attempt #{attempt} "
                        f"({elapsed:.2f}s)"
                    )
                return result

            except Exception as exc:
                if attempt < self.max_retries:
                    delay = self._compute_delay(attempt)
                    logger.warning(
                        f"[Retry] Tool '{tool_name}' failed on attempt #{attempt}/"
                        f"{self.max_retries}: {exc}. Retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
                else:
                    logger.error(
                        f"[Retry] Tool '{tool_name}' exhausted all "
                        f"{self.max_retries} attempts. Last error: {exc}"
                    )
                    raise
