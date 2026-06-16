"""RetryMiddleware — 为 DeepAgent 工具调用提供指数退避重试。

通过 wrap_tool_call 钩子注入到每个工具调用中。
"""

import time
import random
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from loguru import logger

from app.config import settings


class RetryMiddleware(AgentMiddleware):
    """工具调用失败时自动重试，使用指数退避 + 随机抖动。

    配置项（来自 app.config.settings）：
        - RETRY_MAX_ATTEMPTS  （默认 3）    最大重试次数
        - RETRY_BACKOFF_BASE   （默认 2.0）   退避基数 delay = base^attempt 秒
        - RETRY_MAX_DELAY      （默认 60.0）  单次最大等待秒数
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
        """计算第 attempt 次重试的等待时间：指数退避 + 30% 随机抖动。"""
        delay = self.backoff_base ** attempt
        delay = min(delay, self.max_delay)
        jitter = random.uniform(0, delay * 0.3)
        return delay + jitter

    def before_agent(self, state: dict, runtime: Any) -> dict | None:
        """Agent 启动前注入重试计数器到状态中。"""
        state["_retry_counts"] = {}
        return None

    def wrap_tool_call(
        self,
        request: Any,
        handler: callable,
    ) -> Any:
        """包装每个工具调用，失败时自动重试。

        参数：
            request: 工具调用请求（含 name、args 等）。
            handler: 原始工具执行函数。

        返回：
            工具执行结果。

        异常：
            所有重试耗尽后抛出最后一次异常。
        """
        tool_name = getattr(request, "name", "unknown")

        for attempt in range(1, self.max_retries + 1):
            try:
                start_time = time.monotonic()
                result = handler(request)
                elapsed = time.monotonic() - start_time
                if attempt > 1:
                    logger.info(
                        f"[重试] 工具 '{tool_name}' 第 {attempt} 次尝试成功 "
                        f"({elapsed:.2f}s)"
                    )
                return result

            except Exception as exc:
                if attempt < self.max_retries:
                    delay = self._compute_delay(attempt)
                    logger.warning(
                        f"[重试] 工具 '{tool_name}' 第 {attempt}/{self.max_retries} "
                        f"次失败: {exc}。{delay:.1f}s 后重试..."
                    )
                    time.sleep(delay)
                else:
                    logger.error(
                        f"[重试] 工具 '{tool_name}' 已耗尽全部 "
                        f"{self.max_retries} 次重试。最后错误: {exc}"
                    )
                    raise
