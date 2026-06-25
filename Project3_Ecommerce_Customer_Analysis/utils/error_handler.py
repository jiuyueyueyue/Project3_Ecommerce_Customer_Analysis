"""
error_handler.py
================
异常处理装饰器 —— 统一函数执行错误捕获与降级。

使用场景：
    - API 调用超时/网络异常 → 自动重试 + 降级返回
    - 文件 I/O 异常 → 记录日志 + 抛清晰错误
    - Agent 执行异常 → 记录上下文 + 安全返回 None
"""
import functools
import time
from typing import Any, Callable, Optional, Type, Union

from utils.logger import get_logger

logger = get_logger(__name__)


def safe_execute(
    default_return: Any = None,
    log_context: str = "",
    reraise: bool = False,
) -> Callable:
    """装饰器：安全执行函数，捕获异常并返回默认值。

    适用于：数据处理、文件 I/O、非关键流程。

    Args:
        default_return: 异常时的默认返回值
        log_context:    日志上下文描述
        reraise:        是否重新抛出异常（True=抛出, False=返回默认值）

    Example:
        @safe_execute(default_return=[], log_context="加载FAQ数据")
        def load_faq_data(path: str) -> list:
            ...
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            ctx = log_context or func.__name__
            try:
                return func(*args, **kwargs)
            except Exception as e:
                logger.error(
                    "[%s] %s 执行异常: %s", ctx, func.__name__, e, exc_info=True
                )
                if reraise:
                    raise
                return default_return

        return wrapper

    return decorator


def api_error_handler(
    max_retries: int = 2,
    retry_delay: float = 1.0,
    fallback_return: Any = None,
) -> Callable:
    """装饰器：API 调用自动重试 + 降级。

    适用于：LLM API、外部 HTTP 接口调用。

    Args:
        max_retries:    最大重试次数
        retry_delay:    重试间隔（秒）
        fallback_return: 全部重试失败后的降级返回值

    Example:
        @api_error_handler(max_retries=3, fallback_return="服务繁忙，请稍后重试")
        def call_llm_api(prompt: str) -> str:
            ...
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_error: Optional[Exception] = None

            for attempt in range(1, max_retries + 2):  # 1 + N retries
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_error = e
                    if attempt <= max_retries:
                        logger.warning(
                            "[%s] 第 %d/%d 次调用失败，%.1fs 后重试: %s",
                            func.__name__,
                            attempt,
                            max_retries + 1,
                            retry_delay,
                            e,
                        )
                        time.sleep(retry_delay)
                    else:
                        logger.error(
                            "[%s] 全部 %d 次重试失败: %s",
                            func.__name__,
                            max_retries + 1,
                            e,
                            exc_info=True,
                        )

            return fallback_return

        return wrapper

    return decorator
