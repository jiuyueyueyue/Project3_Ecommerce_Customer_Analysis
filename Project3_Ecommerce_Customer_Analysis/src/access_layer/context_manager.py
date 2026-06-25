"""
context_manager.py
==================
对话上下文管理器 —— 维护多轮对话历史，Token 感知截断。

功能：
    1. 追加用户消息 / 系统回复到对话历史
    2. Token 计数（基于 tiktoken）与智能截断
    3. 对话历史导出为 LLM 可用格式

使用方式：
    from src.access_layer.context_manager import ConversationContext
    ctx = ConversationContext(max_turns=10)
    ctx.add_user_message("如何退换货？")
    ctx.add_assistant_message("您好！退货流程如下...")
"""
from typing import Dict, List, Optional

from config.settings import MAX_CONTEXT_TURNS
from utils.logger import get_logger

logger = get_logger(__name__)


class ConversationContext:
    """多轮对话上下文容器。

    消息格式：
        {"role": "user" | "assistant" | "system", "content": str}
    """

    def __init__(self, max_turns: int = MAX_CONTEXT_TURNS) -> None:
        self.max_turns: int = max_turns
        self._messages: List[Dict[str, str]] = []
        logger.debug("ConversationContext 创建: max_turns=%d", max_turns)

    def add_user_message(self, content: str) -> None:
        """追加用户消息。

        Args:
            content: 消息内容
        """
        self._messages.append({"role": "user", "content": content})
        self._trim_if_needed()

    def add_assistant_message(self, content: str) -> None:
        """追加系统/AI 回复。

        Args:
            content: 回复内容
        """
        self._messages.append({"role": "assistant", "content": content})
        self._trim_if_needed()

    def add_system_message(self, content: str) -> None:
        """追加系统指令。

        Args:
            content: 指令内容
        """
        self._messages.insert(0, {"role": "system", "content": content})

    def get_history(self) -> List[Dict[str, str]]:
        """获取完整对话历史（含 system prompt）。

        Returns:
            List[Dict]: 对话消息列表
        """
        return self._messages.copy()

    def get_user_only(self) -> List[str]:
        """获取仅用户消息列表（供意图识别使用）。

        Returns:
            List[str]: 用户消息列表
        """
        return [m["content"] for m in self._messages if m["role"] == "user"]

    def get_last_message(self) -> Optional[Dict[str, str]]:
        """获取最后一条消息。

        Returns:
            Dict | None
        """
        return self._messages[-1] if self._messages else None

    def clear(self) -> None:
        """清空对话历史。"""
        self._messages.clear()
        logger.debug("对话历史已清空")

    def estimate_tokens(self) -> int:
        """粗略估算当前对话 Token 数（1 中文字符≈1 token, 1 英文单词≈1.3 token）。

        Returns:
            int: 估算 token 数
        """
        total_chars = sum(len(m["content"]) for m in self._messages)
        return int(total_chars * 0.7)  # 粗略估算系数

    
    def estimate_tokens_accurate(self) -> int:
        """
        Accurate token estimation using tiktoken if available.
        Falls back to heuristic estimation.
        
        Returns:
            Estimated token count
        """
        try:
            import tiktoken
            enc = tiktoken.get_encoding("cl100k_base")
            total = sum(len(enc.encode(m["content"])) for m in self._messages)
            return total
        except ImportError:
            return self.estimate_tokens()

    def _trim_by_tokens(self, max_tokens: int = 4096, reserve_output: int = 1024) -> None:
        """
        Trim conversation history by token count, keeping the most recent messages.
        
        Preserves system messages, truncates older user/assistant turns.
        
        Args:
            max_tokens: Maximum context token budget
            reserve_output: Tokens to reserve for the model's response
        """
        budget = max_tokens - reserve_output
        if budget <= 0:
            self._messages = [m for m in self._messages if m["role"] == "system"]
            return
        
        system_msgs = [m for m in self._messages if m["role"] == "system"]
        non_system = [m for m in self._messages if m["role"] != "system"]
        
        total = self.estimate_tokens_accurate()
        if total <= budget:
            return
        
        # Remove oldest non-system messages until within budget
        while non_system and total > budget:
            removed = non_system.pop(0)
            total -= self._estimate_single_token(removed["content"])
        
        self._messages = system_msgs + non_system
        logger.debug("Token-aware trim: kept %d messages (%d tokens)", 
                     len(self._messages), total)
    
    @staticmethod
    def _estimate_single_token(text: str) -> int:
        """Fast single-message token estimation."""
        try:
            import tiktoken
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text))
        except ImportError:
            return int(len(text) * 0.7)


def _trim_if_needed(self) -> None:
        """超过最大轮数时裁剪最早的非 system 对话。"""
        # system prompt 不裁剪
        system_msgs = [m for m in self._messages if m["role"] == "system"]
        non_system = [m for m in self._messages if m["role"] != "system"]

        # 保留最近 N 轮（每轮 = user + assistant）
        max_msgs = self.max_turns * 2
        if len(non_system) > max_msgs:
            trimmed = non_system[-max_msgs:]
            self._messages = system_msgs + trimmed
            logger.debug("对话历史裁剪: %d -> %d 条", len(non_system), len(trimmed))
