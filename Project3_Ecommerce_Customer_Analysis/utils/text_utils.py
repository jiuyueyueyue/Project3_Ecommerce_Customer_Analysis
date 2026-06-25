"""
text_utils.py
=============
客服场景文本处理工具 —— 消息清洗、截断、归一化。

业务场景：
    - 用户消息预处理（去空格/特殊字符/敏感词过滤预留）
    - 对话上下文文本截断（防止超过 LLM token 限制）
    - FAQ 问题归一化（提高匹配准确率）
"""
import re
from typing import List, Optional

from config.settings import MAX_MESSAGE_LENGTH
from utils.logger import get_logger

logger = get_logger(__name__)


def clean_message(text: str, remove_emoji: bool = False) -> str:
    """清洗用户输入消息。

    处理项：
        1. 首尾空白去除
        2. 多余空白合并
        3. 可选：删除 emoji 表情符号

    Args:
        text:         原始消息文本
        remove_emoji: 是否移除 emoji

    Returns:
        str: 清洗后的文本
    """
    if not text or not isinstance(text, str):
        return ""

    # 首尾空白 + 合并中间空白
    cleaned = " ".join(text.strip().split())

    # emoji 移除（简单正则，仅覆盖常见 emoji 范围）
    if remove_emoji:
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"  # emoticons
            "\U0001F300-\U0001F5FF"  # symbols & pictographs
            "\U0001F680-\U0001F6FF"  # transport & map
            "\U0001F1E0-\U0001F1FF"  # flags
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "]+",
            flags=re.UNICODE,
        )
        cleaned = emoji_pattern.sub("", cleaned)

    return cleaned


def truncate_text(text: str, max_length: int = MAX_MESSAGE_LENGTH) -> str:
    """截断文本至指定最大长度。

    用于防止消息/上下文超过模型 token 限制。

    Args:
        text:       原始文本
        max_length: 最大字符数

    Returns:
        str: 截断后的文本，超长时尾部附加 "..."
    """
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."


def normalize_text(text: str) -> str:
    """文本归一化 —— 全角转半角、统一大小写。

    用于 FAQ 匹配前的预处理，提高匹配准确率。

    Args:
        text: 原始文本

    Returns:
        str: 归一化后的文本
    """
    result = []
    for ch in text:
        code = ord(ch)
        # 全角英文字母 → 半角 (FF21-FF3A → 41-5A, FF41-FF5A → 61-7A)
        if 0xFF21 <= code <= 0xFF3A:
            result.append(chr(code - 0xFF21 + 0x41))
        elif 0xFF41 <= code <= 0xFF5A:
            result.append(chr(code - 0xFF41 + 0x61))
        # 全角数字 → 半角 (FF10-FF19 → 30-39)
        elif 0xFF10 <= code <= 0xFF19:
            result.append(chr(code - 0xFF10 + 0x30))
        # 全角空格 → 半角空格
        elif code == 0x3000:
            result.append(" ")
        else:
            result.append(ch)

    return "".join(result).strip().lower()
