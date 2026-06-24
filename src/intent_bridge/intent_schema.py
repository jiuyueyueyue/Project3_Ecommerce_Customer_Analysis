"""
intent_schema.py
================
意图识别 Schema 定义 —— 对接 Project2 的数据契约。

使用方式：
    from src.intent_bridge.intent_schema import Intent, IntentResult
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional

from config.settings import INTENT_CONFIDENCE_THRESHOLD


class Intent(str, Enum):
    """用户意图枚举 —— 电商智能客服标准分类。

    FAQ:         知识库问答（退换货政策、运费规则等）
    ORDER_QUERY: 订单状态查询
    LOGISTICS:   物流进度查询
    AFTER_SALES: 售后处理（退款 / 换货 / 投诉）
    COMPLAINT:   投诉建议
    CHITCHAT:    闲聊寒暄（你好 / 谢谢 / 再见）
    UNKNOWN:     无法识别 → 澄清追问
    """

    FAQ = "faq"
    ORDER_QUERY = "order_query"
    LOGISTICS = "logistics"
    AFTER_SALES = "after_sales"
    COMPLAINT = "complaint"
    CHITCHAT = "chitchat"
    UNKNOWN = "unknown"


@dataclass
class IntentResult:
    """意图识别结果。

    Attributes:
        intent:      识别出的意图类别
        confidence:  置信度 (0.0~1.0)
        entities:    提取的实体 (如订单号、物流单号)
        raw_response: Project2 原始返回（调试用）
    """

    intent: Intent = Intent.UNKNOWN
    confidence: float = 0.0
    entities: Dict[str, Any] = field(default_factory=dict)
    raw_response: Optional[Dict[str, Any]] = None

    def is_confident(self, threshold: float = INTENT_CONFIDENCE_THRESHOLD) -> bool:
        """置信度是否达到阈值。

        Args:
            threshold: 置信度阈值

        Returns:
            bool: True=可信任, False=需澄清
        """
        return self.confidence >= threshold

    def to_dict(self) -> Dict[str, Any]:
        """导出为字典。"""
        return {
            "intent": self.intent.value,
            "confidence": self.confidence,
            "entities": self.entities,
        }
