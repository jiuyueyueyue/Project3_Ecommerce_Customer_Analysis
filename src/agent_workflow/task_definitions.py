"""
task_definitions.py
===================
Agent 任务注册表 —— 意图 → 任务映射 + 业务 handler 绑定。

转人工策略:
    1. complaint 意图 → 直接转人工（自动触发）
    2. unknown 连续 >= TRANSFER_LOW_CONFIDENCE_ROUNDS 轮 → 转人工
    3. 用户消息包含"转人工"等关键词 → 立即转人工

使用方式:
    from src.agent_workflow.task_definitions import (
        TASK_REGISTRY, get_task_by_intent, should_transfer_human
    )
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from config.settings import (
    TRANSFER_AUTO_INTENTS,
    TRANSFER_KEYWORDS,
    TRANSFER_LOW_CONFIDENCE_ROUNDS,
)
from utils.logger import get_logger

logger = get_logger(__name__)


class TaskType(str, Enum):
    """任务类型枚举。"""
    FAQ_SEARCH = "faq_search"
    ORDER_LOOKUP = "order_lookup"
    LOGISTICS_TRACK = "logistics_track"
    AFTER_SALES_HANDLE = "after_sales"
    CLARIFY = "clarify"
    TRANSFER_HUMAN = "transfer_human"
    CHITCHAT_REPLY = "chitchat_reply"
    FALLBACK = "fallback"


@dataclass
class TaskDefinition:
    """任务定义 —— 绑定意图 + handler。

    Attributes:
        task_type:         任务类型
        display_name:      展示名称
        description:       功能描述
        required_intents:  触发意图列表
        handler:           实际执行函数（接收 context dict，返回 reply str）
        auto_transfer:     是否自动转人工
        parameters:        任务参数 schema
    """

    task_type: TaskType
    display_name: str
    description: str
    required_intents: List[str] = field(default_factory=list)
    handler: Optional[Callable] = None
    auto_transfer: bool = False
    parameters: Dict[str, Any] = field(default_factory=dict)


# ============================================================================
# 任务注册表
# ============================================================================
TASK_REGISTRY: Dict[str, TaskDefinition] = {
    "faq": TaskDefinition(
        task_type=TaskType.FAQ_SEARCH,
        display_name="RAG 知识库问答",
        description="基于知识库检索生成回答（售前咨询/政策规则）",
        required_intents=["faq"],
        auto_transfer=False,
    ),
    "order_lookup": TaskDefinition(
        task_type=TaskType.ORDER_LOOKUP,
        display_name="订单查询",
        description="根据订单号/用户ID查询订单状态",
        required_intents=["order_query"],
        auto_transfer=False,
        parameters={"order_id": "str", "user_id": "str"},
    ),
    "logistics_track": TaskDefinition(
        task_type=TaskType.LOGISTICS_TRACK,
        display_name="物流追踪",
        description="根据物流单号查询配送进度",
        required_intents=["logistics"],
        auto_transfer=False,
        parameters={"tracking_number": "str"},
    ),
    "after_sales": TaskDefinition(
        task_type=TaskType.AFTER_SALES_HANDLE,
        display_name="售后处理",
        description="处理退换货/退款/售后流程",
        required_intents=["after_sales"],
        auto_transfer=False,
    ),
    "complaint": TaskDefinition(
        task_type=TaskType.TRANSFER_HUMAN,
        display_name="投诉 → 自动转人工",
        description="投诉类问题自动升级转接人工客服",
        required_intents=["complaint"],
        auto_transfer=True,  # 投诉直接转人工
    ),
    "clarify": TaskDefinition(
        task_type=TaskType.CLARIFY,
        display_name="澄清追问",
        description="意图不明确时引导用户澄清问题",
        required_intents=["unknown"],
        auto_transfer=False,
    ),
    "chitchat": TaskDefinition(
        task_type=TaskType.CHITCHAT_REPLY,
        display_name="闲聊寒暄",
        description="简单问候/感谢/再见回复",
        required_intents=["chitchat"],
        auto_transfer=False,
    ),
    "transfer_human": TaskDefinition(
        task_type=TaskType.TRANSFER_HUMAN,
        display_name="人工转接",
        description="转接人工客服处理",
        required_intents=[],
        auto_transfer=True,
    ),
}

# ============================================================================
# 查询接口
# ============================================================================
def get_task_by_intent(intent: str) -> TaskDefinition:
    """根据意图查找对应任务。

    Args:
        intent: 意图名称

    Returns:
        TaskDefinition (未匹配返回 fallback)
    """
    for task in TASK_REGISTRY.values():
        if intent in task.required_intents:
            return task
    return TASK_REGISTRY.get("clarify", list(TASK_REGISTRY.values())[-1])


def should_transfer_human(
    intent: str,
    user_message: str = "",
    consecutive_low_confidence: int = 0,
) -> tuple:
    """判断是否应转人工。

    触发条件（满足任一即转人工）：
        1. 意图在 TRANSFER_AUTO_INTENTS 中（如 complaint）
        2. 用户消息包含转人工关键词
        3. 连续低置信度轮数 >= 阈值

    Args:
        intent:                     当前意图
        user_message:               用户消息
        consecutive_low_confidence: 连续低置信度轮数

    Returns:
        tuple: (should_transfer: bool, reason: str)
    """
    # 条件1: 投诉类意图自动转人工
    if intent in TRANSFER_AUTO_INTENTS:
        return True, f"投诉意图自动转人工 (intent={intent})"

    # 条件2: 用户主动要求转人工
    msg_lower = user_message.lower()
    for kw in TRANSFER_KEYWORDS:
        if kw.lower() in msg_lower:
            return True, f"用户主动要求转人工 (keyword='{kw}')"

    # 条件3: 连续低置信度超过阈值
    if consecutive_low_confidence >= TRANSFER_LOW_CONFIDENCE_ROUNDS:
        return True, (
            f"连续 {consecutive_low_confidence} 轮低置信度 "
            f"(阈值={TRANSFER_LOW_CONFIDENCE_ROUNDS})，自动转人工"
        )

    return False, ""


def list_all_tasks() -> List[Dict[str, Any]]:
    """列出全部已注册任务。"""
    return [
        {
            "type": t.task_type.value,
            "name": t.display_name,
            "description": t.description,
            "intents": t.required_intents,
            "auto_transfer": t.auto_transfer,
        }
        for t in TASK_REGISTRY.values()
    ]
