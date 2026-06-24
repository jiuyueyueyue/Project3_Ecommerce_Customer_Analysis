"""
order_api.py
============
订单查询接口 —— 当前为 Mock 实现，返回仿真数据。

================================================================================
商业化对接路径（当前 Mock → 真实 ERP）：
    短期: 替换为 erp_interface.KingdeeERPAdapter（金蝶 K/3 Cloud REST API）
    中期: 对接 Shopify Admin API / 淘宝开放平台 taobao.trade.get
    长期: 通过 Kafka 消费 ERP 订单变更事件，实时同步至客服系统

Mock 数据仅供开发测试，生产环境务必替换为真实 ERP 数据源。
================================================================================
"""
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from utils.error_handler import safe_execute
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class OrderInfo:
    """订单信息 Schema。"""
    order_id: str
    user_id: str
    status: str           # pending / shipped / delivered / cancelled
    amount: float
    created_at: str
    items: List[Dict[str, Any]]


class OrderAPI:
    """订单查询 API（Mock 实现）。

    TODO: 对接真实 ERP 时替换为 HTTP 调用。
    """

    def __init__(self) -> None:
        self._mock_orders: Dict[str, OrderInfo] = {}
        logger.info("OrderAPI 初始化（Mock 模式）")

    @safe_execute(default_return=None, log_context="订单查询")
    def query_by_id(self, order_id: str) -> Optional[Dict[str, Any]]:
        """根据订单号查询订单详情。

        Args:
            order_id: 订单号

        Returns:
            Dict | None: 订单信息
        """
        order = self._mock_orders.get(order_id)
        if order:
            return {
                "order_id": order.order_id,
                "user_id": order.user_id,
                "status": order.status,
                "amount": order.amount,
                "created_at": order.created_at,
                "items": order.items,
            }
        return None

    @safe_execute(default_return=[], log_context="用户订单列表")
    def query_by_user(self, user_id: str) -> List[Dict[str, Any]]:
        """根据用户ID查询订单列表。

        Args:
            user_id: 用户ID

        Returns:
            List[Dict]: 订单列表
        """
        return [
            {
                "order_id": o.order_id,
                "status": o.status,
                "amount": o.amount,
                "created_at": o.created_at,
            }
            for o in self._mock_orders.values()
            if o.user_id == user_id
        ]

    def add_mock_order(
        self,
        order_id: str,
        user_id: str,
        status: str = "pending",
        amount: float = 0.0,
    ) -> None:
        """添加测试用模拟订单。

        Args:
            order_id: 订单号
            user_id:  用户ID
            status:   订单状态
            amount:   金额
        """
        self._mock_orders[order_id] = OrderInfo(
            order_id=order_id,
            user_id=user_id,
            status=status,
            amount=amount,
            created_at=datetime.now().isoformat(),
            items=[],
        )
