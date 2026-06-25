"""
after_sales_api.py
==================
售后处理接口 —— 当前为 Mock 实现。

================================================================================
对接方向：ERP 售后模块 / 电商平台退款 API / 工单系统（Zendesk/Jira Service）
替换方式：实现 erp_interface.ERPAdapter.sync_returns() 方法
================================================================================
"""
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional

from utils.error_handler import safe_execute
from utils.logger import get_logger

logger = get_logger(__name__)


class TicketStatus(str, Enum):
    """售后工单状态。"""
    PENDING = "pending"          # 待审核
    APPROVED = "approved"        # 已通过
    RETURNING = "returning"      # 退货中
    REFUNDING = "refunding"      # 退款中
    COMPLETED = "completed"      # 已完成
    REJECTED = "rejected"        # 已拒绝


class AfterSalesAPI:
    """售后处理 API（Mock 实现）。

    TODO: 对接真实 ERP 售后系统。
    """

    def __init__(self) -> None:
        self._mock_tickets: Dict[str, Dict[str, Any]] = {}
        logger.info("AfterSalesAPI 初始化（Mock 模式）")

    @safe_execute(default_return=None, log_context="售后工单查询")
    def query_ticket(self, ticket_id: str) -> Optional[Dict[str, Any]]:
        """查询售后工单状态。

        Args:
            ticket_id: 工单号

        Returns:
            Dict | None
        """
        return self._mock_tickets.get(ticket_id)

    @safe_execute(default_return=None, log_context="创建售后工单")
    def create_ticket(
        self,
        user_id: str,
        order_id: str,
        reason: str,
        ticket_type: str = "return",
    ) -> Dict[str, Any]:
        """创建售后工单。

        Args:
            user_id:     用户ID
            order_id:    关联订单号
            reason:      申请原因
            ticket_type: 类型（return/refund/exchange）

        Returns:
            Dict: 创建的工单信息
        """
        ticket_id = f"TK{len(self._mock_tickets) + 1:05d}"
        ticket = {
            "ticket_id": ticket_id,
            "user_id": user_id,
            "order_id": order_id,
            "type": ticket_type,
            "reason": reason,
            "status": TicketStatus.PENDING.value,
            "created_at": datetime.now().isoformat(),
            "estimated_refund_days": "3-5 个工作日",
        }
        self._mock_tickets[ticket_id] = ticket
        logger.info("售后工单创建: %s (类型=%s)", ticket_id, ticket_type)
        return ticket
