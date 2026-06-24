"""
logistics_api.py
================
物流追踪接口 —— 当前为 Mock 实现。

================================================================================
对接方向：快递鸟即时查询 API / 菜鸟物流云 / 17TRACK 跨境电商追踪
替换方式：实现 erp_interface.ERPAdapter.track_logistics() 方法
================================================================================
"""
from typing import Any, Dict, List, Optional

from utils.error_handler import safe_execute
from utils.logger import get_logger

logger = get_logger(__name__)


class LogisticsAPI:
    """物流追踪 API（Mock 实现）。

    TODO: 对接真实物流平台时替换。
    """

    _MOCK_STATUSES = ["已揽收", "运输中", "到达分拣中心", "派送中", "已签收"]

    def __init__(self) -> None:
        self._mock_tracks: Dict[str, Dict[str, Any]] = {}
        logger.info("LogisticsAPI 初始化（Mock 模式）")

    @safe_execute(default_return=None, log_context="物流追踪")
    def track(self, tracking_number: str) -> Optional[Dict[str, Any]]:
        """查询物流单号轨迹。

        Args:
            tracking_number: 物流单号

        Returns:
            Dict | None: 物流信息
        """
        return self._mock_tracks.get(tracking_number)

    @safe_execute(default_return=[], log_context="订单物流")
    def track_by_order(self, order_id: str) -> List[Dict[str, Any]]:
        """根据订单号查询关联物流。

        Args:
            order_id: 订单号

        Returns:
            List[Dict]: 关联物流列表
        """
        return [
            t for t in self._mock_tracks.values()
            if t.get("order_id") == order_id
        ]

    def add_mock_track(
        self,
        tracking_number: str,
        order_id: str,
        status: str = "运输中",
        location: str = "分拣中心",
    ) -> None:
        """添加测试用物流记录。

        Args:
            tracking_number: 物流单号
            order_id:        关联订单号
            status:          物流状态
            location:        当前位置
        """
        self._mock_tracks[tracking_number] = {
            "tracking_number": tracking_number,
            "order_id": order_id,
            "status": status,
            "location": location,
            "estimated_delivery": "预计 2-3 天送达",
            "history": [
                {"time": "08:00", "status": "已揽收", "location": "深圳仓"},
                {"time": "12:00", "status": "运输中", "location": "广州分拣中心"},
            ],
        }
