"""
erp_adapter.py
==============
ERP 系统抽象适配器 —— 定义扩展接口规范，后续可按需对接具体 ERP 系统。

设计模式：
    1. 适配器模式（Adapter Pattern）：统一外部系统接口
    2. 抽象基类定义接口契约，子类实现具体对接逻辑

迭代路线（面试/简历可描述）：
    Phase 1: 抽象接口定义（当前阶段）
    Phase 2: REST API 对接具体 ERP 系统
    Phase 3: 消息队列（Kafka/RabbitMQ）实时数据同步
    Phase 4: Webhook 事件驱动 + 自动化工作流闭环
"""
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

from utils.logger import get_logger

logger = get_logger(__name__)


class ERPAdapter(ABC):
    """ERP 系统抽象适配器基类。

    定义标准化的数据交互接口，子类需实现具体对接逻辑。

    核心接口：
        1. sync_orders()       - 订单数据同步
        2. query_inventory()   - 库存查询
        3. track_logistics()   - 物流追踪
        4. sync_customers()    - 客户信息同步
        5. health_check()      - 连接健康检查
    """

    def __init__(self, system_name: str = "UnknownERP"):
        """初始化适配器。

        Args:
            system_name: ERP 系统名称（用于日志标识）
        """
        self.system_name = system_name
        self._connected = False
        logger.info("ERP 适配器已注册: %s", system_name)

    @abstractmethod
    def connect(self, **credentials) -> bool:
        """建立与 ERP 系统的连接。

        Args:
            **credentials: 连接凭证（API Key / Token / 用户名密码等）

        Returns:
            bool: 连接成功返回 True
        """
        ...

    @abstractmethod
    def sync_orders(
        self,
        start_date: datetime,
        end_date: Optional[datetime] = None,
        status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """从 ERP 系统同步订单数据。

        Args:
            start_date: 同步起始日期
            end_date: 同步结束日期（None=至今）
            status: 订单状态过滤（None=全部）

        Returns:
            List[Dict]: 订单数据列表
        """
        ...

    @abstractmethod
    def query_inventory(
        self,
        sku_ids: Optional[List[str]] = None,
        warehouse_id: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """查询实时库存信息。

        Args:
            sku_ids: SKU ID 列表（None=全部）
            warehouse_id: 仓库ID（None=全部仓库）

        Returns:
            Dict[str, Dict]: {sku_id: {quantity, location, ...}}
        """
        ...

    @abstractmethod
    def track_logistics(
        self,
        tracking_numbers: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """查询物流轨迹信息。

        Args:
            tracking_numbers: 物流单号列表

        Returns:
            Dict[str, Dict]: {tracking_no: {status, location, estimated_delivery, ...}}
        """
        ...

    @abstractmethod
    def sync_customers(
        self,
        customer_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """同步客户信息。

        Args:
            customer_ids: 客户ID列表（None=全部）

        Returns:
            List[Dict]: 客户数据列表
        """
        ...

    def health_check(self) -> Dict[str, Any]:
        """连接健康检查。

        Returns:
            Dict: {"status": str, "latency_ms": float, "message": str}
        """
        return {
            "status": "not_implemented",
            "latency_ms": 0.0,
            "message": f"{self.system_name} 适配器未实现具体连接逻辑",
        }

    @property
    def is_connected(self) -> bool:
        """是否已连接 ERP 系统。"""
        return self._connected

    def disconnect(self) -> None:
        """断开 ERP 连接。"""
        self._connected = False
        logger.info("已断开 ERP 连接: %s", self.system_name)


class MockERPAdapter(ERPAdapter):
    """模拟 ERP 适配器 —— 用于开发测试，返回示例数据。

    在实际对接前可验证业务逻辑是否正确。
    """

    def __init__(self):
        super().__init__(system_name="MockERP")

    def connect(self, **credentials) -> bool:
        logger.info("MockERP 连接成功（模拟模式）")
        self._connected = True
        return True

    def sync_orders(
        self,
        start_date: datetime,
        end_date: Optional[datetime] = None,
        status: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        logger.info(
            "MockERP: 模拟同步订单 [%s ~ %s]",
            start_date.date(),
            (end_date or datetime.now()).date(),
        )
        return [
            {
                "order_id": "MOCK-001",
                "customer_id": "C00001",
                "status": "已发货",
                "total_amount": 299.00,
                "created_at": start_date.isoformat(),
            }
        ]

    def query_inventory(
        self,
        sku_ids: Optional[List[str]] = None,
        warehouse_id: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        logger.info("MockERP: 模拟查询库存 [sku=%s]",
                      sku_ids or "ALL")
        return {
            "PROD001": {"quantity": 150, "warehouse": "上海仓", "status": "充足"},
            "PROD002": {"quantity": 5, "warehouse": "深圳仓", "status": "预警"},
        }

    def track_logistics(
        self,
        tracking_numbers: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        logger.info("MockERP: 模拟追踪物流 [%s]", tracking_numbers)
        return {
            tn: {
                "status": "运输中",
                "location": "上海分拣中心",
                "estimated_delivery": "2025-01-20",
            }
            for tn in tracking_numbers
        }

    def sync_customers(
        self,
        customer_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        logger.info("MockERP: 模拟同步客户 [%s]",
                      customer_ids or "ALL")
        return [
            {
                "customer_id": "C00001",
                "name": "测试客户A",
                "level": "VIP",
                "total_spent": 15000.00,
            }
        ]


# ============================================================================
# 适配器工厂
# ============================================================================
_SUPPORTED_ERP_SYSTEMS: Dict[str, type] = {
    "mock": MockERPAdapter,
    # 后续扩展：
    # "kingdee": KingdeeERPAdapter,
    # "yongyou": YongyouERPAdapter,
    # "sap": SAPERPAdapter,
    # "shopify": ShopifyAdapter,
}


def create_erp_adapter(
    system_type: str = "mock",
    **kwargs,
) -> Optional[ERPAdapter]:
    """工厂函数：根据系统类型创建对应的 ERP 适配器。

    Args:
        system_type: ERP 系统类型标识（"mock" / "kingdee" / "sap" 等）
        **kwargs: 传递给适配器构造函数的参数

    Returns:
        ERPAdapter | None: 适配器实例（不支持的类型返回 None）

    Example:
        >>> adapter = create_erp_adapter("mock")
        >>> adapter.connect()
        >>> orders = adapter.sync_orders(datetime(2025, 1, 1))
    """
    adapter_class = _SUPPORTED_ERP_SYSTEMS.get(system_type.lower())

    if adapter_class is None:
        available = list(_SUPPORTED_ERP_SYSTEMS.keys())
        logger.error(
            "不支持的 ERP 系统: '%s'。支持: %s", system_type, available
        )
        return None

    logger.info("创建 ERP 适配器: %s", system_type)
    return adapter_class(**kwargs)
