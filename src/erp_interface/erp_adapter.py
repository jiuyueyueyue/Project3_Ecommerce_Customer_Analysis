"""
erp_adapter.py
==============
ERP 系统抽象适配器 —— 定义标准化对接接口规范。

================================================================================
商业化集成思路（面试/简历可重点描述）
================================================================================

一、为什么需要 ERP 对接？
    当前 biz_api_mock 返回的是硬编码仿真数据。
    生产环境下，订单状态、物流轨迹、库存余量必须来自真实 ERP 系统。
    本模块定义了标准化接口，使上层 agent_workflow 无须感知底层 ERP 品牌。

二、对接目标系统
    - 电商 ERP：     金蝶 K/3 Cloud、用友 U8、管易 ERP、旺店通
    - 跨境电商 ERP：  领星 ERP、马帮 ERP、店小秘
    - 物流平台：     快递鸟、菜鸟物流云、17TRACK
    - 电商平台 API：  Shopify、淘宝开放平台、抖音电商

三、对接方式（按复杂度递增）
    方式A - REST API 直连：
        优点：开发快、维护简单
        缺点：耦合强、各 ERP 接口异构
        适用：初期 MVP 阶段，对接 1~2 个主要 ERP

    方式B - 适配器模式（本模块实现）：
        优点：上层统一调用，下层按品牌切换
        缺点：适配器需逐个实现
        适用：多品牌 ERP 共存的中型电商

    方式C - 消息队列解耦（Kafka/RabbitMQ）：
        优点：实时同步、削峰填谷、异步解耦
        缺点：运维复杂
        适用：大促期间高并发、多系统数据同步

    方式D - 集成平台（MuleSoft / Apache Camel）：
        优点：低代码、可视化编排
        缺点：成本高
        适用：大型企业多系统集成

四、落地方案（推荐路径）
    Phase 1 (2周):  Mock 接口验证 + 抽象适配器定义（当前阶段）
    Phase 2 (4周):  对接目标 ERP REST API，实现 KingdeeAdapter
    Phase 3 (2周):  异常补偿（重试/降级/告警）
    Phase 4 (4周):  消息队列异步同步 + 全链路压测
    Phase 5 (长期):  Webhook 事件驱动 + 全流程自动化

五、关键设计原则
    1. 接口隔离：上层代码依赖抽象（ERPAdapter），不依赖具体实现
    2. 数据一致性：订单状态变更使用乐观锁 + 版本号
    3. 降级策略：ERP 不可用时使用本地缓存数据兜底（biz_api_mock 作为 fallback）
    4. 可观测性：每次 ERP 调用记录耗时/成功/失败指标

================================================================================
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


class ERPAdapter(ABC):
    """ERP 系统抽象适配器基类。

    子类需实现具体对接逻辑：
        - KingdeeERPAdapter  → 金蝶 K/3 Cloud
        - YongyouERPAdapter  → 用友 U8
        - GuanyiERPAdapter   → 管易 ERP
        - ShopifyAdapter     → Shopify Admin API
        - TiktokShopAdapter  → 抖音电商开放平台

    接口规范:
        connect()         建立连接 + 鉴权
        sync_orders()     订单同步（增量/全量）
        query_inventory()  库存查询（按 SKU / 按仓库）
        track_logistics()  物流轨迹查询
        sync_returns()     退货/退款单同步
        health_check()     连接健康检查
    """

    def __init__(self, system_name: str = "GenericERP") -> None:
        self.system_name = system_name
        self._connected = False

    # -- 连接管理 --
    @abstractmethod
    def connect(self, **credentials) -> bool:
        """建立 ERP 连接。

        典型实现：
            KingdeeAdapter:
                requests.post(f"{base_url}/oauth/token",
                    json={"client_id": cid, "client_secret": secret})
            ShopifyAdapter:
                session = shopify.Session(store_url, api_version, access_token)
        """
        ...

    def disconnect(self) -> None:
        """断开连接。"""
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    # -- 订单同步 --
    @abstractmethod
    def sync_orders(
        self,
        start_time: datetime,
        end_time: Optional[datetime] = None,
        status_filter: Optional[List[str]] = None,
        page_size: int = 100,
    ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """同步订单数据。

        Returns:
            (orders, next_cursor):
                orders:      本批订单列表
                next_cursor: 下一页游标（None=已全部同步）

        典型返回格式:
            [{
                "order_id": "SO202501001",
                "platform_order_id": "TB123456789",
                "status": "shipped",
                "amount": 299.00,
                "items": [{"sku": "PROD001", "qty": 2}],
                "customer_name": "张三",
                "shipping_address": "...",
                "created_at": "2025-01-15T10:30:00",
                "updated_at": "2025-01-15T14:00:00",
            }]
        """
        ...

    # -- 库存查询 --
    @abstractmethod
    def query_inventory(
        self,
        sku_list: Optional[List[str]] = None,
        warehouse_code: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """查询实时库存。

        Returns:
            {sku: {"quantity": int, "available": int, "warehouse": str, "updated_at": str}}
        """
        ...

    # -- 物流追踪 --
    @abstractmethod
    def track_logistics(
        self,
        tracking_numbers: List[str],
        carrier_code: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """查询物流轨迹。

        Returns:
            {tracking_no: {"status": str, "details": [...], "estimated_delivery": str}}
        """
        ...

    # -- 售后同步 --
    @abstractmethod
    def sync_returns(
        self,
        start_time: datetime,
        end_time: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """同步退货/退款单。"""
        ...

    # -- 健康检查 --
    def health_check(self) -> Dict[str, Any]:
        """连接健康检查（含延迟）。"""
        return {
            "system": self.system_name,
            "connected": self._connected,
            "status": "not_implemented",
            "message": "适配器未实现具体连接逻辑",
        }
