"""
biz_api_mock package
====================
业务 API 模拟层 —— 对标 ERP/OMS/WMS 系统对接。

核心职责：
    1. 模拟订单查询接口（后续可对接真实 ERP）
    2. 模拟物流追踪接口（后续可对接快递鸟/菜鸟等）
    3. 模拟售后处理接口（退换货/退款流程）

设计模式：
    抽象基类 + Mock 实现 → 后续替换为真实对接实现
    统一数据 Schema，无缝切换

模块：
    - order_api:       订单查询 Mock API
    - logistics_api:   物流追踪 Mock API
    - after_sales_api: 售后处理 Mock API
"""
