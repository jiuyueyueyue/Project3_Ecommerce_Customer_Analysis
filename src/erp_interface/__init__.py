"""
erp_interface package
=====================
ERP 系统对接扩展接口 —— 企业级商业化集成预留。

当前阶段：抽象接口定义 + Mock 实现（biz_api_mock 层）
后续阶段：对接真实 ERP/OMS/WMS 系统

商业化集成路线图：
    Phase 1 (当前):  Mock 接口 + 抽象适配器 → 验证业务流程可行性
    Phase 2 (短期):  REST API 对接金蝶/用友/管易 ERP
    Phase 3 (中期):  消息队列（Kafka）实时库存/订单同步
    Phase 4 (长期):  Webhook 事件驱动 + 全流程自动化闭环
"""
