"""
intent_bridge package
=====================
意图识别桥接层 —— 对接外部 Project2 意图识别引擎。

核心职责：
    1. 封装调用 Project2 意图识别 API 的客户端
    2. 定义意图分类 schema（FAQ / 订单 / 物流 / 售后 / 闲聊 / 未知）
    3. 意图置信度过滤 + 低置信度回退逻辑

依赖关系：
    Project3 (本系统) → intent_bridge → Project2 (意图识别引擎)

模块：
    - intent_client:  HTTP/RPC 调用 Project2 接口的客户端
    - intent_schema:  意图枚举、置信度阈值、输入/输出 Schema
"""
