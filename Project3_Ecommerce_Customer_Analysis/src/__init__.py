"""
src package
===========
电商智能客服核心业务源码层。

模块分层：
    access_layer/   → 会话管理 / 上下文维护 / 消息路由        (对标 飞鸽 接入层)
    intent_bridge/  → 对接 Project2 意图识别引擎               (对标 京小智 NLU)
    rag_kb_engine/  → RAG 知识库向量构建 / 检索匹配            (对标 京小智 知识库)
    agent_workflow/ → 智能体任务调度工作流                     (对标 京小智 DM)
    prompt_center/  → 多场景提示词管理文件夹                   (Prompt 管理台)
    biz_api_mock/   → 订单 / 物流 / 售后模拟接口               (ERP/OMS 对接层)
    stats_analysis/ → 对话统计 / 报表生成                      (数据分析看板)
"""
