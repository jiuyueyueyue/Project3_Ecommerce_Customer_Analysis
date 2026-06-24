"""
agent_workflow package
======================
LangChain Agent 智能体工作流 —— 多步骤任务编排与调度。

模块：
- agent_orchestrator: Agent 总调度器，统一管理各业务 Agent
- customer_service: 智能客服问答 Agent（RAG 增强）
- data_analyst: 订单/库存/物流数据统计分析 Agent
- anomaly_detector: 运营异常检测 + 自动化复盘报表 Agent

三大核心业务场景（简历亮点）：
    场景1 - 智能客服: RAG检索业务知识 → LLM生成专业回复
    场景2 - 数据分析: 订单/库存/物流多维统计 → 结构化分析报告
    场景3 - 异常检测: 运营指标监控 → 自动预警 → 复盘报表
"""
