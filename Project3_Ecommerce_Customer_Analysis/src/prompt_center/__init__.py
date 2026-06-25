"""
prompt_center package
=====================
多场景提示词管理中心 —— 对标京小智 Prompt 管理台。

核心职责：
    1. 按业务场景分类管理 Prompt 模板（FAQ / 售后 / 订单 / 物流）
    2. 模板变量注入（用户消息、知识上下文、对话历史）
    3. 支持模板版本管理与 A/B 测试预留

目录结构：
    prompt_center/
    ├── template_loader.py   # 模板加载器（从文件/代码读取）
    └── templates/           # 按场景分文件存放模板
        ├── faq.py           # FAQ 知识问答 Prompt
        ├── after_sales.py   # 售后处理 Prompt
        └── order_inquiry.py # 订单/物流查询 Prompt
"""
