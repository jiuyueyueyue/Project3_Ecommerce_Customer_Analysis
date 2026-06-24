"""
stats_analysis package
======================
对话统计与报表生成 —— 对标京小智数据分析看板。

核心职责：
    1. 对话量/响应时间/解决率等核心指标统计
    2. 意图分布 / 知识库命中率分析
    3. 日/周/月度运营报表自动生成

输出格式：
    - Markdown 报表（output/reports/）
    - CSV 统计数据（output/charts/）
    - 后续可扩展为 BI 看板（Grafana / Metabase）

模块：
    - conversation_stats: 对话指标计算
    - report_generator:   报表生成器
"""
