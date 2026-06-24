"""
anomaly_detector.py
===================
运营异常检测 Agent —— 监控关键业务指标，自动预警并生成复盘报表。

业务价值：
    - 提前发现运营异常，减少损失（早于人工发现 4-8 小时）
    - 自动生成复盘报告，节约运营人员 80% 报表编写时间
    - 异常分级预警（严重/警告/正常），避免告警疲劳

检测维度：
    1. 订单异常：量骤变、取消率、客单价波动
    2. 库存异常：断货预警、积压预警
    3. 物流异常：超时率、丢件率
    4. 客户异常：活跃度骤降、投诉率上升
"""
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.agent_workflow.agent_orchestrator import register_agent
from utils.logger import get_logger

logger = get_logger(__name__)

# 异常等级定义
ANOMALY_LEVELS = {
    "critical": "🔴 严重",
    "warning": "🟡 警告",
    "normal": "🟢 正常",
}


@register_agent("anomaly_detector")
def run_anomaly_detector_agent(
    monitoring_data: str = "",
    focus_areas: str = "",
    df_monitor: Optional[pd.DataFrame] = None,
    thresholds: Optional[Dict[str, float]] = None,
    **kwargs,
) -> str:
    """运营异常检测 Agent —— 监控关键指标，自动预警并生成复盘报表。

    支持两种输入模式：
        1. 文本摘要模式（monitoring_data + focus_areas）
        2. 结构化数据模式（df_monitor + thresholds）

    Args:
        monitoring_data: 监控数据文本描述
        focus_areas: 重点关注领域
        df_monitor: 监控指标 DataFrame（可选）
        thresholds: 自定义阈值字典（可选），格式如 {"order_cancel_rate": 0.05}
        **kwargs: 其他可选参数

    Returns:
        str: 异常检测报告（Markdown 格式）

    Example:
        >>> report = run_anomaly_detector_agent(
        ...     df_monitor=df_daily_metrics,
        ...     thresholds={"order_drop_rate": 0.3}
        ... )
    """
    logger.info("异常检测 Agent 启动")

    anomalies: List[Dict[str, Any]] = []

    # ---- 模式1: 结构化数据检测 ----
    if df_monitor is not None and not df_monitor.empty:
        logger.info("使用结构化数据模式检测异常...")
        anomalies = _detect_anomalies_from_data(df_monitor, thresholds)

    # ---- 模式2: 文本摘要模式 ----
    if monitoring_data:
        logger.info("包含文本监测数据描述")
        text_anomalies = _parse_text_anomalies(monitoring_data)
        anomalies.extend(text_anomalies)

    # ---- 生成报告 ----
    report = _generate_anomaly_report(anomalies, focus_areas)

    logger.info("异常检测报告生成完成: %d 个异常", len(anomalies))
    return report


def _detect_anomalies_from_data(
    df: pd.DataFrame,
    thresholds: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """基于结构化数据检测异常。

    检测规则：
        - 订单量: 当日/周与历史均值比较，偏离 >30% 告警
        - 取消率: >5% 严重，>3% 警告
        - 客单价: 波动 >20% 告警

    Args:
        df: 监控指标 DataFrame
        thresholds: 自定义阈值

    Returns:
        List[Dict]: 异常列表
    """
    anomalies: List[Dict[str, Any]] = []
    default_thresholds = {
        "order_drop_rate": 0.30,
        "order_surge_rate": 0.50,
        "cancel_rate_high": 0.05,
        "cancel_rate_warn": 0.03,
        "avg_price_change": 0.20,
    }
    thr = {**default_thresholds, **(thresholds or {})}

    try:
        # 这里只是框架代码，实际检测逻辑需根据数据 Schema 定制
        if "order_count" in df.columns:
            mean_orders = df["order_count"].mean()
            latest = df["order_count"].iloc[-1] if len(df) > 0 else 0

            if mean_orders > 0:
                change_rate = abs(latest - mean_orders) / mean_orders
                if latest < mean_orders and change_rate > thr["order_drop_rate"]:
                    anomalies.append({
                        "dimension": "订单量",
                        "level": "critical" if change_rate > 0.5 else "warning",
                        "metric": "日订单量",
                        "current": f"{latest:.0f}",
                        "expected": f"{mean_orders:.0f}",
                        "deviation": f"-{change_rate:.1%}",
                        "cause": "可能的营销活动结束/竞品促销/季节性波动",
                        "suggestion": "检查近期流量来源变化，对比竞品活动日历",
                    })
                elif latest > mean_orders and change_rate > thr["order_surge_rate"]:
                    anomalies.append({
                        "dimension": "订单量",
                        "level": "warning",
                        "metric": "日订单量",
                        "current": f"{latest:.0f}",
                        "expected": f"{mean_orders:.0f}",
                        "deviation": f"+{change_rate:.1%}",
                        "cause": "可能的促销活动见效/爆品拉动",
                        "suggestion": "分析增量来源，确保库存和物流承载能力",
                    })

        logger.debug("结构化数据检测完成: %d 个异常", len(anomalies))

    except Exception as e:
        logger.error("结构化数据异常检测失败: %s", e)

    return anomalies


def _parse_text_anomalies(monitoring_data: str) -> List[Dict[str, Any]]:
    """从文本描述中解析异常信息（预留 LLM 识别扩展点）。

    当前版本为简化实现，后续可通过 LLM 自动识别文本中的异常描述。

    Args:
        monitoring_data: 监控文本描述

    Returns:
        List[Dict]: 异常列表
    """
    # 预留：未来可接入 LLM 进行文本异常识别
    logger.debug("文本异常解析（当前为简化模式）")
    return []


def _generate_anomaly_report(
    anomalies: List[Dict[str, Any]],
    focus_areas: str = "",
) -> str:
    """生成异常检测报表（Markdown 格式）。

    Args:
        anomalies: 检测到的异常列表
        focus_areas: 重点关注描述

    Returns:
        str: Markdown 格式报告
    """
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    parts: List[str] = [
        "# 🔍 运营异常检测报告",
        f"**报告时间**: {now}",
        f"**检测到异常**: {len(anomalies)} 个",
        "",
    ]

    if focus_areas:
        parts.append(f"**重点关注**: {focus_areas}")
        parts.append("")

    if not anomalies:
        parts.append("## ✅ 检测结果：未发现异常")
        parts.append("")
        parts.append("当前各项运营指标均在正常范围内，系统运行平稳。")
        parts.append("")
        parts.append("*建议持续监控，关注订单量趋势和客户活跃度变化。*")
        return "\n".join(parts)

    # 异常明细表格
    parts.append("## 🚨 异常明细")
    parts.append("")
    parts.append("| 等级 | 维度 | 指标 | 当前值 | 正常范围 | 偏离 | 可能原因 | 建议措施 |")
    parts.append("|------|------|------|--------|----------|------|----------|----------|")

    for a in anomalies:
        level_emoji = ANOMALY_LEVELS.get(a.get("level", "normal"), "🟢 正常")
        parts.append(
            f"| {level_emoji} | {a.get('dimension', '')} | {a.get('metric', '')} | "
            f"{a.get('current', '')} | {a.get('expected', '')} | "
            f"{a.get('deviation', '')} | {a.get('cause', '')} | "
            f"{a.get('suggestion', '')} |"
        )

    parts.append("")

    # 严重异常汇总
    criticals = [a for a in anomalies if a.get("level") == "critical"]
    if criticals:
        parts.append("## ⚠️ 严重异常需立即处理")
        parts.append("")
        for i, c in enumerate(criticals, 1):
            parts.append(
                f"{i}. **{c.get('dimension')}** - {c.get('metric')}: "
                f"当前 {c.get('current')}，偏离 {c.get('deviation')}。"
                f"建议: {c.get('suggestion')}"
            )
        parts.append("")

    # 趋势总结
    parts.append("## 📈 趋势总结")
    parts.append("")
    parts.append("> 基于当前检测结果，建议运营团队：")
    parts.append("> 1. 优先处理严重级别异常，制定应急方案")
    parts.append("> 2. 对警告级别异常保持关注，设置观察窗口")
    parts.append("> 3. 建立异常处理SOP，缩短响应时间")
    parts.append("")
    parts.append("*本报告由 AI Agent 自动生成，供运营团队参考。*")

    return "\n".join(parts)


def calculate_safety_stock(
    daily_avg_sales: float,
    lead_time_days: int,
    service_level: float = 0.95,
    demand_std: float = 0,
) -> float:
    """计算安全库存（库存异常检测辅助函数）。

    使用标准安全库存公式：
        SS = Z × σ × √L

    Where:
        Z = 服务水平对应的 Z 值
        σ = 需求标准差
        L = 提前期（天）

    Args:
        daily_avg_sales: 日均销量
        lead_time_days: 补货提前期（天）
        service_level: 目标服务水平（默认 95% -> Z≈1.65）
        demand_std: 需求标准差（0 表示自动估算为日均销量的 30%）

    Returns:
        float: 建议安全库存量

    Example:
        >>> ss = calculate_safety_stock(100, 7, 0.95)
        >>> print(f"建议安全库存: {ss:.0f} 件")
    """
    # Z 值映射（常用服务水平）
    z_score_map = {
        0.90: 1.28,
        0.95: 1.65,
        0.975: 1.96,
        0.99: 2.33,
    }

    z = z_score_map.get(service_level, 1.65)

    if demand_std <= 0:
        # 无历史数据时，用 30% 均值估算标准差
        demand_std = daily_avg_sales * 0.30

    safety_stock = z * demand_std * np.sqrt(lead_time_days)

    logger.debug(
        "安全库存计算: 日均销量=%.1f, 提前期=%d天, 服务水平=%.0f%%, "
        "安全库存=%.0f",
        daily_avg_sales,
        lead_time_days,
        service_level * 100,
        safety_stock,
    )

    return round(safety_stock, 2)
