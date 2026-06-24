"""
data_analyst.py
===============
电商数据分析 Agent —— 订单/库存/物流/客户多维统计分析。

业务价值：
    - 自动生成日报/周报/月度数据分析报告
    - 多维度交叉分析，发现隐藏业务规律
    - 辅助运营决策，提升 GMV 和客户满意度

分析维度：
    1. 订单分析：订单量、销售额、客单价、复购率
    2. 库存分析：SKU 动销率、滞销品预警、安全库存计算
    3. 物流分析：平均配送时长、各渠道时效对比、延迟率
    4. 客户分析：RFM 分群、新老客占比、流失趋势
"""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.agent_workflow.agent_orchestrator import register_agent
from utils.logger import get_logger

logger = get_logger(__name__)


@register_agent("data_analyst")
def run_data_analyst_agent(
    data_summary: str = "",
    task_description: str = "",
    df_orders: Optional[pd.DataFrame] = None,
    df_rfm: Optional[pd.DataFrame] = None,
    **kwargs,
) -> str:
    """电商数据分析 Agent —— 基于订单和RFM数据生成多维分析报告。

    当提供 DataFrame 时自动计算统计指标；
    当仅提供 data_summary 文本时基于 LLM 分析；
    两者兼有时会合并结构化数据与 LLM 洞察。

    Args:
        data_summary: 数据摘要文本
        task_description: 分析任务描述
        df_orders: 订单数据 DataFrame（可选）
        df_rfm: RFM 客户分群数据（可选）
        **kwargs: 其他可选参数

    Returns:
        str: 结构化分析报告（Markdown 格式）

    Example:
        >>> report = run_data_analyst_agent(
        ...     df_orders=df_clean,
        ...     df_rfm=rfm,
        ...     task_description="分析本月销售趋势"
        ... )
    """
    logger.info("数据分析 Agent 启动")

    report_parts: List[str] = [
        "# 📊 跨境电商运营数据分析报告",
        f"生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]

    # ---- 1. 订单数据分析 ----
    if df_orders is not None and not df_orders.empty:
        logger.info("执行订单维度分析...")
        order_analysis = _analyze_orders(df_orders)
        report_parts.extend(order_analysis)

    # ---- 2. 客户 RFM 分析 ----
    if df_rfm is not None and not df_rfm.empty:
        logger.info("执行客户RFM分析...")
        rfm_analysis = _analyze_rfm(df_rfm)
        report_parts.extend(rfm_analysis)

    # ---- 3. 数据摘要补充 ----
    if data_summary:
        report_parts.append("## 📝 数据摘要")
        report_parts.append(data_summary)
        report_parts.append("")

    # ---- 4. 总结 ----
    report_parts.extend(_generate_summary_section())

    report = "\n".join(report_parts)
    logger.info("数据分析报告生成完成 (%d 字符)", len(report))
    return report


def _analyze_orders(df: pd.DataFrame) -> List[str]:
    """订单维度统计分析。

    Args:
        df: 订单数据

    Returns:
        List[str]: Markdown 格式的分析段落
    """
    parts: List[str] = ["## 📦 一、订单分析", ""]

    try:
        # 基础指标
        total_orders = len(df)
        parts.append(f"- **总订单数**: {total_orders:,}")

        if "TotalAmount" in df.columns and "CustomerID" in df.columns:
            total_revenue = df["TotalAmount"].sum()
            avg_order_value = df["TotalAmount"].mean()
            unique_customers = df["CustomerID"].nunique()
            avg_orders_per_customer = total_orders / max(unique_customers, 1)

            parts.append(f"- **总销售额**: ¥{total_revenue:,.2f}")
            parts.append(f"- **平均客单价**: ¥{avg_order_value:,.2f}")
            parts.append(f"- **独立客户数**: {unique_customers:,}")
            parts.append(f"- **人均订单数**: {avg_orders_per_customer:.1f}")

        # 时间维度（如果有日期列）
        if "InvoiceDate" in df.columns:
            df_temp = df.copy()
            df_temp["InvoiceDate"] = pd.to_datetime(df_temp["InvoiceDate"])
            df_temp["Month"] = df_temp["InvoiceDate"].dt.to_period("M")

            monthly_orders = df_temp.groupby("Month").size()
            if len(monthly_orders) > 1:
                parts.append("")
                parts.append("### 月度订单趋势")
                parts.append("| 月份 | 订单数 |")
                parts.append("|------|--------|")
                for month, count in monthly_orders.items():
                    parts.append(f"| {month} | {count:,} |")

                # 趋势判断
                first_half = monthly_orders.iloc[:len(monthly_orders)//2].mean()
                second_half = monthly_orders.iloc[len(monthly_orders)//2:].mean()
                if second_half > first_half * 1.1:
                    parts.append(f"\n📈 **趋势**: 订单量呈上升趋势 (+{(second_half/first_half - 1)*100:.1f}%)")
                elif second_half < first_half * 0.9:
                    parts.append(f"\n📉 **趋势**: 订单量呈下降趋势 ({(second_half/first_half - 1)*100:.1f}%)")
                else:
                    parts.append("\n➡️ **趋势**: 订单量保持稳定")

    except Exception as e:
        logger.error("订单分析异常: %s", e)
        parts.append(f"*订单数据分析异常: {e}*")

    parts.append("")
    return parts


def _analyze_rfm(df_rfm: pd.DataFrame) -> List[str]:
    """RFM 客户分群分析。

    Args:
        df_rfm: RFM 特征数据

    Returns:
        List[str]: Markdown 格式的分析段落
    """
    parts: List[str] = ["## 👥 二、客户RFM分析", ""]

    try:
        rfm_cols = ["Recency", "Frequency", "Monetary"]

        if not all(c in df_rfm.columns for c in rfm_cols):
            parts.append("*RFM 数据列不完整，跳过分析*")
            parts.append("")
            return parts

        total_customers = len(df_rfm)
        parts.append(f"- **总客户数**: {total_customers:,}")

        # RFM 统计摘要
        for col, name, unit in [
            ("Recency", "最近购买天数(R)", "天"),
            ("Frequency", "购买频率(F)", "次"),
            ("Monetary", "消费金额(M)", "元"),
        ]:
            parts.append(
                f"- **{name}**: 中位数 {df_rfm[col].median():.1f}{unit}, "
                f"均值 {df_rfm[col].mean():.1f}{unit}"
            )

        # 如果包含聚类结果
        if "Cluster" in df_rfm.columns:
            parts.append("")
            parts.append("### 客户分群分布")
            parts.append("| 群体 | 客户数 | 占比 | R均值 | F均值 | M均值 |")
            parts.append("|------|--------|------|-------|-------|-------|")

            for cluster in sorted(df_rfm["Cluster"].unique()):
                cluster_data = df_rfm[df_rfm["Cluster"] == cluster]
                count = len(cluster_data)
                pct = count / total_customers * 100
                r_mean = cluster_data["Recency"].mean()
                f_mean = cluster_data["Frequency"].mean()
                m_mean = cluster_data["Monetary"].mean()

                # 客户类型标签
                if r_mean < 50 and f_mean > 5 and m_mean > 1000:
                    ctype = "💎 VIP"
                elif r_mean < 100 and f_mean > 3:
                    ctype = "⭐ 活跃"
                elif r_mean < 200:
                    ctype = "👤 普通"
                else:
                    ctype = "⚠️ 流失风险"

                parts.append(
                    f"| 群体{cluster} - {ctype} | {count} | {pct:.1f}% | "
                    f"{r_mean:.0f}天 | {f_mean:.1f}次 | ¥{m_mean:.0f} |"
                )

    except Exception as e:
        logger.error("RFM分析异常: %s", e)
        parts.append(f"*RFM分析异常: {e}*")

    parts.append("")
    return parts


def _generate_summary_section() -> List[str]:
    """生成报告总结段落。

    Returns:
        List[str]: 总结 Markdown 段落
    """
    return [
        "---",
        "## 📋 三、结论与建议",
        "",
        "> 💡 本报告由 AI Agent 自动生成。",
        "> 建议结合具体业务场景，关注以下要点：",
        "> 1. 高价值客户占比及其消费趋势变化",
        "> 2. 订单量异常波动的时间节点分析",
        "> 3. 流失风险客户的激活策略效果跟踪",
        "> 4. 各商品品类的动销率与库存健康度",
        "",
        "*报告完毕*",
    ]
