"""
report_generator.py
===================
运营报表生成器 —— 对标京小智自动化报表。

生成类型：
    - 日报：每日核心指标 + 异常标注
    - 周报：周趋势对比 + 热门问题 Top-10
    - 月报：月度汇总 + 环比分析 + 优化建议

输出目录：output/reports/
"""
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

from config.settings import OUTPUT_REPORTS_DIR
from src.stats_analysis.conversation_stats import ConversationMetrics, HotQuestion
from utils.file_utils import ensure_dir
from utils.logger import get_logger

logger = get_logger(__name__)


class ReportGenerator:
    """运营报表生成器。

    TODO (商业化迭代):
        - Jinja2 HTML 模板渲染 → 邮件自动推送
        - WeasyPrint PDF 导出 → 管理层每日简报
        - APScheduler 定时任务 → 每周一早 9:00 自动生成
        - Grafana / Metabase 对接 → 实时 BI 看板
    """

    def __init__(self, output_dir: Optional[Path] = None) -> None:
        self.output_dir = output_dir or OUTPUT_REPORTS_DIR
        ensure_dir(self.output_dir)
        logger.info("ReportGenerator 初始化: %s", self.output_dir)

    # ========================================================================
    # 日报
    # ========================================================================
    def generate_daily_report(
        self,
        metrics: ConversationMetrics,
    ) -> Path:
        """生成运营日报 —— 单日核心指标 + 异常标注。

        Args:
            metrics: 日度统计指标

        Returns:
            Path: 报告文件路径
        """
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        filepath = self.output_dir / f"daily_report_{date_str}.md"

        lines = self._build_header(f"电商智能客服运营日报", date_str, now)
        lines.extend(self._build_kpi_section(metrics))
        lines.extend(self._build_intent_section(metrics))
        lines.extend(self._build_transfer_section(metrics))
        lines.extend(self._build_alerts_section(metrics))
        lines.extend(self._build_footer("日报"))

        filepath.write_text("\n".join(lines), encoding="utf-8")
        logger.info("日报已生成: %s", filepath.name)
        return filepath

    # ========================================================================
    # 周报
    # ========================================================================
    def generate_weekly_report(
        self,
        metrics: ConversationMetrics,
        previous_week_metrics: Optional[ConversationMetrics] = None,
    ) -> Path:
        """生成运营周报 —— 周趋势 + 环比 + 热门问题 Top-10。

        Args:
            metrics:              本周统计指标
            previous_week_metrics: 上周指标（用于环比）

        Returns:
            Path: 报告文件路径
        """
        now = datetime.now()
        monday = (now - timedelta(days=now.weekday())).strftime("%Y-%m-%d")
        sunday = now.strftime("%Y-%m-%d")
        filepath = self.output_dir / f"weekly_report_{monday}_{sunday}.md"

        lines = self._build_header(
            "电商智能客服运营周报",
            f"{monday} ~ {sunday}",
            now,
        )
        lines.extend(self._build_kpi_section(metrics))
        lines.extend(self._build_wow_comparison(metrics, previous_week_metrics))
        lines.extend(self._build_intent_section(metrics))
        lines.extend(self._build_hot_questions_section(metrics.hot_questions, top_n=10))
        lines.extend(self._build_transfer_section(metrics))
        lines.extend(self._build_recommendations(metrics))
        lines.extend(self._build_footer("周报"))

        filepath.write_text("\n".join(lines), encoding="utf-8")
        logger.info("周报已生成: %s", filepath.name)
        return filepath

    # ========================================================================
    # 月报
    # ========================================================================
    def generate_monthly_report(
        self,
        metrics: ConversationMetrics,
        previous_month_metrics: Optional[ConversationMetrics] = None,
    ) -> Path:
        """生成运营月报 —— 月度汇总 + 环比 + 趋势分析 + 优化建议。

        Args:
            metrics:                本月统计指标
            previous_month_metrics: 上月指标（用于环比）

        Returns:
            Path: 报告文件路径
        """
        now = datetime.now()
        month_str = now.strftime("%Y-%m")
        filepath = self.output_dir / f"monthly_report_{month_str}.md"

        lines = self._build_header(
            "电商智能客服运营月报",
            f"{month_str}",
            now,
        )
        lines.extend(self._build_kpi_section(metrics))
        lines.extend(self._build_mom_comparison(metrics, previous_month_metrics))
        lines.extend(self._build_intent_section(metrics))
        lines.extend(self._build_hot_questions_section(metrics.hot_questions))
        lines.extend(self._build_transfer_section(metrics))
        lines.extend(self._build_inquiry_loss_section(metrics))
        lines.extend(self._build_recommendations(metrics))
        lines.extend([
            "",
            "## 六、下月优化建议",
            "",
            f"1. **降低转人工率**：当前 {metrics.transfer_rate}%，目标 < 10%",
            "   - 优化 FAQ 知识库覆盖率",
            "   - 增加高频问题自助解决方案",
            "2. **提升意图解决率**：关注低解决率意图类型",
            "3. **热门问题知识库补充**：将 Top-10 热门问题纳入 FAQ 文档",
            "4. **询单流失挽回**：对流失用户推送优惠券/客服回访",
        ])
        lines.extend(self._build_footer("月报"))

        filepath.write_text("\n".join(lines), encoding="utf-8")
        logger.info("月报已生成: %s", filepath.name)
        return filepath

    # ========================================================================
    # 报告章节构建器
    # ========================================================================
    @staticmethod
    def _build_header(title: str, period: str, now: datetime) -> List[str]:
        return [
            f"# {title}",
            f"**统计周期**: {period}",
            f"**生成时间**: {now.strftime('%Y-%m-%d %H:%M:%S')}",
            f"**生成方式**: AI Agent 自动生成",
            "",
        ]

    @staticmethod
    def _build_kpi_section(m: ConversationMetrics) -> List[str]:
        return [
            "## 一、核心 KPI",
            "",
            "| 指标 | 数值 | 说明 |",
            "|------|------|------|",
            f"| 咨询总量 | {m.total_sessions} 次 | 统计周期内总会话数 |",
            f"| 独立用户 | {m.unique_users} 人 | 去重后用户数 |",
            f"| 消息总量 | {m.total_messages} 条 | 用户+客服消息总数 |",
            f"| 转人工率 | {m.transfer_rate}% | 触发转人工的会话占比 |",
            f"| FAQ 命中率 | {m.faq_hit_rate}% | FAQ意图中有效解决比例 |",
            f"| 询单流失率 | {m.inquiry_loss_rate}% | 未解决即离开比例 |",
            f"| 平均响应 | {m.avg_first_response_ms:.0f} ms | 单轮平均处理耗时 |",
            "",
        ]

    @staticmethod
    def _build_intent_section(m: ConversationMetrics) -> List[str]:
        lines = ["## 二、意图分布与解决率", ""]
        if not m.intent_distribution:
            lines.append("（暂无意图数据）")
            return lines

        total = sum(m.intent_distribution.values())
        lines.append("| 意图 | 数量 | 占比 | 解决率 |")
        lines.append("|------|------|------|--------|")

        for intent, count in sorted(
            m.intent_distribution.items(),
            key=lambda x: x[1], reverse=True,
        ):
            pct = count / total * 100 if total > 0 else 0
            resolution = m.intent_resolution_rate.get(intent, 0)
            lines.append(f"| {intent} | {count} | {pct:.1f}% | {resolution}% |")

        lines.append("")
        return lines

    @staticmethod
    def _build_hot_questions_section(
        questions: List[HotQuestion], top_n: int = 10,
    ) -> List[str]:
        lines = ["## 三、热门问题 Top-10", ""]
        if not questions:
            lines.append("（暂无热门问题数据）")
            lines.append("")
            return lines

        lines.append("| 排名 | 问题 | 次数 | 类别 | 平均置信度 |")
        lines.append("|------|------|------|------|------------|")
        for i, q in enumerate(questions[:top_n], 1):
            lines.append(
                f"| {i} | {q.question[:40]} | {q.count} | "
                f"{q.category} | {q.avg_confidence:.2f} |"
            )
        lines.append("")
        return lines

    @staticmethod
    def _build_transfer_section(m: ConversationMetrics) -> List[str]:
        return [
            "## 四、转人工分析",
            "",
            "| 转人工原因 | 次数 | 占比 |",
            "|------------|------|------|",
            f"| 投诉自动转接 | {m.transfer_by_complaint} | {_pct(m.transfer_by_complaint, m.transfer_total)} |",
            f"| 用户主动要求 | {m.transfer_by_user_request} | {_pct(m.transfer_by_user_request, m.transfer_total)} |",
            f"| 低置信度触发 | {m.transfer_by_low_confidence} | {_pct(m.transfer_by_low_confidence, m.transfer_total)} |",
            f"| **合计** | **{m.transfer_total}** | **{m.transfer_rate}%** |",
            "",
        ]

    @staticmethod
    def _build_inquiry_loss_section(m: ConversationMetrics) -> List[str]:
        return [
            "## 五、询单流失分析",
            "",
            f"- 流失会话数：{m.inquiry_loss_count}",
            f"- 流失率：{m.inquiry_loss_rate}%",
            f"- 定义：最后一轮为转人工/低置信度兜底且未继续的会话",
            "",
        ]

    @staticmethod
    def _build_wow_comparison(
        current: ConversationMetrics,
        previous: Optional[ConversationMetrics],
    ) -> List[str]:
        """周环比分析。"""
        if previous is None or previous.total_sessions == 0:
            return []
        lines = ["### 周环比趋势", ""]
        lines.append("| 指标 | 上周 | 本周 | 环比 |")
        lines.append("|------|------|------|------|")

        for label, key in [
            ("咨询总量", "total_sessions"),
            ("转人工率", "transfer_rate"),
            ("FAQ命中率", "faq_hit_rate"),
            ("流失率", "inquiry_loss_rate"),
        ]:
            prev_val = getattr(previous, key, 0)
            curr_val = getattr(current, key, 0)
            if prev_val > 0 and isinstance(curr_val, (int, float)):
                change = round((curr_val - prev_val) / prev_val * 100, 1)
                arrow = "+" if change > 0 else ""
                lines.append(f"| {label} | {prev_val} | {curr_val} | {arrow}{change}% |")
            else:
                lines.append(f"| {label} | {prev_val} | {curr_val} | - |")

        lines.append("")
        return lines

    @staticmethod
    def _build_mom_comparison(
        current: ConversationMetrics,
        previous: Optional[ConversationMetrics],
    ) -> List[str]:
        """月环比分析（与周环比格式相同，标题不同）。"""
        if previous is None or previous.total_sessions == 0:
            return ["### 月环比趋势", "", "（上月无数据，无法对比）", ""]
        # 复用周环比格式
        result = []
        result.append("### 月环比趋势")
        result.append("")
        result.extend(
            ReportGenerator._build_wow_comparison(current, previous)
        )
        return result

    @staticmethod
    def _build_alerts_section(m: ConversationMetrics) -> List[str]:
        """异常指标预警。"""
        alerts = []
        if m.transfer_rate > 20:
            alerts.append(f"- [WARN] 转人工率 {m.transfer_rate}% 超过 20% 警戒线")
        if m.faq_hit_rate < 50 and m.total_sessions > 10:
            alerts.append(f"- [WARN] FAQ 命中率 {m.faq_hit_rate}% 低于 50%")
        if m.inquiry_loss_rate > 30 and m.total_sessions > 10:
            alerts.append(f"- [WARN] 询单流失率 {m.inquiry_loss_rate}% 超过 30%")

        if not alerts:
            return []
        return [
            "",
            "## 异常预警",
            "",
        ] + alerts + [""]

    @staticmethod
    def _build_recommendations(m: ConversationMetrics) -> List[str]:
        """基于数据给出行动建议。"""
        recs = []
        if m.transfer_rate > 15:
            recs.append("- 转人工率偏高，建议扩充 FAQ 知识库覆盖高频转人工问题")
        if m.faq_hit_rate < 70:
            recs.append("- FAQ 命中率偏低，建议检查知识库内容与用户实际问题的匹配度")
        if m.inquiry_loss_rate > 20:
            recs.append("- 询单流失率高，建议增加主动挽留话术或优惠券弹窗")
        if not recs:
            return []
        return [
            "",
            "## 运营建议",
            "",
        ] + recs + [""]

    @staticmethod
    
    def export_to_csv(self, metrics: "ConversationMetrics", filepath: str = None) -> str:
        """Export conversation metrics to CSV for further analysis.
        
        Args:
            metrics: Conversation metrics to export
            filepath: Output CSV path (default: output/reports/export.csv)
            
        Returns:
            str: Path to the exported CSV file
        """
        from datetime import datetime
        import csv, io
        
        filepath = filepath or str(self.output_dir / f"export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        
        rows = []
        # Intent distribution
        for intent, count in metrics.intent_distribution.items():
            res_rate = metrics.intent_resolution_rate.get(intent, 0)
            rows.append({
                "metric": "intent_distribution",
                "category": intent,
                "value": count,
                "sub_value": res_rate,
            })
        
        # KPI summary
        kpis = [
            ("total_sessions", metrics.total_sessions, ""),
            ("unique_users", metrics.unique_users, ""),
            ("total_messages", metrics.total_messages, ""),
            ("transfer_rate", metrics.transfer_rate, "%"),
            ("faq_hit_rate", metrics.faq_hit_rate, "%"),
            ("inquiry_loss_rate", metrics.inquiry_loss_rate, "%"),
            ("avg_response_ms", metrics.avg_first_response_ms, "ms"),
        ]
        for name, val, unit in kpis:
            rows.append({"metric": name, "category": "", "value": val, "sub_value": unit})
        
        path = pathlib.Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=["metric", "category", "value", "sub_value"])
            writer.writeheader()
            writer.writerows(rows)
        
        logger.info("Metrics exported to CSV: %s", path)
        return str(path)


def _build_footer(report_type: str) -> List[str]:
        return [
            "---",
            "",
            f"> 本{report_type}由 AI Agent 自动生成 | "
            f"Project3 电商智能客服系统",
            "> 对标：京小智 / 飞鸽 数据分析看板",
            "",
        ]


def _pct(part: int, total: int) -> str:
    """安全计算百分比。"""
    if total == 0:
        return "0%"
    return f"{round(part / total * 100, 1)}%"
