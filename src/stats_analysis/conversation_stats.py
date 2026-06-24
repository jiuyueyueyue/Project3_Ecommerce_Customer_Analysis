"""
conversation_stats.py
=====================
对话运营数据统计 —— 对标京小智数据分析看板。

核心指标：
    - 咨询总量 / 独立访客数
    - 意图分布 + 解决率
    - 转人工率（投诉/低置信/用户主动）
    - 热门问题 Top-N 排行
    - 询单流失率（未解决即离开）
    - FAQ 检索命中率
    - 平均首响时长 / 平均会话时长
"""
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class HotQuestion:
    """热门问题实体。"""
    question: str
    count: int
    category: str = ""
    avg_confidence: float = 0.0


@dataclass
class ConversationMetrics:
    """完整对话运营指标。

    对标京小智数据看板的 KPI 体系。
    """

    # 基础量
    total_sessions: int = 0
    total_messages: int = 0
    total_user_messages: int = 0
    total_assistant_messages: int = 0
    unique_users: int = 0

    # 意图分析
    intent_distribution: Dict[str, int] = field(default_factory=dict)
    intent_resolution_rate: Dict[str, float] = field(default_factory=dict)

    # 转人工分析
    transfer_total: int = 0
    transfer_rate: float = 0.0
    transfer_by_complaint: int = 0
    transfer_by_user_request: int = 0
    transfer_by_low_confidence: int = 0

    # 质量指标
    faq_hit_rate: float = 0.0
    avg_first_response_ms: float = 0.0
    avg_session_duration_seconds: float = 0.0

    # 流失分析
    inquiry_loss_count: int = 0       # 未解决即离开的会话数
    inquiry_loss_rate: float = 0.0

    # 热门问题
    hot_questions: List[HotQuestion] = field(default_factory=list)

    # 元数据
    generated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    period_start: str = ""
    period_end: str = ""


class StatsCollector:
    """对话统计收集器 —— 对标京小智数据分析引擎。

    数据来源：
        - DialogueEngine._dialogue_log（内存环形缓冲）
        - chat_log/ 目录的持久化日志（后续迭代接入）
    """

    def __init__(self) -> None:
        self._sessions: List[Dict[str, Any]] = []
        self._messages: List[Dict[str, Any]] = []
        # 对话结果记录（含解决状态）
        self._results: List[Dict[str, Any]] = []
        logger.info("StatsCollector 初始化")

    # ========================================================================
    # 数据录入
    # ========================================================================
    def record_session(self, session_data: Dict[str, Any]) -> None:
        """记录会话元数据。"""
        self._sessions.append(session_data)

    def record_message(self, message_data: Dict[str, Any]) -> None:
        """记录消息。"""
        self._messages.append(message_data)

    def record_dialogue_result(self, result: Dict[str, Any]) -> None:
        """记录单轮对话完整结果（来自 DialogueResult.to_dict()）。

        Args:
            result: DialogueResult 的字典表示
        """
        self._results.append(result)

    # ========================================================================
    # 指标计算
    # ========================================================================
    def compute_metrics(
        self,
        period_start: str = "",
        period_end: str = "",
    ) -> ConversationMetrics:
        """计算全量运营指标。

        Args:
            period_start: 统计周期起始（ISO格式）
            period_end:   统计周期截止

        Returns:
            ConversationMetrics: 完整指标
        """
        m = ConversationMetrics()
        m.period_start = period_start
        m.period_end = period_end or datetime.now().isoformat()

        if not self._results and not self._sessions:
            logger.warning("无统计数据")
            return m

        # ---- 基础量 ----
        m.total_sessions = len(self._sessions) or len(set(
            r.get("session_id", "") for r in self._results if r.get("session_id")
        ))
        m.total_messages = len(self._messages) or len(self._results)
        m.total_user_messages = sum(
            1 for msg in self._messages if msg.get("role") == "user"
        )
        m.total_assistant_messages = sum(
            1 for msg in self._messages if msg.get("role") == "assistant"
        )
        m.unique_users = len(set(
            s.get("user_id", "") for s in self._sessions if s.get("user_id")
        ))

        # ---- 意图分布 + 解决率 ----
        intent_counter: Counter = Counter()
        intent_resolved: Dict[str, int] = {}
        intent_total: Dict[str, int] = {}

        for r in self._results:
            intent = r.get("intent", "unknown")
            intent_counter[intent] += 1
            intent_total[intent] = intent_total.get(intent, 0) + 1
            # 非转人工 且 非兜底 = 视为已解决
            if not r.get("transfer_human") and not r.get("compliance_blocked"):
                if r.get("confidence", 0) >= 0.5:
                    intent_resolved[intent] = intent_resolved.get(intent, 0) + 1

        m.intent_distribution = dict(intent_counter)
        for k, v in intent_total.items():
            resolved = intent_resolved.get(k, 0)
            m.intent_resolution_rate[k] = round(resolved / v * 100, 1) if v > 0 else 0.0

        # ---- 转人工分析 ----
        for r in self._results:
            if r.get("transfer_human"):
                m.transfer_total += 1
                reason = r.get("transfer_reason", "")
                if "投诉" in reason or "complaint" in reason:
                    m.transfer_by_complaint += 1
                elif "用户" in reason or "keyword" in reason:
                    m.transfer_by_user_request += 1
                elif "低置信" in reason or "low" in reason.lower():
                    m.transfer_by_low_confidence += 1

        if m.total_sessions > 0:
            m.transfer_rate = round(m.transfer_total / m.total_sessions * 100, 1)

        # ---- FAQ 命中率 ----
        faq_results = [
            r for r in self._results if r.get("intent") == "faq"
        ]
        if faq_results:
            hits = sum(
                1 for r in faq_results
                if not r.get("transfer_human") and r.get("confidence", 0) >= 0.6
            )
            m.faq_hit_rate = round(hits / len(faq_results) * 100, 1)

        # ---- 响应时长 ----
        elapsed_times = [
            r.get("elapsed_ms", 0) for r in self._results if r.get("elapsed_ms")
        ]
        if elapsed_times:
            m.avg_first_response_ms = round(sum(elapsed_times) / len(elapsed_times), 1)

        # ---- 询单流失 ----
        # 定义为：最后一轮是兜底/转人工且用户未继续的会话
        session_last_result: Dict[str, Dict] = {}
        for r in self._results:
            sid = r.get("session_id", "")
            if sid:
                session_last_result[sid] = r

        for sid, last in session_last_result.items():
            if last.get("transfer_human") or last.get("confidence", 0) < 0.5:
                m.inquiry_loss_count += 1

        if m.total_sessions > 0:
            m.inquiry_loss_rate = round(
                m.inquiry_loss_count / m.total_sessions * 100, 1
            )

        # ---- 热门问题 Top-N ----
        m.hot_questions = self._compute_hot_questions(top_n=10)

        logger.info(
            "指标计算完成: sessions=%d transfer_rate=%.1f%% "
            "faq_hit=%.1f%% loss=%.1f%%",
            m.total_sessions, m.transfer_rate,
            m.faq_hit_rate, m.inquiry_loss_rate,
        )
        return m

    def _compute_hot_questions(self, top_n: int = 10) -> List[HotQuestion]:
        """从对话结果中提取热门问题 Top-N。

        Args:
            top_n: 返回 Top N

        Returns:
            List[HotQuestion]
        """
        question_counter: Counter = Counter()
        question_info: Dict[str, Dict] = {}

        for r in self._results:
            msg = r.get("user_message", "").strip()
            if not msg or len(msg) < 2:
                continue
            # 归一化：取前 40 字符作为问题摘要
            key = msg[:40]
            question_counter[key] += 1
            if key not in question_info:
                question_info[key] = {
                    "full": msg,
                    "intents": [],
                    "confidences": [],
                }
            question_info[key]["intents"].append(r.get("intent", ""))
            question_info[key]["confidences"].append(r.get("confidence", 0))

        hot = []
        for key, count in question_counter.most_common(top_n):
            info = question_info[key]
            # 确定主要类别
            intent_counts = Counter(info["intents"])
            main_intent = intent_counts.most_common(1)[0][0] if intent_counts else ""
            avg_conf = (
                sum(info["confidences"]) / len(info["confidences"])
                if info["confidences"] else 0
            )
            hot.append(HotQuestion(
                question=info["full"][:60],
                count=count,
                category=main_intent,
                avg_confidence=round(avg_conf, 3),
            ))

        return hot

    # ========================================================================
    # 管理
    # ========================================================================
    def reset(self) -> None:
        """重置全部统计数据。"""
        self._sessions.clear()
        self._messages.clear()
        self._results.clear()
        logger.info("统计数据已重置")

    def record_batch_from_engine(self, engine) -> int:
        """从 DialogueEngine 批量导入对话日志。

        Args:
            engine: DialogueEngine 实例

        Returns:
            int: 导入的条目数
        """
        log = engine.get_dialogue_log(limit=9999)
        for entry in log:
            self.record_dialogue_result(entry)
        logger.info("从对话引擎导入 %d 条记录", len(log))
        return len(log)
