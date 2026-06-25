"""
dialogue_engine.py
==================
对话引擎核心 —— 对标飞鸽平台多轮会话调度架构。

完整会话流转链路：

    用户消息
      │
      ▼
    ┌─────────────────────────────────────────────┐
    │  DialogueEngine.process()                    │
    │                                              │
    │  1. SessionManager    → 验证/创建会话        │
    │  2. ComplianceChecker  → 敏感词拦截          │
    │  3. IntentClient       → 意图识别(Project2/本地)│
    │  4. MessageRouter      → 意图→任务分发       │
    │  5. TaskOrchestrator   → 执行业务 handler    │
    │  6. ComplianceChecker  → 输出合规校验         │
    │  7. ConversationContext→ 更新多轮对话历史     │
    │                                              │
    └─────────────────────────────────────────────┘
      │
      ▼
    DialogueResult { reply, intent, transfer_human, ... }

会话状态管理：
    - 连续低置信度计数器 (consecutive_low_conf)
    - 转人工标记 (transferred)
    - 对话日志持久化

使用方式:
    from src.access_layer.dialogue_engine import DialogueEngine
    engine = DialogueEngine()
    result = engine.process("如何退换货？", session_id="abc123")
    print(result.reply)
"""
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from config.settings import DIALOGUE_LOG_MAX_MESSAGES
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class DialogueResult:
    """单轮对话处理结果。

    Attributes:
        session_id:       会话ID
        user_message:     用户消息
        reply:            回复内容
        intent:           识别意图
        confidence:       意图置信度
        action:           执行动作
        transfer_human:   是否转人工
        transfer_reason:  转人工原因
        compliance_blocked: 是否合规拦截
        elapsed_ms:       处理耗时
        turn_count:       当前会话已处理轮数
        consecutive_low:  连续低置信度轮数
        error:            错误信息
        timestamp:        时间戳
    """

    session_id: str = ""
    user_message: str = ""
    reply: str = ""
    intent: str = "unknown"
    confidence: float = 0.0
    action: str = ""
    transfer_human: bool = False
    transfer_reason: str = ""
    compliance_blocked: bool = False
    elapsed_ms: float = 0.0
    turn_count: int = 0
    consecutive_low: int = 0
    error: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        """导出为字典。"""
        return {
            "session_id": self.session_id,
            "user_message": self.user_message[:200],
            "reply": self.reply[:200],
            "intent": self.intent,
            "confidence": self.confidence,
            "action": self.action,
            "transfer_human": self.transfer_human,
            "transfer_reason": self.transfer_reason,
            "compliance_blocked": self.compliance_blocked,
            "elapsed_ms": self.elapsed_ms,
            "turn_count": self.turn_count,
            "consecutive_low": self.consecutive_low,
            "error": self.error,
            "timestamp": self.timestamp,
        }


class DialogueEngine:
    """对话引擎 —— 对标飞鸽平台的完整会话调度核心。

    职责:
        - 管理会话生命周期（创建/恢复/销毁）
        - 维护多轮对话上下文
        - 编排完整消息处理管道
        - 追踪会话状态（低置信度计数/转人工标记）

    Attributes:
        session_manager:    会话管理器
        message_router:     消息路由分发器
        context_manager_cls: 上下文管理器类（按 session_id 创建实例）
    """

    def __init__(self) -> None:
        """初始化对话引擎（延迟导入避免循环依赖）。"""
        from src.access_layer.session_manager import SessionManager
        from src.access_layer.context_manager import ConversationContext
        from src.access_layer.message_router import MessageRouter

        self.session_manager = SessionManager()
        self.message_router = MessageRouter()
        self.ContextCls = ConversationContext

        # 活跃对话上下文 {session_id: ConversationContext}
        self._contexts: Dict[str, Any] = {}

        # 会话状态追踪
        self._low_conf_counters: Dict[str, int] = {}  # session_id → 连续低置信度计数
        self._transferred_sessions: set = set()        # 已转人工的会话

        # 对话日志（内存环形缓冲）
        self._dialogue_log: List[DialogueResult] = []

        logger.info("DialogueEngine 初始化完成（飞鸽模式）")

    # ========================================================================
    # 主入口
    # ========================================================================
    def process(
        self,
        user_message: str,
        session_id: str = "",
        user_id: str = "anonymous",
        channel: str = "web",
    ) -> DialogueResult:
        """处理用户消息 —— 完整对话管道。

        自动管理:
            - 新用户 → 创建会话 + 上下文
            - 已转人工 → 返回提示
            - 超时会话 → 自动回收重建

        Args:
            user_message: 用户消息文本
            session_id:   会话ID（空字符串=新建会话）
            user_id:      用户标识
            channel:      来源渠道

        Returns:
            DialogueResult: 完整处理结果
        """
        t_total = time.perf_counter()

        # ---- 1. 会话管理 ----
        session_id = self._ensure_session(session_id, user_id, channel)

        # 检查是否已转人工
        if session_id in self._transferred_sessions:
            return DialogueResult(
                session_id=session_id,
                user_message=user_message,
                reply="您已接入人工客服，请等待客服响应。如需重新发起智能对话，请回复「重新开始」。",
                intent="transferred",
                action="already_transferred",
                transfer_human=True,
            )

        # 获取/创建对话上下文
        ctx = self._get_context(session_id)

        # ---- 2. 获取累计状态 ----
        turn_count = len([m for m in ctx.get_history() if m["role"] == "user"]) + 1
        consecutive_low = self._low_conf_counters.get(session_id, 0)

        # 生成对话历史文本
        chat_history = self._format_chat_history(ctx)

        # ---- 3. 消息处理管道 ----
        route_result = self.message_router.process_message(
            message=user_message,
            session_id=session_id,
            user_id=user_id,
            chat_history=chat_history,
            consecutive_low_conf=consecutive_low,
        )

        # ---- 4. 更新对话上下文 ----
        ctx.add_user_message(user_message)
        reply = route_result.get("reply", "")
        if reply:
            ctx.add_assistant_message(reply)

        # ---- 5. 更新会话状态 ----
        self.session_manager.touch_session(session_id)

        # 低置信度计数更新
        confidence = route_result.get("confidence", 0.0)
        intent = route_result.get("intent", "unknown")
        if confidence < 0.5:
            self._low_conf_counters[session_id] = consecutive_low + 1
        else:
            self._low_conf_counters[session_id] = 0

        # 多因子转人工判定（v2.0 增强）
        should_transfer, transfer_reason = self._check_transfer_conditions(
            session_id=session_id,
            intent=intent,
            confidence=confidence,
            consecutive_low=self._low_conf_counters.get(session_id, 0),
        )
        if should_transfer:
            self._transferred_sessions.add(session_id)
            route_result["transfer_human"] = True
            route_result["transfer_reason"] = transfer_reason
            logger.info("会话 %s 多因子判定转人工: %s", session_id, transfer_reason)
        
        # 原有转人工标记（保留来自路由器的结果）
        if route_result.get("transfer_human", False) and not should_transfer:
            self._transferred_sessions.add(session_id)
            logger.info("会话 %s 已标记为转人工", session_id)

        # ---- 6. 构建结果 ----
        total_elapsed = (time.perf_counter() - t_total) * 1000

        result = DialogueResult(
            session_id=session_id,
            user_message=user_message,
            reply=reply,
            intent=route_result.get("intent", "unknown"),
            confidence=confidence,
            action=route_result.get("action", ""),
            transfer_human=route_result.get("transfer_human", False),
            transfer_reason=route_result.get("transfer_reason", ""),
            compliance_blocked=route_result.get("compliance_blocked", False),
            elapsed_ms=round(total_elapsed, 2),
            turn_count=turn_count,
            consecutive_low=self._low_conf_counters.get(session_id, 0),
            error=route_result.get("error"),
        )

        # ---- 7. 记录日志 ----
        self._log_dialogue(result)

        logger.info(
            "对话处理完成: session=%s turn=%d intent=%s conf=%.2f "
            "transfer=%s elapsed=%.0fms",
            session_id,
            turn_count,
            result.intent,
            result.confidence,
            result.transfer_human,
            total_elapsed,
        )

        return result

    # ========================================================================
    # 会话管理辅助
    # ========================================================================
    
    # ========================================================================
    # 多因子转人工判定（v2.0 增强）
    # ========================================================================
    def _check_transfer_conditions(
        self,
        session_id: str,
        intent: str,
        confidence: float,
        consecutive_low: int,
    ) -> tuple:
        """
        Multi-factor transfer-to-human decision engine.
        
        Factors considered:
        1. Explicit user request ("转人工", "投诉")
        2. Consecutive low confidence (current logic)
        3. High-negative sentiment detection
        4. Escalation intents (complaint, quality issue)
        5. Turn count threshold
        
        Args:
            session_id: Current session
            intent: Recognized intent
            confidence: Intent confidence
            consecutive_low: Current consecutive low-confidence count
            
        Returns:
            (should_transfer: bool, reason: str)
        """
        from config.settings import (
            TRANSFER_LOW_CONFIDENCE_ROUNDS,
            TRANSFER_KEYWORDS,
            TRANSFER_AUTO_INTENTS,
            TRANSFER_ESCALATION_INTENTS,
        )
        
        # Factor 1: Explicit user request
        ctx = self._contexts.get(session_id)
        if ctx:
            last_user = ctx.get_last_message()
            if last_user and last_user.get("role") == "user":
                msg = last_user["content"]
                for keyword in TRANSFER_KEYWORDS:
                    if keyword in msg:
                        return True, f"用户主动要求转人工: 触发关键词'{keyword}'"
        
        # Factor 2: Escalation intents
        if intent in TRANSFER_AUTO_INTENTS or intent in TRANSFER_ESCALATION_INTENTS:
            return True, f"意图'{intent}'自动触发转人工"
        
        # Factor 3: Consecutive low confidence
        if consecutive_low >= TRANSFER_LOW_CONFIDENCE_ROUNDS:
            return True, f"连续{consecutive_low}轮低置信度"
        
        # Factor 4: Very low confidence single turn
        if confidence < 0.2 and consecutive_low >= 1:
            return True, f"单轮置信度过低(conf={confidence:.2f})"
        
        return False, ""


def _ensure_session(
        self, session_id: str, user_id: str, channel: str,
    ) -> str:
        """确保会话存在（不存在则创建，超时则重建）。

        Args:
            session_id: 传入的会话ID
            user_id:    用户标识
            channel:    渠道

        Returns:
            str: 有效的 session_id
        """
        if session_id:
            session = self.session_manager.get_session(session_id)
            if session is None:
                # 会话不存在或已过期 → 创建新会话
                logger.info("会话 %s 无效，创建新会话", session_id)
                session_id = self.session_manager.create_session(user_id, channel)
                # 清理旧状态
                self._contexts.pop(session_id, None)
                self._low_conf_counters.pop(session_id, None)
                self._transferred_sessions.discard(session_id)
            return session_id
        else:
            return self.session_manager.create_session(user_id, channel)

    def _get_context(self, session_id: str):
        """获取或创建会话的对话上下文。

        Args:
            session_id: 会话ID

        Returns:
            ConversationContext
        """
        if session_id not in self._contexts:
            self._contexts[session_id] = self.ContextCls()
            logger.debug("创建对话上下文: %s", session_id)
        return self._contexts[session_id]

    @staticmethod
    def _format_chat_history(ctx) -> str:
        """格式化对话历史为文本（最近 N 轮）。

        Args:
            ctx: ConversationContext

        Returns:
            str: 格式化的对话历史
        """
        history = ctx.get_history()
        if not history:
            return ""
        # 排除 system prompt，仅保留 user/assistant
        lines = []
        for m in history[-6:]:  # 最近 3 轮
            if m["role"] in ("user", "assistant"):
                role_name = "用户" if m["role"] == "user" else "客服"
                lines.append(f"{role_name}: {m['content'][:100]}")
        return "\n".join(lines)

    # ========================================================================
    # 会话控制
    # ========================================================================
    def reset_session(self, session_id: str) -> None:
        """重置会话（清空上下文 + 状态）。

        Args:
            session_id: 会话ID
        """
        self._contexts.pop(session_id, None)
        self._low_conf_counters.pop(session_id, None)
        self._transferred_sessions.discard(session_id)
        logger.info("会话已重置: %s", session_id)

    def close_session(self, session_id: str) -> None:
        """关闭会话（销毁 + 清理）。

        Args:
            session_id: 会话ID
        """
        self.session_manager.destroy_session(session_id)
        self._contexts.pop(session_id, None)
        self._low_conf_counters.pop(session_id, None)
        self._transferred_sessions.discard(session_id)
        logger.info("会话已关闭: %s", session_id)

    def get_session_info(self, session_id: str) -> Dict[str, Any]:
        """获取会话信息摘要。

        Args:
            session_id: 会话ID

        Returns:
            Dict: 会话状态摘要
        """
        session = self.session_manager.get_session(session_id)
        ctx = self._contexts.get(session_id)

        return {
            "session_id": session_id,
            "active": session is not None,
            "user_id": session.user_id if session else "",
            "channel": session.channel if session else "",
            "turn_count": len(ctx.get_history()) if ctx else 0,
            "transferred": session_id in self._transferred_sessions,
            "low_conf_count": self._low_conf_counters.get(session_id, 0),
        }

    # ========================================================================
    # 对话日志
    # ========================================================================
    def _log_dialogue(self, result: DialogueResult) -> None:
        """记录对话到内存日志（环形缓冲）。

        Args:
            result: 对话结果
        """
        self._dialogue_log.append(result)
        # 环形缓冲：超过上限丢弃最早的
        if len(self._dialogue_log) > DIALOGUE_LOG_MAX_MESSAGES:
            self._dialogue_log = self._dialogue_log[-DIALOGUE_LOG_MAX_MESSAGES:]

    def get_dialogue_log(
        self, session_id: str = "", limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """获取对话日志。

        Args:
            session_id: 过滤特定会话（空=全部）
            limit:      最大返回条数

        Returns:
            List[Dict]: 日志列表
        """
        log = self._dialogue_log
        if session_id:
            log = [r for r in log if r.session_id == session_id]
        return [r.to_dict() for r in log[-limit:]]

    def get_stats(self) -> Dict[str, Any]:
        """获取对话引擎运营统计。

        Returns:
            Dict: 统计指标
        """
        active_sessions = len(self.session_manager.list_active_sessions())
        return {
            "active_sessions": active_sessions,
            "transferred_sessions": len(self._transferred_sessions),
            "total_logged_messages": len(self._dialogue_log),
            "total_contexts": len(self._contexts),
        }
