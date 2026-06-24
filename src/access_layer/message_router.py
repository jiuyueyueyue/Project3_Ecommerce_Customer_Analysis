"""
message_router.py
=================
消息路由分发器 —— 意图 → 任务调度 → 回复生成。

完整消息处理管道:
    合规校验 → 意图识别 → 路由分发 → 任务执行 → 合规审查 → 回复

使用方式:
    from src.access_layer.message_router import MessageRouter
    router = MessageRouter()
    result = router.process_message("如何退换货？", session_id="abc123")
"""
import time
from typing import Any, Dict, Optional

from src.intent_bridge.intent_client import IntentClient
from src.intent_bridge.intent_schema import IntentResult
from utils.logger import get_logger

logger = get_logger(__name__)


class MessageRouter:
    """消息路由分发器 —— 集成合规校验 + 意图识别 + 任务编排。

    管道:
        1. 合规校验 (ComplianceChecker.check_input)
        2. 意图识别 (IntentClient.predict)
        3. 任务执行 (TaskOrchestrator.execute)
        4. 合规审查 (ComplianceChecker.check_output)
    """

    def __init__(
        self,
        intent_client: Optional[IntentClient] = None,
    ) -> None:
        """初始化消息路由。

        Args:
            intent_client: 意图识别客户端（None=自动创建）
        """
        self.intent_client = intent_client or IntentClient()

        # 延迟导入避免循环依赖
        from src.access_layer.compliance import ComplianceChecker
        self.compliance = ComplianceChecker()

        from src.agent_workflow.task_orchestrator import TaskOrchestrator
        self.orchestrator = TaskOrchestrator()

        logger.info("MessageRouter 初始化完成")

    def process_message(
        self,
        message: str,
        session_id: str = "",
        user_id: str = "",
        chat_history: str = "",
        consecutive_low_conf: int = 0,
    ) -> Dict[str, Any]:
        """处理单条用户消息的完整流程。

        Args:
            message:              用户消息文本
            session_id:           会话ID
            user_id:              用户ID
            chat_history:         对话历史
            consecutive_low_conf: 连续低置信度轮数

        Returns:
            Dict: {
                "reply": str,               # 回复内容
                "intent": str,              # 意图
                "confidence": float,        # 置信度
                "action": str,              # 执行动作
                "transfer_human": bool,     # 是否转人工
                "transfer_reason": str,     # 转人工原因
                "compliance_blocked": bool, # 是否被合规拦截
                "elapsed_ms": float,        # 总耗时
                "error": Optional[str],
            }
        """
        t_start = time.perf_counter()

        # ---- Step 1: 合规校验（输入层） ----
        compliance_result = self.compliance.check_input(message)
        if not compliance_result.passed:
            elapsed = (time.perf_counter() - t_start) * 1000
            logger.warning("消息被合规拦截: %s", compliance_result.blocked_reason)
            return {
                "reply": (
                    "为了维护良好的服务环境，您的问题暂时无法通过智能客服处理。"
                    "如有疑问，请拨打客服热线：400-XXX-XXXX。"
                ),
                "intent": "blocked",
                "confidence": 1.0,
                "action": "compliance_blocked",
                "transfer_human": False,
                "transfer_reason": compliance_result.blocked_reason,
                "compliance_blocked": True,
                "elapsed_ms": round(elapsed, 2),
                "error": None,
            }

        # ---- Step 2: 意图识别 ----
        intent_result = self.intent_client.predict(message)
        intent = intent_result.intent.value
        confidence = intent_result.confidence

        # ---- Step 3: 任务执行 ----
        context = {
            "message": message,
            "session_id": session_id,
            "user_id": user_id,
            "chat_history": chat_history,
            "consecutive_low_conf": consecutive_low_conf,
            "entities": intent_result.entities,
        }
        orchestration_result = self.orchestrator.execute(
            intent=intent,
            confidence=confidence,
            context=context,
        )

        # ---- Step 4: 合规审查（输出层） ----
        reply = orchestration_result.get("reply", "")
        if reply and not orchestration_result.get("transfer_human", False):
            output_check = self.compliance.check_output(reply)
            if output_check.verdict.value == "warn":
                # 使用清洗后的文本
                if output_check.sanitized_text:
                    reply = output_check.sanitized_text
                logger.warning("输出合规警告: %s", output_check.hit_keywords)

        elapsed = (time.perf_counter() - t_start) * 1000

        result = {
            "reply": reply,
            "intent": intent,
            "confidence": confidence,
            "action": orchestration_result.get("action", "unknown"),
            "transfer_human": orchestration_result.get("transfer_human", False),
            "transfer_reason": orchestration_result.get("transfer_reason", ""),
            "compliance_blocked": False,
            "elapsed_ms": round(elapsed, 2),
            "error": orchestration_result.get("error"),
        }

        logger.info(
            "消息处理完成: intent=%s conf=%.2f action=%s "
            "transfer=%s elapsed=%.0fms",
            intent,
            confidence,
            result["action"],
            result["transfer_human"],
            elapsed,
        )

        return result
