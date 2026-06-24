"""
task_orchestrator.py
====================
Agent 任务编排执行器 —— 对标京小智 DM (Dialogue Manager)。

职责：
    1. 接收意图分类结果 → 匹配任务 → 执行 handler → 返回回复
    2. 集成 RAG 问答、模拟业务 API、转人工流程
    3. 异常降级与超时保护

意图 → 执行映射:
    faq          → RAGQAEngine.ask()
    order_query  → OrderAPI.query_by_id()
    logistics    → LogisticsAPI.track()
    after_sales  → AfterSalesAPI + RAG 混合
    complaint    → 自动转人工
    chitchat     → 预设闲聊回复
    unknown      → 澄清追问 / 连续低置信度转人工
"""
import time
from typing import Any, Dict, Optional

from src.agent_workflow.task_definitions import (
    TASK_REGISTRY,
    TaskDefinition,
    get_task_by_intent,
    should_transfer_human,
)
from utils.logger import get_logger

logger = get_logger(__name__)


class TaskOrchestrator:
    """Agent 任务编排执行器。

    核心方法:
        execute(): 根据意图执行对应业务 handler，返回 (reply, metadata)
    """

    def __init__(self) -> None:
        self._init_handlers()
        logger.info("TaskOrchestrator 初始化: %d 个任务就绪", len(TASK_REGISTRY))

    def _init_handlers(self) -> None:
        """延迟初始化各任务的业务 handler 引用。

        采用延迟导入避免循环依赖。
        """
        # RAG 问答 handler
        try:
            from src.rag_kb_engine.qa_engine import RAGQAEngine
            self._rag_engine = RAGQAEngine()
            TASK_REGISTRY["faq"].handler = self._handle_faq
            TASK_REGISTRY["after_sales"].handler = self._handle_after_sales
            logger.debug("RAG handler 已绑定")
        except Exception as e:
            logger.warning("RAG 引擎不可用: %s", e)
            self._rag_engine = None

        # 业务 API handler
        try:
            from src.biz_api_mock.order_api import OrderAPI
            from src.biz_api_mock.logistics_api import LogisticsAPI
            self._order_api = OrderAPI()
            self._logistics_api = LogisticsAPI()
            TASK_REGISTRY["order_lookup"].handler = self._handle_order_lookup
            TASK_REGISTRY["logistics_track"].handler = self._handle_logistics_track
            logger.debug("业务 API handler 已绑定")
        except Exception as e:
            logger.warning("业务 API 不可用: %s", e)
            self._order_api = None
            self._logistics_api = None

        # 闲聊 + 澄清 + 转人工 handler（无外部依赖）
        TASK_REGISTRY["chitchat"].handler = self._handle_chitchat
        TASK_REGISTRY["clarify"].handler = self._handle_clarify
        TASK_REGISTRY["transfer_human"].handler = self._handle_transfer_human

    # ========================================================================
    # 主执行入口
    # ========================================================================
    def execute(
        self,
        intent: str,
        confidence: float,
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """根据意图执行对应任务，返回回复。

        Args:
            intent:     意图名称
            confidence: 意图置信度
            context:    {
                "message": str,        # 用户消息
                "session_id": str,     # 会话ID
                "user_id": str,        # 用户ID
                "chat_history": str,   # 对话历史
                "consecutive_low_conf": int,  # 连续低置信度轮数
                "entities": dict,      # 意图实体
            }

        Returns:
            Dict: {
                "reply": str,              # 回复内容
                "action": str,             # 执行的动作
                "intent": str,             # 使用的意图
                "confidence": float,       # 置信度
                "transfer_human": bool,    # 是否转人工
                "transfer_reason": str,    # 转人工原因
                "elapsed_ms": float,       # 执行耗时
                "error": Optional[str],    # 错误信息
            }
        """
        t_start = time.perf_counter()
        user_msg = context.get("message", "")
        consecutive_low = context.get("consecutive_low_conf", 0)

        # ---- 转人工检测 ----
        should_transfer, transfer_reason = should_transfer_human(
            intent, user_msg, consecutive_low,
        )
        if should_transfer:
            reply = self._handle_transfer_human({"reason": transfer_reason})
            elapsed = (time.perf_counter() - t_start) * 1000
            logger.info("触发转人工: %s", transfer_reason)
            return {
                "reply": reply,
                "action": "transfer_human",
                "intent": intent,
                "confidence": confidence,
                "transfer_human": True,
                "transfer_reason": transfer_reason,
                "elapsed_ms": round(elapsed, 2),
                "error": None,
            }

        # ---- 查找任务 ----
        task = get_task_by_intent(intent)
        logger.info("执行任务: intent=%s → %s (%.2f)", intent, task.display_name, confidence)

        # ---- 执行 handler ----
        reply = ""
        error = None
        try:
            if task.handler is not None:
                reply = task.handler(context)
            else:
                reply = (
                    f"抱歉，{task.display_name}功能暂未开放。"
                    "建议联系人工客服获取帮助。"
                )
                logger.warning("任务 '%s' 无 handler", task.task_type.value)
        except Exception as e:
            logger.error("任务执行失败 [%s]: %s", task.task_type.value, e, exc_info=True)
            reply = "抱歉，处理您的请求时出现了问题，请稍后重试或联系人工客服。"
            error = str(e)

        elapsed = (time.perf_counter() - t_start) * 1000

        return {
            "reply": reply,
            "action": task.task_type.value,
            "intent": intent,
            "confidence": confidence,
            "transfer_human": False,
            "transfer_reason": "",
            "elapsed_ms": round(elapsed, 2),
            "error": error,
        }

    # ========================================================================
    # 业务 Handler 实现
    # ========================================================================
    def _handle_faq(self, context: Dict[str, Any]) -> str:
        """FAQ → RAG 知识库问答。"""
        msg = context.get("message", "")
        chat_history = context.get("chat_history", "")

        if self._rag_engine is None:
            return "抱歉，知识库问答服务暂不可用。请尝试联系人工客服。"

        answer = self._rag_engine.ask(msg, chat_history=chat_history)
        if answer.is_fallback:
            return answer.answer  # 已包含转人工引导
        return answer.answer

    def _handle_order_lookup(self, context: Dict[str, Any]) -> str:
        """订单查询 → 调用 OrderAPI。"""
        entities = context.get("entities", {})
        order_id = entities.get("order_id", "")

        if self._order_api is None:
            return "订单查询服务暂不可用，请联系人工客服查询。"

        if order_id:
            order = self._order_api.query_by_id(order_id)
            if order:
                return (
                    f"您的订单 {order_id} 状态为「{order['status']}」，"
                    f"金额 ¥{order['amount']:.2f}，"
                    f"下单时间 {order.get('created_at', '未知')}。"
                )
            return f"未找到订单 {order_id}，请确认订单号是否正确。"

        # 无订单号时引导
        return "请提供您的订单号，我可以帮您查询订单状态。格式如：INV123456"

    def _handle_logistics_track(self, context: Dict[str, Any]) -> str:
        """物流追踪 → 调用 LogisticsAPI。"""
        entities = context.get("entities", {})
        tracking_no = entities.get("tracking_number", "")

        if self._logistics_api is None:
            return "物流查询服务暂不可用，请联系人工客服查询。"

        if tracking_no:
            track = self._logistics_api.track(tracking_no)
            if track:
                return (
                    f"物流单号 {tracking_no}：当前状态「{track['status']}」，"
                    f"位置「{track['location']}」，{track.get('estimated_delivery', '')}。"
                )
            return f"未找到物流单号 {tracking_no}，请确认单号是否正确。"

        return "请提供您的物流单号，我可以帮您查询配送进度。"

    def _handle_after_sales(self, context: Dict[str, Any]) -> str:
        """售后处理 → RAG 检索 + 模拟售后流程指引。"""
        msg = context.get("message", "")
        chat_history = context.get("chat_history", "")

        # 优先用 RAG 检索售后政策
        if self._rag_engine is not None:
            answer = self._rag_engine.ask(msg, chat_history=chat_history)
            if not answer.is_fallback:
                return answer.answer

        # RAG 不可用时的固定话术
        return (
            "收到您的售后需求，我为您整理了以下流程：\n"
            "1. 请在订单详情页点击「申请售后」\n"
            "2. 选择售后类型（退货/换货/退款）并填写原因\n"
            "3. 客服将在1个工作日内审核\n\n"
            "如需加急处理，可联系人工客服。"
        )

    def _handle_clarify(self, context: Dict[str, Any]) -> str:
        """澄清追问 —— 引导用户说明意图。"""
        return (
            "抱歉，我没太理解您的问题。您是想咨询：\n"
            "1. 订单/物流相关问题？\n"
            "2. 退换货或售后政策？\n"
            "3. 其他问题？\n\n"
            "请简单描述，我会尽快为您解答。"
        )

    def _handle_chitchat(self, context: Dict[str, Any]) -> str:
        """闲聊寒暄 —— 简单友好回复。"""
        msg = context.get("message", "").lower()
        if any(w in msg for w in ["你好", "hi", "在吗"]):
            return "您好！我是电商智能客服，有什么可以帮您的吗？"
        if any(w in msg for w in ["谢谢", "感谢", "thanks"]):
            return "不客气！如有其他问题随时找我。祝您购物愉快！"
        if any(w in msg for w in ["再见", "拜拜", "bye"]):
            return "再见！如有需要随时回来。祝您生活愉快！"
        return "您好，有什么可以帮您的吗？"

    @staticmethod
    def _handle_transfer_human(context: Dict[str, Any]) -> str:
        """转人工 —— 返回转接通知话术。"""
        reason = context.get("reason", "")
        logger.info("转人工通知: %s", reason)
        return (
            "正在为您转接人工客服，请稍候...\n\n"
            "转接期间您可以简要描述问题，客服接入后会第一时间看到。\n"
            "预计等待时间：1-2 分钟。\n\n"
            "您也可以直接拨打客服热线：400-XXX-XXXX"
        )
