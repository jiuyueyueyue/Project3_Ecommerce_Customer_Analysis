"""
qa_engine.py
============
RAG 问答引擎 —— 整合检索 + Prompt 组装 + LLM 生成 + 兜底处理。

核心流程:
    1. 接收用户问题
    2. Retriever 语义检索知识库
    3. 置信度判断 → 低置信度直接兜底
    4. Prompt 模板填充（检索上下文 + 对话历史 + 防幻觉约束）
    5. 调用 LLM 生成回答
    6. 异常降级 + 耗时监控

使用方式:
    from src.rag_kb_engine.qa_engine import RAGQAEngine
    qa = RAGQAEngine()
    answer = qa.ask("如何申请退货？")
    print(answer.answer, answer.sources)
"""
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from config.llm_config import (
    LLM_MODEL_NAME,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    OPENAI_API_KEY,
    ANTHROPIC_API_KEY,
    OPENAI_BASE_URL,
    RAG_HALLUCINATION_GUARD,
    RAG_CITE_SOURCES,
)
from config.settings import RAG_FALLBACK_RESPONSE
from src.rag_kb_engine.retriever import (
    ConfidenceTier,
    RetrievalResult,
    Retriever,
)
from utils.error_handler import api_error_handler
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class QAAnswer:
    """RAG 问答结果。

    Attributes:
        question:         原始问题
        answer:           生成的回答
        confidence_tier:  置信度等级
        retrieval_score:  最高检索分数
        sources:          引用的知识来源列表
        retrieval_time_ms: 检索耗时
        generation_time_ms: LLM 生成耗时
        total_time_ms:    总耗时
        is_fallback:      是否为兜底回复
        is_cached:        是否命中检索缓存
    """

    question: str
    answer: str
    confidence_tier: ConfidenceTier = ConfidenceTier.LOW
    retrieval_score: float = 0.0
    sources: List[str] = field(default_factory=list)
    retrieval_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    total_time_ms: float = 0.0
    is_fallback: bool = False
    is_cached: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """导出为字典。"""
        return {
            "question": self.question,
            "answer": self.answer,
            "confidence_tier": self.confidence_tier.value,
            "retrieval_score": self.retrieval_score,
            "sources": self.sources,
            "retrieval_time_ms": self.retrieval_time_ms,
            "generation_time_ms": self.generation_time_ms,
            "total_time_ms": self.total_time_ms,
            "is_fallback": self.is_fallback,
        }


class RAGQAEngine:
    """RAG 问答引擎 —— 检索→组装→生成→兜底。

    防幻觉策略:
        1. Prompt 强制要求「基于检索内容回答」
        2. 检索不到 → 明确告知"未找到"而非编造
        3. 可选：在回复末尾标注知识来源
        4. LLM 返回空 → 优雅降级

    Attributes:
        retriever:      语义检索器
        hallucination_guard: 是否启用防幻觉约束
        cite_sources:   是否在回复中标注来源
    """

    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        hallucination_guard: bool = RAG_HALLUCINATION_GUARD,
        cite_sources: bool = RAG_CITE_SOURCES,
    ) -> None:
        """初始化问答引擎。

        Args:
            retriever:          检索器实例（None=自动创建）
            hallucination_guard: 防幻觉约束开关
            cite_sources:        来源标注开关
        """
        self.retriever = retriever or Retriever()
        self.hallucination_guard = hallucination_guard
        self.cite_sources = cite_sources
        self._total_questions: int = 0
        self._fallback_count: int = 0
        logger.info(
            "RAGQAEngine 初始化: guard=%s cite=%s",
            hallucination_guard, cite_sources,
        )

    # ========================================================================
    # 主入口
    # ========================================================================
    def ask(
        self,
        question: str,
        chat_history: str = "",
    ) -> QAAnswer:
        """接收问题，返回完整 RAG 回答。

        流程:
            1. 检索知识库 (Retriever.search)
            2. 置信度检查 → LOW 直接兜底
            3. 组装 Prompt (检索上下文 + 防幻觉约束)
            4. 调用 LLM 生成答案
            5. 异常降级

        Args:
            question:     用户问题
            chat_history: 对话历史文本

        Returns:
            QAAnswer: 结构化问答结果
        """
        t_total_start = time.perf_counter()

        if not question or not question.strip():
            return QAAnswer(
                question=question or "",
                answer="您好，请问有什么可以帮您的？",
                is_fallback=True,
            )

        self._total_questions += 1
        question_clean = question.strip()
        logger.info("RAG 问答请求: '%s'", question_clean[:120])

        # ---- Phase 1: 检索 ----
        retrieval_result = self.retriever.search(question_clean)

        # ---- Phase 2: 置信度判定 ----
        if retrieval_result.is_low_confidence:
            return self._handle_low_confidence(question_clean, retrieval_result)

        # ---- Phase 3: 组装 Prompt ----
        prompt = self._build_prompt(
            question=question_clean,
            context=self.retriever.format_context(retrieval_result),
            chat_history=chat_history,
            confidence_tier=retrieval_result.confidence_tier,
        )

        # ---- Phase 4: LLM 生成 ----
        t_gen_start = time.perf_counter()
        try:
            llm_answer = self._call_llm(prompt)
        except Exception as e:
            logger.error("LLM 调用失败: %s", e, exc_info=True)
            return self._handle_llm_failure(question_clean, retrieval_result)

        gen_time_ms = (time.perf_counter() - t_gen_start) * 1000
        total_time_ms = (time.perf_counter() - t_total_start) * 1000

        # 空回复检查
        if not llm_answer or not llm_answer.strip():
            logger.warning("LLM 返回空回复，降级为兜底")
            return self._handle_low_confidence(question_clean, retrieval_result)

        # ---- Phase 5: 构建结果 ----
        sources = self._extract_sources(retrieval_result)

        answer = QAAnswer(
            question=question_clean,
            answer=llm_answer.strip(),
            confidence_tier=retrieval_result.confidence_tier,
            retrieval_score=retrieval_result.best_score,
            sources=sources,
            retrieval_time_ms=retrieval_result.search_time_ms,
            generation_time_ms=round(gen_time_ms, 2),
            total_time_ms=round(total_time_ms, 2),
            is_fallback=False,
            is_cached=(
                retrieval_result.search_time_ms < 1.0
                and retrieval_result.total_candidates > 0
            ),
        )

        logger.info(
            "RAG 问答完成: score=%.4f tier=%s "
            "retrieval=%.0fms gen=%.0fms total=%.0fms "
            "fallback_rate=%.1f%%",
            answer.retrieval_score,
            answer.confidence_tier.value,
            answer.retrieval_time_ms,
            answer.generation_time_ms,
            answer.total_time_ms,
            self._fallback_count / max(self._total_questions, 1) * 100,
        )

        return answer

    # ========================================================================
    # Prompt 组装
    # ========================================================================
    def _build_prompt(
        self,
        question: str,
        context: str,
        chat_history: str = "",
        confidence_tier: ConfidenceTier = ConfidenceTier.MEDIUM,
    ) -> str:
        """组装完整的 RAG Prompt。

        Args:
            question:        用户问题
            context:         检索到的知识上下文
            chat_history:    对话历史
            confidence_tier: 置信度等级

        Returns:
            str: 完整 Prompt 文本
        """
        # 加载 FAQ 模板并填充变量
        from src.prompt_center.template_loader import get_template, fill_template

        try:
            prompt = fill_template(
                "faq",
                {
                    "context": context,
                    "question": question,
                    "chat_history": chat_history or "（新对话）",
                },
            )
        except KeyError:
            # 模板不存在时使用内联 fallback
            prompt = self._inline_prompt(question, context, chat_history)

        # 追加防幻觉约束
        if self.hallucination_guard:
            prompt += (
                "\n\n**重要约束**: "
                "1. 请严格基于上述「知识库检索结果」回答，不要编造信息。"
                "2. 如检索内容不足以回答，请明确告知用户而非猜测。"
                "3. 回答中请引用知识来源编号（如 [来源 1]）。"
            )

        # 中置信度时追加谨慎提示
        if confidence_tier == ConfidenceTier.MEDIUM:
            prompt += (
                "\n\n**注意**: 检索匹配度中等，回答时请注明「以下信息仅供参考」，"
                "建议用户如有疑问联系人工客服确认。"
            )

        return prompt

    @staticmethod
    def _inline_prompt(question: str, context: str, chat_history: str) -> str:
        """内联 Prompt（模板加载失败时的降级方案）。"""
        return (
            "你是一位专业的跨境电商客服专家。\n\n"
            "请基于以下知识库内容回答用户问题:\n"
            f"{context}\n\n"
            f"对话历史: {chat_history}\n"
            f"用户问题: {question}\n\n"
            "请用中文回答。如知识库未覆盖，请如实告知。"
        )

    # ========================================================================
    # LLM 调用
    # ========================================================================
    @api_error_handler(max_retries=2, fallback_return="")
    def _call_llm(self, prompt: str) -> str:
        """调用 LLM 生成回答（支持 OpenAI / Anthropic 双后端）。

        Args:
            prompt: 完整 Prompt 文本

        Returns:
            str: LLM 生成的回答
        """
        # Anthropic 优先
        if ANTHROPIC_API_KEY:
            return self._call_anthropic(prompt)

        # OpenAI 备选
        if OPENAI_API_KEY:
            return self._call_openai(prompt)

        # 无可用 API → 模拟回复（仅用于测试流程）
        logger.warning("无可用 LLM API Key，返回模拟回复")
        return self._mock_reply(prompt)

    def _call_openai(self, prompt: str) -> str:
        """调用 OpenAI Chat Completion。"""
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("请安装 openai: pip install openai")

        kwargs: Dict[str, Any] = {"api_key": OPENAI_API_KEY}
        if OPENAI_BASE_URL:
            kwargs["base_url"] = OPENAI_BASE_URL

        client = OpenAI(**kwargs)
        response = client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
        )
        return response.choices[0].message.content or ""

    def _call_anthropic(self, prompt: str) -> str:
        """调用 Anthropic Claude Messages API。"""
        try:
            from anthropic import Anthropic
        except ImportError:
            raise ImportError("请安装 anthropic: pip install anthropic")

        client = Anthropic(api_key=ANTHROPIC_API_KEY)
        message = client.messages.create(
            model=LLM_MODEL_NAME,
            max_tokens=LLM_MAX_TOKENS,
            temperature=LLM_TEMPERATURE,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text

    # ========================================================================
    # 兜底处理
    # ========================================================================
    def _handle_low_confidence(
        self,
        question: str,
        retrieval_result: RetrievalResult,
    ) -> QAAnswer:
        """低置信度兜底：返回预设话术，引导用户换个方式提问或转人工。

        Args:
            question:         用户问题
            retrieval_result: 检索结果

        Returns:
            QAAnswer
        """
        self._fallback_count += 1
        logger.warning(
            "触发兜底: score=%.4f tier=%s query='%s'",
            retrieval_result.best_score,
            retrieval_result.confidence_tier.value,
            question[:100],
        )

        return QAAnswer(
            question=question,
            answer=RAG_FALLBACK_RESPONSE,
            confidence_tier=retrieval_result.confidence_tier,
            retrieval_score=retrieval_result.best_score,
            sources=[],
            retrieval_time_ms=retrieval_result.search_time_ms,
            generation_time_ms=0.0,
            total_time_ms=retrieval_result.search_time_ms,
            is_fallback=True,
            is_cached=False,
        )

    def _handle_llm_failure(
        self,
        question: str,
        retrieval_result: RetrievalResult,
    ) -> QAAnswer:
        """LLM 调用失败时的降级处理。

        Args:
            question:         用户问题
            retrieval_result: 检索结果

        Returns:
            QAAnswer
        """
        self._fallback_count += 1
        logger.error("LLM 调用失败，返回降级回复")

        return QAAnswer(
            question=question,
            answer="抱歉，当前服务繁忙，暂时无法处理您的问题。"
                   "请稍后重试或联系人工客服：support@example.com / 400-XXX-XXXX。",
            confidence_tier=retrieval_result.confidence_tier,
            retrieval_score=retrieval_result.best_score,
            retrieval_time_ms=retrieval_result.search_time_ms,
            is_fallback=True,
        )

    # ========================================================================
    # 辅助方法
    # ========================================================================
    @staticmethod
    def _extract_sources(result: RetrievalResult) -> List[str]:
        """从检索结果提取来源列表（去重）。

        Args:
            result: 检索结果

        Returns:
            List[str]: 来源文件名列表
        """
        sources: List[str] = []
        seen: set = set()
        for content, _ in result.matches:
            # 简单的来源提取（从 content 前 200 字符中查找 ## 标题）
            for line in content.split("\n")[:5]:
                if line.startswith("#") and line not in seen:
                    sources.append(line.strip("# ").strip())
                    seen.add(line)
        return sources[:5]  # 最多返回 5 个来源

    @staticmethod
    def _mock_reply(prompt: str) -> str:
        """模拟回复（无 LLM API 时的测试降级方案）。

        Args:
            prompt: 完整 Prompt 文本

        Returns:
            str: 基于关键词的模拟回复
        """
        keyword_replies = {
            "退货": "您好！退货申请流程如下：\n1. 在订单详情页点击「申请退货」\n2. 填写退货原因并上传商品照片\n3. 客服1个工作日内审核\n4. 审核通过后寄回商品\n5. 仓库验收后3-5个工作日退款\n\n以上信息来自知识库 [来源 1]。",
            "退换货": "退换货政策：\n- 签收后7天内可申请退货\n- 15天内可申请换货\n- 商品需保持原包装完整\n- 特殊商品不支持无理由退换\n\n以上信息来自知识库 [来源 1]。",
            "物流": "物流配送时效：\n- 国内仓：1-3个工作日\n- 保税仓：3-7个工作日\n- 海外直邮：7-15个工作日\n\n您可在订单详情页查看实时物流轨迹。\n\n以上信息来自知识库 [来源 1]。",
            "支付": "支持的支付方式：支付宝、微信支付、银联卡、信用卡（Visa/MasterCard）、PayPal。\n\n以上信息来自知识库 [来源 1]。",
            "退款": "退款时效：仓库验收退货商品后，3-5个工作日退款到原支付账户。信用卡支付退款可能延长至7-15个工作日。\n\n以上信息来自知识库 [来源 1]。",
            "客服": "客服联系方式：\n- 在线客服：工作日 9:00-18:00（实时响应）\n- 邮件客服：support@example.com（24小时内回复）\n- 紧急电话：400-XXX-XXXX\n\n以上信息来自知识库 [来源 1]。",
        }

        for keyword, reply in keyword_replies.items():
            if keyword in prompt:
                return reply

        return (
            "根据知识库中的信息，我为您整理了相关内容。\n\n"
            "如有更多疑问，建议您联系人工客服获取更准确的帮助。\n"
            "客服邮箱：support@example.com\n"
            "客服电话：400-XXX-XXXX（工作日 9:00-18:00）\n\n"
            "以上信息来自知识库 [来源 1]。"
        )

    # ========================================================================
    # 统计
    # ========================================================================
    def get_stats(self) -> Dict[str, Any]:
        """获取问答引擎统计信息。

        Returns:
            Dict: 统计指标
        """
        return {
            "total_questions": self._total_questions,
            "fallback_count": self._fallback_count,
            "fallback_rate": (
                self._fallback_count / max(self._total_questions, 1) * 100
            ),
            "retriever_cache": self.retriever.get_cache_stats(),
        }
