"""
customer_service.py
===================
智能客服问答 Agent —— 基于 RAG 知识库检索 + LLM 生成专业客服回复。

业务价值：
    - 7×24小时自动应答，降低人工客服成本 40%+
    - 基于业务知识库的准确回复，避免主观臆断
    - 支持多轮对话上下文理解

技术实现：
    1. 问题分类 → 确定问题类型
    2. RAG 检索 → 从知识库查找相关内容
    3. LLM 生成 → 基于检索上下文生成回答
"""
from typing import Any, Dict, List, Optional

from src.agent_workflow.agent_orchestrator import register_agent
from utils.logger import get_logger

logger = get_logger(__name__)


@register_agent("customer_service")
def run_customer_service_agent(
    query: str,
    chat_history: Optional[str] = None,
    knowledge_context: Optional[str] = None,
    **kwargs,
) -> str:
    """智能客服 Agent —— 回答客户关于订单、物流、退换货等业务问题。

    执行流程：
        1. 接收用户问题
        2. 可选：RAG 检索业务知识（由调用方预先检索）
        3. 基于 Prompt 模板生成回答
        4. 支持对话历史上下文

    Args:
        query: 客户问题文本
        chat_history: 对话历史（格式: "客户: xxx\\n客服: xxx\\n..."）
        knowledge_context: 外部传入的知识上下文（如已通过 retriever 检索）
        **kwargs: 其他可选参数

    Returns:
        str: 客服回复文本

    Example:
        >>> reply = run_customer_service_agent(
        ...     query="如何申请退货？",
        ...     knowledge_context="退货需在签收后7天内申请..."
        ... )
        >>> print(reply)
    """
    if not query or not query.strip():
        logger.warning("收到空查询")
        return "您好，请问有什么可以帮您的吗？请描述您遇到的问题。"

    logger.info("智能客服 Agent 收到问题: %s", query[:100])

    # ---- 1. 准备知识上下文 ----
    if knowledge_context is None:
        # 尝试自动检索（可选）
        knowledge_context = _auto_retrieve_context(query)

    # ---- 2. 构建 Prompt ----
    try:
        from src.prompt_manager.prompt_loader import fill_template

        prompt = fill_template(
            "customer_service",
            {
                "context": knowledge_context or "（暂无相关知识库内容，请基于通用电商知识回答）",
                "question": query,
                "chat_history": chat_history or "（新对话）",
            },
        )
    except KeyError as e:
        logger.error("Prompt 模板加载失败: %s", e)
        return "抱歉，系统配置异常，请稍后重试。"

    # ---- 3. 调用 LLM 生成回答 ----
    try:
        reply = _call_llm(prompt)
        logger.info("客服 Agent 回复生成完成 (%d 字符)", len(reply))
        return reply
    except Exception as e:
        logger.error("LLM 调用失败: %s", e)
        return "抱歉，当前访问量较大，请稍后重试或联系人工客服。"


def _auto_retrieve_context(query: str) -> Optional[str]:
    """自动从 RAG 知识库检索相关上下文。

    Args:
        query: 用户查询

    Returns:
        Optional[str]: 检索到的上下文文本，失败返回 None
    """
    try:
        from src.rag_engine.retriever import retrieve_context_for_llm

        context = retrieve_context_for_llm(query)
        if context:
            logger.debug("RAG 检索成功: %d 字符", len(context))
            return context
        return None
    except ImportError:
        logger.debug("RAG 引擎不可用，使用纯 LLM 模式")
        return None
    except Exception as e:
        logger.warning("RAG 检索失败: %s", e)
        return None


def _call_llm(prompt: str) -> str:
    """调用 LLM 生成回复（支持 OpenAI / Anthropic 多后端）。

    Args:
        prompt: 完整 Prompt 文本

    Returns:
        str: LLM 生成的回复
    """
    from config.llm_config import (
        ANTHROPIC_API_KEY,
        LLM_MAX_TOKENS,
        LLM_MODEL_NAME,
        LLM_TEMPERATURE,
        OPENAI_API_KEY,
        OPENAI_BASE_URL,
    )

    # 优先 Anthropic
    if ANTHROPIC_API_KEY:
        try:
            from anthropic import Anthropic

            client = Anthropic(api_key=ANTHROPIC_API_KEY)
            message = client.messages.create(
                model=LLM_MODEL_NAME,
                max_tokens=LLM_MAX_TOKENS,
                temperature=LLM_TEMPERATURE,
                messages=[{"role": "user", "content": prompt}],
            )
            return message.content[0].text
        except ImportError:
            logger.warning("anthropic SDK 未安装")
        except Exception as e:
            logger.error("Anthropic API 调用失败: %s", e)

    # 备选 OpenAI
    if OPENAI_API_KEY:
        try:
            from openai import OpenAI

            kwargs: dict = {"api_key": OPENAI_API_KEY}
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
        except ImportError:
            logger.warning("openai SDK 未安装")
        except Exception as e:
            logger.error("OpenAI API 调用失败: %s", e)

    # 无可用 API → 返回模拟回复
    logger.warning("无可用 LLM API，返回模拟回复")
    return _generate_mock_reply(prompt)


def _generate_mock_reply(prompt: str) -> str:
    """模拟客服回复（LLM API 不可用时的降级方案）。

    Args:
        prompt: 原始 Prompt

    Returns:
        str: 模拟回复文本
    """
    keywords_map = {
        "退货": (
            "您好！退货申请流程如下：\n"
            "1. 在订单详情页点击【申请退货】\n"
            "2. 填写退货原因并上传商品照片\n"
            "3. 客服审核通过后寄回商品\n"
            "4. 仓库验收后3-5个工作日退款到账"
        ),
        "退换货": (
            "退换货政策：\n"
            "- 签收7天内可退货，15天内可换货\n"
            "- 商品需保持原包装完整\n"
            "- 特殊商品不支持无理由退换"
        ),
        "物流": (
            "物流查询：您可以在订单详情页查看实时物流轨迹。"
            "国内仓发货1-3个工作日，保税仓3-7个工作日，海外直邮7-15个工作日。"
        ),
        "订单": (
            "订单状态说明：\n"
            "- 待付款：30分钟后自动取消\n"
            "- 待发货：仓库备货中\n"
            "- 已发货：物流运输中\n"
            "- 已完成：确认收货"
        ),
        "退款": (
            "退款政策：\n"
            "- 商品质量问题全额退款+卖家承担运费\n"
            "- 个人原因退款客户承担运费\n"
            "- 退款到账时间：3-5个工作日"
        ),
    }

    for keyword, reply in keywords_map.items():
        if keyword in prompt:
            return reply

    return (
        "您好！感谢您的咨询。目前无法连接智能服务系统，"
        "建议您通过人工渠道联系客服："
        "邮件 support@example.com 或拨打 400-XXX-XXXX（工作日9:00-18:00）。"
    )
