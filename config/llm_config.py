"""
llm_config.py
=============
大语言模型参数、Embedding 模型、Chroma 向量库、Agent 配置管理。

所有敏感信息（API Key）通过环境变量注入，禁止硬编码。
配置文件值均为可覆盖的合理默认值，生产环境请通过 .env 覆盖。

使用方式：
    from config.llm_config import LLM_MODEL_NAME, CHROMA_COLLECTION_NAME
"""
import os
from typing import Dict, Any

# ============================================================================
# LLM 模型配置
# ============================================================================
# 模型名称（支持 OpenAI / Anthropic / 本地模型等多种后端）
LLM_MODEL_NAME: str = os.getenv("LLM_MODEL_NAME", "gpt-4o-mini")

# 推理温度 (0.0=确定性输出, 1.0=创造性输出)
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.3"))

# 最大输出 Token 数
LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "2048"))

# API 密钥（严禁硬编码，必须通过 .env 或系统环境变量注入）
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")

# API 基础 URL（支持代理/私有部署）
OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "")

# ============================================================================
# Embedding 模型配置
# ============================================================================
EMBEDDING_MODEL_NAME: str = os.getenv(
    "EMBEDDING_MODEL_NAME", "text-embedding-3-small"
)

# Embedding 维度（text-embedding-3-small: 1536, text-embedding-3-large: 3072）
EMBEDDING_DIMENSION: int = int(os.getenv("EMBEDDING_DIMENSION", "1536"))

# ============================================================================
# Chroma 向量数据库配置
# ============================================================================
CHROMA_COLLECTION_NAME: str = os.getenv(
    "CHROMA_COLLECTION_NAME", "ecommerce_knowledge_base"
)

# Chroma 持久化模式（True=本地持久化, False=内存模式）
CHROMA_PERSIST: bool = (
    os.getenv("CHROMA_PERSIST", "true").lower() in ("true", "1", "yes")
)

# ============================================================================
# 文档切片参数
# ============================================================================
# 文本切片大小（字符数）
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))

# 切片重叠大小（保证语义连续性）
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

# ============================================================================
# 检索参数
# ============================================================================
# 默认返回文档数
RETRIEVER_K: int = int(os.getenv("RETRIEVER_K", "4"))

# 相似度阈值（低于此值的文档不返回，范围 0.0~1.0）
RETRIEVER_SCORE_THRESHOLD: float = float(
    os.getenv("RETRIEVER_SCORE_THRESHOLD", "0.6")
)

# ============================================================================
# Agent 配置
# ============================================================================
# Agent 最大迭代步数（防止无限循环）
AGENT_MAX_ITERATIONS: int = int(os.getenv("AGENT_MAX_ITERATIONS", "5"))

# Agent 详细日志（调试时开启）
AGENT_VERBOSE: bool = os.getenv("AGENT_VERBOSE", "false").lower() in (
    "true", "1", "yes"
)

# ============================================================================
# 业务 Agent 角色定义
# ============================================================================
AGENT_ROLES: Dict[str, str] = {
    "customer_service": "跨境电商智能客服专家，擅长解答订单状态、退换货政策、物流进度等问题",
    "data_analyst": "电商数据分析师，擅长订单统计、库存分析、物流时效分析、销售趋势洞察",
    "anomaly_detector": "电商运营异常检测专家，擅长识别订单异常、库存预警、物流延迟、客户流失风险",
}

# ============================================================================
# 环境校验（启动时可选调用）
# ============================================================================
def validate_llm_config() -> Dict[str, Any]:
    """校验 LLM 配置完整性，返回缺失项列表。

    不阻止程序运行（允许离线/仅数据分析模式），仅做诊断提示。

    Returns:
        Dict[str, Any]: {"valid": bool, "warnings": List[str], "missing_keys": List[str]}
    """
    warnings: list = []
    missing_keys: list = []

    # 检查 API Key 是否配置
    if not OPENAI_API_KEY and not ANTHROPIC_API_KEY:
        warnings.append(
            "未检测到 OPENAI_API_KEY 或 ANTHROPIC_API_KEY，"
            "RAG/Agent 功能将不可用。若仅使用数据分析模式，可忽略此警告。"
        )

    # 检查关键模型名
    if not LLM_MODEL_NAME:
        missing_keys.append("LLM_MODEL_NAME")

    # 检查 Embedding 模型
    if not EMBEDDING_MODEL_NAME:
        missing_keys.append("EMBEDDING_MODEL_NAME")

    return {
        "valid": len(missing_keys) == 0,
        "warnings": warnings,
        "missing_keys": missing_keys,
    }
