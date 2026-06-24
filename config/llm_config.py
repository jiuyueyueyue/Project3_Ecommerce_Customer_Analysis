"""
llm_config.py
=============
大语言模型参数、Embedding 模型、Chroma 向量库、Agent 配置管理。

安全原则：
    - API Key 严禁硬编码，必须通过 .env 或环境变量注入
    - 所有配置项均有合理默认值，生产环境请通过 .env 覆盖
"""
import os
from typing import Any, Dict, List

# ============================================================================
# 环境变量加载
# ============================================================================
try:
    from dotenv import load_dotenv

    _ENV_FILE = __import__("pathlib").Path(__file__).resolve().parent.parent / ".env"
    if _ENV_FILE.exists():
        load_dotenv(_ENV_FILE)
except ImportError:
    pass

# ============================================================================
# LLM 模型配置
# ============================================================================
LLM_MODEL_NAME: str = os.getenv("LLM_MODEL_NAME", "gpt-4o-mini")
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.3"))
LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "2048"))

# ============================================================================
# API 密钥（多后端支持）
# ============================================================================
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "")  # 代理/私有部署

# ============================================================================
# Embedding 模型配置
# ============================================================================
EMBEDDING_MODEL_NAME: str = os.getenv(
    "EMBEDDING_MODEL_NAME", "text-embedding-3-small"
)

# ============================================================================
# Chroma 向量库配置
# ============================================================================
CHROMA_COLLECTION_NAME: str = os.getenv(
    "CHROMA_COLLECTION_NAME", "ecommerce_cs_knowledge"
)
CHROMA_PERSIST: bool = os.getenv("CHROMA_PERSIST", "true").lower() in (
    "true", "1", "yes",
)

# ============================================================================
# 文档切片参数
# ============================================================================
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

# ============================================================================
# 检索参数
# ============================================================================
RETRIEVER_TOP_K: int = int(os.getenv("RETRIEVER_TOP_K", "4"))

# ============================================================================
# RAG 防幻觉与质量控制
# ============================================================================
# 是否启用防幻觉约束（强制引用来源）
RAG_HALLUCINATION_GUARD: bool = os.getenv(
    "RAG_HALLUCINATION_GUARD", "true"
).lower() in ("true", "1", "yes")

# 是否在回复中标注知识来源
RAG_CITE_SOURCES: bool = os.getenv(
    "RAG_CITE_SOURCES", "true"
).lower() in ("true", "1", "yes")

# ============================================================================
# Agent 配置
# ============================================================================
AGENT_MAX_ITERATIONS: int = int(os.getenv("AGENT_MAX_ITERATIONS", "5"))
AGENT_VERBOSE: bool = os.getenv("AGENT_VERBOSE", "false").lower() in (
    "true", "1", "yes",
)

# ============================================================================
# 配置校验
# ============================================================================
def validate_llm_config() -> Dict[str, Any]:
    """校验 LLM 配置完整性（不阻止运行，仅诊断提示）。

    Returns:
        Dict: {"valid": bool, "warnings": List[str]}
    """
    warnings: List[str] = []

    if not OPENAI_API_KEY and not ANTHROPIC_API_KEY:
        warnings.append(
            "未检测到 OPENAI_API_KEY 或 ANTHROPIC_API_KEY，"
            "RAG/Agent 功能将不可用。若仅测试基础流程，可忽略。"
        )
    if not LLM_MODEL_NAME:
        warnings.append("LLM_MODEL_NAME 未配置")

    return {
        "valid": len(warnings) == 0,
        "warnings": warnings,
    }
