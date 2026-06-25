"""
settings.py
===========
全局路径常量、业务阈值、会话参数管理。

设计原则：
    1. 所有硬编码值抽离至此，实现配置与代码解耦
    2. 支持 .env 环境变量覆盖（通过 python-dotenv）
    3. 路径基于项目根目录动态推导，保证跨环境可移植
"""
import os
from pathlib import Path
from typing import Dict, List

# ============================================================================
# 环境变量加载
# ============================================================================
try:
    from dotenv import load_dotenv

    _ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
    if _ENV_FILE.exists():
        load_dotenv(_ENV_FILE)
except ImportError:
    pass

# ============================================================================
# 项目根路径推导
# ============================================================================
BASE_DIR: Path = Path(__file__).resolve().parent.parent
CONFIG_DIR: Path = BASE_DIR / "config"
SRC_DIR: Path = BASE_DIR / "src"
UTILS_DIR: Path = BASE_DIR / "utils"

# ============================================================================
# 数据目录
# ============================================================================
DATA_DIR: Path = BASE_DIR / "data"
DATA_RAW_KB_DIR: Path = DATA_DIR / "raw_kb"        # FAQ/商品/售后知识文档
DATA_CHAT_LOG_DIR: Path = DATA_DIR / "chat_log"     # 对话会话日志
DATA_BIZ_DATA_DIR: Path = DATA_DIR / "biz_data"     # 模拟订单/库存/物流数据

# ============================================================================
# 输出目录
# ============================================================================
OUTPUT_DIR: Path = BASE_DIR / "output"
OUTPUT_REPORTS_DIR: Path = OUTPUT_DIR / "reports"
OUTPUT_CHARTS_DIR: Path = OUTPUT_DIR / "charts"
OUTPUT_LOGS_DIR: Path = OUTPUT_DIR / "logs"

# ============================================================================
# 向量数据库目录
# ============================================================================
VECTOR_STORE_DIR: Path = BASE_DIR / "vector_store"

# ============================================================================
# 提示词模板目录
# ============================================================================
PROMPT_TEMPLATES_DIR: Path = SRC_DIR / "prompt_center" / "templates"

# ============================================================================
# 会话接入层参数（对标飞鸽会话管理）
# ============================================================================
SESSION_TIMEOUT_SECONDS: int = int(
    os.getenv("SESSION_TIMEOUT_SECONDS", "1800")
)  # 会话超时 30 分钟
MAX_CONTEXT_TURNS: int = int(
    os.getenv("MAX_CONTEXT_TURNS", "10")
)  # 最大对话轮数
MAX_MESSAGE_LENGTH: int = int(
    os.getenv("MAX_MESSAGE_LENGTH", "2000")
)  # 单条消息最大字符数

# ============================================================================
# 意图识别桥接参数（对接 Project2）
# ============================================================================
INTENT_CONFIDENCE_THRESHOLD: float = float(
    os.getenv("INTENT_CONFIDENCE_THRESHOLD", "0.7")
)  # 意图置信度阈值（低于此值走澄清流程）

# ============================================================================
# RAG 检索参数
# ============================================================================
RETRIEVAL_SCORE_THRESHOLD: float = float(
    os.getenv("RETRIEVAL_SCORE_THRESHOLD", "0.6")
)  # 检索相似度阈值（低于此值触发兜底）
FAQ_MATCH_THRESHOLD: float = float(
    os.getenv("FAQ_MATCH_THRESHOLD", "0.85")
)  # FAQ 精确匹配阈值

# RAG 置信度分级阈值
RAG_HIGH_CONFIDENCE: float = float(
    os.getenv("RAG_HIGH_CONFIDENCE", "0.80")
)  # 高置信度：直接回复
RAG_LOW_CONFIDENCE: float = float(
    os.getenv("RAG_LOW_CONFIDENCE", "0.55")
)  # 低置信度：触发兜底（低于此值不回复，走澄清/转人工）
RAG_SEARCH_TIMEOUT_MS: int = int(
    os.getenv("RAG_SEARCH_TIMEOUT_MS", "5000")
)  # 单次检索超时（毫秒）
RAG_MAX_BATCH_SIZE: int = int(
    os.getenv("RAG_MAX_BATCH_SIZE", "500")
)  # 批量入库单次最大文档数

# RAG 兜底回复话术
RAG_FALLBACK_RESPONSE: str = (
    "抱歉，我目前的知识库中暂未找到与您问题直接相关的信息。"
    "建议您：\n"
    "1. 换个方式重新描述您的问题\n"
    "2. 联系人工客服获取更准确的帮助\n"
    "3. 访问帮助中心查阅更多文档"
)

# ============================================================================
# 合规与内容安全
# ============================================================================
# 输入敏感词拦截（示例列表，生产环境建议接外部敏感词库）
SENSITIVE_KEYWORDS: List[str] = [
    "假货", "虚假宣传", "诈骗", "传销",
    "刷单", "好评返现", "绝对化用语",
]

# 营销合规禁用词（输出校验）
MARKETING_BANNED_WORDS: List[str] = [
    "绝对最好", "100%有效", "永不损坏",
    "全网最低价", "第一品牌", "国家级",
]

# 输出合规：禁止向用户做出的承诺词
OUTPUT_BANNED_PROMISES: List[str] = [
    "保证一定", "肯定没问题", "包赔",
    "全额退款承诺", "无条件退款",
]

# ============================================================================
# 转人工策略参数
# ============================================================================
# 连续低置信度轮数触发转人工
TRANSFER_LOW_CONFIDENCE_ROUNDS: int = int(
    os.getenv("TRANSFER_LOW_CONFIDENCE_ROUNDS", "3")
)
# 用户主动要求转人工的关键词
TRANSFER_KEYWORDS: List[str] = [
    "转人工", "人工客服", "人工服务",
    "找人工", "真人客服", "我要投诉",
    "找你们领导", "投诉电话",
]
# 投诉/纠纷意图直接转人工
TRANSFER_AUTO_INTENTS: List[str] = ["complaint"]

# ============================================================================
# 对话引擎配置
# ============================================================================
# 对话日志存储最大条数（内存中）
DIALOGUE_LOG_MAX_MESSAGES: int = int(
    os.getenv("DIALOGUE_LOG_MAX_MESSAGES", "1000")
)

# ============================================================================
# 日志配置
# ============================================================================
LOG_FORMAT: str = (
    "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d | %(message)s"
)
LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"
LOG_LEVEL_CONSOLE: str = os.getenv("LOG_LEVEL_CONSOLE", "INFO")
LOG_LEVEL_FILE: str = os.getenv("LOG_LEVEL_FILE", "DEBUG")
LOG_FILENAME: str = "app.log"
LOG_MAX_BYTES: int = 10 * 1024 * 1024     # 10MB
LOG_BACKUP_COUNT: int = 5                  # 保留5个轮转文件

# ============================================================================


# ========================================================================
# 混合检索参数（v2.0 新增）
# ========================================================================
ENABLE_HYBRID_SEARCH: bool = os.getenv("ENABLE_HYBRID_SEARCH", "true").lower() == "true"
BM25_WEIGHT: float = float(os.getenv("BM25_WEIGHT", "0.3"))
SEMANTIC_WEIGHT: float = float(os.getenv("SEMANTIC_WEIGHT", "0.7"))
MMR_LAMBDA: float = float(os.getenv("MMR_LAMBDA", "0.5"))
QUERY_REWRITE_ENABLED: bool = os.getenv("QUERY_REWRITE_ENABLED", "true").lower() == "true"

# ========================================================================
# 多因子转人工参数（v2.0 新增）
# ========================================================================
TRANSFER_SENTIMENT_NEGATIVE_THRESHOLD: float = float(os.getenv("TRANSFER_SENTIMENT_NEGATIVE_THRESHOLD", "0.7"))
TRANSFER_ESCALATION_INTENTS: list = ["complaint", "quality_issue"]
TRANSFER_NEGATIVE_TURNS_THRESHOLD: int = int(os.getenv("TRANSFER_NEGATIVE_TURNS_THRESHOLD", "2"))
TRANSFER_TIMEOUT_AUTO_TRANSFER: bool = os.getenv("TRANSFER_TIMEOUT_AUTO_TRANSFER", "false").lower() == "true"

# ========================================================================
# 上下文窗口参数（v2.0 新增）
# ========================================================================
MAX_CONTEXT_TOKENS: int = int(os.getenv("MAX_CONTEXT_TOKENS", "4096"))
CONTEXT_RESERVE_OUTPUT_TOKENS: int = int(os.getenv("CONTEXT_RESERVE_OUTPUT_TOKENS", "1024"))

# 目录初始化
# ============================================================================
def ensure_directories() -> Dict[str, Path]:
    """确保所有项目目录存在。

    Returns:
        Dict[str, Path]: 目录名到路径的映射
    """
    directories: Dict[str, Path] = {
        "config":             CONFIG_DIR,
        "data_raw_kb":        DATA_RAW_KB_DIR,
        "data_chat_log":      DATA_CHAT_LOG_DIR,
        "data_biz_data":      DATA_BIZ_DATA_DIR,
        "vector_store":       VECTOR_STORE_DIR,
        "output_reports":     OUTPUT_REPORTS_DIR,
        "output_charts":      OUTPUT_CHARTS_DIR,
        "output_logs":        OUTPUT_LOGS_DIR,
        "prompt_templates":   PROMPT_TEMPLATES_DIR,
    }
    for name, path in directories.items():
        path.mkdir(parents=True, exist_ok=True)
    return directories
