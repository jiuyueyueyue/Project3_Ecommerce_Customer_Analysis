"""
settings.py
===========
全局配置常量、路径常量、业务阈值、聚类参数管理。

设计原则：
    1. 所有硬编码数值/路径抽离至此，实现配置与代码解耦
    2. 支持环境变量覆盖（通过 python-dotenv 加载 .env 文件）
    3. 路径常量基于项目根目录动态推导，保证跨环境可移植性
"""
import os
from pathlib import Path
from typing import Dict, List, Tuple

# ============================================================================
# 环境变量加载
# ============================================================================
try:
    from dotenv import load_dotenv

    _ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
    if _ENV_FILE.exists():
        load_dotenv(_ENV_FILE)
except ImportError:
    pass  # python-dotenv 非硬依赖，缺失时跳过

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
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
DATA_KNOWLEDGE_DIR: Path = DATA_DIR / "knowledge"

# ============================================================================
# 输出目录
# ============================================================================
OUTPUT_DIR: Path = BASE_DIR / "output"
OUTPUT_REPORTS_DIR: Path = OUTPUT_DIR / "reports"
OUTPUT_LOGS_DIR: Path = OUTPUT_DIR / "logs"
OUTPUT_MODELS_DIR: Path = OUTPUT_DIR / "models"

# 保留原 img/ 目录（可视化图表）
IMG_DIR: Path = BASE_DIR / "img"

# ============================================================================
# 向量库目录
# ============================================================================
VECTOR_STORE_DIR: Path = BASE_DIR / "vector_store"

# ============================================================================
# 数据列名常量（避免字符串硬编码，便于IDE重构追踪）
# ============================================================================
COL_CUSTOMER_ID: str = "CustomerID"
COL_INVOICE_NO: str = "InvoiceNo"
COL_STOCK_CODE: str = "StockCode"
COL_DESCRIPTION: str = "Description"
COL_QUANTITY: str = "Quantity"
COL_INVOICE_DATE: str = "InvoiceDate"
COL_UNIT_PRICE: str = "UnitPrice"
COL_COUNTRY: str = "Country"
COL_TOTAL_AMOUNT: str = "TotalAmount"
COL_CLUSTER: str = "Cluster"

# RFM 特征列名
COL_RECENCY: str = "Recency"
COL_FREQUENCY: str = "Frequency"
COL_MONETARY: str = "Monetary"

# RFM 特征列集合
RFM_COLUMNS: List[str] = [COL_RECENCY, COL_FREQUENCY, COL_MONETARY]

# ============================================================================
# 文件命名常量
# ============================================================================
FILENAME_RAW_DATA: str = "raw_data.csv"
FILENAME_CLEANED_DATA: str = "cleaned_data.csv"
FILENAME_RFM_FEATURES: str = "rfm_features.csv"
FILENAME_CLUSTERED_CUSTOMERS: str = "clustered_customers.csv"
FILENAME_ELBOW_METHOD: str = "elbow_method.png"
FILENAME_RFM_DISTRIBUTION: str = "rfm_distribution.png"
FILENAME_RFM_CORRELATION: str = "rfm_correlation.png"
FILENAME_RFM_BOXPLOT: str = "rfm_boxplot.png"
FILENAME_TOP_CUSTOMERS: str = "top_customers.png"
FILENAME_SPENDING_TREND: str = "spending_trend.png"
FILENAME_CLUSTER_DISTRIBUTION: str = "cluster_distribution.png"
FILENAME_KMEANS_MODEL: str = "kmeans_rfm_model.pkl"
FILENAME_KMEANS_SCALER: str = "kmeans_rfm_scaler.pkl"
FILENAME_BUSINESS_KNOWLEDGE: str = "business_knowledge.md"

# ============================================================================
# RFM 客户分群业务阈值
# 说明：基于电商行业经验设定，可按实际业务调整
# ============================================================================
# VIP高价值客户门槛
VIP_RECENCY_THRESHOLD: int = int(
    os.getenv("VIP_RECENCY_THRESHOLD", "50")
)  # 最近购买 ≤50天
VIP_FREQUENCY_THRESHOLD: int = int(
    os.getenv("VIP_FREQUENCY_THRESHOLD", "5")
)  # 购买次数 >5次
VIP_MONETARY_THRESHOLD: float = float(
    os.getenv("VIP_MONETARY_THRESHOLD", "1000")
)  # 消费金额 >1000元

# 潜力活跃客户门槛
ACTIVE_RECENCY_THRESHOLD: int = int(
    os.getenv("ACTIVE_RECENCY_THRESHOLD", "100")
)  # 最近购买 ≤100天
ACTIVE_FREQUENCY_THRESHOLD: int = int(
    os.getenv("ACTIVE_FREQUENCY_THRESHOLD", "3")
)  # 购买次数 >3次
ACTIVE_MONETARY_THRESHOLD: float = float(
    os.getenv("ACTIVE_MONETARY_THRESHOLD", "500")
)  # 消费金额 >500元

# ============================================================================
# K-Means 聚类参数
# ============================================================================
K_RANGE_MIN: int = int(os.getenv("K_RANGE_MIN", "2"))
K_RANGE_MAX: int = int(os.getenv("K_RANGE_MAX", "11"))
RANDOM_SEED: int = int(os.getenv("RANDOM_SEED", "42"))
N_INIT: int = int(os.getenv("N_INIT", "10"))  # KMeans 初始化次数
MAX_ITER: int = int(os.getenv("MAX_ITER", "300"))  # KMeans 最大迭代次数

# ============================================================================
# 可视化参数
# ============================================================================
TOP_N_CUSTOMERS: int = 10  # Top N 客户柱状图显示数量
FIGURE_DPI: int = 150  # 图表保存 DPI
SPENDING_TREND_FREQ: str = "ME"  # 消费趋势聚合频率 (D/W/ME/YS)

# 中文字体设置（跨平台兼容）
MATPLOTLIB_FONT_SANS_SERIF: List[str] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
MATPLOTLIB_STYLE: str = "whitegrid"

# ============================================================================
# 数据清洗参数
# ============================================================================
ENCODING_LIST: List[str] = ["utf-8", "gbk", "latin1", "iso-8859-1"]
SUPPORTED_EXTENSIONS_READ: List[str] = [".csv", ".xlsx", ".xls"]
SUPPORTED_EXTENSIONS_WRITE: List[str] = [".csv", ".xlsx", ".xls"]

# 异常值过滤阈值
MIN_QUANTITY: int = 1  # 最小数量（排除负数/零）
MIN_UNIT_PRICE: float = 0.01  # 最小单价（排除负数/零）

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
LOG_MAX_BYTES: int = 10 * 1024 * 1024  # 10MB 单文件上限
LOG_BACKUP_COUNT: int = 5  # 保留最近5个轮转文件


def ensure_directories() -> Dict[str, Path]:
    """确保所有项目目录存在，返回创建/验证的目录字典。

    Returns:
        Dict[str, Path]: 目录名到路径的映射
    """
    directories: Dict[str, Path] = {
        "data_raw": DATA_RAW_DIR,
        "data_processed": DATA_PROCESSED_DIR,
        "data_knowledge": DATA_KNOWLEDGE_DIR,
        "img": IMG_DIR,
        "output_reports": OUTPUT_REPORTS_DIR,
        "output_logs": OUTPUT_LOGS_DIR,
        "output_models": OUTPUT_MODELS_DIR,
        "vector_store": VECTOR_STORE_DIR,
    }

    for name, path in directories.items():
        path.mkdir(parents=True, exist_ok=True)

    return directories


def get_data_path(filename: str, is_raw: bool = True) -> Path:
    """获取数据文件完整路径。

    Args:
        filename: 文件名
        is_raw: True=原始数据目录, False=处理后数据目录

    Returns:
        Path: 数据文件完整路径
    """
    base = DATA_RAW_DIR if is_raw else DATA_PROCESSED_DIR
    return base / filename


def get_output_path(
    filename: str,
    category: str = "reports",
) -> Path:
    """获取输出文件完整路径。

    Args:
        filename: 文件名
        category: 输出类别 ("reports" | "logs" | "models")

    Returns:
        Path: 输出文件完整路径
    """
    mapping = {
        "reports": OUTPUT_REPORTS_DIR,
        "logs": OUTPUT_LOGS_DIR,
        "models": OUTPUT_MODELS_DIR,
    }
    target_dir = mapping.get(category, OUTPUT_REPORTS_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / filename
