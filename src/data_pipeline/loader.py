"""
loader.py
=========
多格式数据加载模块 —— 支持 CSV、Excel 文件的自动编码检测与加载。

功能：
    1. 多编码自动检测加载（utf-8/gbk/latin1/iso-8859-1）
    2. 数据质量初步检查报告生成
    3. 文件存在性、格式、编码的完整异常保护

原始位置：utils/data_clean.py → load_data(), check_data_quality()
改造内容：
    - print() → logging 分级日志
    - 增加 try-except 全链路异常保护
    - 引用 config.settings 常量替代硬编码
    - 全函数类型注解 + 完整 docstring
"""
from pathlib import Path
from typing import Dict, Optional, Union

import pandas as pd

from config.settings import ENCODING_LIST, SUPPORTED_EXTENSIONS_READ
from utils.file_utils import detect_encoding, validate_file_extension
from utils.logger import get_logger
from utils.validators import validate_dataframe_not_empty

logger = get_logger(__name__)


def load_data(file_path: Union[str, Path]) -> pd.DataFrame:
    """加载原始数据集，自动检测编码与格式。

    支持格式：CSV (.csv)、Excel (.xlsx/.xls)

    编码检测策略：
        按 config.settings.ENCODING_LIST 顺序尝试解码，
        返回首个成功读取的编码。

    Args:
        file_path: 数据文件路径

    Returns:
        pd.DataFrame: 原始数据

    Raises:
        FileNotFoundError: 数据文件不存在
        ValueError: 文件格式不支持或编码不可识别
        RuntimeError: 数据加载过程中发生未知错误

    Example:
        >>> df = load_data("data/raw/raw_data.csv")
        >>> print(df.shape)
        (1000, 8)
    """
    path = Path(file_path)
    logger.info("━━━ 数据加载开始 ━━━")

    # ---- 1. 文件存在性检查 ----
    if not path.exists():
        raise FileNotFoundError(f"数据文件不存在: {path.resolve()}")

    # ---- 2. 文件扩展名校验 ----
    if not validate_file_extension(path, SUPPORTED_EXTENSIONS_READ):
        raise ValueError(
            f"不支持的文件格式: {path.suffix}，"
            f"支持格式: {SUPPORTED_EXTENSIONS_READ}"
        )

    ext = path.suffix.lower()

    # ---- 3. 按格式加载 ----
    try:
        if ext == ".csv":
            encoding = detect_encoding(path)
            logger.info("检测到编码: %s", encoding)
            df = pd.read_csv(path, encoding=encoding)
        elif ext in (".xlsx", ".xls"):
            df = pd.read_excel(path)
        else:
            # 理论上不会到达这里（已在 validate_file_extension 中过滤）
            raise ValueError(f"不支持的文件格式: {ext}")
    except FileNotFoundError:
        raise
    except ValueError:
        raise
    except Exception as e:
        logger.error("数据加载失败: %s", e, exc_info=True)
        raise RuntimeError(f"加载数据文件 {path.name} 时发生未知错误: {e}") from e

    # ---- 4. 空数据检查 ----
    validate_dataframe_not_empty(df, context="load_data")

    logger.info("数据加载成功: %d 行 x %d 列", len(df), len(df.columns))
    return df


def check_data_quality(df: pd.DataFrame) -> Dict:
    """检查数据质量，生成结构化质量报告。

    检查项：
        - 总行数/列数
        - 每列缺失值数量与缺失率
        - 重复行数量与重复率
        - 各列数据类型
        - 数值列描述统计（均值/标准差/分位数等）

    Args:
        df: 原始数据 DataFrame

    Returns:
        Dict: 数据质量报告，包含以下键：
            - total_rows: 总行数
            - total_columns: 总列数
            - missing_counts: 各列缺失值数量
            - missing_rates: 各列缺失率(%)
            - duplicate_count: 重复行数
            - duplicate_rate: 重复率(%)
            - dtypes: 各列数据类型
            - numeric_stats: 数值列描述统计

    Raises:
        TypeError: df 不是 DataFrame

    Example:
        >>> report = check_data_quality(df)
        >>> print(f"缺失率最高列: {max(report['missing_rates'], key=report['missing_rates'].get)}")
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"期望 pd.DataFrame，实际类型: {type(df).__name__}")

    logger.info("开始数据质量检查...")
    total_rows = len(df)

    if total_rows == 0:
        logger.warning("数据质量检查: 输入 DataFrame 为空")
        return {
            "total_rows": 0,
            "total_columns": 0,
            "missing_counts": {},
            "missing_rates": {},
            "duplicate_count": 0,
            "duplicate_rate": 0.0,
            "dtypes": {},
            "numeric_stats": {},
        }

    # 缺失值统计
    missing_counts = df.isnull().sum().to_dict()
    missing_rates = (
        (df.isnull().sum() / total_rows * 100).round(2).to_dict()
    )

    # 重复值统计
    duplicate_count = int(df.duplicated().sum())
    duplicate_rate = round(duplicate_count / total_rows * 100, 2)

    # 数据类型
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    # 数值列描述统计
    numeric_cols = df.select_dtypes(include="number").columns
    numeric_stats = (
        df[numeric_cols].describe().to_dict() if len(numeric_cols) > 0 else {}
    )

    report: Dict = {
        "total_rows": total_rows,
        "total_columns": len(df.columns),
        "missing_counts": missing_counts,
        "missing_rates": missing_rates,
        "duplicate_count": duplicate_count,
        "duplicate_rate": duplicate_rate,
        "dtypes": dtypes,
        "numeric_stats": numeric_stats,
    }

    # 日志输出质量摘要
    logger.info("数据质量报告: %d 行 x %d 列", total_rows, len(df.columns))
    logger.info("  重复行: %d (%.2f%%)", duplicate_count, duplicate_rate)

    cols_with_missing = [
        col
        for col, count in missing_counts.items()
        if count > 0
    ]
    if cols_with_missing:
        logger.warning("  存在缺失值的列 (%d):", len(cols_with_missing))
        for col in cols_with_missing:
            logger.warning(
                "    %s: %d (%.2f%%)",
                col,
                missing_counts[col],
                missing_rates[col],
            )
    else:
        logger.info("  无缺失值")

    return report
