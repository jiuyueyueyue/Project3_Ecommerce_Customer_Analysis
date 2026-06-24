"""
file_utils.py
=============
安全文件读写、目录管理、编码检测等通用文件操作工具。

设计原则：
    1. 所有文件 I/O 操作包裹 try-except，提供清晰的错误信息
    2. 自动处理目录创建、编码检测等常见问题
    3. 统一接口，减少各模块重复代码
"""
import os
from pathlib import Path
from typing import List, Optional, Union

import pandas as pd

from config.settings import ENCODING_LIST, SUPPORTED_EXTENSIONS_READ
from utils.logger import get_logger

logger = get_logger(__name__)


def ensure_dir(dir_path: Union[str, Path]) -> Path:
    """确保目录存在，不存在则递归创建。

    Args:
        dir_path: 目录路径

    Returns:
        Path: 创建/验证后的 Path 对象

    Raises:
        OSError: 目录创建失败（权限不足、磁盘满等）
    """
    path = Path(dir_path)
    try:
        path.mkdir(parents=True, exist_ok=True)
        logger.debug("目录就绪: %s", path)
        return path
    except OSError as e:
        logger.error("无法创建目录 %s: %s", path, e)
        raise


def detect_encoding(file_path: Union[str, Path]) -> str:
    """自动检测文本文件编码。

    按 ENCODING_LIST 顺序尝试读取，返回首个成功解码的编码。

    Args:
        file_path: 文件路径

    Returns:
        str: 检测到的编码名称

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 无法识别文件编码
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")

    for encoding in ENCODING_LIST:
        try:
            with open(path, "r", encoding=encoding) as f:
                f.read(1024)  # 读取前1KB采样即可
            return encoding
        except (UnicodeDecodeError, UnicodeError):
            continue

    raise ValueError(f"无法识别文件编码，已尝试: {ENCODING_LIST}")


def safe_read_csv(
    file_path: Union[str, Path],
    encoding: Optional[str] = None,
    **kwargs,
) -> pd.DataFrame:
    """安全读取 CSV 文件，自动处理编码和异常。

    Args:
        file_path: CSV 文件路径
        encoding: 文件编码（None=自动检测）
        **kwargs: 传递给 pd.read_csv 的额外参数

    Returns:
        pd.DataFrame: 读取到的数据

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 无法读取或编码不匹配
    """
    path = Path(file_path)
    logger.info("正在读取数据文件: %s", path.name)

    if not path.exists():
        raise FileNotFoundError(f"数据文件不存在: {path}")

    if encoding is None:
        encoding = detect_encoding(path)

    try:
        df = pd.read_csv(path, encoding=encoding, **kwargs)
        logger.info("成功读取 %s，编码: %s，形状: %s", path.name, encoding, df.shape)
        return df
    except Exception as e:
        logger.error("读取文件失败 %s: %s", path, e)
        raise ValueError(f"无法读取文件 {path}: {e}") from e


def safe_write_csv(
    df: pd.DataFrame,
    file_path: Union[str, Path],
    index: bool = False,
    encoding: str = "utf-8-sig",
    **kwargs,
) -> Path:
    """安全写入 CSV 文件，自动创建目录、处理异常。

    Args:
        df: 要保存的 DataFrame
        file_path: 输出文件路径
        index: 是否保存行索引
        encoding: 文件编码（默认 utf-8-sig，Excel 兼容 BOM）
        **kwargs: 传递给 df.to_csv 的额外参数

    Returns:
        Path: 实际写入的文件路径

    Raises:
        ValueError: DataFrame 为空
        OSError: 写入失败
    """
    if df.empty:
        raise ValueError("DataFrame 为空，拒绝写入空文件")

    path = Path(file_path)
    ensure_dir(path.parent)

    try:
        df.to_csv(path, index=index, encoding=encoding, **kwargs)
        logger.info("数据已保存: %s (%d 行 x %d 列)", path.name, len(df), len(df.columns))
        return path
    except Exception as e:
        logger.error("保存文件失败 %s: %s", path, e)
        raise OSError(f"无法保存文件 {path}: {e}") from e


def get_file_extension(file_path: Union[str, Path]) -> str:
    """获取文件的扩展名（小写）。

    Args:
        file_path: 文件路径

    Returns:
        str: 小写扩展名（含点号，如 '.csv'）
    """
    return Path(file_path).suffix.lower()


def validate_file_extension(
    file_path: Union[str, Path],
    allowed_extensions: Optional[List[str]] = None,
) -> bool:
    """校验文件扩展名是否在允许列表中。

    Args:
        file_path: 文件路径
        allowed_extensions: 允许的扩展名列表（默认使用 SUPPORTED_EXTENSIONS_READ）

    Returns:
        bool: 扩展名合法返回 True
    """
    if allowed_extensions is None:
        allowed_extensions = SUPPORTED_EXTENSIONS_READ

    ext = get_file_extension(file_path)
    is_valid = ext in allowed_extensions

    if not is_valid:
        logger.warning(
            "文件扩展名 %s 不在允许列表中: %s", ext, allowed_extensions
        )

    return is_valid
