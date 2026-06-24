"""
file_utils.py
=============
安全文件读写、目录管理、编码检测工具。

设计原则：
    1. 所有 I/O 包裹 try-except，提供清晰错误信息
    2. 自动处理目录创建、编码检测
    3. 统一接口减少各模块重复代码
"""
import os
from pathlib import Path
from typing import List, Optional, Union

import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)

_ENCODING_LIST = ["utf-8", "gbk", "latin1", "iso-8859-1"]


def ensure_dir(dir_path: Union[str, Path]) -> Path:
    """确保目录存在，不存在则递归创建。

    Args:
        dir_path: 目录路径

    Returns:
        Path: 创建后的 Path 对象

    Raises:
        OSError: 创建失败
    """
    path = Path(dir_path)
    try:
        path.mkdir(parents=True, exist_ok=True)
        return path
    except OSError as e:
        logger.error("无法创建目录 %s: %s", path, e)
        raise


def detect_encoding(file_path: Union[str, Path]) -> str:
    """自动检测文本文件编码（按顺序尝试）。

    Args:
        file_path: 文件路径

    Returns:
        str: 检测到的编码

    Raises:
        FileNotFoundError: 文件不存在
        ValueError:        无法识别编码
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")

    for enc in _ENCODING_LIST:
        try:
            with open(path, "r", encoding=enc) as f:
                f.read(1024)
            return enc
        except (UnicodeDecodeError, UnicodeError):
            continue

    raise ValueError(f"无法识别文件编码: {path}")


def safe_read_csv(
    file_path: Union[str, Path],
    encoding: Optional[str] = None,
    **kwargs,
) -> pd.DataFrame:
    """安全读取 CSV，自动处理编码和异常。

    Args:
        file_path: CSV 文件路径
        encoding:  文件编码（None=自动检测）
        **kwargs:  传递给 pd.read_csv

    Returns:
        pd.DataFrame

    Raises:
        FileNotFoundError: 文件不存在
        ValueError:        无法读取
    """
    path = Path(file_path)
    logger.info("读取数据: %s", path.name)

    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")

    if encoding is None:
        encoding = detect_encoding(path)

    try:
        df = pd.read_csv(path, encoding=encoding, **kwargs)
        logger.info("读取成功: %s (%d 行 x %d 列)", path.name, len(df), len(df.columns))
        return df
    except Exception as e:
        logger.error("读取失败 %s: %s", path, e)
        raise ValueError(f"无法读取 {path}: {e}") from e


def safe_write_csv(
    df: pd.DataFrame,
    file_path: Union[str, Path],
    index: bool = False,
    encoding: str = "utf-8-sig",
    **kwargs,
) -> Path:
    """安全写入 CSV，自动创建目录、处理异常。

    Args:
        df:       待保存 DataFrame
        file_path: 输出路径
        index:    是否保存索引
        encoding: 输出编码

    Returns:
        Path: 保存路径

    Raises:
        ValueError: DataFrame 为空
        OSError:    写入失败
    """
    if df.empty:
        raise ValueError("DataFrame 为空，拒绝写入")

    path = Path(file_path)
    ensure_dir(path.parent)

    try:
        df.to_csv(path, index=index, encoding=encoding, **kwargs)
        logger.info("保存成功: %s (%d 行 x %d 列)", path.name, len(df), len(df.columns))
        return path
    except Exception as e:
        logger.error("保存失败 %s: %s", path, e)
        raise OSError(f"无法保存 {path}: {e}") from e
