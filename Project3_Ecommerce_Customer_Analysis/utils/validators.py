"""
validators.py
=============
参数与数据校验工具 —— 快速失败（fail-fast）原则。

功能：
    1. DataFrame 必须列校验
    2. 参数类型校验（TypeError）
    3. 数值范围校验（ValueError）
"""
from typing import Any, List, Optional, Union

import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)


def check_required_columns(
    df: pd.DataFrame,
    required_cols: List[str],
    context: str = "",
) -> None:
    """校验 DataFrame 是否包含必需列。

    Args:
        df:            待校验 DataFrame
        required_cols: 必需列名列表
        context:       调用上下文（用于错误信息）

    Raises:
        TypeError:  df 不是 DataFrame
        ValueError: 存在缺失列
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"期望 pd.DataFrame，实际: {type(df).__name__}")

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        msg = f"缺少列: {missing}，当前列: {list(df.columns)}"
        if context:
            msg = f"[{context}] {msg}"
        logger.error(msg)
        raise ValueError(msg)


def validate_type(
    value: Any,
    expected_type: type,
    param_name: str = "value",
) -> None:
    """校验参数类型。

    Args:
        value:         待校验值
        expected_type: 期望类型
        param_name:    参数名

    Raises:
        TypeError: 类型不匹配
    """
    if not isinstance(value, expected_type):
        raise TypeError(
            f"参数 '{param_name}' 期望 {expected_type.__name__}，"
            f"实际: {type(value).__name__}"
        )


def validate_numeric_range(
    value: Union[int, float],
    min_val: Optional[Union[int, float]] = None,
    max_val: Optional[Union[int, float]] = None,
    param_name: str = "value",
) -> None:
    """校验数值在指定范围内。

    Args:
        value:      待校验数值
        min_val:    最小值（None=不检查）
        max_val:    最大值（None=不检查）
        param_name: 参数名

    Raises:
        TypeError:  非数值类型
        ValueError: 超出范围
    """
    if not isinstance(value, (int, float)):
        raise TypeError(
            f"参数 '{param_name}' 期望数值，实际: {type(value).__name__}"
        )
    if min_val is not None and value < min_val:
        raise ValueError(f"参数 '{param_name}'={value} < {min_val}")
    if max_val is not None and value > max_val:
        raise ValueError(f"参数 '{param_name}'={value} > {max_val}")
