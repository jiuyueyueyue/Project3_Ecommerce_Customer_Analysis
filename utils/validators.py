"""
validators.py
=============
数据校验工具 —— DataFrame 结构校验、参数类型/范围校验。

设计原则：
    1. 在函数入口统一校验输入，快速失败（fail-fast）
    2. 提供清晰的错误信息，帮助调用方快速定位问题
    3. 可复用的校验函数，减少各模块重复的断言代码
"""
from functools import wraps
from typing import Any, Callable, List, Optional, Union

import pandas as pd

from utils.logger import get_logger

logger = get_logger(__name__)


def check_required_columns(
    df: pd.DataFrame,
    required_cols: List[str],
    context: str = "",
) -> None:
    """校验 DataFrame 是否包含必需的列。

    缺失列时抛出 ValueError 并列出缺失列名，方便快速定位。

    Args:
        df: 待校验的 DataFrame
        required_cols: 必需的列名列表
        context: 调用上下文描述（用于错误信息）

    Raises:
        ValueError: 存在缺失列时抛出
        TypeError: df 不是 DataFrame 时抛出

    Example:
        >>> check_required_columns(df, ["CustomerID", "InvoiceDate"])
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"期望 pd.DataFrame，实际类型: {type(df).__name__}"
        )

    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        msg = (
            f"DataFrame 缺少必需的列: {missing}，"
            f"当前列: {list(df.columns)}"
        )
        if context:
            msg = f"[{context}] {msg}"
        logger.error(msg)
        raise ValueError(msg)

    logger.debug(
        "列校验通过 [%s]: 需要 %d 列，实际 %d 列",
        context or "unknown",
        len(required_cols),
        len(df.columns),
    )


def validate_type(
    value: Any,
    expected_type: type,
    param_name: str = "value",
) -> None:
    """校验参数类型。

    Args:
        value: 待校验的值
        expected_type: 期望的类型
        param_name: 参数名（用于错误信息）

    Raises:
        TypeError: 类型不匹配时抛出
    """
    if not isinstance(value, expected_type):
        raise TypeError(
            f"参数 {param_name} 期望类型 {expected_type.__name__}，"
            f"实际类型: {type(value).__name__}"
        )


def validate_numeric_range(
    value: Union[int, float],
    min_val: Optional[Union[int, float]] = None,
    max_val: Optional[Union[int, float]] = None,
    param_name: str = "value",
) -> None:
    """校验数值是否在指定范围内。

    Args:
        value: 待校验的数值
        min_val: 最小值（None=不检查下限）
        max_val: 最大值（None=不检查上限）
        param_name: 参数名（用于错误信息）

    Raises:
        ValueError: 数值超出范围时抛出
        TypeError: value 不是数值类型时抛出
    """
    if not isinstance(value, (int, float)):
        raise TypeError(
            f"参数 {param_name} 期望数值类型，实际类型: {type(value).__name__}"
        )

    if min_val is not None and value < min_val:
        raise ValueError(
            f"参数 {param_name}={value} 不能小于 {min_val}"
        )
    if max_val is not None and value > max_val:
        raise ValueError(
            f"参数 {param_name}={value} 不能大于 {max_val}"
        )


def validate_dataframe_not_empty(
    df: pd.DataFrame,
    context: str = "",
) -> None:
    """校验 DataFrame 非空。

    Args:
        df: 待校验的 DataFrame
        context: 调用上下文描述

    Raises:
        ValueError: DataFrame 为空时抛出
    """
    if df.empty:
        msg = "DataFrame 为空"
        if context:
            msg = f"[{context}] {msg}"
        logger.error(msg)
        raise ValueError(msg)


def type_check(*arg_types: type, **kwarg_types: type) -> Callable:
    """装饰器：自动校验函数参数类型。

    使用方式：
        @type_check(pd.DataFrame, str, k_range=tuple)
        def func(df, name, k_range=(2, 11)):
            ...

    Note:
        仅校验装饰器中指定的参数，未指定的参数不做校验。
        对 None 值会跳过类型检查（允许 Optional 参数）。

    Args:
        *arg_types: 位置参数期望类型
        **kwarg_types: 关键字参数期望类型

    Returns:
        Callable: 装饰后的函数
    """

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            # 校验位置参数
            for i, (arg, expected_type) in enumerate(
                zip(args, arg_types)
            ):
                if arg is not None:  # None 值跳过检查
                    validate_type(
                        arg, expected_type, f"{func.__name__} 的第{i+1}个位置参数"
                    )

            # 校验关键字参数
            for param_name, expected_type in kwarg_types.items():
                if param_name in kwargs and kwargs[param_name] is not None:
                    validate_type(
                        kwargs[param_name],
                        expected_type,
                        f"{func.__name__} 的参数 '{param_name}'",
                    )

            return func(*args, **kwargs)

        return wrapper

    return decorator
