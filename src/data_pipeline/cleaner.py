"""
cleaner.py
==========
数据清洗与 RFM 特征工程模块。

功能：
    1. 缺失值/重复值/异常值处理
    2. 数据类型标准化转换
    3. 订单金额计算
    4. RFM 特征构造（Recency, Frequency, Monetary）
    5. 清洗后数据持久化

原始位置：utils/data_clean.py → clean_data(), create_rfm_features(), save_cleaned_data()
改造内容：
    - print() → logging 分级日志
    - 全链路 try-except 保护
    - 引用 config.settings 常量替代硬编码
    - 全函数类型注解 + 完整 docstring
    - 拆分清洗步骤为独立子函数，提升可读性
"""
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from config.settings import (
    COL_CUSTOMER_ID,
    COL_INVOICE_DATE,
    COL_INVOICE_NO,
    COL_QUANTITY,
    COL_TOTAL_AMOUNT,
    COL_UNIT_PRICE,
    MIN_QUANTITY,
    MIN_UNIT_PRICE,
)
from utils.logger import get_logger
from utils.validators import check_required_columns, validate_dataframe_not_empty

logger = get_logger(__name__)


def _drop_missing_customer_id(
    df: pd.DataFrame,
    customer_col: str = COL_CUSTOMER_ID,
) -> pd.DataFrame:
    """删除客户ID缺失的行（无法进行客户维度分析）。

    Args:
        df: 输入数据
        customer_col: 客户ID列名

    Returns:
        pd.DataFrame: 删除后的数据
    """
    if customer_col not in df.columns:
        logger.warning("未找到列 '%s'，跳过客户ID缺失值处理", customer_col)
        return df

    before = len(df)
    df_result = df.dropna(subset=[customer_col]).copy()
    dropped = before - len(df_result)

    if dropped > 0:
        logger.info("删除 %s 缺失行: %d 条", customer_col, dropped)
    else:
        logger.debug("无 %s 缺失行", customer_col)

    return df_result


def _drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """删除完全重复的行。

    Args:
        df: 输入数据

    Returns:
        pd.DataFrame: 去重后的数据
    """
    before = len(df)
    df_result = df.drop_duplicates()
    dropped = before - len(df_result)

    if dropped > 0:
        logger.info("删除重复行: %d 条", dropped)
    else:
        logger.debug("无重复行")

    return df_result


def _filter_negative_quantity(
    df: pd.DataFrame,
    quantity_col: str = COL_QUANTITY,
) -> pd.DataFrame:
    """过滤数量无效（≤0）的异常记录。

    Args:
        df: 输入数据
        quantity_col: 数量列名

    Returns:
        pd.DataFrame: 过滤后的数据
    """
    if quantity_col not in df.columns:
        logger.warning("未找到列 '%s'，跳过数量异常过滤", quantity_col)
        return df

    before = len(df)
    df_result = df[df[quantity_col] >= MIN_QUANTITY].copy()
    dropped = before - len(df_result)

    if dropped > 0:
        logger.info("删除 %s <= 0 的记录: %d 条", quantity_col, dropped)
    else:
        logger.debug("无 %s 异常记录", quantity_col)

    return df_result


def _filter_negative_price(
    df: pd.DataFrame,
    price_col: str = COL_UNIT_PRICE,
) -> pd.DataFrame:
    """过滤单价无效（≤0）的异常记录。

    Args:
        df: 输入数据
        price_col: 单价列名

    Returns:
        pd.DataFrame: 过滤后的数据
    """
    if price_col not in df.columns:
        logger.warning("未找到列 '%s'，跳过单价异常过滤", price_col)
        return df

    before = len(df)
    df_result = df[df[price_col] >= MIN_UNIT_PRICE].copy()
    dropped = before - len(df_result)

    if dropped > 0:
        logger.info("删除 %s <= 0 的记录: %d 条", price_col, dropped)
    else:
        logger.debug("无 %s 异常记录", price_col)

    return df_result


def _convert_types(df: pd.DataFrame) -> pd.DataFrame:
    """统一转换数据类型（客户ID→str，日期→datetime）。

    Args:
        df: 输入数据

    Returns:
        pd.DataFrame: 类型转换后的数据
    """
    df_result = df.copy()

    # 客户 ID → 字符串
    if COL_CUSTOMER_ID in df_result.columns:
        col = df_result[COL_CUSTOMER_ID]
        if col.dtype in ("int64", "float64", "int32", "float32"):
            df_result[COL_CUSTOMER_ID] = col.astype(int).astype(str)
        else:
            df_result[COL_CUSTOMER_ID] = col.astype(str)
        logger.debug("%s 转换为字符串类型", COL_CUSTOMER_ID)

    # 日期 → datetime
    if COL_INVOICE_DATE in df_result.columns:
        try:
            df_result[COL_INVOICE_DATE] = pd.to_datetime(
                df_result[COL_INVOICE_DATE]
            )
            logger.debug("%s 转换为日期类型", COL_INVOICE_DATE)
        except Exception as e:
            logger.error("%s 转换日期类型失败: %s", COL_INVOICE_DATE, e)
            raise ValueError(f"日期列 {COL_INVOICE_DATE} 转换失败: {e}") from e

    return df_result


def _calculate_total_amount(df: pd.DataFrame) -> pd.DataFrame:
    """计算订单总金额 = Quantity × UnitPrice。

    Args:
        df: 输入数据

    Returns:
        pd.DataFrame: 包含 TotalAmount 列的数据
    """
    if COL_QUANTITY in df.columns and COL_UNIT_PRICE in df.columns:
        df[COL_TOTAL_AMOUNT] = df[COL_QUANTITY] * df[COL_UNIT_PRICE]
        logger.debug("新增 %s 列 (Quantity × UnitPrice)", COL_TOTAL_AMOUNT)
    else:
        logger.warning(
            "缺少 %s 或 %s 列，跳过总金额计算",
            COL_QUANTITY,
            COL_UNIT_PRICE,
        )
    return df


def clean_data(
    df: pd.DataFrame,
    customer_col: str = COL_CUSTOMER_ID,
    invoice_col: str = COL_INVOICE_NO,
    date_col: str = COL_INVOICE_DATE,
    amount_col: str = COL_UNIT_PRICE,
    quantity_col: str = COL_QUANTITY,
) -> pd.DataFrame:
    """数据清洗主函数 —— 按顺序执行完整的清洗流水线。

    清洗步骤：
        1. 删除客户ID缺失记录（无法进行客户分析）
        2. 删除完全重复的行
        3. 过滤数量 ≤0 的异常记录
        4. 过滤单价 ≤0 的异常记录
        5. 数据类型标准化（ID→str，日期→datetime）
        6. 计算订单总金额

    Args:
        df: 原始数据
        customer_col: 客户ID列名
        invoice_col: 订单号列名
        date_col: 日期列名
        amount_col: 单价列名
        quantity_col: 数量列名

    Returns:
        pd.DataFrame: 清洗后的数据

    Raises:
        TypeError: df 不是 DataFrame
        ValueError: DataFrame 为空

    Example:
        >>> df_clean = clean_data(df_raw)
        >>> print(f"清洗完成: {len(df_clean)} 条记录")
    """
    validate_dataframe_not_empty(df, context="clean_data")

    logger.info("━━━ 数据清洗开始 ━━━")
    initial_rows = len(df)
    df_clean = df.copy()

    # 清洗流水线
    df_clean = _drop_missing_customer_id(df_clean, customer_col)
    df_clean = _drop_duplicates(df_clean)
    df_clean = _filter_negative_quantity(df_clean, quantity_col)
    df_clean = _filter_negative_price(df_clean, amount_col)
    df_clean = _convert_types(df_clean)
    df_clean = _calculate_total_amount(df_clean)

    # 清洗总结
    final_rows = len(df_clean)
    retention_rate = final_rows / initial_rows * 100 if initial_rows > 0 else 0
    logger.info(
        "清洗完成: %d → %d 行 (保留 %.1f%%)",
        initial_rows,
        final_rows,
        retention_rate,
    )

    return df_clean


def create_rfm_features(
    df: pd.DataFrame,
    customer_col: str = COL_CUSTOMER_ID,
    date_col: str = COL_INVOICE_DATE,
    amount_col: str = COL_TOTAL_AMOUNT,
    invoice_col: str = COL_INVOICE_NO,
    reference_date: Optional[datetime] = None,
) -> pd.DataFrame:
    """基于清洗后的订单数据构造 RFM 特征表。

    RFM 说明：
        - Recency (R):  客户最近一次购买距参考日期的天数，值越小越活跃
        - Frequency (F): 客户的独立订单数（购买频次），值越大越忠诚
        - Monetary (M): 客户累计消费金额，值越大价值越高

    Args:
        df: 清洗后的订单数据
        customer_col: 客户ID列名
        date_col: 订单日期列名
        amount_col: 金额列名
        invoice_col: 订单号列名
        reference_date: 参考日期（默认=数据中最大日期+1天）

    Returns:
        pd.DataFrame: RFM 特征表，列为 [CustomerID, Recency, Frequency, Monetary]

    Raises:
        ValueError: 数据为空或缺少必需列

    Example:
        >>> rfm = create_rfm_features(df_clean)
        >>> rfm.head()
           CustomerID  Recency  Frequency  Monetary
        0      C00001      120          5   2500.00
    """
    validate_dataframe_not_empty(df, context="create_rfm_features")
    required_cols = [customer_col, date_col, amount_col, invoice_col]
    check_required_columns(df, required_cols, context="RFM特征构造")

    logger.info("━━━ RFM 特征构造开始 ━━━")

    # 确定参考日期
    if reference_date is None:
        reference_date = df[date_col].max() + timedelta(days=1)
    logger.info("参考日期: %s", reference_date.strftime("%Y-%m-%d"))

    try:
        # 按客户聚合
        rfm = (
            df.groupby(customer_col)
            .agg(
                {
                    date_col: lambda x: (reference_date - x.max()).days,
                    invoice_col: "nunique",
                    amount_col: "sum",
                }
            )
            .rename(
                columns={
                    date_col: "Recency",
                    invoice_col: "Frequency",
                    amount_col: "Monetary",
                }
            )
            .reset_index()
        )

        # 日志输出统计摘要
        logger.info("RFM 特征构造完成: %d 个客户", len(rfm))
        logger.info(
            "  Recency:   %.0f ~ %.0f 天",
            rfm["Recency"].min(),
            rfm["Recency"].max(),
        )
        logger.info(
            "  Frequency: %.0f ~ %.0f 次",
            rfm["Frequency"].min(),
            rfm["Frequency"].max(),
        )
        logger.info(
            "  Monetary:  %.2f ~ %.2f 元",
            rfm["Monetary"].min(),
            rfm["Monetary"].max(),
        )

        return rfm
    except Exception as e:
        logger.error("RFM 特征构造失败: %s", e, exc_info=True)
        raise RuntimeError(f"RFM 特征构造异常: {e}") from e


def save_data(
    df: pd.DataFrame,
    output_path: Union[str, Path],
    index: bool = False,
) -> Path:
    """保存数据到文件，自动识别格式。

    支持格式：CSV (.csv)、Excel (.xlsx/.xls)

    Args:
        df: 要保存的 DataFrame
        output_path: 输出文件路径
        index: 是否保存行索引

    Returns:
        Path: 实际保存的文件路径

    Raises:
        ValueError: DataFrame 为空或格式不支持
        OSError: 文件写入失败
    """
    validate_dataframe_not_empty(df, context="save_data")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ext = path.suffix.lower()
    logger.info("正在保存数据: %s", path.name)

    try:
        if ext == ".csv":
            df.to_csv(path, index=index, encoding="utf-8-sig")
        elif ext in (".xlsx", ".xls"):
            df.to_excel(path, index=index)
        else:
            raise ValueError(f"不支持的保存格式: {ext}，支持: .csv / .xlsx / .xls")

        logger.info(
            "数据已保存: %s (%d 行 x %d 列)",
            path.name,
            len(df),
            len(df.columns),
        )
        return path
    except ValueError:
        raise
    except Exception as e:
        logger.error("保存数据失败 %s: %s", path, e)
        raise OSError(f"无法保存文件 {path}: {e}") from e
