"""
generator.py
============
示例数据生成模块 —— 用于演示与测试场景，模拟跨境电子商务订单数据。

功能：
    1. 生成指定数量客户的仿真订单数据
    2. 支持自定义客户数、最大订单数、时间跨度等参数
    3. 输出符合标准电商数据 schema 的 DataFrame

原始位置：utils/data_clean.py → get_sample_data()
改造内容：
    - 函数重命名为 generate_sample_data，语义更明确
    - 增加参数化配置（n_customers / max_orders_per_customer / date_span_days）
    - 全类型注解 + docstring + logging
    - 支持 seed 参数控制可复现性
"""
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import RANDOM_SEED
from utils.logger import get_logger

logger = get_logger(__name__)


def generate_sample_data(
    n_customers: int = 100,
    max_orders_per_customer: int = 20,
    date_span_days: int = 365,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """生成跨境电商仿真订单数据集，用于功能演示与算法测试。

    数据特征：
        - 每个客户随机 1~max_orders_per_customer 个订单
        - 订单日期均匀分布在过去 date_span_days 天
        - 商品单价：10 ~ 500 元（均匀分布）
        - 单笔数量：1 ~ 10 件
        - 所有订单归属地默认设为 China

    Args:
        n_customers: 模拟的客户数量，默认 100
        max_orders_per_customer: 单个客户最大订单数，默认 20
        date_span_days: 订单时间跨度（天），默认 365
        seed: NumPy 随机种子（None=使用 RANDOM_SEED 常量）

    Returns:
        pd.DataFrame: 包含以下列的仿真订单数据：
            - InvoiceNo:   订单号 (INV 开头)
            - StockCode:   商品编码
            - Description: 商品描述
            - Quantity:    购买数量
            - InvoiceDate: 订单日期
            - UnitPrice:   商品单价
            - CustomerID:  客户ID (C 开头)
            - Country:     国家

    Example:
        >>> df = generate_sample_data(n_customers=50, seed=42)
        >>> print(df.shape)
        (523, 8)
    """
    if seed is None:
        seed = RANDOM_SEED
    np.random.seed(seed)

    logger.info("生成示例数据: %d 客户, 最多 %d 订单/客户, 时间跨度 %d 天",
                 n_customers, max_orders_per_customer, date_span_days)

    customer_ids = [f"C{str(i).zfill(5)}" for i in range(1, n_customers + 1)]
    base_date = datetime.now() - timedelta(days=date_span_days)
    records: list = []

    for customer_id in customer_ids:
        n_orders = np.random.randint(1, max_orders_per_customer + 1)

        for _ in range(n_orders):
            days_offset = np.random.randint(0, date_span_days)
            order_date = base_date + timedelta(days=days_offset)

            invoice_no = f"INV{np.random.randint(10000, 99999)}"
            stock_code = f"PROD{np.random.randint(100, 999)}"
            description = f"商品{np.random.randint(1, 100)}"
            quantity = np.random.randint(1, 10)
            unit_price = round(np.random.uniform(10, 500), 2)

            records.append({
                "InvoiceNo": invoice_no,
                "StockCode": stock_code,
                "Description": description,
                "Quantity": quantity,
                "InvoiceDate": order_date,
                "UnitPrice": unit_price,
                "CustomerID": customer_id,
                "Country": "China",
            })

    df = pd.DataFrame(records)
    logger.info("示例数据生成完成: %d 条订单, %d 个客户", len(df), n_customers)
    return df
