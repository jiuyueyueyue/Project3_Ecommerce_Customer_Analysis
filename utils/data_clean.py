"""
data_clean.py
==============
Project3_Ecommerce_Customer_Analysis - 数据清洗与RFM特征工程模块

功能：
1. 数据加载与初步检查
2. 缺失值、异常值、重复值处理
3. RFM特征构造（Recency, Frequency, Monetary）
4. 数据保存与导出

RFM模型说明：
- R (Recency): 客户最近一次购买距今天数，越小越活跃
- F (Frequency): 客户购买频率（订单数），越大越忠诚
- M (Monetary): 客户消费总金额，越大价值越高
"""
import os
from datetime import datetime, timedelta

import pandas as pd


def load_data(file_path: str) -> pd.DataFrame:
    """
    加载原始数据集

    Args:
        file_path: 数据文件路径（支持csv、xlsx格式）

    Returns:
        DataFrame: 原始数据
    """
    print(f"[数据加载] 正在加载: {file_path}")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"数据文件不存在: {file_path}")

    # 根据文件扩展名选择读取方式
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".csv":
        # 尝试不同编码
        for encoding in ["utf-8", "gbk", "latin1", "iso-8859-1"]:
            try:
                df = pd.read_csv(file_path, encoding=encoding)
                print(f"[数据加载] 成功读取，编码: {encoding}")
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError(f"无法识别文件编码: {file_path}")
    elif ext in [".xlsx", ".xls"]:
        df = pd.read_excel(file_path)
        print("[数据加载] 成功读取Excel文件")
    else:
        raise ValueError(f"不支持的文件格式: {ext}")

    print(f"[数据加载] 数据形状: {df.shape}")
    return df


def check_data_quality(df: pd.DataFrame) -> dict:
    """
    检查数据质量，生成质量报告

    Args:
        df: 原始数据

    Returns:
        dict: 数据质量报告
    """
    report = {
        "总行数": len(df),
        "总列数": len(df.columns),
        "缺失值统计": df.isnull().sum().to_dict(),
        "缺失率统计": (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        "重复行数": df.duplicated().sum(),
        "重复率": round(df.duplicated().sum() / len(df) * 100, 2),
        "数据类型": df.dtypes.to_dict(),
        "数值列统计": df.describe().to_dict() if len(df.select_dtypes(include="number").columns) > 0 else {},
    }

    print("\n" + "=" * 50)
    print("数据质量报告")
    print("=" * 50)
    print(f"总行数: {report['总行数']}")
    print(f"总列数: {report['总列数']}")
    print(f"重复行数: {report['重复行数']} ({report['重复率']}%)")
    print("\n缺失值统计:")
    for col, count in report["缺失值统计"].items():
        if count > 0:
            print(f"  - {col}: {count} ({report['缺失率统计'][col]}%)")

    return report


def clean_data(
    df: pd.DataFrame,
    customer_col: str = "CustomerID",
    invoice_col: str = "InvoiceNo",
    date_col: str = "InvoiceDate",
    amount_col: str = "UnitPrice",
    quantity_col: str = "Quantity",
) -> pd.DataFrame:
    """
    数据清洗主函数

    Args:
        df: 原始数据
        customer_col: 客户ID列名
        invoice_col: 订单号列名
        date_col: 日期列名
        amount_col: 单价列名
        quantity_col: 数量列名

    Returns:
        DataFrame: 清洗后的数据
    """
    print("\n" + "=" * 50)
    print("开始数据清洗")
    print("=" * 50)

    df_clean = df.copy()
    initial_rows = len(df_clean)

    # 1. 处理缺失值
    print("\n[步骤1] 处理缺失值...")
    # 删除客户ID缺失的记录（无法进行客户分析）
    if customer_col in df_clean.columns:
        before = len(df_clean)
        df_clean = df_clean.dropna(subset=[customer_col])
        print(f"  - 删除 {customer_col} 缺失行: {before - len(df_clean)} 条")

    # 2. 处理重复值
    print("\n[步骤2] 处理重复值...")
    before = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    print(f"  - 删除重复行: {before - len(df_clean)} 条")

    # 3. 处理异常值
    print("\n[步骤3] 处理异常值...")
    # 删除数量为负或0的记录（退货或异常）
    if quantity_col in df_clean.columns:
        before = len(df_clean)
        df_clean = df_clean[df_clean[quantity_col] > 0]
        print(f"  - 删除 {quantity_col} <= 0 的记录: {before - len(df_clean)} 条")

    # 删除单价为负或0的记录
    if amount_col in df_clean.columns:
        before = len(df_clean)
        df_clean = df_clean[df_clean[amount_col] > 0]
        print(f"  - 删除 {amount_col} <= 0 的记录: {before - len(df_clean)} 条")

    # 4. 数据类型转换
    print("\n[步骤4] 数据类型转换...")
    if customer_col in df_clean.columns:
        # 智能转换：如果是数值型则转为int再转str，如果已是字符串则保持
        if df_clean[customer_col].dtype in ["int64", "float64", "int32", "float32"]:
            df_clean[customer_col] = df_clean[customer_col].astype(int).astype(str)
        else:
            df_clean[customer_col] = df_clean[customer_col].astype(str)
        print(f"  - {customer_col} 转换为字符串类型")

    if date_col in df_clean.columns:
        df_clean[date_col] = pd.to_datetime(df_clean[date_col])
        print(f"  - {date_col} 转换为日期类型")

    # 5. 计算订单金额
    print("\n[步骤5] 计算订单金额...")
    if quantity_col in df_clean.columns and amount_col in df_clean.columns:
        df_clean["TotalAmount"] = df_clean[quantity_col] * df_clean[amount_col]
        print(f"  - 新增 TotalAmount 列 (Quantity × UnitPrice)")

    # 清洗总结
    final_rows = len(df_clean)
    print("\n" + "-" * 50)
    print(f"清洗完成: {initial_rows} → {final_rows} 行 (保留 {final_rows/initial_rows*100:.1f}%)")
    print("-" * 50)

    return df_clean


def create_rfm_features(
    df: pd.DataFrame,
    customer_col: str = "CustomerID",
    date_col: str = "InvoiceDate",
    amount_col: str = "TotalAmount",
    invoice_col: str = "InvoiceNo",
    reference_date: datetime = None,
) -> pd.DataFrame:
    """
    构造RFM特征

    Args:
        df: 清洗后的数据
        customer_col: 客户ID列名
        date_col: 日期列名
        amount_col: 金额列名
        invoice_col: 订单号列名
        reference_date: 参考日期（默认为数据最大日期+1天）

    Returns:
        DataFrame: RFM特征表
    """
    print("\n" + "=" * 50)
    print("构造RFM特征")
    print("=" * 50)

    # 确定参考日期
    if reference_date is None:
        reference_date = df[date_col].max() + timedelta(days=1)
    print(f"参考日期: {reference_date}")

    # 按客户聚合计算RFM
    rfm = df.groupby(customer_col).agg(
        {
            date_col: lambda x: (reference_date - x.max()).days,  # Recency
            invoice_col: "nunique",  # Frequency (不同订单数)
            amount_col: "sum",  # Monetary (总金额)
        }
    )

    # 重命名列
    rfm.columns = ["Recency", "Frequency", "Monetary"]
    rfm = rfm.reset_index()

    print(f"\nRFM特征统计:")
    print(f"  - 客户数量: {len(rfm)}")
    print(f"  - Recency: {rfm['Recency'].min()} ~ {rfm['Recency'].max()} 天")
    print(f"  - Frequency: {rfm['Frequency'].min()} ~ {rfm['Frequency'].max()} 次")
    print(f"  - Monetary: {rfm['Monetary'].min():.2f} ~ {rfm['Monetary'].max():.2f} 元")

    return rfm


def save_cleaned_data(
    df: pd.DataFrame,
    output_path: str,
    index: bool = False,
) -> None:
    """
    保存清洗后的数据

    Args:
        df: 清洗后的数据
        output_path: 输出路径
        index: 是否保存索引
    """
    # 确保目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 根据扩展名选择保存格式
    ext = os.path.splitext(output_path)[1].lower()
    if ext == ".csv":
        df.to_csv(output_path, index=index, encoding="utf-8-sig")
    elif ext in [".xlsx", ".xls"]:
        df.to_excel(output_path, index=index)
    else:
        raise ValueError(f"不支持的文件格式: {ext}")

    print(f"[数据保存] 已保存至: {output_path}")


def get_sample_data() -> pd.DataFrame:
    """
    生成示例数据集（用于演示）

    Returns:
        DataFrame: 示例电商订单数据
    """
    print("\n[数据准备] 生成示例数据集...")

    # 模拟电商订单数据
    import numpy as np

    np.random.seed(42)

    # 生成100个客户，每个客户1-20个订单
    n_customers = 100
    customer_ids = [f"C{str(i).zfill(5)}" for i in range(1, n_customers + 1)]

    data = []
    base_date = datetime(2023, 1, 1)

    for customer_id in customer_ids:
        # 每个客户1-20个订单
        n_orders = np.random.randint(1, 21)

        for _ in range(n_orders):
            # 随机日期（最近一年内）
            days_ago = np.random.randint(1, 365)
            order_date = base_date + timedelta(days=365 - days_ago)

            # 随机订单号
            invoice_no = f"INV{np.random.randint(10000, 99999)}"

            # 随机商品数量和单价
            quantity = np.random.randint(1, 10)
            unit_price = round(np.random.uniform(10, 500), 2)

            data.append(
                {
                    "InvoiceNo": invoice_no,
                    "StockCode": f"PROD{np.random.randint(100, 999)}",
                    "Description": f"商品{np.random.randint(1, 100)}",
                    "Quantity": quantity,
                    "InvoiceDate": order_date,
                    "UnitPrice": unit_price,
                    "CustomerID": customer_id,
                    "Country": "China",
                }
            )

    df = pd.DataFrame(data)
    print(f"[数据准备] 生成 {len(df)} 条订单记录，{n_customers} 个客户")
    return df


if __name__ == "__main__":
    # 测试代码
    print("=" * 60)
    print("数据清洗模块测试")
    print("=" * 60)

    # 生成示例数据
    df = get_sample_data()

    # 检查数据质量
    report = check_data_quality(df)

    # 清洗数据
    df_clean = clean_data(df)

    # 构造RFM特征
    rfm = create_rfm_features(df_clean)

    print("\nRFM数据预览:")
    print(rfm.head(10))