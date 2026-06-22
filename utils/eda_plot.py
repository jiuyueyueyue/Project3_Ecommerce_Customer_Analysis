"""
eda_plot.py
============
Project3_Ecommerce_Customer_Analysis - EDA探索性分析与可视化模块

功能：
1. RFM特征分布可视化（直方图）
2. RFM相关性分析（热力图）
3. RFM异常值检测（箱线图）
4. 高价值客户识别（柱状图）
5. 消费趋势分析（时间序列图）

可视化风格：
- 使用matplotlib + seaborn
- 中文友好字体设置
- 统一配色方案
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# 设置中文字体
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 设置绘图风格
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["figure.dpi"] = 100


def plot_rfm_distribution(
    rfm: pd.DataFrame,
    output_dir: str = "img",
    filename: str = "rfm_distribution.png",
) -> str:
    """
    绘制RFM特征分布直方图

    Args:
        rfm: RFM特征数据
        output_dir: 输出目录
        filename: 输出文件名

    Returns:
        str: 保存的文件路径
    """
    print("\n[可视化] 绘制RFM分布直方图...")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Recency分布
    axes[0].hist(rfm["Recency"], bins=30, color="#3498db", alpha=0.7, edgecolor="black")
    axes[0].set_title("Recency分布（最近购买天数）", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Recency (天)", fontsize=12)
    axes[0].set_ylabel("客户数量", fontsize=12)
    axes[0].axvline(
        rfm["Recency"].median(),
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"中位数: {rfm['Recency'].median():.0f}",
    )
    axes[0].legend()

    # Frequency分布
    axes[1].hist(rfm["Frequency"], bins=30, color="#2ecc71", alpha=0.7, edgecolor="black")
    axes[1].set_title("Frequency分布（购买频率）", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Frequency (次)", fontsize=12)
    axes[1].set_ylabel("客户数量", fontsize=12)
    axes[1].axvline(
        rfm["Frequency"].median(),
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"中位数: {rfm['Frequency'].median():.0f}",
    )
    axes[1].legend()

    # Monetary分布
    axes[2].hist(rfm["Monetary"], bins=30, color="#e74c3c", alpha=0.7, edgecolor="black")
    axes[2].set_title("Monetary分布（消费金额）", fontsize=14, fontweight="bold")
    axes[2].set_xlabel("Monetary (元)", fontsize=12)
    axes[2].set_ylabel("客户数量", fontsize=12)
    axes[2].axvline(
        rfm["Monetary"].median(),
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"中位数: {rfm['Monetary'].median():.0f} 元",
    )
    axes[2].legend()

    plt.tight_layout()

    # 保存图片
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"[可视化] 已保存: {filepath}")
    return filepath


def plot_rfm_correlation(
    rfm: pd.DataFrame,
    output_dir: str = "img",
    filename: str = "rfm_correlation.png",
) -> str:
    """
    绘制RFM特征相关性热力图

    Args:
        rfm: RFM特征数据
        output_dir: 输出目录
        filename: 输出文件名

    Returns:
        str: 保存的文件路径
    """
    print("\n[可视化] 绘制RFM相关性热力图...")

    # 计算相关系数矩阵
    corr_matrix = rfm[["Recency", "Frequency", "Monetary"]].corr()

    # 绘制热力图
    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".3f",
        cmap="RdYlBu_r",
        center=0,
        square=True,
        linewidths=1,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )

    ax.set_title("RFM特征相关性矩阵", fontsize=14, fontweight="bold", pad=20)

    plt.tight_layout()

    # 保存图片
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"[可视化] 已保存: {filepath}")
    return filepath


def plot_rfm_boxplot(
    rfm: pd.DataFrame,
    output_dir: str = "img",
    filename: str = "rfm_boxplot.png",
) -> str:
    """
    绘制RFM特征箱线图（异常值检测）

    Args:
        rfm: RFM特征数据
        output_dir: 输出目录
        filename: 输出文件名

    Returns:
        str: 保存的文件路径
    """
    print("\n[可视化] 绘制RFM箱线图...")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Recency箱线图
    axes[0].boxplot(rfm["Recency"], vert=True, patch_artist=True)
    axes[0].set_title("Recency箱线图", fontsize=14, fontweight="bold")
    axes[0].set_ylabel("Recency (天)", fontsize=12)
    axes[0].set_xticklabels(["Recency"])

    # Frequency箱线图
    axes[1].boxplot(rfm["Frequency"], vert=True, patch_artist=True)
    axes[1].set_title("Frequency箱线图", fontsize=14, fontweight="bold")
    axes[1].set_ylabel("Frequency (次)", fontsize=12)
    axes[1].set_xticklabels(["Frequency"])

    # Monetary箱线图
    axes[2].boxplot(rfm["Monetary"], vert=True, patch_artist=True)
    axes[2].set_title("Monetary箱线图", fontsize=14, fontweight="bold")
    axes[2].set_ylabel("Monetary (元)", fontsize=12)
    axes[2].set_xticklabels(["Monetary"])

    plt.tight_layout()

    # 保存图片
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"[可视化] 已保存: {filepath}")
    return filepath


def plot_top_customers(
    rfm: pd.DataFrame,
    top_n: int = 10,
    output_dir: str = "img",
    filename: str = "top_customers.png",
) -> str:
    """
    绘制消费金额Top N客户柱状图

    Args:
        rfm: RFM特征数据
        top_n: Top N数量
        output_dir: 输出目录
        filename: 输出文件名

    Returns:
        str: 保存的文件路径
    """
    print(f"\n[可视化] 绘制消费金额Top {top_n}客户...")

    # 获取Top N客户
    top_customers = rfm.nlargest(top_n, "Monetary")

    fig, ax = plt.subplots(figsize=(12, 6))

    # 绘制柱状图
    bars = ax.bar(
        range(len(top_customers)),
        top_customers["Monetary"],
        color="#3498db",
        alpha=0.8,
        edgecolor="black",
    )

    # 设置标签
    ax.set_xlabel("客户ID", fontsize=12)
    ax.set_ylabel("消费金额 (元)", fontsize=12)
    ax.set_title(f"消费金额Top {top_n}客户", fontsize=14, fontweight="bold")
    ax.set_xticks(range(len(top_customers)))
    ax.set_xticklabels(top_customers["CustomerID"], rotation=45, ha="right")

    # 在柱子上方显示数值
    for bar, value in zip(bars, top_customers["Monetary"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.0f} 元",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()

    # 保存图片
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"[可视化] 已保存: {filepath}")
    return filepath


def plot_spending_trend(
    df: pd.DataFrame,
    date_col: str = "InvoiceDate",
    amount_col: str = "TotalAmount",
    freq: str = "ME",  # ME=月末, W=周, D=日
    output_dir: str = "img",
    filename: str = "spending_trend.png",
) -> str:
    """
    绘制消费金额时间趋势图

    Args:
        df: 清洗后的订单数据
        date_col: 日期列名
        amount_col: 金额列名
        freq: 时间频率 (D=日, W=周, ME=月末)
        output_dir: 输出目录
        filename: 输出文件名

    Returns:
        str: 保存的文件路径
    """
    print("\n[可视化] 绘制消费趋势图...")

    # 按时间聚合
    df_temp = df.copy()
    df_temp[date_col] = pd.to_datetime(df_temp[date_col])
    df_temp = df_temp.set_index(date_col)

    # 按指定频率聚合
    trend = df_temp.resample(freq)[amount_col].sum().reset_index()
    trend.columns = ["Date", "Amount"]

    fig, ax = plt.subplots(figsize=(14, 6))

    # 绘制折线图
    ax.plot(trend["Date"], trend["Amount"], color="#3498db", linewidth=2, marker="o", markersize=4)

    # 填充区域
    ax.fill_between(trend["Date"], trend["Amount"], alpha=0.3, color="#3498db")

    ax.set_xlabel("日期", fontsize=12)
    ax.set_ylabel("消费金额 (元)", fontsize=12)
    ax.set_title("客户消费金额趋势", fontsize=14, fontweight="bold")

    # 添加网格
    ax.grid(True, alpha=0.3)

    # 旋转x轴标签
    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()

    # 保存图片
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"[可视化] 已保存: {filepath}")
    return filepath


def plot_cluster_distribution(
    rfm: pd.DataFrame,
    cluster_col: str = "Cluster",
    output_dir: str = "img",
    filename: str = "cluster_distribution.png",
) -> str:
    """
    绘制聚类结果分布图（3D散点图）

    Args:
        rfm: 包含聚类标签的RFM数据
        cluster_col: 聚类标签列名
        output_dir: 输出目录
        filename: 输出文件名

    Returns:
        str: 保存的文件路径
    """
    print("\n[可视化] 绘制聚类分布图...")

    from mpl_toolkits.mplot3d import Axes3D

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")

    # 获取聚类标签
    clusters = rfm[cluster_col].unique()
    colors = plt.cm.Set1(np.linspace(0, 1, len(clusters)))

    for cluster, color in zip(sorted(clusters), colors):
        cluster_data = rfm[rfm[cluster_col] == cluster]
        ax.scatter(
            cluster_data["Recency"],
            cluster_data["Frequency"],
            cluster_data["Monetary"],
            c=[color],
            label=f"群体 {cluster}",
            alpha=0.6,
            s=50,
        )

    ax.set_xlabel("Recency (天)", fontsize=10)
    ax.set_ylabel("Frequency (次)", fontsize=10)
    ax.set_zlabel("Monetary (元)", fontsize=10)
    ax.set_title("客户分群3D可视化", fontsize=14, fontweight="bold")
    ax.legend()

    plt.tight_layout()

    # 保存图片
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"[可视化] 已保存: {filepath}")
    return filepath


def generate_eda_report(
    rfm: pd.DataFrame,
    df_clean: pd.DataFrame = None,
    output_dir: str = "img",
) -> dict:
    """
    生成完整的EDA报告（包含所有可视化）

    Args:
        rfm: RFM特征数据
        df_clean: 清洗后的订单数据（可选，用于趋势分析）
        output_dir: 输出目录

    Returns:
        dict: 生成的图表文件路径
    """
    print("\n" + "=" * 50)
    print("生成EDA可视化报告")
    print("=" * 50)

    report = {}

    # 1. RFM分布直方图
    report["rfm_distribution"] = plot_rfm_distribution(rfm, output_dir)

    # 2. RFM相关性热力图
    report["rfm_correlation"] = plot_rfm_correlation(rfm, output_dir)

    # 3. RFM箱线图
    report["rfm_boxplot"] = plot_rfm_boxplot(rfm, output_dir)

    # 4. Top 10客户
    report["top_customers"] = plot_top_customers(rfm, output_dir=output_dir)

    # 5. 消费趋势（如果有订单数据）
    if df_clean is not None and "InvoiceDate" in df_clean.columns:
        report["spending_trend"] = plot_spending_trend(df_clean, output_dir=output_dir)

    print("\n" + "=" * 50)
    print(f"EDA报告生成完成，共 {len(report)} 张图表")
    print("=" * 50)

    return report


if __name__ == "__main__":
    # 测试代码
    print("=" * 60)
    print("EDA可视化模块测试")
    print("=" * 60)

    # 生成测试数据
    import numpy as np
    from datetime import datetime, timedelta

    np.random.seed(42)

    n_customers = 100
    customer_ids = [f"C{str(i).zfill(5)}" for i in range(1, n_customers + 1)]

    rfm_data = {
        "CustomerID": customer_ids,
        "Recency": np.random.randint(1, 365, n_customers),
        "Frequency": np.random.randint(1, 20, n_customers),
        "Monetary": np.random.uniform(100, 10000, n_customers),
    }

    rfm = pd.DataFrame(rfm_data)

    # 生成可视化报告
    report = generate_eda_report(rfm)

    print("\n生成的图表:")
    for name, path in report.items():
        print(f"  - {name}: {path}")