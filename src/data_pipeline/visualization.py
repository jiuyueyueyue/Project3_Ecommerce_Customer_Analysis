"""
visualization.py
================
EDA 探索性分析可视化模块 —— 生成 RFM 分群、趋势等分析图表。

功能：
    1. RFM 特征分布直方图
    2. RFM 特征相关性热力图
    3. RFM 异常值箱线图
    4. 消费金额 Top N 客户柱状图
    5. 消费趋势时间序列图
    6. 客户聚类 3D 散点图

原始位置：utils/eda_plot.py
改造内容：
    - print() → logging 分级日志
    - 全链路 try-except 保护
    - 引用 config.settings 常量替代硬编码
    - 全函数类型注解 + 完整 docstring
"""
from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config.settings import (
    TOP_N_CUSTOMERS,
    FIGURE_DPI,
    SPENDING_TREND_FREQ,
    FILENAME_RFM_DISTRIBUTION,
    FILENAME_RFM_CORRELATION,
    FILENAME_RFM_BOXPLOT,
    FILENAME_TOP_CUSTOMERS,
    FILENAME_SPENDING_TREND,
    FILENAME_CLUSTER_DISTRIBUTION,
    IMG_DIR,
    COL_RECENCY,
    COL_FREQUENCY,
    COL_MONETARY,
    COL_CLUSTER,
    COL_CUSTOMER_ID,
    COL_INVOICE_DATE,
    COL_TOTAL_AMOUNT,
    MATPLOTLIB_FONT_SANS_SERIF,
    MATPLOTLIB_STYLE,
)
from utils.logger import get_logger
from utils.validators import validate_dataframe_not_empty

logger = get_logger(__name__)

# matplotlib 全局配置
plt.rcParams["font.sans-serif"] = MATPLOTLIB_FONT_SANS_SERIF
plt.rcParams["axes.unicode_minus"] = False
sns.set_style(MATPLOTLIB_STYLE)


def _save_figure(
    output_dir: Path,
    filename: str,
    close: bool = True,
) -> str:
    """保存当前 matplotlib 图表并返回路径。

    Args:
        output_dir: 输出目录
        filename: 文件名
        close: 是否关闭图表释放内存

    Returns:
        str: 保存的文件路径
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = str(output_dir / filename)
    plt.savefig(filepath, dpi=FIGURE_DPI, bbox_inches="tight")
    if close:
        plt.close()
    logger.debug("图表已保存: %s", filepath)
    return filepath


def plot_rfm_distribution(
    rfm: pd.DataFrame,
    output_dir: Optional[Union[str, Path]] = None,
    filename: str = FILENAME_RFM_DISTRIBUTION,
) -> str:
    """绘制 RFM 三特征分布直方图。

    Args:
        rfm: RFM 特征数据
        output_dir: 输出目录
        filename: 输出文件名

    Returns:
        str: 保存的文件路径
    """
    validate_dataframe_not_empty(rfm, context="plot_rfm_distribution")
    if output_dir is None:
        output_dir = IMG_DIR
    output_dir = Path(output_dir)

    logger.info("绘制 RFM 分布直方图...")

    try:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        colors = ["#3498db", "#2ecc71", "#e74c3c"]
        titles = [
            "Recency分布（最近购买天数）",
            "Frequency分布（购买频率）",
            "Monetary分布（消费金额）",
        ]
        xlabels = ["Recency (天)", "Frequency (次)", "Monetary (元)"]
        cols = [COL_RECENCY, COL_FREQUENCY, COL_MONETARY]

        for ax, col, color, title, xlabel in zip(axes, cols, colors, titles, xlabels):
            if col not in rfm.columns:
                ax.text(0.5, 0.5, f"列 {col} 不存在", ha="center", va="center")
                continue
            ax.hist(rfm[col], bins=30, color=color, alpha=0.7, edgecolor="black")
            ax.set_title(title, fontsize=14, fontweight="bold")
            ax.set_xlabel(xlabel, fontsize=12)
            ax.set_ylabel("客户数量", fontsize=12)
            median_val = rfm[col].median()
            ax.axvline(median_val, color="red", linestyle="--", linewidth=2,
                        label=f"中位数: {median_val:.0f}")
            ax.legend()

        plt.tight_layout()
        filepath = _save_figure(output_dir, filename)
        return filepath
    except Exception as e:
        logger.error("RFM 分布图绘制失败: %s", e, exc_info=True)
        raise RuntimeError(f"分布图绘制失败: {e}") from e


def plot_rfm_correlation(
    rfm: pd.DataFrame,
    output_dir: Optional[Union[str, Path]] = None,
    filename: str = FILENAME_RFM_CORRELATION,
) -> str:
    """绘制 RFM 特征相关性热力图。

    Args:
        rfm: RFM 特征数据
        output_dir: 输出目录
        filename: 输出文件名

    Returns:
        str: 保存的文件路径
    """
    validate_dataframe_not_empty(rfm, context="plot_rfm_correlation")
    if output_dir is None:
        output_dir = IMG_DIR

    logger.info("绘制 RFM 相关性热力图...")

    try:
        available_cols = [c for c in [COL_RECENCY, COL_FREQUENCY, COL_MONETARY] if c in rfm.columns]
        if len(available_cols) < 2:
            logger.warning("相关性热力图需要至少2列RFM数据")
            return ""

        corr_matrix = rfm[available_cols].corr()
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            corr_matrix, annot=True, fmt=".3f", cmap="RdYlBu_r", center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax,
        )
        ax.set_title("RFM特征相关性矩阵", fontsize=14, fontweight="bold", pad=20)
        plt.tight_layout()

        return _save_figure(Path(output_dir), filename)
    except Exception as e:
        logger.error("相关性热力图绘制失败: %s", e, exc_info=True)
        return ""


def plot_rfm_boxplot(
    rfm: pd.DataFrame,
    output_dir: Optional[Union[str, Path]] = None,
    filename: str = FILENAME_RFM_BOXPLOT,
) -> str:
    """绘制 RFM 特征箱线图（异常值检测）。

    Args:
        rfm: RFM 特征数据
        output_dir: 输出目录
        filename: 输出文件名

    Returns:
        str: 保存的文件路径
    """
    validate_dataframe_not_empty(rfm, context="plot_rfm_boxplot")
    if output_dir is None:
        output_dir = IMG_DIR

    logger.info("绘制 RFM 箱线图...")

    try:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        cols = [COL_RECENCY, COL_FREQUENCY, COL_MONETARY]
        titles = ["Recency箱线图", "Frequency箱线图", "Monetary箱线图"]
        ylabels = ["Recency (天)", "Frequency (次)", "Monetary (元)"]

        for ax, col, title, ylabel in zip(axes, cols, titles, ylabels):
            if col not in rfm.columns:
                ax.text(0.5, 0.5, f"列 {col} 不存在", ha="center", va="center")
                continue
            ax.boxplot(rfm[col].dropna(), vert=True, patch_artist=True)
            ax.set_title(title, fontsize=14, fontweight="bold")
            ax.set_ylabel(ylabel, fontsize=12)
            ax.set_xticklabels([col])

        plt.tight_layout()
        return _save_figure(Path(output_dir), filename)
    except Exception as e:
        logger.error("箱线图绘制失败: %s", e, exc_info=True)
        return ""


def plot_top_customers(
    rfm: pd.DataFrame,
    top_n: int = TOP_N_CUSTOMERS,
    sort_column: str = COL_MONETARY,
    output_dir: Optional[Union[str, Path]] = None,
    filename: str = FILENAME_TOP_CUSTOMERS,
) -> str:
    """绘制消费金额 Top N 客户柱状图。

    Args:
        rfm: RFM 特征数据
        top_n: 展示 Top N 客户
        sort_column: 排序依据列
        output_dir: 输出目录
        filename: 输出文件名

    Returns:
        str: 保存的文件路径
    """
    validate_dataframe_not_empty(rfm, context="plot_top_customers")
    if output_dir is None:
        output_dir = IMG_DIR

    actual_n = min(top_n, len(rfm))
    logger.info("绘制 Top %d 客户柱状图...", actual_n)

    try:
        top_customers = rfm.nlargest(actual_n, sort_column)
        fig, ax = plt.subplots(figsize=(12, 6))

        bars = ax.bar(range(len(top_customers)), top_customers[sort_column],
                      color="#3498db", alpha=0.8, edgecolor="black")
        ax.set_xlabel("客户ID", fontsize=12)
        ax.set_ylabel(f"{sort_column}", fontsize=12)
        ax.set_title(f"消费金额 Top {actual_n} 客户", fontsize=14, fontweight="bold")
        ax.set_xticks(range(len(top_customers)))

        if COL_CUSTOMER_ID in top_customers.columns:
            ax.set_xticklabels(top_customers[COL_CUSTOMER_ID], rotation=45, ha="right")

        for bar, value in zip(bars, top_customers[sort_column]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                     f"{value:.0f}", ha="center", va="bottom", fontsize=9)

        plt.tight_layout()
        return _save_figure(Path(output_dir), filename)
    except Exception as e:
        logger.error("Top 客户图绘制失败: %s", e, exc_info=True)
        return ""


def plot_spending_trend(
    df: pd.DataFrame,
    date_col: str = COL_INVOICE_DATE,
    amount_col: str = COL_TOTAL_AMOUNT,
    freq: str = SPENDING_TREND_FREQ,
    output_dir: Optional[Union[str, Path]] = None,
    filename: str = FILENAME_SPENDING_TREND,
) -> str:
    """绘制消费金额时间趋势图。

    Args:
        df: 清洗后的订单数据
        date_col: 日期列名
        amount_col: 金额列名
        freq: 聚合频率 (D/W/ME/YS)
        output_dir: 输出目录
        filename: 输出文件名

    Returns:
        str: 保存的文件路径
    """
    validate_dataframe_not_empty(df, context="plot_spending_trend")
    if output_dir is None:
        output_dir = IMG_DIR

    logger.info("绘制消费趋势图 (freq=%s)...", freq)

    try:
        df_temp = df.copy()
        df_temp[date_col] = pd.to_datetime(df_temp[date_col])
        df_temp = df_temp.set_index(date_col)
        trend = df_temp.resample(freq)[amount_col].sum().reset_index()
        trend.columns = ["Date", "Amount"]

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(trend["Date"], trend["Amount"], color="#3498db",
                linewidth=2, marker="o", markersize=4)
        ax.fill_between(trend["Date"], trend["Amount"], alpha=0.3, color="#3498db")
        ax.set_xlabel("日期", fontsize=12)
        ax.set_ylabel("消费金额 (元)", fontsize=12)
        ax.set_title("客户消费金额趋势", fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        return _save_figure(Path(output_dir), filename)
    except Exception as e:
        logger.error("趋势图绘制失败: %s", e, exc_info=True)
        return ""


def plot_cluster_distribution(
    rfm: pd.DataFrame,
    cluster_col: str = COL_CLUSTER,
    output_dir: Optional[Union[str, Path]] = None,
    filename: str = FILENAME_CLUSTER_DISTRIBUTION,
) -> str:
    """绘制客户聚类 3D 散点图。

    Args:
        rfm: 包含聚类标签的 RFM 数据
        cluster_col: 聚类标签列名
        output_dir: 输出目录
        filename: 输出文件名

    Returns:
        str: 保存的文件路径
    """
    validate_dataframe_not_empty(rfm, context="plot_cluster_distribution")
    if output_dir is None:
        output_dir = IMG_DIR

    logger.info("绘制聚类 3D 分布图...")

    try:
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection="3d")

        clusters = sorted(rfm[cluster_col].unique())
        colors = plt.cm.Set1(np.linspace(0, 1, len(clusters)))

        for cluster, color in zip(clusters, colors):
            cluster_data = rfm[rfm[cluster_col] == cluster]
            ax.scatter(
                cluster_data[COL_RECENCY],
                cluster_data[COL_FREQUENCY],
                cluster_data[COL_MONETARY],
                c=[color], label=f"群体 {cluster}", alpha=0.6, s=50,
            )

        ax.set_xlabel("Recency (天)", fontsize=10)
        ax.set_ylabel("Frequency (次)", fontsize=10)
        ax.set_zlabel("Monetary (元)", fontsize=10)
        ax.set_title("客户分群3D可视化", fontsize=14, fontweight="bold")
        ax.legend()
        plt.tight_layout()

        return _save_figure(Path(output_dir), filename)
    except ImportError:
        logger.warning("mpl_toolkits 不可用，跳过 3D 图绘制")
        return ""
    except Exception as e:
        logger.error("聚类分布图绘制失败: %s", e, exc_info=True)
        return ""


def generate_eda_report(
    rfm: pd.DataFrame,
    df_clean: Optional[pd.DataFrame] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, str]:
    """生成完整的 EDA 可视化报告（包含所有图表）。

    Args:
        rfm: RFM 特征数据
        df_clean: 清洗后的订单数据（可选，用于趋势分析）
        output_dir: 输出目录

    Returns:
        Dict[str, str]: {"chart_name": "file_path", ...}
    """
    if output_dir is None:
        output_dir = IMG_DIR

    logger.info("━━━ 生成 EDA 可视化报告 ━━━")

    report: Dict[str, str] = {}

    # 1. RFM 分布直方图
    report["rfm_distribution"] = plot_rfm_distribution(rfm, output_dir)

    # 2. RFM 相关性热力图
    report["rfm_correlation"] = plot_rfm_correlation(rfm, output_dir)

    # 3. RFM 箱线图
    report["rfm_boxplot"] = plot_rfm_boxplot(rfm, output_dir)

    # 4. Top N 客户柱状图
    report["top_customers"] = plot_top_customers(rfm, output_dir=output_dir)

    # 5. 消费趋势（如果提供了订单数据）
    if df_clean is not None and not df_clean.empty:
        if COL_INVOICE_DATE in df_clean.columns and COL_TOTAL_AMOUNT in df_clean.columns:
            report["spending_trend"] = plot_spending_trend(df_clean, output_dir=output_dir)

    valid_reports = {k: v for k, v in report.items() if v}
    logger.info("EDA 报告生成完成: %d/%d 张图表成功", len(valid_reports), len(report))
    return valid_reports
