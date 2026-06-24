"""
data_pipeline package
=====================
数据流水线模块 —— 负责电商数据的加载、清洗、RFM特征构造、
                    K-Means聚类建模、EDA可视化。

模块：
- loader:        多格式数据加载（CSV/Excel），自动编码检测
- cleaner:       数据清洗（缺失值/重复值/异常值处理）+ RFM特征构造
- generator:     示例数据生成（用于演示与测试）
- clustering:    K-Means 聚类建模、最佳K值搜索、模型持久化
- visualization: EDA 探索性分析可视化（分布图/热力图/箱线图/趋势图/3D散点图）
"""

from src.data_pipeline.loader import check_data_quality, load_data
from src.data_pipeline.cleaner import clean_data, create_rfm_features, save_data
from src.data_pipeline.generator import generate_sample_data
from src.data_pipeline.clustering import (
    scale_rfm_data,
    find_optimal_k,
    train_kmeans,
    analyze_clusters,
    save_model,
    load_model,
    run_full_clustering_pipeline,
)
from src.data_pipeline.visualization import (
    plot_rfm_distribution,
    plot_rfm_correlation,
    plot_rfm_boxplot,
    plot_top_customers,
    plot_spending_trend,
    plot_cluster_distribution,
    generate_eda_report,
)

__all__ = [
    # loader
    "load_data",
    "check_data_quality",
    # cleaner
    "clean_data",
    "create_rfm_features",
    "save_data",
    # generator
    "generate_sample_data",
    # clustering
    "scale_rfm_data",
    "find_optimal_k",
    "train_kmeans",
    "analyze_clusters",
    "save_model",
    "load_model",
    "run_full_clustering_pipeline",
    # visualization
    "plot_rfm_distribution",
    "plot_rfm_correlation",
    "plot_rfm_boxplot",
    "plot_top_customers",
    "plot_spending_trend",
    "plot_cluster_distribution",
    "generate_eda_report",
]
