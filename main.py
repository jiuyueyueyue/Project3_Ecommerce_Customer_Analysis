"""
main.py
=======
Project3_Ecommerce_Customer_Analysis - 项目总入口

功能：
一键执行完整数据分析流程：
1. 数据加载（支持外部数据集或生成示例数据）
2. 数据清洗（缺失值、异常值、重复值处理）
3. RFM特征构造（Recency, Frequency, Monetary）
4. EDA探索性分析（5种可视化图表）
5. K-Means客户分群（肘部法则+轮廓系数）
6. 结果保存与业务解读

使用方式：
    python main.py                    # 使用示例数据
    python main.py --data data.csv    # 使用外部数据集
    python main.py --help             # 查看帮助

项目目录结构：
    Project3_Ecommerce_Customer_Analysis/
    ├── data/                # 数据目录
    │   ├── raw_data.csv     # 原始数据（用户提供或自动生成）
    │   ├── cleaned_data.csv # 清洗后数据
    │   └── rfm_features.csv # RFM特征数据
    ├── img/                 # 可视化图表目录
    ├── models/              # 模型保存目录
    ├── utils/               # 工具模块
    │   ├── data_clean.py    # 数据清洗
    │   ├── eda_plot.py      # EDA可视化
    │   └── cluster_model.py # 聚类建模
    ├── main.py              # 主入口（本文件）
    ├── requirements.txt     # 依赖列表
    └── README.md            # 项目说明
"""
import argparse
import os
import sys
from datetime import datetime

# 添加utils模块路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.cluster_model import (
    analyze_clusters,
    find_optimal_k,
    run_full_clustering_pipeline,
    save_model,
    scale_rfm_data,
    train_kmeans,
)
from utils.data_clean import (
    check_data_quality,
    clean_data,
    create_rfm_features,
    get_sample_data,
    load_data,
    save_cleaned_data,
)
from utils.eda_plot import (
    generate_eda_report,
    plot_cluster_distribution,
)


def print_banner():
    """打印项目标题"""
    banner = """
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║   Project3: 电商用户消费行为分析与客户分群系统                ║
║   Ecommerce Customer Behavior Analysis & Segmentation        ║
║                                                              ║
║   技术栈: Python + Pandas + Scikit-learn + Matplotlib        ║
║   方法: RFM分析 + K-Means聚类                                ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(banner)


def main(
    data_path: str = None,
    output_dir: str = None,
    use_sample_data: bool = False,
    k_range: tuple = (2, 11),
    save_model_flag: bool = True,
):
    """
    主函数：执行完整数据分析流程

    Args:
        data_path: 外部数据文件路径
        output_dir: 输出目录
        use_sample_data: 是否使用示例数据
        k_range: K值搜索范围
        save_model_flag: 是否保存模型
    """
    print_banner()

    # 设置输出目录
    if output_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = base_dir

    data_dir = os.path.join(output_dir, "data")
    img_dir = os.path.join(output_dir, "img")
    model_dir = os.path.join(output_dir, "models")

    # 确保目录存在
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    print(f"\n项目目录: {output_dir}")
    print(f"数据目录: {data_dir}")
    print(f"图表目录: {img_dir}")
    print(f"模型目录: {model_dir}")

    # ========== 步骤1: 数据加载 ==========
    print("\n" + "=" * 60)
    print("步骤1: 数据加载")
    print("=" * 60)

    if data_path:
        # 使用外部数据
        print(f"加载外部数据: {data_path}")
        df_raw = load_data(data_path)
    elif use_sample_data:
        # 使用示例数据
        print("生成示例数据...")
        df_raw = get_sample_data()
    else:
        # 默认使用示例数据
        print("未提供数据文件，使用示例数据...")
        df_raw = get_sample_data()

    # 保存原始数据
    raw_data_path = os.path.join(data_dir, "raw_data.csv")
    save_cleaned_data(df_raw, raw_data_path)

    # ========== 步骤2: 数据清洗 ==========
    print("\n" + "=" * 60)
    print("步骤2: 数据清洗")
    print("=" * 60)

    # 检查数据质量
    quality_report = check_data_quality(df_raw)

    # 清洗数据
    df_clean = clean_data(df_raw)

    # 保存清洗后的数据
    cleaned_data_path = os.path.join(data_dir, "cleaned_data.csv")
    save_cleaned_data(df_clean, cleaned_data_path)

    # ========== 步骤3: RFM特征构造 ==========
    print("\n" + "=" * 60)
    print("步骤3: RFM特征构造")
    print("=" * 60)

    rfm = create_rfm_features(df_clean)

    # 保存RFM特征
    rfm_path = os.path.join(data_dir, "rfm_features.csv")
    save_cleaned_data(rfm, rfm_path)

    # ========== 步骤4: EDA探索性分析 ==========
    print("\n" + "=" * 60)
    print("步骤4: EDA探索性分析")
    print("=" * 60)

    # 生成EDA可视化报告
    eda_report = generate_eda_report(rfm, df_clean, img_dir)

    print("\n生成的可视化图表:")
    for name, path in eda_report.items():
        print(f"  ✓ {name}: {path}")

    # ========== 步骤5: K-Means客户分群 ==========
    print("\n" + "=" * 60)
    print("步骤5: K-Means客户分群")
    print("=" * 60)

    # 执行完整聚类流程
    cluster_results = run_full_clustering_pipeline(
        rfm,
        k_range=k_range,
        output_dir=img_dir,
        model_dir=model_dir,
        save_model_flag=save_model_flag,
    )

    # 获取聚类结果
    rfm_clustered = cluster_results["rfm_clustered"]
    best_k = cluster_results["k_evaluation"]["best_k"]

    # 绘制聚类分布图
    cluster_plot_path = plot_cluster_distribution(rfm_clustered, "Cluster", img_dir)

    # ========== 步骤6: 结果保存与输出 ==========
    print("\n" + "=" * 60)
    print("步骤6: 结果保存与输出")
    print("=" * 60)

    # 保存聚类结果
    clustered_data_path = os.path.join(data_dir, "clustered_customers.csv")
    save_cleaned_data(rfm_clustered, clustered_data_path)

    # 输出最终统计
    print("\n" + "=" * 60)
    print("项目执行完成 - 最终统计")
    print("=" * 60)

    print(f"\n数据统计:")
    print(f"  - 原始数据: {len(df_raw)} 条订单")
    print(f"  - 清洗后数据: {len(df_clean)} 条订单")
    print(f"  - 客户数量: {len(rfm)} 个")

    print(f"\n聚类结果:")
    print(f"  - 最佳聚类数: K={best_k}")
    print(f"  - 轮廓系数: {cluster_results['k_evaluation']['best_silhouette']:.4f}")

    print(f"\n各群体客户分布:")
    cluster_counts = rfm_clustered["Cluster"].value_counts().sort_index()
    for cluster, count in cluster_counts.items():
        print(f"  - 群体 {cluster}: {count} 个客户 ({count/len(rfm_clustered)*100:.1f}%)")

    print(f"\n生成的文件:")
    print(f"  数据文件:")
    print(f"    - {raw_data_path}")
    print(f"    - {cleaned_data_path}")
    print(f"    - {rfm_path}")
    print(f"    - {clustered_data_path}")

    print(f"\n  可视化图表:")
    for name, path in eda_report.items():
        print(f"    - {path}")
    print(f"    - {cluster_results['k_evaluation']['plot_path']}")
    print(f"    - {cluster_plot_path}")

    if save_model_flag:
        print(f"\n  模型文件:")
        print(f"    - {cluster_results['model_paths']['model_path']}")
        print(f"    - {cluster_results['model_paths']['scaler_path']}")

    print("\n" + "=" * 60)
    print("项目执行成功完成！")
    print("=" * 60)

    return {
        "df_raw": df_raw,
        "df_clean": df_clean,
        "rfm": rfm,
        "rfm_clustered": rfm_clustered,
        "cluster_results": cluster_results,
        "eda_report": eda_report,
    }


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="电商用户消费行为分析与客户分群系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    python main.py                    # 使用示例数据运行
    python main.py --data data.csv    # 使用外部数据集
    python main.py --k-min 2 --k-max 8  # 指定K值范围
    python main.py --no-save-model    # 不保存模型
        """,
    )

    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="外部数据文件路径（支持csv、xlsx格式）",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出目录路径",
    )

    parser.add_argument(
        "--sample",
        action="store_true",
        help="强制使用示例数据",
    )

    parser.add_argument(
        "--k-min",
        type=int,
        default=2,
        help="K值搜索最小值",
    )

    parser.add_argument(
        "--k-max",
        type=int,
        default=11,
        help="K值搜索最大值",
    )

    parser.add_argument(
        "--no-save-model",
        action="store_true",
        help="不保存模型文件",
    )

    return parser.parse_args()


if __name__ == "__main__":
    # 解析参数
    args = parse_args()

    # 执行主函数
    results = main(
        data_path=args.data,
        output_dir=args.output,
        use_sample_data=args.sample,
        k_range=(args.k_min, args.k_max),
        save_model_flag=not args.no_save_model,
    )