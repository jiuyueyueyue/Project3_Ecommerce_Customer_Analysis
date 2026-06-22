"""
cluster_model.py
================
Project3_Ecommerce_Customer_Analysis - K-Means聚类建模模块

功能：
1. 数据标准化（StandardScaler）
2. 肘部法则确定最佳聚类数K
3. 轮廓系数评估聚类质量
4. K-Means聚类训练与预测
5. 聚类结果业务解读

客户分群业务含义：
- 群体0: 高价值客户（低R、高F、高M）- VIP客户，重点维护
- 群体1: 活跃客户（低R、中F、中M）- 潜力客户，促进复购
- 群体2: 普通客户（中R、低F、低M）- 一般客户，维持关系
- 群体3: 流失客户（高R、低F、低M）- 需要唤醒激活
"""
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def scale_rfm_data(rfm: pd.DataFrame) -> tuple:
    """
    对RFM数据进行标准化处理

    Args:
        rfm: RFM特征数据

    Returns:
        tuple: (标准化后的数据, scaler对象)
    """
    print("\n" + "=" * 50)
    print("数据标准化")
    print("=" * 50)

    # 提取RFM特征列
    rfm_features = rfm[["Recency", "Frequency", "Monetary"]].copy()

    # 创建标准化器
    scaler = StandardScaler()

    # 标准化
    rfm_scaled = scaler.fit_transform(rfm_features)

    print(f"[标准化] 原始数据范围:")
    print(f"  - Recency: {rfm_features['Recency'].min()} ~ {rfm_features['Recency'].max()}")
    print(f"  - Frequency: {rfm_features['Frequency'].min()} ~ {rfm_features['Frequency'].max()}")
    print(f"  - Monetary: {rfm_features['Monetary'].min():.2f} ~ {rfm_features['Monetary'].max():.2f} 元")

    print(f"\n[标准化] 标准化后范围:")
    print(f"  - Recency: {rfm_scaled[:, 0].min():.2f} ~ {rfm_scaled[:, 0].max():.2f}")
    print(f"  - Frequency: {rfm_scaled[:, 1].min():.2f} ~ {rfm_scaled[:, 1].max():.2f}")
    print(f"  - Monetary: {rfm_scaled[:, 2].min():.2f} ~ {rfm_scaled[:, 2].max():.2f}")

    return rfm_scaled, scaler


def find_optimal_k(
    rfm_scaled: np.ndarray,
    k_range: tuple = (2, 11),
    output_dir: str = "img",
    filename: str = "elbow_method.png",
) -> dict:
    """
    使用肘部法则和轮廓系数确定最佳聚类数K

    Args:
        rfm_scaled: 标准化后的RFM数据
        k_range: K值搜索范围
        output_dir: 输出目录
        filename: 输出文件名

    Returns:
        dict: 包含最佳K值和评估指标
    """
    print("\n" + "=" * 50)
    print("确定最佳聚类数K")
    print("=" * 50)

    k_min, k_max = k_range
    k_values = range(k_min, k_max)

    inertias = []  # 聚类惯性（肘部法则）
    silhouette_scores = []  # 轮廓系数

    for k in k_values:
        # 训练K-Means
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(rfm_scaled)

        # 记录惯性
        inertias.append(kmeans.inertia_)

        # 计算轮廓系数
        if k > 1:  # 轮廓系数需要至少2个簇
            score = silhouette_score(rfm_scaled, kmeans.labels_)
            silhouette_scores.append(score)
        else:
            silhouette_scores.append(0)

        print(f"  K={k}: Inertia={kmeans.inertia_:.2f}, Silhouette={silhouette_scores[-1]:.4f}")

    # 绘制肘部法则图
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 肘部法则图
    axes[0].plot(k_values, inertias, "bo-", linewidth=2, markersize=8)
    axes[0].set_xlabel("聚类数 K", fontsize=12)
    axes[0].set_ylabel("聚类惯性 (Inertia)", fontsize=12)
    axes[0].set_title("肘部法则 - 确定最佳K值", fontsize=14, fontweight="bold")
    axes[0].grid(True, alpha=0.3)

    # 轮廓系数图
    axes[1].plot(k_values, silhouette_scores, "ro-", linewidth=2, markersize=8)
    axes[1].set_xlabel("聚类数 K", fontsize=12)
    axes[1].set_ylabel("轮廓系数", fontsize=12)
    axes[1].set_title("轮廓系数 - 聚类质量评估", fontsize=14, fontweight="bold")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    # 保存图片
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n[可视化] 已保存肘部法则图: {filepath}")

    # 确定最佳K值（轮廓系数最大）
    best_k = k_values[np.argmax(silhouette_scores)]
    best_silhouette = max(silhouette_scores)

    print(f"\n[结论] 最佳聚类数: K={best_k}")
    print(f"[结论] 最佳轮廓系数: {best_silhouette:.4f}")

    return {
        "best_k": best_k,
        "best_silhouette": best_silhouette,
        "inertias": inertias,
        "silhouette_scores": silhouette_scores,
        "plot_path": filepath,
    }


def train_kmeans(
    rfm_scaled: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
) -> tuple:
    """
    训练K-Means聚类模型

    Args:
        rfm_scaled: 标准化后的RFM数据
        n_clusters: 聚类数
        random_state: 随机种子

    Returns:
        tuple: (kmeans模型, 聚类标签)
    """
    print("\n" + "=" * 50)
    print(f"训练K-Means模型 (K={n_clusters})")
    print("=" * 50)

    # 创建并训练模型
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10,
        max_iter=300,
    )

    kmeans.fit(rfm_scaled)

    # 获取聚类标签
    labels = kmeans.labels_

    # 计算轮廓系数
    silhouette = silhouette_score(rfm_scaled, labels)

    print(f"[训练完成]")
    print(f"  - 聚类数: {n_clusters}")
    print(f"  - 轮廓系数: {silhouette:.4f}")
    print(f"  - 聚类惯性: {kmeans.inertia_:.2f}")

    # 各簇样本数量
    cluster_counts = np.bincount(labels)
    print(f"\n[各簇样本分布]")
    for i, count in enumerate(cluster_counts):
        print(f"  - 簇 {i}: {count} 个客户 ({count/len(labels)*100:.1f}%)")

    return kmeans, labels


def analyze_clusters(
    rfm: pd.DataFrame,
    labels: np.ndarray,
    cluster_col: str = "Cluster",
) -> pd.DataFrame:
    """
    分析聚类结果的业务特征

    Args:
        rfm: RFM特征数据
        labels: 聚类标签
        cluster_col: 聚类标签列名

    Returns:
        DataFrame: 包含聚类标签的RFM数据
    """
    print("\n" + "=" * 50)
    print("聚类结果业务分析")
    print("=" * 50)

    # 添加聚类标签
    rfm_clustered = rfm.copy()
    rfm_clustered[cluster_col] = labels

    # 计算各簇RFM均值
    cluster_stats = rfm_clustered.groupby(cluster_col).agg(
        {
            "Recency": ["mean", "median", "min", "max"],
            "Frequency": ["mean", "median", "min", "max"],
            "Monetary": ["mean", "median", "min", "max"],
            "CustomerID": "count",
        }
    )

    print("\n[各簇RFM特征统计]")
    print(cluster_stats)

    # 业务解读
    print("\n[业务解读]")

    # 根据RFM均值判断客户类型
    for cluster in sorted(rfm_clustered[cluster_col].unique()):
        cluster_data = rfm_clustered[rfm_clustered[cluster_col] == cluster]

        r_mean = cluster_data["Recency"].mean()
        f_mean = cluster_data["Frequency"].mean()
        m_mean = cluster_data["Monetary"].mean()
        count = len(cluster_data)

        # 判断客户类型
        if r_mean < 50 and f_mean > 5 and m_mean > 1000:
            customer_type = "VIP高价值客户"
            strategy = "重点维护，提供专属服务，定期回访"
        elif r_mean < 100 and f_mean > 3 and m_mean > 500:
            customer_type = "潜力活跃客户"
            strategy = "促进复购，推荐相关商品，提升客单价"
        elif r_mean < 200 and f_mean < 3 and m_mean < 500:
            customer_type = "普通客户"
            strategy = "维持关系，定期推送优惠信息"
        else:
            customer_type = "流失风险客户"
            strategy = "唤醒激活，发送召回优惠券，了解流失原因"

        print(f"\n  簇 {cluster} ({customer_type}):")
        print(f"    - 客户数: {count} ({count/len(rfm_clustered)*100:.1f}%)")
        print(f"    - 平均Recency: {r_mean:.0f} 天")
        print(f"    - 平均Frequency: {f_mean:.1f} 次")
        print(f"    - 平均Monetary: {m_mean:.0f} 元")
        print(f"    - 运营策略: {strategy}")

    return rfm_clustered


def save_model(
    model: KMeans,
    scaler: StandardScaler,
    output_dir: str = "models",
    filename_prefix: str = "kmeans_rfm",
) -> dict:
    """
    保存聚类模型和标准化器

    Args:
        model: K-Means模型
        scaler: StandardScaler对象
        output_dir: 输出目录
        filename_prefix: 文件名前缀

    Returns:
        dict: 保存的文件路径
    """
    print("\n" + "=" * 50)
    print("保存模型")
    print("=" * 50)

    os.makedirs(output_dir, exist_ok=True)

    # 保存K-Means模型
    model_path = os.path.join(output_dir, f"{filename_prefix}_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"[保存] K-Means模型: {model_path}")

    # 保存标准化器
    scaler_path = os.path.join(output_dir, f"{filename_prefix}_scaler.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    print(f"[保存] StandardScaler: {scaler_path}")

    return {
        "model_path": model_path,
        "scaler_path": scaler_path,
    }


def load_model(
    model_dir: str = "models",
    filename_prefix: str = "kmeans_rfm",
) -> tuple:
    """
    加载聚类模型和标准化器

    Args:
        model_dir: 模型目录
        filename_prefix: 文件名前缀

    Returns:
        tuple: (K-Means模型, StandardScaler对象)
    """
    print("\n" + "=" * 50)
    print("加载模型")
    print("=" * 50)

    # 加载K-Means模型
    model_path = os.path.join(model_dir, f"{filename_prefix}_model.pkl")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    print(f"[加载] K-Means模型: {model_path}")

    # 加载标准化器
    scaler_path = os.path.join(model_dir, f"{filename_prefix}_scaler.pkl")
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    print(f"[加载] StandardScaler: {scaler_path}")

    return model, scaler


def predict_cluster(
    rfm_new: pd.DataFrame,
    model: KMeans,
    scaler: StandardScaler,
) -> np.ndarray:
    """
    对新客户进行聚类预测

    Args:
        rfm_new: 新客户的RFM数据
        model: K-Means模型
        scaler: StandardScaler对象

    Returns:
        np.ndarray: 聚类标签
    """
    print("\n" + "=" * 50)
    print("新客户聚类预测")
    print("=" * 50)

    # 提取RFM特征
    rfm_features = rfm_new[["Recency", "Frequency", "Monetary"]]

    # 标准化
    rfm_scaled = scaler.transform(rfm_features)

    # 预测
    labels = model.predict(rfm_scaled)

    print(f"[预测完成] 共 {len(labels)} 个客户")

    return labels


def run_full_clustering_pipeline(
    rfm: pd.DataFrame,
    k_range: tuple = (2, 11),
    output_dir: str = "img",
    model_dir: str = "models",
    save_model_flag: bool = True,
) -> dict:
    """
    执行完整的聚类流程

    Args:
        rfm: RFM特征数据
        k_range: K值搜索范围
        output_dir: 可视化输出目录
        model_dir: 模型保存目录
        save_model_flag: 是否保存模型

    Returns:
        dict: 包含所有结果的字典
    """
    print("\n" + "=" * 60)
    print("执行完整聚类流程")
    print("=" * 60)

    results = {}

    # 1. 数据标准化
    rfm_scaled, scaler = scale_rfm_data(rfm)
    results["scaler"] = scaler
    results["rfm_scaled"] = rfm_scaled

    # 2. 确定最佳K值
    k_result = find_optimal_k(rfm_scaled, k_range, output_dir)
    results["k_evaluation"] = k_result

    # 3. 训练模型
    best_k = k_result["best_k"]
    kmeans, labels = train_kmeans(rfm_scaled, best_k)
    results["model"] = kmeans
    results["labels"] = labels

    # 4. 分析聚类结果
    rfm_clustered = analyze_clusters(rfm, labels)
    results["rfm_clustered"] = rfm_clustered

    # 5. 保存模型
    if save_model_flag:
        model_paths = save_model(kmeans, scaler, model_dir)
        results["model_paths"] = model_paths

    print("\n" + "=" * 60)
    print("聚类流程完成")
    print("=" * 60)

    return results


if __name__ == "__main__":
    # 测试代码
    print("=" * 60)
    print("聚类建模模块测试")
    print("=" * 60)

    # 生成测试数据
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

    # 执行完整聚类流程
    results = run_full_clustering_pipeline(rfm)

    print("\n聚类结果预览:")
    print(results["rfm_clustered"].head(10))