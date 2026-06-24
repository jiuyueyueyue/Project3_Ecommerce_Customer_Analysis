"""
clustering.py
=============
K-Means 客户分群聚类建模模块。

功能：
    1. 数据标准化（StandardScaler）
    2. 肘部法则 + 轮廓系数确定最佳 K 值
    3. K-Means 聚类训练与预测
    4. 聚类结果业务解读与运营策略建议
    5. 模型持久化（pickle）与加载

原始位置：utils/cluster_model.py
改造内容：
    - print() → logging 分级日志
    - 全链路 try-except 保护
    - 引用 config.settings 常量替代硬编码
    - 全函数类型注解 + 完整 docstring
"""
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import seaborn as sns

from config.settings import (
    COL_RECENCY,
    COL_FREQUENCY,
    COL_MONETARY,
    COL_CLUSTER,
    COL_CUSTOMER_ID,
    K_RANGE_MIN,
    K_RANGE_MAX,
    RANDOM_SEED,
    N_INIT,
    MAX_ITER,
    FIGURE_DPI,
    FILENAME_ELBOW_METHOD,
    FILENAME_KMEANS_MODEL,
    FILENAME_KMEANS_SCALER,
    IMG_DIR,
    OUTPUT_MODELS_DIR,
    VIP_RECENCY_THRESHOLD,
    VIP_FREQUENCY_THRESHOLD,
    VIP_MONETARY_THRESHOLD,
    ACTIVE_RECENCY_THRESHOLD,
    ACTIVE_FREQUENCY_THRESHOLD,
    ACTIVE_MONETARY_THRESHOLD,
    MATPLOTLIB_FONT_SANS_SERIF,
    MATPLOTLIB_STYLE,
    RFM_COLUMNS,
)
from utils.logger import get_logger
from utils.validators import (
    check_required_columns,
    validate_dataframe_not_empty,
    validate_numeric_range,
)

logger = get_logger(__name__)

# 设置 matplotlib 中文字体
plt.rcParams["font.sans-serif"] = MATPLOTLIB_FONT_SANS_SERIF
plt.rcParams["axes.unicode_minus"] = False
sns.set_style(MATPLOTLIB_STYLE)


def scale_rfm_data(
    rfm: pd.DataFrame,
    rfm_cols: Optional[List[str]] = None,
) -> Tuple[np.ndarray, StandardScaler]:
    """对 RFM 数据进行 StandardScaler 标准化。

    Args:
        rfm: RFM 特征数据
        rfm_cols: RFM 列名列表（默认 ["Recency", "Frequency", "Monetary"]）

    Returns:
        Tuple[np.ndarray, StandardScaler]: (标准化后的数组, scaler 对象)

    Raises:
        ValueError: RFM 列缺失或数据为空
    """
    if rfm_cols is None:
        rfm_cols = RFM_COLUMNS

    validate_dataframe_not_empty(rfm, context="scale_rfm_data")
    check_required_columns(rfm, rfm_cols, context="RFM标准化")

    logger.info("━━━ RFM 数据标准化开始 ━━━")

    try:
        rfm_features = rfm[rfm_cols].copy()
        scaler = StandardScaler()
        rfm_scaled = scaler.fit_transform(rfm_features)

        logger.info("标准化完成: 形状 %s", rfm_scaled.shape)
        logger.debug(
            "标准化后范围 - R: [%.2f, %.2f], F: [%.2f, %.2f], M: [%.2f, %.2f]",
            rfm_scaled[:, 0].min(), rfm_scaled[:, 0].max(),
            rfm_scaled[:, 1].min(), rfm_scaled[:, 1].max(),
            rfm_scaled[:, 2].min(), rfm_scaled[:, 2].max(),
        )

        return rfm_scaled, scaler
    except Exception as e:
        logger.error("数据标准化失败: %s", e, exc_info=True)
        raise RuntimeError(f"标准化失败: {e}") from e


def find_optimal_k(
    rfm_scaled: np.ndarray,
    k_range: Optional[Tuple[int, int]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    filename: str = FILENAME_ELBOW_METHOD,
) -> Dict[str, Any]:
    """使用肘部法则和轮廓系数确定最佳聚类数 K。

    绘制两张图：
        1. 肘部法则图（Inertia vs K）
        2. 轮廓系数图（Silhouette Score vs K）

    Args:
        rfm_scaled: 标准化后的 RFM 数据 (n_samples, 3)
        k_range: K 值搜索范围 (min, max+1)
        output_dir: 图表输出目录
        filename: 输出文件名

    Returns:
        Dict: {"best_k": int, "best_silhouette": float,
               "inertias": List[float], "silhouette_scores": List[float],
               "plot_path": str}

    Raises:
        ValueError: 数据为空或样本数不足
    """
    if rfm_scaled is None or len(rfm_scaled) == 0:
        raise ValueError("标准化数据不能为空")

    if k_range is None:
        k_range = (K_RANGE_MIN, K_RANGE_MAX)

    k_min, k_max = k_range
    validate_numeric_range(k_min, 2, None, "k_min")
    validate_numeric_range(k_max, k_min + 1, None, "k_max")

    if output_dir is None:
        output_dir = IMG_DIR
    output_dir = Path(output_dir)

    n_samples = len(rfm_scaled)
    effective_max = min(k_max, n_samples)
    if effective_max < k_max:
        logger.warning("样本数 %d < k_max %d，限制为 %d", n_samples, k_max, effective_max)

    k_values = list(range(k_min, effective_max))
    logger.info("━━━ 最佳 K 值搜索 ━━━ [K=%d~%d, 样本=%d]",
                 k_min, effective_max - 1, n_samples)

    inertias: List[float] = []
    silhouette_scores: List[float] = []

    for k in k_values:
        try:
            kmeans = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=N_INIT)
            kmeans.fit(rfm_scaled)
            inertias.append(kmeans.inertia_)
            score = silhouette_score(rfm_scaled, kmeans.labels_) if k > 1 else 0.0
            silhouette_scores.append(score)
            logger.debug("  K=%d: Inertia=%.2f, Silhouette=%.4f", k, kmeans.inertia_, score)
        except Exception as e:
            logger.error("K=%d 评估失败: %s", k, e)
            inertias.append(float("nan"))
            silhouette_scores.append(float("nan"))

    # ---- 绘图 ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(k_values, inertias, "bo-", linewidth=2, markersize=8)
    axes[0].set_xlabel("聚类数 K", fontsize=12)
    axes[0].set_ylabel("聚类惯性 (Inertia)", fontsize=12)
    axes[0].set_title("肘部法则 - 确定最佳K值", fontsize=14, fontweight="bold")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(k_values, silhouette_scores, "ro-", linewidth=2, markersize=8)
    axes[1].set_xlabel("聚类数 K", fontsize=12)
    axes[1].set_ylabel("轮廓系数", fontsize=12)
    axes[1].set_title("轮廓系数 - 聚类质量评估", fontsize=14, fontweight="bold")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = str(output_dir / filename)
    plt.savefig(filepath, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
    logger.info("肘部法则图已保存: %s", filepath)

    # 确定最佳 K
    valid_scores = [(i, s) for i, s in enumerate(silhouette_scores) if not np.isnan(s)]
    if not valid_scores:
        best_k = k_min
        best_silhouette = 0.0
    else:
        best_idx = max(valid_scores, key=lambda x: x[1])[0]
        best_k = k_values[best_idx]
        best_silhouette = silhouette_scores[best_idx]

    logger.info("最佳聚类数 K=%d (轮廓系数=%.4f)", best_k, best_silhouette)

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
    random_state: int = RANDOM_SEED,
) -> Tuple[KMeans, np.ndarray]:
    """训练 K-Means 聚类模型。

    Args:
        rfm_scaled: 标准化后的 RFM 数据
        n_clusters: 聚类数 K
        random_state: 随机种子

    Returns:
        Tuple[KMeans, np.ndarray]: (模型, 聚类标签)

    Raises:
        ValueError: n_clusters 无效
    """
    validate_numeric_range(n_clusters, 2, None, "n_clusters")

    logger.info("━━━ K-Means 训练 (K=%d) ━━━", n_clusters)

    try:
        kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init=N_INIT,
            max_iter=MAX_ITER,
        )
        kmeans.fit(rfm_scaled)
        labels = kmeans.labels_
        silhouette = silhouette_score(rfm_scaled, labels)

        logger.info("训练完成: 轮廓系数=%.4f, Inertia=%.2f", silhouette, kmeans.inertia_)

        cluster_counts = np.bincount(labels[labels >= 0])
        for i, count in enumerate(cluster_counts):
            logger.info("  簇 %d: %d 个客户 (%.1f%%)",
                         i, count, count / len(labels) * 100)

        return kmeans, labels
    except Exception as e:
        logger.error("K-Means 训练失败: %s", e, exc_info=True)
        raise RuntimeError(f"K-Means 训练失败: {e}") from e


def analyze_clusters(
    rfm: pd.DataFrame,
    labels: np.ndarray,
    cluster_col: str = COL_CLUSTER,
) -> pd.DataFrame:
    """分析聚类结果并输出业务解读与运营策略。

    客户分群策略：
        - VIP 高价值客户: R低 + F高 + M高 → 重点维护，专属服务
        - 潜力活跃客户: R中 + F中 + M中 → 促进复购，提升客单价
        - 普通客户:      R中高 + F低 + M低 → 维持关系，定期推送
        - 流失风险客户:  R高 + F低 + M低 → 唤醒激活，了解流失原因

    Args:
        rfm: RFM 特征数据
        labels: 聚类标签
        cluster_col: 聚类标签列名

    Returns:
        pd.DataFrame: 包含聚类标签的完整 RFM 数据
    """
    logger.info("━━━ 聚类结果业务分析 ━━━")

    rfm_clustered = rfm.copy()
    rfm_clustered[cluster_col] = labels

    rfm_cols_list = RFM_COLUMNS
    available_cols = [c for c in rfm_cols_list if c in rfm_clustered.columns]

    # 各簇 RFM 统计
    agg_dict = {col: ["mean", "median", "min", "max"] for col in available_cols}
    if COL_CUSTOMER_ID in rfm_clustered.columns:
        agg_dict[COL_CUSTOMER_ID] = "count"

    try:
        cluster_stats = rfm_clustered.groupby(cluster_col).agg(agg_dict)
        logger.info("各簇 RFM 统计:\n%s", cluster_stats.to_string())
    except Exception as e:
        logger.warning("聚类统计计算异常: %s", e)

    # 业务解读
    for cluster in sorted(rfm_clustered[cluster_col].unique()):
        cluster_data = rfm_clustered[rfm_clustered[cluster_col] == cluster]
        count = len(cluster_data)

        r_mean = cluster_data[COL_RECENCY].mean() if COL_RECENCY in cluster_data.columns else 0
        f_mean = cluster_data[COL_FREQUENCY].mean() if COL_FREQUENCY in cluster_data.columns else 0
        m_mean = cluster_data[COL_MONETARY].mean() if COL_MONETARY in cluster_data.columns else 0

        # 客户类型判定
        if r_mean < VIP_RECENCY_THRESHOLD and f_mean > VIP_FREQUENCY_THRESHOLD and m_mean > VIP_MONETARY_THRESHOLD:
            customer_type = "VIP高价值客户"
            strategy = "重点维护，提供专属服务，建立VIP社群"
        elif r_mean < ACTIVE_RECENCY_THRESHOLD and f_mean > ACTIVE_FREQUENCY_THRESHOLD and m_mean > ACTIVE_MONETARY_THRESHOLD:
            customer_type = "潜力活跃客户"
            strategy = "促进复购，推荐关联商品，提升客单价"
        elif r_mean < ACTIVE_RECENCY_THRESHOLD * 2:
            customer_type = "普通客户"
            strategy = "维持关系，定期推送优惠信息"
        else:
            customer_type = "流失风险客户"
            strategy = "唤醒激活，发送召回优惠券，了解流失原因"

        logger.info(
            "  簇 %d (%s): %d个客户 | R=%.0f天 F=%.1f次 M=¥%.0f | %s",
            cluster, customer_type, count, r_mean, f_mean, m_mean, strategy,
        )

    return rfm_clustered


def save_model(
    model: KMeans,
    scaler: StandardScaler,
    output_dir: Optional[Union[str, Path]] = None,
    filename_prefix: str = "kmeans_rfm",
) -> Dict[str, str]:
    """保存聚类模型和标准化器（pickle 序列化）。

    Args:
        model: K-Means 模型
        scaler: StandardScaler 对象
        output_dir: 输出目录
        filename_prefix: 文件名前缀

    Returns:
        Dict[str, str]: {"model_path": str, "scaler_path": str}
    """
    if output_dir is None:
        output_dir = OUTPUT_MODELS_DIR
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("━━━ 模型持久化 ━━━")

    try:
        model_path = str(output_dir / f"{filename_prefix}_model.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        logger.info("K-Means 模型已保存: %s", model_path)
    except Exception as e:
        logger.error("模型保存失败: %s", e)
        raise OSError(f"模型保存失败: {e}") from e

    try:
        scaler_path = str(output_dir / f"{filename_prefix}_scaler.pkl")
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
        logger.info("Scaler 已保存: %s", scaler_path)
    except Exception as e:
        logger.error("Scaler 保存失败: %s", e)
        raise OSError(f"Scaler 保存失败: {e}") from e

    return {"model_path": model_path, "scaler_path": scaler_path}


def load_model(
    model_dir: Optional[Union[str, Path]] = None,
    filename_prefix: str = "kmeans_rfm",
) -> Tuple[KMeans, StandardScaler]:
    """加载已保存的聚类模型和标准化器。

    Args:
        model_dir: 模型目录
        filename_prefix: 文件名前缀

    Returns:
        Tuple[KMeans, StandardScaler]: (模型, Scaler)
    """
    if model_dir is None:
        model_dir = OUTPUT_MODELS_DIR
    model_dir = Path(model_dir)

    logger.info("━━━ 加载模型 ━━━")

    try:
        model_path = model_dir / f"{filename_prefix}_model.pkl"
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        logger.info("K-Means 模型已加载: %s", model_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    except Exception as e:
        raise RuntimeError(f"模型加载失败: {e}") from e

    try:
        scaler_path = model_dir / f"{filename_prefix}_scaler.pkl"
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        logger.info("Scaler 已加载: %s", scaler_path)
    except Exception as e:
        raise RuntimeError(f"Scaler 加载失败: {e}") from e

    return model, scaler


def run_full_clustering_pipeline(
    rfm: pd.DataFrame,
    k_range: Optional[Tuple[int, int]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    model_dir: Optional[Union[str, Path]] = None,
    save_model_flag: bool = True,
) -> Dict[str, Any]:
    """执行完整的 RFM 聚类流水线（一站式）。

    流程: 标准化 → K值搜索 → 训练 → 分析 → 保存模型

    Args:
        rfm: RFM 特征 DataFrame
        k_range: K 值搜索范围
        output_dir: 可视化输出目录
        model_dir: 模型保存目录
        save_model_flag: 是否保存模型

    Returns:
        Dict: 包含所有步骤结果的字典
    """
    logger.info("=" * 60)
    logger.info("RFM 聚类流水线启动")
    logger.info("=" * 60)

    if k_range is None:
        k_range = (K_RANGE_MIN, K_RANGE_MAX)
    if output_dir is None:
        output_dir = IMG_DIR
    if model_dir is None:
        model_dir = OUTPUT_MODELS_DIR

    results: Dict[str, Any] = {}

    # 1. 标准化
    rfm_scaled, scaler = scale_rfm_data(rfm)
    results["scaler"] = scaler
    results["rfm_scaled"] = rfm_scaled

    # 2. 最佳 K 值
    k_result = find_optimal_k(rfm_scaled, k_range, output_dir)
    results["k_evaluation"] = k_result

    # 3. 训练
    kmeans, labels = train_kmeans(rfm_scaled, k_result["best_k"])
    results["model"] = kmeans
    results["labels"] = labels

    # 4. 分析
    rfm_clustered = analyze_clusters(rfm, labels)
    results["rfm_clustered"] = rfm_clustered

    # 5. 保存
    if save_model_flag:
        results["model_paths"] = save_model(kmeans, scaler, model_dir)

    logger.info("=" * 60)
    logger.info("RFM 聚类流水线完成")
    logger.info("=" * 60)

    return results
