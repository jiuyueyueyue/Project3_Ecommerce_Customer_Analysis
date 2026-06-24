"""
retriever.py
============
语义检索模块 —— 将用户查询转换为向量，从 Chroma 中检索最相关文档。

功能：
    1. 查询向量化 + 语义相似度检索
    2. 相似度过滤（低于阈值的文档不返回）
    3. 返回格式化上下文文本（供 LLM 使用）
"""
from typing import Any, Dict, List, Optional, Tuple

from config.llm_config import RETRIEVER_K, RETRIEVER_SCORE_THRESHOLD
from src.rag_engine.vector_store import init_vector_store
from utils.logger import get_logger

logger = get_logger(__name__)


def semantic_search(
    query: str,
    k: int = RETRIEVER_K,
    score_threshold: float = RETRIEVER_SCORE_THRESHOLD,
    vector_store: Optional[Any] = None,
) -> List[Tuple[str, float]]:
    """语义检索 —— 根据查询返回最相关的文档切片及相似度分数。

    Args:
        query: 用户查询文本
        k: 返回的文档数量
        score_threshold: 相似度阈值（0.0~1.0），低于此值的文档不返回
        vector_store: 向量库实例（None=使用全局实例）

    Returns:
        List[Tuple[str, float]]: [(文档内容, 相似度分数), ...]，按相似度降序

    Example:
        >>> results = semantic_search("退换货政策是什么？")
        >>> for doc, score in results:
        ...     print(f"[{score:.3f}] {doc[:100]}...")
    """
    if not query or not query.strip():
        raise ValueError("查询内容不能为空")

    store = vector_store or init_vector_store()
    if store is None:
        logger.warning("向量库不可用，返回空结果")
        return []

    logger.info("语义检索: '%s' (k=%d, threshold=%.2f)", query[:80], k, score_threshold)

    try:
        # 使用 Chroma 的 similarity_search_with_score
        results_with_scores = store.similarity_search_with_score(query, k=k)

        # 过滤低相似度文档 & 格式化为 (content, score) 列表
        filtered: List[Tuple[str, float]] = []
        for doc, score in results_with_scores:
            # Chroma 返回的是 distance，转换为相似度分数 (1 - distance)
            # 注意：不同 Embedding 距离度量可能不同，这里使用通用处理
            similarity = 1.0 / (1.0 + score)  # 距离→相似度映射
            if similarity >= score_threshold:
                filtered.append((doc.page_content, round(similarity, 4)))
            else:
                logger.debug("文档被相似度过滤: %.4f < %.2f", similarity, score_threshold)

        logger.info("检索返回 %d/%d 个文档", len(filtered), len(results_with_scores))
        return filtered

    except Exception as e:
        logger.error("语义检索失败: %s", e, exc_info=True)
        return []


def retrieve_context_for_llm(
    query: str,
    k: int = RETRIEVER_K,
    score_threshold: float = RETRIEVER_SCORE_THRESHOLD,
    vector_store: Optional[Any] = None,
) -> str:
    """检索并格式化上下文文本 —— 直接拼接为 LLM 可用格式。

    这是最常用的接口函数：输入查询，输出可直接填入 system prompt 的 context 字符串。

    Args:
        query: 用户查询文本
        k: 返回的文档数量
        score_threshold: 相似度阈值
        vector_store: 向量库实例

    Returns:
        str: 格式化后的上下文文本。若无结果则返回默认提示

    Example:
        >>> context = retrieve_context_for_llm("如何申请退货？")
        >>> print(context)
        ## 相关知识
        **来源1** (相似度: 0.9234)
        商品保持原包装完整...
    """
    results = semantic_search(query, k, score_threshold, vector_store)

    if not results:
        logger.info("未检索到相关文档，返回默认上下文")
        return "（未在知识库中找到相关内容，请基于通用电商知识回答）"

    # 格式化上下文
    parts: List[str] = ["## 知识库相关内容\n"]
    for i, (content, score) in enumerate(results, 1):
        parts.append(f"### 参考片段 {i} (相关度: {score:.2%})")
        parts.append(content.strip())
        parts.append("")

    context = "\n".join(parts)
    logger.debug("上下文长度: %d 字符", len(context))
    return context


def search_with_metadata(
    query: str,
    k: int = RETRIEVER_K,
    vector_store: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """检索并返回包含元数据的完整结果。

    Args:
        query: 用户查询文本
        k: 返回的文档数量
        vector_store: 向量库实例

    Returns:
        List[Dict]: [{"content": str, "metadata": dict, "score": float}, ...]
    """
    results = semantic_search(query, k, 0.0, vector_store)

    return [
        {
            "content": content,
            "score": score,
        }
        for content, score in results
    ]
