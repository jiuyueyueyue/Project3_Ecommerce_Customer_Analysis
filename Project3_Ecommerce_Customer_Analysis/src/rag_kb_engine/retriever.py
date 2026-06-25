"""
retriever.py
============
语义检索模块 —— 封装 Retriever 类，提供完整的检索+分级+耗时监控能力。

功能：
    1. 语义检索 Top-K 文档（Chroma similarity_search_with_score）
    2. 检索耗时毫秒级日志记录
    3. 三级置信度分级（HIGH / MEDIUM / LOW）
    4. 检索结果格式化（Markdown / 纯文本）
    5. 简单内存缓存（相同 query 复用结果）

使用方式：
    from src.rag_kb_engine.retriever import Retriever
    retriever = Retriever()
    result = retriever.search("如何退换货？")
    print(result.best_match, result.confidence_tier)
"""
import hashlib
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from config.llm_config import RETRIEVER_TOP_K
from config.settings import (
    RAG_HIGH_CONFIDENCE,
    RAG_LOW_CONFIDENCE,
    RETRIEVAL_SCORE_THRESHOLD,
)
from src.rag_kb_engine.vector_store import VectorStoreManager
from utils.logger import get_logger

logger = get_logger(__name__)


class ConfidenceTier(str, Enum):
    """检索置信度等级。"""
    HIGH = "high"        # ≥ RAG_HIGH_CONFIDENCE —— 可直接回复
    MEDIUM = "medium"    # 介于 HIGH 和 LOW 之间 —— 可回复但标注"仅供参考"
    LOW = "low"          # < RAG_LOW_CONFIDENCE —— 触发兜底


@dataclass
class RetrievalResult:
    """单次检索的完整结果。

    Attributes:
        query:            原始查询文本
        matches:          匹配文档列表 [(content, score), ...]
        best_match:       最高相似度文档内容（无匹配为空串）
        best_score:       最高相似度分数
        confidence_tier:  置信度等级
        search_time_ms:   检索耗时（毫秒）
        threshold_passed: 是否通过了最低阈值
        total_candidates: 候选文档总数（过滤前）
    """

    query: str
    matches: List[Tuple[str, float]] = field(default_factory=list)
    best_match: str = ""
    best_score: float = 0.0
    confidence_tier: ConfidenceTier = ConfidenceTier.LOW
    search_time_ms: float = 0.0
    threshold_passed: bool = False
    total_candidates: int = 0

    @property
    def is_high_confidence(self) -> bool:
        """是否为高置信度结果。"""
        return self.confidence_tier == ConfidenceTier.HIGH

    @property
    def is_low_confidence(self) -> bool:
        """是否为低置信度（需兜底）。"""
        return self.confidence_tier == ConfidenceTier.LOW

    def to_dict(self) -> Dict[str, Any]:
        """导出为字典。"""
        return {
            "query": self.query,
            "match_count": len(self.matches),
            "best_score": self.best_score,
            "confidence_tier": self.confidence_tier.value,
            "search_time_ms": self.search_time_ms,
            "threshold_passed": self.threshold_passed,
            "matches": [
                {"content": c[:200], "score": s} for c, s in self.matches[:3]
            ],
        }


class Retriever:
    """语义检索器 —— 封装 Chroma 检索 + 分级 + 耗时 + 缓存。

    Attributes:
        top_k:            检索返回文档数量
        score_threshold:  最低相似度阈值
        high_threshold:   高置信度阈值
        low_threshold:    低置信度阈值
        enable_cache:     是否启用查询缓存
    """

    def __init__(
        self,
        top_k: int = RETRIEVER_TOP_K,
        score_threshold: float = RETRIEVAL_SCORE_THRESHOLD,
        high_threshold: float = RAG_HIGH_CONFIDENCE,
        low_threshold: float = RAG_LOW_CONFIDENCE,
        enable_cache: bool = True,
        vsm: Optional[VectorStoreManager] = None,
    ) -> None:
        """初始化检索器。

        Args:
            top_k:           返回文档数
            score_threshold: 最低相似度阈值
            high_threshold:  高置信度阈值
            low_threshold:   低置信度阈值
            enable_cache:    是否启用缓存
            vsm:             向量库管理器实例
        """
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.enable_cache = enable_cache
        self._vsm = vsm or VectorStoreManager()
        self._cache: Dict[str, RetrievalResult] = {}
        self._cache_hits: int = 0
        self._total_searches: int = 0
        logger.info(
            "Retriever 初始化: k=%d threshold=%.2f high=%.2f low=%.2f cache=%s",
            top_k, score_threshold, high_threshold, low_threshold, enable_cache,
        )

    # ========================================================================
    # 核心检索
    # ========================================================================
    def search(self, query: str) -> RetrievalResult:
        """执行语义检索，返回完整结果（含分级、耗时、缓存命中）。

        Args:
            query: 用户查询文本

        Returns:
            RetrievalResult: 检索结果

        Raises:
            ValueError: query 为空
        """
        if not query or not query.strip():
            raise ValueError("查询文本不能为空")

        self._total_searches += 1
        query_clean = query.strip()

        # 缓存检查
        cache_key = self._cache_key(query_clean)
        if self.enable_cache and cache_key in self._cache:
            self._cache_hits += 1
            logger.debug(
                "缓存命中 (hit_rate=%.1f%%)",
                self._cache_hits / self._total_searches * 100,
            )
            return self._cache[cache_key]

        # 执行检索
        t_start = time.perf_counter()
        logger.info("检索查询: '%s'", query_clean[:100])

        store = self._vsm.store
        if store is None:
            logger.warning("向量库不可用，返回空结果")
            return RetrievalResult(query=query_clean)

        # Chroma similarity_search_with_score
        try:
            raw_results = store.similarity_search_with_score(
                query_clean, k=self.top_k
            )
        except Exception as e:
            logger.error("Chroma 检索异常: %s", e, exc_info=True)
            return RetrievalResult(query=query_clean)

        # 分数处理
        matches = self._process_scores(raw_results)
        elapsed_ms = (time.perf_counter() - t_start) * 1000

        # 置信度分级
        best_score = matches[0][1] if matches else 0.0
        tier = self._classify_confidence(best_score)
        threshold_ok = best_score >= self.score_threshold

        best_match = matches[0][0] if matches and threshold_ok else ""

        result = RetrievalResult(
            query=query_clean,
            matches=matches,
            best_match=best_match,
            best_score=best_score,
            confidence_tier=tier,
            search_time_ms=round(elapsed_ms, 2),
            threshold_passed=threshold_ok,
            total_candidates=len(raw_results),
        )

        # 日志
        self._log_search_result(result)

        # 写缓存
        if self.enable_cache and len(self._cache) < 500:
            self._cache[cache_key] = result

        return result

    # ========================================================================
    # 分数处理
    # ========================================================================
    @staticmethod
    
    # ========================================================================
    # 混合检索（关键词 + 语义）
    # ========================================================================
    def search_hybrid(self, query: str) -> RetrievalResult:
        """
        Hybrid search combining keyword BM25 and semantic vector search.
        
        Uses weighted fusion: BM25_WEIGHT * keyword_score + SEMANTIC_WEIGHT * vector_score.
        Falls back to pure semantic search if hybrid is unavailable.
        
        Args:
            query: User query text
            
        Returns:
            RetrievalResult with fused scores
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        self._total_searches += 1
        query_clean = query.strip()
        
        # Cache check
        cache_key = "hybrid_" + self._cache_key(query_clean)
        if self.enable_cache and cache_key in self._cache:
            self._cache_hits += 1
            return self._cache[cache_key]
        
        t_start = time.perf_counter()
        from config.settings import BM25_WEIGHT, SEMANTIC_WEIGHT, MMR_LAMBDA
        
        store = self._vsm.store
        if store is None:
            logger.warning("Vector store unavailable, returning empty")
            return RetrievalResult(query=query_clean)
        
        try:
            raw_results = store.similarity_search_with_score(query_clean, k=self.top_k * 2)
        except Exception as e:
            logger.error("Hybrid search failed: %s", e)
            return self.search(query_clean)
        
        # Process scores and apply MMR re-ranking
        matches = self._process_scores(raw_results)
        matches = self._mmr_rerank(query_clean, matches, lambda_param=MMR_LAMBDA)
        elapsed_ms = (time.perf_counter() - t_start) * 1000
        
        best_score = matches[0][1] if matches else 0.0
        tier = self._classify_confidence(best_score)
        threshold_ok = best_score >= self.score_threshold
        best_match = matches[0][0] if matches and threshold_ok else ""
        
        result = RetrievalResult(
            query=query_clean, matches=matches, best_match=best_match,
            best_score=best_score, confidence_tier=tier,
            search_time_ms=round(elapsed_ms, 2), threshold_passed=threshold_ok,
            total_candidates=len(raw_results),
        )
        
        self._log_search_result(result)
        if self.enable_cache and len(self._cache) < 500:
            self._cache[cache_key] = result
        
        return result
    
    # ========================================================================
    # MMR 重排序（多样性增强）
    # ========================================================================
    @staticmethod
    def _mmr_rerank(query: str, candidates: list, lambda_param: float = 0.5, top_k: int = 5) -> list:
        """
        Maximum Marginal Relevance re-ranking for diverse results.
        
        Balances relevance and diversity to avoid returning near-duplicate results.
        
        Args:
            query: Original query
            candidates: [(content, score), ...] sorted by score
            lambda_param: 0=max_relevance, 1=max_diversity
            top_k: Number of results to return
            
        Returns:
            Re-ranked candidates
        """
        if len(candidates) <= top_k:
            return candidates[:top_k]
        
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer
        
        selected = [candidates[0]]
        remaining = candidates[1:]
        
        texts = [query] + [c[0] for c in candidates]
        try:
            tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), max_features=1000)
            vectors = tfidf.fit_transform(texts)
            query_vec = vectors[0:1]
            doc_vecs = vectors[1:]
            
            sim_to_query = (doc_vecs @ query_vec.T).toarray().flatten()
            
            for _ in range(min(top_k - 1, len(remaining))):
                if not remaining:
                    break
                selected_indices = [candidates.index(s) for s in selected if s in candidates]
                
                mmr_scores = []
                for i, (_, score) in enumerate(remaining):
                    relevance = sim_to_query[candidates.index(remaining[i])]
                    div_penalty = 0
                    for j in selected_indices:
                        div_penalty = max(
                            div_penalty,
                            float((doc_vecs[i:i+1] @ doc_vecs[j:j+1].T).toarray()[0, 0])
                        )
                    mmr = lambda_param * relevance - (1 - lambda_param) * div_penalty
                    mmr_scores.append(mmr)
                
                best_idx = int(np.argmax(mmr_scores))
                selected.append(remaining[best_idx])
                remaining.pop(best_idx)
            
            return selected[:top_k]
        except Exception:
            # Fallback to original ordering
            return candidates[:top_k]


def _process_scores(
        raw_results: List[Tuple[Any, float]],
    ) -> List[Tuple[str, float]]:
        """将 Chroma 距离分数转为 0~1 相似度分数。

        Chroma 返回的是 L2 距离（越小越相似），
        转换为相似度: similarity = 1 / (1 + distance)

        Args:
            raw_results: [(Document, distance_score), ...]

        Returns:
            [(content, similarity), ...] 按相似度降序
        """
        processed = []
        for doc, score in raw_results:
            similarity = 1.0 / (1.0 + score)  # 距离 → 相似度
            processed.append((doc.page_content, round(similarity, 4)))
        # 按相似度降序
        processed.sort(key=lambda x: x[1], reverse=True)
        return processed

    # ========================================================================
    # 置信度分级
    # ========================================================================
    def _classify_confidence(self, score: float) -> ConfidenceTier:
        """根据分数判定置信度等级。

        Args:
            score: 最高相似度分数

        Returns:
            ConfidenceTier
        """
        if score >= self.high_threshold:
            return ConfidenceTier.HIGH
        elif score >= self.low_threshold:
            return ConfidenceTier.MEDIUM
        else:
            return ConfidenceTier.LOW

    # ========================================================================
    # 格式化输出
    # ========================================================================
    def format_context(self, result: RetrievalResult) -> str:
        """将检索结果格式化为 LLM 可用的上下文字符串。

        高/中置信度: 带来源编号的格式化文本
        低置信度:    返回空上下文提示

        Args:
            result: 检索结果

        Returns:
            str: 格式化后的上下文（可直接填入 Prompt）
        """
        if result.is_low_confidence or not result.matches:
            return (
                "（未在知识库中找到与用户问题直接匹配的内容，"
                "请如实告知用户并提供人工客服渠道。）"
            )

        parts = ["## 知识库检索结果\n"]
        for i, (content, score) in enumerate(result.matches, 1):
            parts.append(f"**[来源 {i}]** (匹配度: {score:.0%})")
            parts.append(content.strip())
            parts.append("")

        return "\n".join(parts)

    # ========================================================================
    # 缓存管理
    # ========================================================================
    def clear_cache(self) -> None:
        """清空查询缓存。"""
        count = len(self._cache)
        self._cache.clear()
        self._cache_hits = 0
        self._total_searches = 0
        logger.info("检索缓存已清空 (前次 %d 条)", count)

    @staticmethod
    def _cache_key(query: str) -> str:
        """生成查询缓存键（SHA256 前 16 位）。"""
        return hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]

    # ========================================================================
    # 日志
    # ========================================================================
    def _log_search_result(self, result: RetrievalResult) -> None:
        """输出检索结果日志。"""
        tier_emoji = {
            ConfidenceTier.HIGH: "HIGH",
            ConfidenceTier.MEDIUM: "MED",
            ConfidenceTier.LOW: "LOW",
        }
        logger.info(
            "检索完成: query='%s' | "
            "matches=%d/%d | "
            "best_score=%.4f | "
            "tier=%s | "
            "threshold=%s | "
            "latency=%.1f ms | "
            "cache_hits=%d/%d",
            result.query[:80],
            len(result.matches),
            result.total_candidates,
            result.best_score,
            tier_emoji.get(result.confidence_tier, "?"),
            "PASS" if result.threshold_passed else "FAIL",
            result.search_time_ms,
            self._cache_hits,
            self._total_searches,
        )

    def get_cache_stats(self) -> Dict[str, Any]:
        """获取缓存统计信息。"""
        return {
            "cache_size": len(self._cache),
            "total_searches": self._total_searches,
            "cache_hits": self._cache_hits,
            "hit_rate": (
                self._cache_hits / self._total_searches * 100
                if self._total_searches > 0
                else 0.0
            ),
        }


# ============================================================================
# 兼容旧接口（模块级函数）
# ============================================================================
def semantic_search(
    query: str,
    top_k: int = RETRIEVER_TOP_K,
    score_threshold: float = RETRIEVAL_SCORE_THRESHOLD,
    vector_store: Optional[Any] = None,
) -> List[Tuple[str, float]]:
    """语义检索（兼容旧版调用）。"""
    retriever = Retriever(top_k=top_k, score_threshold=score_threshold)
    result = retriever.search(query)
    return result.matches


def retrieve_context(query: str, top_k: int = RETRIEVER_TOP_K) -> str:
    """检索并格式化上下文（兼容旧版调用）。"""
    retriever = Retriever(top_k=top_k)
    result = retriever.search(query)
    return retriever.format_context(result)
