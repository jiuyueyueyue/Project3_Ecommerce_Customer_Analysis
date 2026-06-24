"""
vector_store.py
===============
Chroma 向量数据库管理 —— 完整 CRUD + 批量刷新 + 统计信息。

功能：
    1. Chroma 向量库初始化 / 连接
    2. 文档批量入库（支持元数据）
    3. 按 ID / 来源 删除文档
    4. 集合重置（全量清空重建）
    5. 集合统计（文档数 / 名称 / 状态）

使用方式：
    from src.rag_kb_engine.vector_store import VectorStoreManager
    vsm = VectorStoreManager()
    vsm.add_documents(chunks, metadatas)
    stats = vsm.get_stats()
"""
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config.llm_config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST,
    EMBEDDING_MODEL_NAME,
)
from config.settings import RAG_MAX_BATCH_SIZE, VECTOR_STORE_DIR
from utils.logger import get_logger

logger = get_logger(__name__)

# 全局 Embedding 实例缓存
_embedding_instance: Any = None


def get_embedding_model(model_name: Optional[str] = None) -> Any:
    """获取 Embedding 模型实例（带全局缓存）。

    优先级：OpenAI text-embedding → HuggingFace 本地模型

    Args:
        model_name: 模型名（默认 EMBEDDING_MODEL_NAME）

    Returns:
        Embedding 模型实例 | None
    """
    global _embedding_instance
    if _embedding_instance is not None:
        return _embedding_instance

    model = model_name or EMBEDDING_MODEL_NAME
    logger.info("正在加载 Embedding 模型: %s", model)

    # 方式 1: OpenAI
    try:
        from langchain_openai import OpenAIEmbeddings
        from config.llm_config import OPENAI_API_KEY, OPENAI_BASE_URL

        kwargs: Dict[str, Any] = {"model": model}
        if OPENAI_BASE_URL:
            kwargs["base_url"] = OPENAI_BASE_URL
        if OPENAI_API_KEY:
            kwargs["api_key"] = OPENAI_API_KEY

        _embedding_instance = OpenAIEmbeddings(**kwargs)
        logger.info("Embedding 模型就绪: OpenAI/%s", model)
        return _embedding_instance
    except ImportError:
        logger.debug("langchain_openai 未安装，尝试本地模型")
    except Exception as e:
        logger.warning("OpenAI Embedding 不可用: %s", e)

    # 方式 2: HuggingFace 本地
    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        local_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        _embedding_instance = HuggingFaceEmbeddings(model_name=local_model)
        logger.info("Embedding 模型就绪: HuggingFace/%s", local_model)
        return _embedding_instance
    except ImportError:
        logger.error("无法加载 Embedding 模型。请安装: pip install langchain-openai")
        return None


class VectorStoreManager:
    """Chroma 向量库管理器 —— 封装完整的 CRUD 操作。

    生产环境优化方向：
        - 连接池管理（多 Collection 场景）
        - 增量同步（对比文档 Hash 变化）
        - 分片存储（千万级文档规模）
    """

    def __init__(
        self,
        persist_directory: Optional[Path] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        """初始化向量库管理器。

        Args:
            persist_directory: 持久化目录（默认 vector_store/）
            collection_name:   集合名称（默认 ecommerce_cs_knowledge）
        """
        self.persist_dir = str(persist_directory or VECTOR_STORE_DIR)
        self.collection_name = collection_name or CHROMA_COLLECTION_NAME
        self._store: Any = None
        logger.info(
            "VectorStoreManager 创建: collection=%s persist=%s",
            self.collection_name,
            self.persist_dir,
        )

    # ========================================================================
    # 初始化 / 连接
    # ========================================================================
    def initialize(self, force_new: bool = False) -> Any:
        """初始化或连接 Chroma 向量库。

        Args:
            force_new: True=强制创建新实例（忽略缓存）

        Returns:
            Chroma 实例 | None
        """
        if self._store is not None and not force_new:
            return self._store

        embedding = get_embedding_model()
        if embedding is None:
            logger.error("Embedding 模型不可用，无法初始化向量库")
            return None

        try:
            from langchain_chroma import Chroma

            Path(self.persist_dir).mkdir(parents=True, exist_ok=True)

            self._store = Chroma(
                collection_name=self.collection_name,
                embedding_function=embedding,
                persist_directory=self.persist_dir if CHROMA_PERSIST else None,
            )
            logger.info(
                "Chroma 连接成功: collection=%s persist=%s",
                self.collection_name, self.persist_dir if CHROMA_PERSIST else "memory",
            )
            return self._store
        except ImportError:
            logger.error("langchain-chroma 未安装。pip install langchain-chroma")
            return None
        except Exception as e:
            logger.error("Chroma 初始化失败: %s", e, exc_info=True)
            return None

    @property
    def store(self) -> Any:
        """懒加载获取向量库实例。"""
        if self._store is None:
            self.initialize()
        return self._store

    # ========================================================================
    # 文档入库
    # ========================================================================
    def add_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        batch_size: int = RAG_MAX_BATCH_SIZE,
    ) -> int:
        """批量添加文档切片到向量库（支持分批入库避免内存溢出）。

        Args:
            documents:  文本切片列表
            metadatas:  元数据列表（与 documents 等长）
            batch_size: 单批最大数量

        Returns:
            int: 成功入库的文档数量

        Raises:
            ValueError: documents 为空或向量库不可用
        """
        if not documents:
            raise ValueError("documents 列表为空")

        store = self.store
        if store is None:
            raise ValueError("向量库不可用，请检查 Embedding 模型配置")

        total = len(documents)
        logger.info("开始入库: %d 个切片 (batch_size=%d)", total, batch_size)

        t_start = time.perf_counter()
        inserted = 0

        # 分批入库
        for i in range(0, total, batch_size):
            batch_docs = documents[i:i + batch_size]
            batch_metas = (
                metadatas[i:i + batch_size] if metadatas else None
            )
            try:
                store.add_texts(texts=batch_docs, metadatas=batch_metas)
                inserted += len(batch_docs)
                logger.debug(
                    "批次 %d/%d: %d 条入库",
                    i // batch_size + 1,
                    (total + batch_size - 1) // batch_size,
                    len(batch_docs),
                )
            except Exception as e:
                logger.error("批次入库失败 (offset=%d): %s", i, e)
                raise RuntimeError(f"向量库写入失败: {e}") from e

        elapsed_ms = (time.perf_counter() - t_start) * 1000
        logger.info(
            "入库完成: %d/%d 切片 | 耗时=%.0f ms | %.1f docs/s",
            inserted, total, elapsed_ms,
            inserted / (elapsed_ms / 1000) if elapsed_ms > 0 else 0,
        )
        return inserted

    # ========================================================================
    # 文档删除
    # ========================================================================
    def delete_by_source(self, source_name: str) -> int:
        """按来源文件名删除对应切片。

        Args:
            source_name: 来源文件名（如 "faq.md"）

        Returns:
            int: 删除的文档数量（0 表示未找到匹配项）
        """
        store = self.store
        if store is None:
            return 0

        try:
            collection = store._collection
            # 查询匹配 source 的文档 ID
            results = collection.get(where={"source": source_name})
            ids_to_delete = results.get("ids", [])

            if not ids_to_delete:
                logger.info("未找到 source='%s' 的文档，无需删除", source_name)
                return 0

            collection.delete(ids=ids_to_delete)
            logger.info(
                "已删除 source='%s': %d 个切片", source_name, len(ids_to_delete)
            )
            return len(ids_to_delete)
        except Exception as e:
            logger.error("删除失败 (source=%s): %s", source_name, e)
            return 0

    def delete_by_ids(self, ids: List[str]) -> int:
        """按 ID 列表精确删除文档。

        Args:
            ids: 文档 ID 列表

        Returns:
            int: 成功删除数量
        """
        store = self.store
        if store is None or not ids:
            return 0

        try:
            store._collection.delete(ids=ids)
            logger.info("按 ID 删除: %d 个切片", len(ids))
            return len(ids)
        except Exception as e:
            logger.error("按 ID 删除失败: %s", e)
            return 0

    # ========================================================================
    # 集合管理
    # ========================================================================
    def reset_collection(self) -> bool:
        """重置集合 —— 删除集合内全部数据。

        危险操作：不可逆！

        Returns:
            bool: True=成功
        """
        store = self.store
        if store is None:
            return False

        try:
            all_ids = store._collection.get()["ids"]
            if all_ids:
                store._collection.delete(ids=all_ids)
                logger.warning("集合已重置: 删除 %d 条记录", len(all_ids))
            else:
                logger.info("集合为空，无需重置")
            return True
        except Exception as e:
            logger.error("集合重置失败: %s", e)
            return False

    def batch_refresh(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> int:
        """全量刷新 —— 清空集合后重新入库。

        适用场景：知识库整体更新时使用。

        Args:
            documents: 新文档列表
            metadatas: 新元数据列表

        Returns:
            int: 入库数量（-1 表示失败）
        """
        logger.info("开始全量刷新知识库...")
        if not self.reset_collection():
            return -1
        return self.add_documents(documents, metadatas)

    # ========================================================================
    # 统计信息
    # ========================================================================
    def get_stats(self) -> Dict[str, Any]:
        """获取向量库集合统计信息。

        Returns:
            Dict: {
                "collection_name": str,
                "document_count": int,
                "persist_directory": str,
                "status": str,          # "active" | "empty" | "not_initialized" | "error"
                "error": Optional[str],
            }
        """
        store = self.store
        if store is None:
            return {
                "collection_name": self.collection_name,
                "document_count": 0,
                "persist_directory": self.persist_dir,
                "status": "not_initialized",
                "error": "向量库未初始化",
            }

        try:
            count = store._collection.count()
            return {
                "collection_name": self.collection_name,
                "document_count": count,
                "persist_directory": self.persist_dir,
                "status": "active" if count > 0 else "empty",
                "error": None,
            }
        except Exception as e:
            logger.error("获取统计信息失败: %s", e)
            return {
                "collection_name": self.collection_name,
                "document_count": -1,
                "persist_directory": self.persist_dir,
                "status": "error",
                "error": str(e),
            }

    def list_sources(self) -> List[str]:
        """列出当前集合中所有文档来源。

        Returns:
            List[str]: 去重后的来源列表
        """
        store = self.store
        if store is None:
            return []
        try:
            all_metas = store._collection.get()["metadatas"]
            sources = list({
                m.get("source", "unknown") for m in all_metas if m
            })
            return sorted(sources)
        except Exception as e:
            logger.error("获取来源列表失败: %s", e)
            return []


# ============================================================================
# 兼容旧接口（模块级函数）
# ============================================================================
def init_vector_store(
    persist_directory: Optional[Path] = None,
    collection_name: Optional[str] = None,
) -> Any:
    """初始化 Chroma 向量库（兼容旧版调用）。"""
    mgr = VectorStoreManager(persist_directory, collection_name)
    return mgr.initialize()


def add_documents(
    documents: List[str],
    metadatas: Optional[List[Dict[str, Any]]] = None,
    vector_store: Optional[Any] = None,
) -> bool:
    """批量入库（兼容旧版调用）。

    注意: 如果不传 vector_store，会使用默认 VectorStoreManager 实例。
    """
    if vector_store is not None:
        # 直接使用传入的 Chroma 实例
        try:
            vector_store.add_texts(texts=documents, metadatas=metadatas)
            return True
        except Exception as e:
            logger.error("入库失败: %s", e)
            raise
    else:
        mgr = VectorStoreManager()
        return mgr.add_documents(documents, metadatas) > 0
