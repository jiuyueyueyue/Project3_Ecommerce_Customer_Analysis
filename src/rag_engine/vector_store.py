"""
vector_store.py
===============
Chroma 向量数据库管理 —— 初始化、文档入库、持久化、查询。

功能：
    1. 创建/加载 Chroma 向量集合
    2. 文档 Embedding 并入库
    3. 支持持久化存储与内存模式
    4. 批量文档删除与更新
"""
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.llm_config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST,
    EMBEDDING_MODEL_NAME,
)
from config.settings import VECTOR_STORE_DIR
from utils.logger import get_logger

logger = get_logger(__name__)

# 全局向量库实例缓存
_vector_store_instance: Any = None
_embedding_instance: Any = None


def get_embedding_model(model_name: Optional[str] = None):
    """获取 Embedding 模型实例（带缓存）。

    优先使用 OpenAI Embedding，不可用时降级为 HuggingFace 本地模型。

    Args:
        model_name: Embedding 模型名称（默认 EMBEDDING_MODEL_NAME）

    Returns:
        Embedding 模型实例 | None
    """
    global _embedding_instance

    if _embedding_instance is not None:
        return _embedding_instance

    model = model_name or EMBEDDING_MODEL_NAME

    # 尝试 OpenAI Embedding
    try:
        from langchain_openai import OpenAIEmbeddings
        from config.llm_config import OPENAI_API_KEY, OPENAI_BASE_URL

        kwargs: Dict[str, Any] = {"model": model}
        if OPENAI_BASE_URL:
            kwargs["base_url"] = OPENAI_BASE_URL
        if OPENAI_API_KEY:
            kwargs["api_key"] = OPENAI_API_KEY

        _embedding_instance = OpenAIEmbeddings(**kwargs)
        logger.info("Embedding 模型已加载: OpenAI/%s", model)
        return _embedding_instance
    except ImportError:
        logger.warning("langchain_openai 未安装，尝试本地模型...")
    except Exception as e:
        logger.warning("OpenAI Embedding 初始化失败: %s", e)

    # 降级：HuggingFace 本地模型
    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        _embedding_instance = HuggingFaceEmbeddings(
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        logger.info("Embedding 模型已加载: HuggingFace/paraphrase-multilingual-MiniLM-L12-v2")
        return _embedding_instance
    except ImportError:
        logger.error(
            "无法加载任何 Embedding 模型。请安装: "
            "pip install langchain-openai 或 pip install langchain-huggingface sentence-transformers"
        )
        return None


def init_vector_store(
    persist_directory: Optional[Path] = None,
    collection_name: Optional[str] = None,
) -> Any:
    """初始化或加载 Chroma 向量数据库。

    持久化模式下，若目录已有向量数据则直接加载，否则创建新库。

    Args:
        persist_directory: 持久化目录（默认使用 config.VECTOR_STORE_DIR）
        collection_name: 集合名称（默认使用 config.CHROMA_COLLECTION_NAME）

    Returns:
        Chroma 向量库实例 | None

    Example:
        >>> vs = init_vector_store()
        >>> print(type(vs))
    """
    global _vector_store_instance

    if _vector_store_instance is not None:
        return _vector_store_instance

    collection = collection_name or CHROMA_COLLECTION_NAME
    persist_dir = str(persist_directory or VECTOR_STORE_DIR)

    embedding = get_embedding_model()
    if embedding is None:
        logger.error("Embedding 模型不可用，无法初始化向量库")
        return None

    try:
        from langchain_chroma import Chroma

        # 确保持久化目录存在
        Path(persist_dir).mkdir(parents=True, exist_ok=True)

        _vector_store_instance = Chroma(
            collection_name=collection,
            embedding_function=embedding,
            persist_directory=persist_dir if CHROMA_PERSIST else None,
        )

        logger.info(
            "Chroma 向量库已初始化 [collection=%s, persist=%s, dir=%s]",
            collection,
            CHROMA_PERSIST,
            persist_dir,
        )
        return _vector_store_instance

    except ImportError:
        logger.error(
            "langchain_chroma 未安装。请执行: pip install langchain-chroma"
        )
        return None
    except Exception as e:
        logger.error("Chroma 初始化失败: %s", e, exc_info=True)
        return None


def add_documents_to_store(
    documents: List[str],
    metadatas: Optional[List[Dict[str, Any]]] = None,
    vector_store: Optional[Any] = None,
) -> bool:
    """将文本切片导入向量数据库。

    Args:
        documents: 文本切片列表
        metadatas: 对应的元数据列表（可选）
        vector_store: 向量库实例（None=使用全局实例）

    Returns:
        bool: 导入成功返回 True

    Raises:
        ValueError: documents 为空或向量库不可用
    """
    if not documents:
        raise ValueError("documents 列表为空，无法入库")

    store = vector_store or init_vector_store()
    if store is None:
        raise ValueError(
            "向量库不可用。请检查 Embedding 模型和 Chroma 配置。"
        )

    logger.info("正在将 %d 个文档切片导入向量库...", len(documents))

    try:
        store.add_texts(texts=documents, metadatas=metadatas)
        logger.info("文档导入成功: %d 个切片", len(documents))
        return True
    except Exception as e:
        logger.error("文档导入失败: %s", e, exc_info=True)
        raise RuntimeError(f"向量库写入异常: {e}") from e


def get_vector_store_collection_stats(vector_store: Optional[Any] = None) -> Dict[str, Any]:
    """获取向量库集合的统计信息。

    Args:
        vector_store: 向量库实例（None=使用全局实例）

    Returns:
        Dict: 包含 count（文档数）等统计信息的字典
    """
    store = vector_store or _vector_store_instance
    if store is None:
        return {"count": 0, "status": "not_initialized"}

    try:
        collection = store._collection
        count = collection.count()
        return {
            "count": count,
            "collection_name": collection.name,
            "status": "active",
        }
    except Exception as e:
        logger.error("获取向量库统计失败: %s", e)
        return {"count": 0, "status": "error", "error": str(e)}
