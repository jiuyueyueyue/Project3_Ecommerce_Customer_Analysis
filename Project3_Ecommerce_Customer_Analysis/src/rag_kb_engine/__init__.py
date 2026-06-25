"""
rag_kb_engine package
=====================
RAG 知识库引擎 —— 对标京小智知识库问答核心能力。

模块：
    document_loader: 文档加载 + 语义切片（支持 Project1 结构化输入）
    vector_store:    Chroma 向量库完整 CRUD + 批量刷新 + 统计
    retriever:       语义检索 + 置信度分级 + 耗时监控
    qa_engine:       RAG 问答管线（检索→Prompt组装→LLM生成→兜底）

典型使用流程:
    from src.rag_kb_engine import (
        DocumentLoader, VectorStoreManager, Retriever, RAGQAEngine
    )

    # 1. 加载文档
    loader = DocumentLoader()
    chunks, metas = loader.load_from_directory()

    # 2. 入库
    vsm = VectorStoreManager()
    vsm.batch_refresh(chunks, metas)

    # 3. 问答
    qa = RAGQAEngine()
    answer = qa.ask("如何申请退货？")
    print(answer.answer)
"""

from src.rag_kb_engine.document_loader import (
    DocumentLoader,
    load_knowledge_documents,
    create_default_knowledge_files,
)
from src.rag_kb_engine.vector_store import (
    VectorStoreManager,
    get_embedding_model,
    init_vector_store,
    add_documents,
)
from src.rag_kb_engine.retriever import (
    Retriever,
    RetrievalResult,
    ConfidenceTier,
    semantic_search,
    retrieve_context,
)
from src.rag_kb_engine.qa_engine import (
    RAGQAEngine,
    QAAnswer,
)

__all__ = [
    # document_loader
    "DocumentLoader",
    "load_knowledge_documents",
    "create_default_knowledge_files",
    # vector_store
    "VectorStoreManager",
    "get_embedding_model",
    "init_vector_store",
    "add_documents",
    # retriever
    "Retriever",
    "RetrievalResult",
    "ConfidenceTier",
    "semantic_search",
    "retrieve_context",
    # qa_engine
    "RAGQAEngine",
    "QAAnswer",
]
