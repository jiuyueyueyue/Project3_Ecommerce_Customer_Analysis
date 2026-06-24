"""
rag_engine package
==================
RAG（检索增强生成）引擎 —— 基于 LangChain + Chroma 向量数据库。

模块：
- document_loader: 业务知识文档加载、文本切片
- vector_store: Chroma 向量库初始化、持久化管理
- retriever: 语义检索 + 相似度过滤

技术架构：
    文档(Markdown/PDF/TXT) → 切片 → Embedding → Chroma向量库
    用户查询 → 向量检索 → Top-K文档 → LLM生成回答
"""
