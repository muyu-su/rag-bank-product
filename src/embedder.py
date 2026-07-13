"""
=============================================================================
银行产品智能问答 RAG 系统 — Embedding 与向量化模块
=============================================================================

核心功能：
1. 创建/加载 BGE-large-zh-v1.5 Embedding 模型
2. 创建/加载 Chroma 向量库（持久化模式）
3. 批量文档入库（ingest）
4. 向量库统计查询

Embedding 模型特性（对应测试用例 UT-EMB-001 ~ UT-EMB-006）：
- 输出向量维度 = 1024（BGE-large-zh-v1.5 标准维度）
- 支持空文本保护（不抛异常，返回警告日志）
- 相同语义文本余弦相似度 ≥ 0.85
- 不相关文本余弦相似度 < 0.5

参考文档：TECH_01 §二 技术选型，§3.1 向量化入库
"""

import logging
import time
from typing import List, Optional

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from .config import config

logger = logging.getLogger("rag_bank_product.embedder")

# ── 全局 Embedding 模型缓存 ─────────────────────────────────────────────────
# 避免重复加载模型（加载一次约需数 GB 内存）
_embedding_model: Optional[HuggingFaceEmbeddings] = None


def create_embedding_model(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
) -> HuggingFaceEmbeddings:
    """
    创建（或返回缓存的） BGE Embedding 模型实例。

    使用 HuggingFaceEmbeddings 包装 BGE-large-zh-v1.5，
    配置 normalize_embeddings=True 以确保余弦相似度计算正确。

    Args:
        model_name: 模型名，为 None 时使用 config.embedding_model_name
        device:   设备（"cpu" | "cuda"），为 None 时使用 config.embedding_device

    Returns:
        HuggingFaceEmbeddings 实例

    对应测试用例 UT-EMB-001: 验证输出维度 = 1024
    """
    global _embedding_model

    model_name = model_name or config.embedding_model_name
    device = device or config.embedding_device

    # 缓存命中
    if _embedding_model is not None:
        logger.debug("返回缓存的 Embedding 模型: %s", model_name)
        return _embedding_model

    logger.info("加载 Embedding 模型: %s (device=%s)", model_name, device)

    _embedding_model = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={
            "normalize_embeddings": True,  # 归一化，余弦相似度 = 内积
            "batch_size": 32,               # 批量编码大小
        },
    )

    # 验证模型加载正确：编码一句测试文本，检查维度
    test_embedding = _embedding_model.embed_query("测试文本")
    dim = len(test_embedding)
    logger.info(
        "Embedding 模型加载成功: %s, 向量维度=%d", model_name, dim
    )

    # 维度校验（UT-EMB-001）
    expected_dim = 1024  # BGE-large-zh-v1.5 标准维度
    if dim != expected_dim:
        logger.warning(
            "Embedding 维度异常: 期望 %d, 实际 %d", expected_dim, dim
        )

    return _embedding_model


# ── 向量库管理 ──────────────────────────────────────────────────────────────

# Chroma 实例缓存（按 persist_directory 区分）
_chroma_stores: dict = {}


def create_vectorstore(
    collection_name: str = "bank_products",
    persist_dir: Optional[str] = None,
) -> Chroma:
    """
    创建或加载 Chroma 向量库。

    使用持久化模式，数据保存在本地磁盘，重启不丢失。

    Args:
        collection_name: Collection 名称（默认 "bank_products"）
        persist_dir:     持久化目录，为 None 时使用 config.chroma_persist_dir

    Returns:
        Chroma 向量库实例

    对应测试用例 UT-EMB-006: Chroma 写入与读取一致性
    """
    persist_dir = persist_dir or config.chroma_persist_dir

    cache_key = f"{persist_dir}:{collection_name}"
    if cache_key in _chroma_stores:
        return _chroma_stores[cache_key]

    embeddings = create_embedding_model()

    logger.info(
        "初始化 Chroma 向量库: collection=%s, persist_dir=%s",
        collection_name, persist_dir
    )

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )

    _chroma_stores[cache_key] = vectorstore
    return vectorstore


def ingest_documents(
    documents: List[Document],
    vectorstore: Optional[Chroma] = None,
    batch_size: int = 50,
) -> int:
    """
    将 Document 列表批量写入 Chroma 向量库。

    分批次写入，每批次后打印进度，避免一次性写入
    大量数据导致 OOM。

    Args:
        documents:   待入库的 Document 列表（已完成分块和 metadata 注入）
        vectorstore: Chroma 实例，为 None 时自动创建
        batch_size:  每批次写入的文档数

    Returns:
        成功写入的文档总数

    Usage:
        chunks = split_documents(docs)
        count = ingest_documents(chunks)

    对应测试用例：
        UT-EMB-006: 写入后 collection.count() = 预期数量
        PERF-002:   ingestion 耗时 ≤ 5 分钟
    """
    if not documents:
        logger.info("文档列表为空，跳过入库")
        return 0

    store = vectorstore or create_vectorstore()
    total = len(documents)
    ingested = 0

    logger.info("开始文档入库: 共 %d 个片段", total)
    start_time = time.time()

    for i in range(0, total, batch_size):
        batch = documents[i : i + batch_size]

        # 提取文本和 metadata 列表
        texts = [doc.page_content for doc in batch]
        metadatas = [doc.metadata for doc in batch]

        # 写入 Chroma（自动调用 embedding_function 编码）
        store.add_texts(
            texts=texts,
            metadatas=metadatas,
        )

        ingested += len(batch)
        logger.debug(
            "入库进度: %d / %d (%.1f%%)",
            ingested, total, 100.0 * ingested / total,
        )

    elapsed = time.time() - start_time
    logger.info(
        "入库完成: %d 个片段, 耗时 %.2f 秒, 速度 %.1f 片/秒",
        ingested, elapsed, ingested / elapsed if elapsed > 0 else 0,
    )

    return ingested


def get_vectorstore_stats(
    vectorstore: Optional[Chroma] = None,
) -> dict:
    """
    查询向量库的统计信息。

    Returns:
        {
            "collection_name": str,
            "total_chunks": int,
            "persist_directory": str,
        }
    """
    store = vectorstore or create_vectorstore()
    return {
        "collection_name": store._collection.name,
        "total_chunks": store._collection.count(),
        "persist_directory": config.chroma_persist_dir,
    }


def clear_vectorstore(
    vectorstore: Optional[Chroma] = None,
) -> None:
    """
    清空向量库（删除所有向量数据）。

    用于重建索引前清理旧数据。

    Args:
        vectorstore: Chroma 实例
    """
    store = vectorstore or create_vectorstore()
    count_before = store._collection.count()

    # Chroma 没有直接的 "clear" 方法，通过删除所有 ID 来实现
    ids_to_delete = store._collection.get()["ids"]
    if ids_to_delete:
        store._collection.delete(ids=ids_to_delete)

    logger.info(
        "向量库已清空: 删除 %d 条数据 → 剩余 %d 条",
        count_before, store._collection.count(),
    )
