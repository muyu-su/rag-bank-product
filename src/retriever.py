"""
=============================================================================
银行产品智能问答 RAG 系统 — 检索模块
=============================================================================

基于 Chroma 向量库实现语义检索，支持：

核心功能：
- 基于余弦相似度的 Top-K 检索
- 相似度分数过滤（低于阈值自动丢弃）
- Metadata 过滤检索（如按 product_type 筛选）
- 可配置的检索参数（top_k, threshold）
- **多种检索器工厂**（BM25 / Ensemble 混合检索器）

对应测试用例（UT-RET-001 ~ UT-RET-008）：
    UT-RET-001: Top-K=5 返回 5 条结果，按相似度降序
    UT-RET-002: Top-K=1 返回恰好 1 条
    UT-RET-003: 相似度分数在 [0, 1] 区间
    UT-RET-004: 无匹配结果时仍返回结果（相似度低）
    UT-RET-005: 空查询保护
    UT-RET-006: Top-K > 总数时返回实际数量
    UT-RET-007: 检索延迟 ≤ 500ms
    UT-RET-008: Metadata filter 过滤

参考文档：TECH_01 §3.2、笔记 §5（检索器质量评估）
"""

import logging
import time
from typing import Dict, List, Optional, Union

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_chroma import Chroma

from .config import config

logger = logging.getLogger("rag_bank_product.retriever")


def retrieve(
    query: str,
    top_k: Optional[int] = None,
    vectorstore: Optional[Chroma] = None,
    filter_dict: Optional[Dict] = None,
    similarity_threshold: Optional[float] = None,
) -> List[Document]:
    """
    语义检索：将用户问题编码为向量，在 Chroma 中搜索最相似的 Top-K 个文档片段。

    检索流程：
    1. 空查询校验（UT-RET-005）
    2. Chroma.similarity_search_with_score() 向量检索
    3. 相似度分数过滤（低于 threshold 丢弃）
    4. Top-K 截断（K > 实际数量时返回实际数量，UT-RET-006）

    Args:
        query:                用户自然语言问题
        top_k:                返回的文档数量，默认 config.default_top_k (5)
        vectorstore:          Chroma 实例，为 None 时自动创建
        filter_dict:          元数据过滤条件，如 {"product_type": "贷款"}
                              对应 UT-RET-008
        similarity_threshold: 相似度最低阈值，低于此值的丢弃。
                              为 None 时使用 config.similarity_threshold (0.3)

    Returns:
        按相似度降序排列的 Document 列表

        每个 Document.metadata 包含：
        - source: 原始文件名
        - chunk_id: 分块编号
        - page: 页码
        - similarity_score: 与查询的余弦相似度（0~1）

    对应测试用例：
        UT-RET-001: Top-K=5 基本功能
        UT-RET-002: Top-K=1
        UT-RET-003: 相似度分数验证
        UT-RET-004: 无匹配结果
        UT-RET-005: 空查询
        UT-RET-006: Top-K > 总数
        UT-RET-007: 延迟测量
        UT-RET-008: filter 过滤
    """
    # ── 1. 空查询保护 ──
    # 对应 UT-RET-005: 空查询不崩溃
    if not query or not query.strip():
        logger.warning("检索收到空查询，返回空列表")
        return []

    # ── 2. 参数初始化 ──
    top_k = top_k or config.default_top_k
    threshold = similarity_threshold or config.similarity_threshold

    from .embedder import create_vectorstore
    store = vectorstore or create_vectorstore()

    retriever_kwargs = {"k": top_k}
    if filter_dict:
        retriever_kwargs["filter"] = filter_dict
        logger.debug("检索 filter: %s", filter_dict)

    # ── 3. 向量检索 ──
    logger.info("检索查询(Top-%d): %s", top_k, query[:80])
    start_time = time.time()

    try:
        # similarity_search_with_score 返回 (Document, score) 元组列表
        # score 越小越相似（Chroma 使用 L2 距离）
        results_with_scores = store.similarity_search_with_score(
            query, k=top_k, filter=filter_dict
        )
    except Exception as exc:
        logger.error("检索失败: %s", str(exc))
        raise

    elapsed_ms = (time.time() - start_time) * 1000
    logger.debug("检索耗时: %.1f ms", elapsed_ms)

    # ── 4. 相似度转换 + 过滤 ──
    # Chroma 默认使用 L2 距离（越小越相似），
    # 但对于 BGE normalize_embeddings=True 的向量，L2 距离与余弦相似度的关系：
    # cosine_similarity = 1 - (L2_distance^2 / 2)
    retrieved_docs: List[Document] = []

    for doc, l2_distance in results_with_scores:
        # 将 L2 距离转换为余弦相似度
        cosine_sim = 1.0 - (l2_distance ** 2 / 2.0)
        cosine_sim = max(0.0, min(1.0, cosine_sim))  # 裁剪到 [0, 1]

        # 低相似度过滤
        if cosine_sim < threshold:
            logger.debug(
                "丢弃低相似度结果: %.3f < %.3f (threshold)", cosine_sim, threshold
            )
            continue

        doc.metadata["similarity_score"] = round(cosine_sim, 4)
        retrieved_docs.append(doc)

    logger.info(
        "检索完成: %d 条结果 (相似度范围 %.3f ~ %.3f), 耗时 %.1f ms",
        len(retrieved_docs),
        retrieved_docs[0].metadata.get("similarity_score", 0) if retrieved_docs else 0,
        retrieved_docs[-1].metadata.get("similarity_score", 0) if retrieved_docs else 0,
        elapsed_ms,
    )

    return retrieved_docs


def retrieve_as_context_string(
    query: str,
    top_k: Optional[int] = None,
    vectorstore: Optional[Chroma] = None,
    **kwargs,
) -> tuple:
    """
    检索并格式化为可注入 LLM Prompt 的上下文字符串。

    这是 retriever → generator 之间的桥梁函数。

    Args:
        同 retrieve()

    Returns:
        (context_str, sources_list) 元组：
        - context_str: 拼接后的上下文字符串，格式：
          "[来源: {source}, 页码: {page}]
           {text}
           --"
        - sources_list: 结构化的引用来源列表，每个元素包含
          doc / page / text / similarity_score，直接用于接口响应
    """
    docs = retrieve(query, top_k=top_k, vectorstore=vectorstore, **kwargs)

    context_parts = []
    sources = []

    for doc in docs:
        source = doc.metadata.get("source", "未知")
        page = doc.metadata.get("page", "无")
        similarity = doc.metadata.get("similarity_score", 0)

        # 构建上下文块
        context_parts.append(
            f"[来源: {source}, 页码: {page + 1 if isinstance(page, int) else page}]"  # noqa
            f"\n{doc.page_content}\n"
        )

        # 构建结构化来源
        sources.append({
            "doc": source,
            "page": page,
            "text": doc.page_content[:200],  # 截取前 200 字符作为摘要
            "similarity_score": similarity,
        })

    context_str = "\n--\n".join(context_parts)
    return context_str, sources


def retrieve_with_custom_retriever(
    query: str,
    retriever: BaseRetriever,
) -> List[Document]:
    """
    使用任意 LangChain BaseRetriever 实例进行检索（不限于 Chroma）。

    这是评估脚本（retriever_compare.py）的核心接口——
    允许注入 BM25 / Ensemble / 上下文压缩等任意检索器。

    笔记 §7.6 automobile_handbook.py 模式：
    ```
    faiss_retriever = vectordb.as_retriever(search_kwargs={"k": topK_doc_count})
    compression_retriever = ContextualCompressionRetriever(...)
    ```

    Args:
        query:     用户问题
        retriever: LangChain BaseRetriever 实例

    Returns:
        Document 列表（含 page_content + metadata）
    """
    if not query or not query.strip():
        return []

    try:
        docs = retriever.invoke(query)
        # BaseRetriever.invoke() 返回 List[Document]，不包含分数
        # 为每个 doc 添加占位 similarity_score
        for doc in docs:
            if "similarity_score" not in doc.metadata:
                doc.metadata["similarity_score"] = 1.0  # BM25/混合检索器无分数，设占位值
        return docs
    except Exception as exc:
        logger.error("自定义检索器检索失败: %s", str(exc))
        return []


def retrieve_as_context_string_custom(
    query: str,
    retriever: BaseRetriever,
) -> tuple:
    """
    使用自定义检索器获取上下文并格式化为字符串（retrieve_with_custom_retriever 的包装）。

    Args:
        query:     用户问题
        retriever: 自定义 LangChain BaseRetriever

    Returns:
        (context_str, sources_list) 同 retrieve_as_context_string
    """
    docs = retrieve_with_custom_retriever(query, retriever)

    context_parts = []
    sources = []

    for doc in docs:
        source = doc.metadata.get("source", "未知")
        page = doc.metadata.get("page", "无")

        context_parts.append(
            f"[来源: {source}, 页码: {page + 1 if isinstance(page, int) else page}]"
            f"\n{doc.page_content}\n"
        )

        sources.append({
            "doc": source,
            "page": page,
            "text": doc.page_content[:200],
            "similarity_score": doc.metadata.get("similarity_score", 1.0),
        })

    context_str = "\n--\n".join(context_parts)
    return context_str, sources


# ═════════════════════════════════════════════════════════════════════════════
# 检索器工厂（笔记 §5 — 检索器质量评估）
# ═════════════════════════════════════════════════════════════════════════════


def create_bm25_retriever(
    documents: List[Document],
    k: int = 5,
) -> BaseRetriever:
    """
    创建 BM25 全文检索器。

    BM25 是经典的词频-逆文档频率检索算法，擅长精确关键词匹配。
    笔记 §5 和 §7.6 中 BM25 是检索器对比的核心基线。

    Args:
        documents: 分块后的 Document 列表（同 splitter.split_documents 输出）
        k:         返回的 Top-K 数量

    Returns:
        BM25Retriever 实例

    笔记 §7.6 automobile_handbook.py 第 907 行：
    ```
    bm25_retriever = BM25Retriever.from_documents(split_docs)
    bm25_retriever.k = topK_doc_count
    ```
    """
    from langchain_community.retrievers import BM25Retriever

    retriever = BM25Retriever.from_documents(documents)
    retriever.k = k
    logger.info("创建 BM25 检索器: k=%d, documents=%d", k, len(documents))
    return retriever


def create_ensemble_retriever(
    chroma_store: Chroma,
    bm25_documents: List[Document],
    weights: List[float] = None,
    k: int = 5,
) -> BaseRetriever:
    """
    创建混合检索器（BM25 + Chroma 向量检索）。

    笔记 §5 测试了多种权重组合 ([0.5,0.5], [0.7,0.3], [0.2,0.8])，
    发现向量检索权重大时 F1 更高。

    Args:
        chroma_store:    Chroma 向量库实例
        bm25_documents:  BM25 检索器所需的文档列表
        weights:         [bm25_weight, vector_weight]，默认 [0.5, 0.5]
        k:               Top-K 数量

    Returns:
        EnsembleRetriever 实例

    笔记 §7.6 automobile_handbook.py 第 910 行：
    ```
    mix_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, faiss_retriever],
        weights=[0.5, 0.5]
    )
    ```
    """
    from langchain_community.retrievers import BM25Retriever
    from langchain.retrievers import EnsembleRetriever

    if weights is None:
        weights = [0.5, 0.5]

    bm25 = BM25Retriever.from_documents(bm25_documents)
    bm25.k = k
    chroma_retriever = chroma_store.as_retriever(search_kwargs={"k": k})

    ensemble = EnsembleRetriever(
        retrievers=[bm25, chroma_retriever],
        weights=weights,
    )
    logger.info(
        "创建 Ensemble 检索器: BM25+Chroma, weights=%s, k=%d",
        weights, k,
    )
    return ensemble


def create_chroma_retriever(
    chroma_store: Optional[Chroma] = None,
    k: int = 5,
) -> BaseRetriever:
    """
    创建 Chroma 向量检索器（封装为 BaseRetriever）。

    笔记 §5 中向量检索器（FAISS/Chroma）在 F1 上意外优于混合检索器。
    此工厂将 Chroma 封装为标准 BaseRetriever 接口。

    Args:
        chroma_store: Chroma 实例，为 None 时自动创建
        k:            Top-K 数量

    Returns:
        BaseRetriever 实例
    """
    from .embedder import create_vectorstore
    store = chroma_store or create_vectorstore()
    return store.as_retriever(search_kwargs={"k": k})
