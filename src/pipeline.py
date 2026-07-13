"""
=============================================================================
银行产品智能问答 RAG 系统 — 编排层（Pipeline）
=============================================================================

编排层连接 loader → splitter → embedder → retriever → generator，
提供两个顶层接口：

1. ingest_pipeline() — 完整的文档入库流程
2. query_pipeline() — 完整的问答流程

同时也提供 rebuild_index() 用于重建向量库索引。

对应 TECH_01 架构图中的「编排层」，使用 LangChain 链式调用
将各模块串联为端到端 Pipeline。

参考文档：TECH_01 §一 系统架构
"""

import json
import logging
import os
import time
from typing import Dict, List, Optional

from langchain_core.documents import Document

from .config import config
from .loader import load_document, load_all_documents
from .splitter import split_documents
from .embedder import (
    create_vectorstore,
    ingest_documents,
    clear_vectorstore,
    get_vectorstore_stats,
)
from .retriever import (
    retrieve_as_context_string,
    retrieve_as_context_string_custom,
)
from .generator import generate_answer, generate_answer_with_history

logger = logging.getLogger("rag_bank_product.pipeline")


# ═════════════════════════════════════════════════════════════════════════════
# 一、文档入库 Pipeline
# ═════════════════════════════════════════════════════════════════════════════


def ingest_pipeline(
    file_path: Optional[str] = None,
    documents_dir: Optional[str] = None,
    chunk_strategy: Optional[str] = None,
) -> Dict:
    """
    完整的文档入库流程：加载 → 分块 → 向量化 → 写入 Chroma。

    支持两种模式：
    - 单文件模式：传入 file_path，加载单个文件
    - 批量模式：传入 documents_dir，加载目录下所有文件

    Args:
        file_path:     单个文档路径（与 documents_dir 二选一）
        documents_dir: 文档目录路径（与 file_path 二选一）
        chunk_strategy: 分块策略（"128" | "256" | "512" | "semantic"）

    Returns:
        {
            "status": "ok" | "error",
            "files_loaded": int,      # 成功加载的文件数
            "chunks": int,            # 分块数量
            "ingestion_time_ms": int, # 入库耗时（毫秒）
            "strategy": str,          # 使用的分块策略
            "errors": List[str],      # 加载失败的文件列表
        }

    对应接口：TECH_01 §6.2 POST /upload
    对应测试用例：IT-E2E-001, PERF-002
    """
    start_time = time.time()
    errors = []

    # ── 1. 加载文档 ──
    if file_path:
        logger.info("单文件入库模式: %s", file_path)
        try:
            documents = load_document(file_path)
            files_loaded = 1
        except Exception as exc:
            return {
                "status": "error",
                "files_loaded": 0,
                "chunks": 0,
                "ingestion_time_ms": 0,
                "strategy": chunk_strategy or config.default_chunk_strategy,
                "errors": [str(exc)],
            }
    elif documents_dir:
        logger.info("批量入库模式: %s", documents_dir)
        documents = load_all_documents(documents_dir)
        files_loaded = len(set(
            d.metadata.get("source", "") for d in documents
        ))
    else:
        documents = load_all_documents()
        files_loaded = len(set(
            d.metadata.get("source", "") for d in documents
        ))

    if not documents:
        logger.warning("未找到任何有效文档")
        return {
            "status": "ok",
            "files_loaded": 0,
            "chunks": 0,
            "ingestion_time_ms": int((time.time() - start_time) * 1000),
            "strategy": chunk_strategy or config.default_chunk_strategy,
            "errors": ["未找到支持的文档文件（PDF/Word/MD/TXT）"],
        }

    # ── 2. 分块 ──
    chunks = split_documents(documents, strategy=chunk_strategy)

    if not chunks:
        return {
            "status": "error",
            "files_loaded": files_loaded,
            "chunks": 0,
            "ingestion_time_ms": int((time.time() - start_time) * 1000),
            "strategy": chunk_strategy or config.default_chunk_strategy,
            "errors": ["分块后无有效内容"],
        }

    # ── 3. 向量化入库 ──
    vectorstore = create_vectorstore()
    ingested = ingest_documents(chunks, vectorstore=vectorstore)

    elapsed_ms = int((time.time() - start_time) * 1000)

    logger.info(
        "入库 Pipeline 完成: %d 文件 → %d chunk → Chroma, 耗时 %d ms",
        files_loaded, ingested, elapsed_ms,
    )

    return {
        "status": "ok",
        "files_loaded": files_loaded,
        "chunks": ingested,
        "ingestion_time_ms": elapsed_ms,
        "strategy": chunk_strategy or config.default_chunk_strategy,
        "errors": errors,
    }


# ═════════════════════════════════════════════════════════════════════════════
# 二、问答 Pipeline
# ═════════════════════════════════════════════════════════════════════════════


def query_pipeline(
    question: str,
    top_k: Optional[int] = None,
    filter_dict: Optional[Dict] = None,
    custom_retriever=None,
) -> Dict:
    """
    完整的问答流程：检索 → 生成 → 溯源。

    调用链：
    retriever.retrieve_as_context_string() → generator.generate_answer()

    ✅ Phase 2: 支持 custom_retriever 注入（用于 BM25/Ensemble 检索器对比评估）

    Args:
        question:    用户自然语言问题
        top_k:       检索返回数量（默认 5）
        filter_dict: 元数据过滤条件
        custom_retriever: 可选的自定义 LangChain BaseRetriever 实例。
                          如果传入，将使用此检索器替代默认 Chroma 检索器。
                          用于评估脚本中的 BM25/Ensemble 检索器对比。

    Returns:
        {
            "answer": str,            # 答案文本
            "sources": List[Dict],    # 来源引用列表
            "confidence": float,      # 置信度 [0, 1]
            "response_time_ms": int,  # 从检索到生成的端到端耗时
            "model": str,             # 使用的模型
        }

    对应接口：TECH_01 §6.1 POST /ask
    对应测试用例：F-1 ~ F-12 全部集成测试
    """
    start_time = time.time()

    # ── 1. 检索 ──
    # ✅ Phase 2: 如果传入了 custom_retriever，使用自定义检索路径
    if custom_retriever is not None:
        context_str, sources = retrieve_as_context_string_custom(
            question,
            custom_retriever,
        )
    else:
        context_str, sources = retrieve_as_context_string(
            question,
            top_k=top_k,
            filter_dict=filter_dict,
        )

    # ── 2. 生成 ──
    result = generate_answer(
        question=question,
        context_str=context_str,
        sources=sources,
    )

    # ── 3. 端到端耗时 ──
    result["response_time_ms"] = int((time.time() - start_time) * 1000)

    return result


def query_batch(
    questions: List[str],
    top_k: Optional[int] = None,
) -> List[Dict]:
    """
    批量问答（用于评估和压力测试）。

    Args:
        questions: 问题列表
        top_k:     每个问题的检索数量

    Returns:
        答案字典列表，与 query_pipeline 返回格式相同

    对应测试用例：IT-E2E-006（并发查询）、IT-E2E-008（连续 20 次查询）
    """
    results = []
    for q in questions:
        result = query_pipeline(q, top_k=top_k)
        results.append(result)
    return results


# ═════════════════════════════════════════════════════════════════════════════
# 三、索引管理
# ═════════════════════════════════════════════════════════════════════════════


def rebuild_index(
    documents_dir: Optional[str] = None,
    chunk_strategy: Optional[str] = None,
) -> Dict:
    """
    重建向量库索引：清空旧数据 → 重新加载 → 重新分块 → 重新入库。

    用于测试不同分块策略的检索效果（分块策略对比实验）
    或在文档内容更新后重新构建索引。

    Args:
        documents_dir:  文档目录（默认 config.documents_dir）
        chunk_strategy: 新的分块策略

    Returns:
        {
            "status": "ok" | "error",
            "total_chunks": int,
            "strategy": str,
            "ingestion_time_ms": int,
        }

    对应接口：TECH_01 §6.2 POST /rebuild_index
    对应测试用例：IT-E2E-005, API-004
    """
    logger.info(
        "开始重建索引: 策略=%s, 目录=%s",
        chunk_strategy, documents_dir or config.documents_dir,
    )
    start_time = time.time()

    # ── 1. 清空旧索引 ──
    vectorstore = create_vectorstore()
    clear_vectorstore(vectorstore)

    # ── 2. 重新入库 ──
    result = ingest_pipeline(
        documents_dir=documents_dir,
        chunk_strategy=chunk_strategy,
    )

    elapsed_ms = int((time.time() - start_time) * 1000)
    result["ingestion_time_ms"] = elapsed_ms
    # 统一字段命名
    result["total_chunks"] = result.pop("chunks", 0)

    logger.info(
        "索引重建完成: %d chunk, 策略=%s, 耗时 %d ms",
        result.get("total_chunks", 0),
        chunk_strategy or config.default_chunk_strategy,
        elapsed_ms,
    )

    return result


# ═════════════════════════════════════════════════════════════════════════════
# 四、反馈收集
# ═════════════════════════════════════════════════════════════════════════════


def save_feedback(
    question: str,
    answer: str,
    rating: str,           # "like" | "dislike"
    reason: str = "",      # 点踩原因（可选）
    feedback_file: Optional[str] = None,
) -> None:
    """
    记录用户反馈到 JSON 文件。

    Args:
        question: 用户问题
        answer:   LLM 生成的答案
        rating:   "like" 或 "dislike"
        reason:   点踩原因（dislike 时建议填写）

    对应测试用例：US-AC-005（效果反馈）
    """
    feedback_path = feedback_file or config.feedback_path
    os.makedirs(os.path.dirname(feedback_path), exist_ok=True)

    feedback_entry = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "question": question,
        "answer": answer[:500],  # 截断过长回答
        "rating": rating,
        "reason": reason,
    }

    # 追加写入 JSON Lines 格式（每行一条记录，方便逐行读取）
    with open(feedback_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(feedback_entry, ensure_ascii=False) + "\n")

    logger.info("反馈记录已保存: rating=%s, question=%s", rating, question[:80])


# ═════════════════════════════════════════════════════════════════════════════
# 五、多轮对话问答 Pipeline（v3.0 新增）
# ═════════════════════════════════════════════════════════════════════════════


def conversation_query_pipeline(
    question: str,
    session_id: str,
    top_k: Optional[int] = None,
    custom_retriever=None,
) -> Dict:
    """
    多轮对话问答流程：检索 → 注入历史 → 生成 → 溯源。

    与 query_pipeline() 的区别：
    - 接受 session_id 管理对话历史
    - 检索前不修改 query（保持检索信号纯净）
    - 生成时注入历史对话上下文
    - 回答后自动追加到会话历史

    调用链：
    retriever → (conversation_manager.get_history) → generator_with_history

    Args:
        question:   用户问题（可能含代词指代，如"它的利率呢？"）
        session_id: 会话 ID（管理多轮历史）
        top_k:      检索返回数量
        custom_retriever: 自定义检索器

    Returns:
        同 query_pipeline()，额外包含 is_multiturn, session_id, turn_count
    """
    start_time = time.time()

    # ── 1. 检索（当前问题独立检索，不混入历史） ──
    if custom_retriever is not None:
        context_str, sources = retrieve_as_context_string_custom(question, custom_retriever)
    else:
        context_str, sources = retrieve_as_context_string(question, top_k=top_k)

    # ── 2. 获取对话历史 ──
    from .conversation import get_conversation_manager
    mgr = get_conversation_manager()
    history = mgr.format_history_as_text(session_id)

    # ── 3. 生成（注入历史） ──
    result = generate_answer_with_history(
        question=question,
        context_str=context_str,
        sources=sources,
        conversation_history=history,
    )

    # ── 4. 端到端耗时 ──
    result["response_time_ms"] = int((time.time() - start_time) * 1000)

    # ── 5. 追加对话历史 ──
    mgr.add_turn(
        session_id=session_id,
        question=question,
        answer=result["answer"],
        sources=result["sources"],
        confidence=result["confidence"],
    )

    # 补充元数据
    session = mgr.get_session(session_id)
    result["session_id"] = session_id
    result["turn_count"] = session.turn_count if session else 0

    return result
