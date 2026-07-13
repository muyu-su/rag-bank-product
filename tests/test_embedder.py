"""
=============================================================================
C. 单元测试 — Embedding 与向量化（6 条）
对应测试用例：UT-EMB-001 ~ UT-EMB-006

测试覆盖：
- Embedding 输出维度（=1024）
- 相同语义文本相似度（≥ 0.85）
- 不相关文本相似度（< 0.5）
- 批量 Embedding 性能
- 空文本保护
- Chroma 写入与读取一致性
"""

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.documents import Document

from src.config import config
from src.embedder import (
    create_embedding_model,
    create_vectorstore,
    ingest_documents,
    get_vectorstore_stats,
    clear_vectorstore,
)


# 测试专用 collection 名，避免污染生产数据
TEST_COLLECTION = "test_bank_products"


def _cosine_similarity(a, b):
    """计算两个向量的余弦相似度"""
    a = np.array(a)
    b = np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


class TestEmbeddingModel:
    """Embedding 模型测试（UT-EMB-001 ~ UT-EMB-005）"""

    def test_embedding_dimension(self):
        """
        UT-EMB-001: Embedding 输出维度。

        预期：BGE-large-zh-v1.5 标准维度 = 1024；
        元素为浮点数，无 NaN 或 Inf。
        """
        model = create_embedding_model()
        vec = model.embed_query("三年期大额存单利率是多少")

        assert len(vec) == 1024, \
            f"BGE-large-zh 向量维度应为 1024，实际: {len(vec)}"

        # 无 NaN / Inf
        assert not np.any(np.isnan(vec)), "向量不应包含 NaN"
        assert not np.any(np.isinf(vec)), "向量不应包含 Inf"

        # 归一化后 L2 范数应接近 1
        norm = np.linalg.norm(vec)
        assert abs(norm - 1.0) < 0.01, \
            f"归一化向量 L2 范数应接近 1.0，实际: {norm:.4f}"

    def test_similar_texts_high_similarity(self):
        """
        UT-EMB-002: 相同语义文本相似度 ≥ 0.85。

        测试 "三年期大额存单利率" vs "36个月大额定期存款凭证利率"。
        """
        model = create_embedding_model()
        vec1 = model.embed_query("三年期大额存单利率")
        vec2 = model.embed_query("36个月大额定期存款凭证利率")

        sim = _cosine_similarity(vec1, vec2)
        assert sim >= 0.85, \
            f"相同语义文本的余弦相似度应 ≥ 0.85，实际: {sim:.4f}"

    def test_dissimilar_texts_low_similarity(self):
        """
        UT-EMB-003: 不相关文本相似度 < 0.5。

        测试 "三年期大额存单利率" vs "信用卡积分兑换规则"。
        """
        model = create_embedding_model()
        vec1 = model.embed_query("三年期大额存单利率")
        vec2 = model.embed_query("信用卡积分兑换规则")

        sim = _cosine_similarity(vec1, vec2)
        assert sim < 0.5, \
            f"不相关文本的余弦相似度应 < 0.5，实际: {sim:.4f}"

    def test_batch_embedding(self):
        """
        UT-EMB-004: 批量 Embedding 性能。

        预期：100 条文本全部成功 Embedding，耗时合理。
        """
        model = create_embedding_model()
        texts = [f"银行产品介绍文档第{i}页，包含存款利率、贷款条件和信用卡权益" for i in range(100)]

        import time
        start = time.time()
        vecs = model.embed_documents(texts)
        elapsed = time.time() - start

        assert len(vecs) == 100, "应返回 100 个向量"
        # 批量编码 100 条应在合理时间内（< 30 秒视为通过）
        assert elapsed < 30, f"批量编码 100 条耗时 {elapsed:.1f}s，应 < 30s"

    def test_empty_text_embedding(self):
        """
        UT-EMB-005: 空文本 Embedding。

        预期：不抛异常，行为明确。
        """
        model = create_embedding_model()

        # 空字符串应不抛异常
        try:
            vec = model.embed_query("")
            # 返回的应为有效向量（通常为零向量或默认向量）
            assert len(vec) > 0, "空文本也应返回向量"
        except Exception as exc:
            # 如果抛出异常，应该是明确的 ValueError
            assert isinstance(exc, (ValueError, RuntimeError)), \
                f"空文本异常类型应明确: {type(exc)}"


class TestVectorStore:
    """向量库测试（UT-EMB-006）"""

    def test_chroma_write_and_read(self, sample_documents):
        """
        UT-EMB-006: Chroma 写入与读取一致性。

        预期：写入 N 个文档后，collection.count() = N。
        """
        import uuid
        # 使用唯一 collection 名，避免测试间干扰
        coll_name = f"test_{uuid.uuid4().hex[:8]}"

        vectorstore = create_vectorstore(collection_name=coll_name)

        count_before = vectorstore._collection.count()

        # 写入测试文档
        ingested = ingest_documents(
            sample_documents,
            vectorstore=vectorstore,
        )

        count_after = vectorstore._collection.count()
        assert count_after == count_before + ingested, \
            f"写入 {ingested} 条后，总数应为 {count_before + ingested}，实际: {count_after}"

        # 验证检索（通过 Chroma API）
        results = vectorstore.similarity_search("大额存单", k=2)
        assert len(results) > 0, "写入后应能检索到数据"

        # 清理
        try:
            clear_vectorstore(vectorstore)
        except Exception:
            pass

    def test_get_stats(self):
        """get_vectorstore_stats() 应返回基本信息。"""
        stats = get_vectorstore_stats()
        assert "collection_name" in stats
        assert "total_chunks" in stats
        assert "persist_directory" in stats
        assert isinstance(stats["total_chunks"], int)
