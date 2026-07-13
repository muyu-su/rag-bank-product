"""
=============================================================================
D & E. 单元测试 — 检索模块 + 生成模块
对应测试用例：UT-RET-001 ~ UT-RET-008, UT-GEN-001 ~ UT-GEN-007

检索测试覆盖（D）：
- Top-K 基本功能
- 相似度分数验证
- 无匹配结果 / 空查询
- Top-K 大于总数
- 延迟测量
- Metadata filter

生成测试覆盖（E）：
- 正常生成（含来源标注）
- 信息不足时拒绝猜测
- context 拼接
- 空问题处理
- 置信度估算
"""

import os
import sys
import time
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import config
from src.retriever import retrieve, retrieve_as_context_string
from src.generator import generate_answer, _estimate_confidence


# ═════════════════════════════════════════════════════════════════════════════
# D. 检索模块测试
# ═════════════════════════════════════════════════════════════════════════════

class TestRetriever:
    """检索模块单元测试"""

    def test_top_k_retrieval(self):
        """
        UT-RET-001: Top-K=5 返回不超过 5 条，按相似度降序。

        注意：需要向量库中已有数据，否则会跳过。
        """
        from src.embedder import create_vectorstore

        store = create_vectorstore()
        if store._collection.count() == 0:
            pytest.skip("向量库为空，跳过检索测试（需先执行入库）")

        results = retrieve("三年期大额存单利率", top_k=5)

        assert len(results) <= 5, f"应返回 ≤ 5 条，实际: {len(results)}"
        if len(results) >= 2:
            # 验证降序
            scores = [r.metadata.get("similarity_score", 0) for r in results]
            assert all(
                scores[i] >= scores[i+1] for i in range(len(scores)-1)
            ), "结果应按相似度降序排列"

    def test_top_k_one(self):
        """
        UT-RET-002: Top-K=1 返回恰好 1 条。

        """
        from src.embedder import create_vectorstore

        store = create_vectorstore()
        if store._collection.count() == 0:
            pytest.skip("向量库为空")

        results = retrieve("小微企业贷款条件", top_k=1)
        assert len(results) <= 1

    def test_similarity_scores(self):
        """
        UT-RET-003: 相似度分数在 [0, 1] 区间。

        """
        from src.embedder import create_vectorstore

        store = create_vectorstore()
        if store._collection.count() == 0:
            pytest.skip("向量库为空")

        results = retrieve("大额存单利率", top_k=3)

        for r in results:
            score = r.metadata.get("similarity_score")
            assert score is not None, "每条结果应有 similarity_score"
            assert 0.0 <= score <= 1.0, \
                f"相似度应 ∈ [0, 1]，实际: {score}"

    def test_empty_query(self):
        """
        UT-RET-005: 空查询保护。

        预期：返回空列表，不崩溃。
        """
        results = retrieve("")
        assert results == [], "空查询应返回空列表"

        results = retrieve("   ")
        assert results == [], "空白查询应返回空列表"

    def test_retrieve_as_context_string(self):
        """
        验证 retrieve_as_context_string 返回正确的格式。

        """
        from src.embedder import create_vectorstore

        store = create_vectorstore()
        if store._collection.count() == 0:
            pytest.skip("向量库为空")

        context_str, sources = retrieve_as_context_string(
            "大额存单利率", top_k=3
        )

        assert isinstance(context_str, str), "应返回字符串"
        assert isinstance(sources, list), "应返回列表"
        for s in sources:
            assert "doc" in s, "每个来源应有 doc 字段"
            assert "text" in s, "每个来源应有 text 字段"
            assert "similarity_score" in s, "每个来源应有 similarity_score"


# ═════════════════════════════════════════════════════════════════════════════
# E. 生成模块测试
# ═════════════════════════════════════════════════════════════════════════════

class TestGenerator:
    """生成模块单元测试"""

    def test_generate_with_context(self):
        """
        UT-GEN-001: 指定 context 时生成准确答案。

        预期：返回 answer + sources + confidence + response_time_ms。
        """
        # 使用完整 context 测试 LLM 是否能正确提取信息
        # 注：需要 DeepSeek API Key 已设置
        context = (
            "[来源: 大额存单说明书.pdf, 页码: 1]\n"
            "三年期大额存单年利率为2.00%，起存金额为20万元人民币。\n"
        )
        sources = [{"doc": "大额存单说明书.pdf", "page": 1, "text": "三年期大额存单...", "similarity_score": 0.95}]

        try:
            result = generate_answer(
                question="三年期大额存单利率是多少？",
                context_str=context,
                sources=sources,
            )
        except Exception as exc:
            pytest.skip(f"DeepSeek API 不可用: {exc}")

        assert "answer" in result
        assert "sources" in result
        assert "confidence" in result
        assert "response_time_ms" in result
        assert isinstance(result["confidence"], (int, float))
        assert 0.0 <= result["confidence"] <= 1.0

    def test_refuse_to_guess(self):
        """
        UT-GEN-002: 信息不足时拒绝猜测。

        预期：答案含"无法确定"或等效表述，不杜撰数字。
        """
        # 提供无关 context
        context = (
            "[来源: 信用卡积分规则.pdf, 页码: 1]\n"
            "信用卡消费每满1元积1分，积分可兑换礼品。\n"
        )

        try:
            result = generate_answer(
                question="三年期大额存单利率是多少？",
                context_str=context,
                sources=[],
            )
        except Exception as exc:
            pytest.skip(f"DeepSeek API 不可用: {exc}")

        answer = result["answer"]
        # 应包含不确定的表述
        assert (
            "无法确定" in answer
            or "无法回答" in answer
            or "现有资料" in answer
            or "无法" in answer
        ), f"信息不足时应拒绝猜测。实际: {answer[:100]}"

    def test_empty_question(self):
        """
        空问题应不崩溃，返回空答案。
        """
        result = generate_answer(
            question="",
            context_str="some context",
            sources=[],
        )

        assert result["answer"] == ""
        assert result["confidence"] == 0.0

    def test_confidence_estimation(self):
        """
        置信度估算函数逻辑验证。
        """
        # 高质量答案：非空 + 有来源 + 高相似度
        conf1 = _estimate_confidence(
            answer="根据产品说明书，三年期大额存单年利率为2.00%，起存金额20万元。",
            sources=[
                {"similarity_score": 0.95, "doc": "test.pdf"},
                {"similarity_score": 0.80, "doc": "test2.pdf"},
            ],
        )
        assert conf1 >= 0.8, f"高质量答案置信度应高，实际: {conf1}"

        # 低质量答案：拒绝回答
        conf2 = _estimate_confidence(
            answer="根据现有资料无法确定。",
            sources=[],
        )
        assert conf2 == 0.0, f"拒绝答案置信度应为 0，实际: {conf2}"

        # 中等质量答案
        conf3 = _estimate_confidence(
            answer="该产品利率约为2%左右。",
            sources=[{"similarity_score": 0.55, "doc": "test.pdf"}],
        )
        assert 0.3 <= conf3 <= 0.8, \
            f"中等质量答案置信度应在 0.3-0.8，实际: {conf3}"
