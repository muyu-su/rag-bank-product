"""
=============================================================================
银行产品智能问答 RAG 系统 — 检索器质量评估（笔记 §5 完整实现）
=============================================================================

对比 4 种检索器在银行产品数据集上的表现：

1. **Chroma 向量检索器** — 语义相似度，当前默认方案
2. **BM25 全文检索器** — 关键词匹配基线
3. **Ensemble 混合检索器** — BM25 + Chroma，三组权重
4. **上下文压缩检索器** — LLMChainExtractor 后处理

同时测试 **topK 对性能的影响**（笔记 §5.2）：
- topK ∈ {3, 5, 7, 10, 15}
- 观察 Context Precision vs Context Recall 的 trade-off

评估指标：RAGAS 四项 + F1 分数（笔记 §5 calc_f1）

**v2.0 Phase 2 实现：**
- ✅ BM25 检索器（笔记 §7.6 第 907 行）
- ✅ Ensemble 混合检索器，3 组权重（笔记 §7.6 第 910 行）
- ✅ 上下文压缩检索器（笔记 §7.6 第 915-922 行）
- ✅ topK 敏感性分析（笔记 §5.2）
- ✅ 使用 QAEvaluator + RAGAS 真实评估

参考文档：
- 笔记 §5：检索器质量评估（automobile_handbook.py）
- 笔记 §5.2：topK_doc_count 对性能的影响
- 笔记 §7.6：automobile_handbook.py 完整代码

使用方式：
    python evaluate/retriever_compare.py
"""

import csv
import json
import os
import sys
import time
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

from src.config import config
from src.embedder import create_vectorstore, ingest_documents, clear_vectorstore
from src.splitter import split_documents
from src.loader import load_all_documents
from src.retriever import (
    create_bm25_retriever,
    create_ensemble_retriever,
    create_chroma_retriever,
)
from src.generator import generate_answer, _create_llm
from evaluate.ragas_eval import QAEvaluator, calc_f1, load_ground_truth


# ═════════════════════════════════════════════════════════════════════════════
# 评估数据集准备
# ═════════════════════════════════════════════════════════════════════════════


def prepare_documents() -> List[Document]:
    """
    加载并分块所有文档，返回分块后的 Document 列表。

    BM25 检索器和 Ensemble 检索器都需要原始 Document 列表。
    """
    docs = load_all_documents()
    if not docs:
        raise RuntimeError("文档目录为空，请先将银行产品文档放入 data/documents/")
    chunks = split_documents(docs, strategy=config.default_chunk_strategy)
    print(f"文档准备完成: {len(docs)} 页 → {len(chunks)} chunks")
    return chunks


# ═════════════════════════════════════════════════════════════════════════════
# 检索器工厂（笔记 §7.6 automobile_handbook.py 模式）
# ═════════════════════════════════════════════════════════════════════════════


def build_retrievers(
    chunks: List[Document],
    top_k: int = 5,
) -> Dict[str, BaseRetriever]:
    """
    构建所有待评估的检索器实例。

    笔记 §5 和 §7.6：对比 FAISS / BM25 / Ensemble / 压缩检索器。

    Returns:
        {
            "Chroma 向量检索": BaseRetriever,
            "BM25 全文检索": BaseRetriever,
            "Ensemble (0.3+0.7)": BaseRetriever,
            "Ensemble (0.5+0.5)": BaseRetriever,
            "Ensemble (0.7+0.3)": BaseRetriever,
            "上下文压缩": BaseRetriever,
        }
    """
    # 确保 Chroma 中有数据
    chroma_store = create_vectorstore()
    if chroma_store._collection.count() == 0:
        print("向量库为空，执行入库...")
        ingest_documents(chunks, vectorstore=chroma_store)

    retrievers = {}

    # 1. Chroma 向量检索器
    retrievers["Chroma 向量检索"] = create_chroma_retriever(chroma_store, k=top_k)

    # 2. BM25 全文检索器
    retrievers["BM25 全文检索"] = create_bm25_retriever(chunks, k=top_k)

    # 3. Ensemble 混合检索器 — 三组权重（笔记 §5）
    retrievers["Ensemble (0.3+0.7)"] = create_ensemble_retriever(
        chroma_store, chunks, weights=[0.3, 0.7], k=top_k,
    )
    retrievers["Ensemble (0.5+0.5)"] = create_ensemble_retriever(
        chroma_store, chunks, weights=[0.5, 0.5], k=top_k,
    )
    retrievers["Ensemble (0.7+0.3)"] = create_ensemble_retriever(
        chroma_store, chunks, weights=[0.7, 0.3], k=top_k,
    )

    # 4. 上下文压缩检索器（笔记 §7.6 第 915-922 行）
    try:
        llm = _create_llm()
        compressor = LLMChainExtractor.from_llm(llm)
        mix_retriever = retrievers["Ensemble (0.5+0.5)"]
        retrievers["上下文压缩"] = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=mix_retriever,
        )
    except Exception as exc:
        print(f"⚠ 上下文压缩检索器创建失败: {exc}，跳过")

    return retrievers


# ═════════════════════════════════════════════════════════════════════════════
# 检索器评估（笔记 §7.6 generate_answers + evaluate 模式）
# ═════════════════════════════════════════════════════════════════════════════


def evaluate_retriever(
    retriever_name: str,
    retriever: BaseRetriever,
    gt_data: List[Dict],
    evaluator: QAEvaluator,
) -> Dict:
    """
    对单个检索器执行完整 RAGAS 评估。

    笔记 §7.6 模式：
    ```
    qa_evaluator = QAEvaluator(llm, retriever, embeddings)
    answers, contexts = qa_evaluator.generate_answers(questions)
    result = qa_evaluator.evaluate(questions, answers, contexts, ground_truths)
    f1 = calc_f1(result)
    ```

    Args:
        retriever_name: 检索器名称（用于报告）
        retriever:      LangChain BaseRetriever 实例
        gt_data:        Ground Truth 数据
        evaluator:      QAEvaluator 实例

    Returns:
        {"name": str, "faithfulness": float, ..., "f1_score": float}
    """
    print(f"\n{'─'*50}")
    print(f"  检索器: {retriever_name}")
    print(f"{'─'*50}")

    questions = []
    answers = []
    contexts_list = []
    ground_truths = []

    for i, item in enumerate(gt_data):
        question = item["question"]
        gt_answer = item.get("ground_truth_answer", "")
        print(f"  [{i+1}/{len(gt_data)}] {question[:50]}...")

        # 使用自定义检索器获取上下文
        try:
            retrieved_docs = retriever.invoke(question)
        except Exception as exc:
            print(f"    ⚠ 检索失败: {exc}")
            retrieved_docs = []

        contexts = [doc.page_content for doc in retrieved_docs]

        # 生成答案
        from src.retriever import retrieve_as_context_string_custom
        context_str, sources = retrieve_as_context_string_custom(question, retriever)

        try:
            result = generate_answer(
                question=question,
                context_str=context_str,
                sources=sources,
            )
            answer = result["answer"]
        except Exception as exc:
            print(f"    ⚠ 生成失败: {exc}")
            answer = "（生成失败）"

        questions.append(question)
        answers.append(answer)
        contexts_list.append(contexts)
        ground_truths.append(gt_answer)

    # RAGAS 评估
    metrics = evaluator.evaluate(questions, answers, contexts_list, ground_truths)
    metrics["name"] = retriever_name

    print(f"  Faith={metrics['faithfulness']:.4f} "
          f"CP={metrics['context_precision']:.4f} "
          f"CR={metrics['context_recall']:.4f} "
          f"F1={metrics['f1_score']:.4f}")
    return metrics


# ═════════════════════════════════════════════════════════════════════════════
# topK 敏感性分析（笔记 §5.2）
# ═════════════════════════════════════════════════════════════════════════════


def run_topk_sensitivity(
    chunks: List[Document],
    gt_data: List[Dict],
    evaluator: QAEvaluator,
    k_values: List[int] = None,
) -> List[Dict]:
    """
    topK 对检索性能的影响分析。

    笔记 §5.2：topK 从 4 → 14：
    - Faithfulness 从 0.67 → 0.84
    - Context Recall 从 0.67 → 1.0
    - Context Precision 从 0.39 → 0.31（召回更多不相关文档）

    Args:
        chunks:     分块后的文档列表
        gt_data:    Ground Truth
        evaluator:  QAEvaluator
        k_values:   topK 取值列表，默认 [3, 5, 7, 10, 15]

    Returns:
        各 topK 值的评估结果列表
    """
    if k_values is None:
        k_values = [3, 5, 7, 10, 15]

    chroma_store = create_vectorstore()
    print(f"\n{'='*60}")
    print(f"  topK 敏感性分析: k ∈ {k_values}")
    print(f"{'='*60}")

    results = []
    for k in k_values:
        print(f"\n  --- topK = {k} ---")
        retriever = create_chroma_retriever(chroma_store, k=k)
        metrics = evaluate_retriever(
            f"Chroma (topK={k})", retriever, gt_data, evaluator,
        )
        results.append(metrics)

    return results


# ═════════════════════════════════════════════════════════════════════════════
# 报告输出
# ═════════════════════════════════════════════════════════════════════════════


def print_retriever_report(
    retriever_results: List[Dict],
    topk_results: List[Dict] = None,
) -> None:
    """打印检索器对比报告。"""
    print(f"\n\n{'='*80}")
    print("  🏦 检索器质量评估报告（笔记 §5）")
    print(f"{'='*80}\n")

    # ── 检索器对比表 ──
    header = (f"{'检索器':<24} {'Faith':>7} {'Relev':>7} "
              f"{'CP':>7} {'CR':>7} {'F1':>7}")
    print(header)
    print("-" * 70)

    sorted_results = sorted(retriever_results, key=lambda x: x["f1_score"], reverse=True)
    for r in sorted_results:
        name = r["name"]
        line = (f"{name:<24} {r['faithfulness']:>6.2%} {r['answer_relevancy']:>6.2%} "
                f"{r['context_precision']:>6.2%} {r['context_recall']:>6.2%} "
                f"{r['f1_score']:>6.2%}")
        if r == sorted_results[0]:
            line += "  ⭐ 最佳"
        print(line)

    # ── topK 敏感性 ──
    if topk_results:
        print(f"\n{'─'*70}")
        print("  topK 敏感性分析（笔记 §5.2）")
        print(f"{'─'*70}")
        print(f"{'topK':>6} {'Faith':>7} {'CP':>7} {'CR':>7} {'F1':>7}")
        print("-" * 40)
        for r in topk_results:
            k = r["name"].split("=")[-1].rstrip(")")
            print(f"{k:>6} {r['faithfulness']:>6.2%} "
                  f"{r['context_precision']:>6.2%} {r['context_recall']:>6.2%} "
                  f"{r['f1_score']:>6.2%}")

    # ── 推荐 ──
    best = sorted_results[0]
    print(f"\n{'─'*70}")
    print(f"  推荐检索器: {best['name']}")
    print(f"  F1: {best['f1_score']:.4f}  Faith: {best['faithfulness']:.4f}  "
          f"CP: {best['context_precision']:.4f}  CR: {best['context_recall']:.4f}")
    print(f"{'='*80}\n")


def save_retriever_report(
    retriever_results: List[Dict],
    topk_results: List[Dict] = None,
) -> str:
    """保存 Markdown + CSV 报告。"""
    output_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "docs", "retriever_report.md",
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    lines = [
        "# 检索器质量评估报告（笔记 §5）",
        f"\n> 评估时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"\n> LLM: {config.llm_model_name}",
        f"\n> Embedding: {config.embedding_model_name}",
        f"\n> 评估方式: RAGAS v2 + LangchainLLMWrapper",
        "",
        "## 一、检索器对比",
        "",
        "| 检索器 | Faith | Relev | CP | CR | F1 |",
        "|--------|-------|-------|------|------|-----|",
    ]

    sorted_results = sorted(retriever_results, key=lambda x: x["f1_score"], reverse=True)
    for r in sorted_results:
        lines.append(
            f"| {r['name']} | {r['faithfulness']:.4f} | {r['answer_relevancy']:.4f} | "
            f"{r['context_precision']:.4f} | {r['context_recall']:.4f} | "
            f"{r['f1_score']:.4f} |"
        )

    if topk_results:
        lines.extend([
            "",
            "## 二、topK 敏感性",
            "",
            "| topK | Faith | CP | CR | F1 |",
            "|------|-------|------|------|-----|",
        ])
        for r in topk_results:
            k = r["name"].split("=")[-1].rstrip(")")
            lines.append(
                f"| {k} | {r['faithfulness']:.4f} | "
                f"{r['context_precision']:.4f} | {r['context_recall']:.4f} | "
                f"{r['f1_score']:.4f} |"
            )

    best = sorted_results[0]
    lines.extend([
        "",
        "## 三、推荐",
        "",
        f"**推荐检索器: {best['name']}**",
        f"- F1: {best['f1_score']:.4f}",
        f"- Faithfulness: {best['faithfulness']:.4f}",
        f"- Context Precision: {best['context_precision']:.4f}",
        f"- Context Recall: {best['context_recall']:.4f}",
    ])

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # CSV
    csv_path = output_path.replace(".md", ".csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "faithfulness", "answer_relevancy",
                          "context_precision", "context_recall", "f1_score"])
        for r in retriever_results:
            writer.writerow([
                r["name"], r["faithfulness"], r["answer_relevancy"],
                r["context_precision"], r["context_recall"], r["f1_score"],
            ])

    print(f"检索器报告已保存: {output_path}")
    print(f"CSV 已导出: {csv_path}")
    return output_path


# ═════════════════════════════════════════════════════════════════════════════
# 入口
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 80)
    print("  检索器质量评估（笔记 §5 完整实现）")
    print(f"  评估 LLM: {config.llm_model_name}")
    print(f"  Ground Truth: {config.ground_truth_path}")
    if not config.deepseek_api_key:
        print("  ⚠ 未设置 DEEPSEEK_API_KEY！")
    print("=" * 80)

    start_total = time.time()

    # 1. 准备数据
    chunks = prepare_documents()
    gt_data = load_ground_truth()

    # 2. 构建检索器
    retrievers = build_retrievers(chunks, top_k=config.default_top_k)

    # 3. 初始化评估器
    evaluator = QAEvaluator()

    # 4. 逐一评估检索器
    retriever_results = []
    for name, retriever in retrievers.items():
        result = evaluate_retriever(name, retriever, gt_data, evaluator)
        retriever_results.append(result)

    # 5. topK 敏感性
    print(f"\n{'='*80}")
    print("  topK 敏感性分析")
    print(f"{'='*80}")
    topk_results = run_topk_sensitivity(chunks, gt_data, evaluator)

    # 6. 输出报告
    print_retriever_report(retriever_results, topk_results)
    save_retriever_report(retriever_results, topk_results)

    elapsed = time.time() - start_total
    print(f"总耗时: {elapsed:.0f} 秒")
