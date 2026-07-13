"""
=============================================================================
银行产品智能问答 RAG 系统 — 分块策略对比实验（v2.0 — Phase 1 修复版）
=============================================================================

对 4 种分块策略进行系统对比，使用真实 RAGAS 评估（非启发式近似）。

实验设计（对应 TECH_01 §3.1 分块策略对比实验设计 + 笔记 §4）：
- 策略A: chunk_size=128, overlap=20
- 策略B: chunk_size=256, overlap=40
- 策略C: chunk_size=512, overlap=50
- 策略D: 语义分块 (SemanticChunker)

评估维度（对应测试用例 EXP-001 ~ EXP-004 + 笔记 §4）：
1. RAGAS 四项指标（Faithfulness / Answer Relevancy / Context Precision / Context Recall）
2. **F1 分数** = 2*P*R/(P+R)（笔记 §2.5, §4）
3. Chunk 总数
4. 平均检索延迟
5. 入库耗时

**v2.0 Phase 1 修复：**
- ✅ 使用 ragas_eval.QAEvaluator 进行真实 RAGAS 评估（替代启发式近似）
- ✅ 添加 F1 分数（笔记 calc_f1）
- ✅ 添加分隔符敏感性测试（笔记 §4 核心发现：分隔符对 CP 影响 3 倍差异）

报告输出：
- 控制台：对比表格 + F1 排名 + 推荐结论
- docs/experiment_report.md：Markdown 完整报告

使用方式：
    python evaluate/experiment_runner.py

注意：
- 每次实验会清空并重建向量库索引
- 实验总耗时取决于文档数量和 API 调用，预计 10-30 分钟
- 需要 DEEPSEEK_API_KEY 环境变量（评估 LLM）
"""

import json
import os
import sys
import time
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import config
from src.pipeline import rebuild_index

# ✅ Phase 1: 导入 QAEvaluator + calc_f1
from evaluate.ragas_eval import QAEvaluator, calc_f1, load_ground_truth


def run_single_experiment(
    strategy: str,
    gt_data: List[Dict],
    evaluator: Optional[QAEvaluator] = None,
) -> Dict:
    """
    对单个分块策略执行完整实验。

    ✅ Phase 1 修复：使用 QAEvaluator 进行真实 RAGAS 评估。

    步骤：重建索引 → QAEvaluator.generate_answers() → QAEvaluator.evaluate()

    Args:
        strategy:  分块策略名（"128" | "256" | "512" | "semantic"）
        gt_data:   Ground Truth 数据列表
        evaluator: QAEvaluator 实例（复用避免重复初始化）

    Returns:
        {
            "strategy": str,
            "total_chunks": int,
            "avg_retrieval_ms": int,
            "ingestion_time_ms": int,
            "faithfulness": float,        # ✅ RAGAS 真实评估
            "answer_relevancy": float,    # ✅ RAGAS 真实评估
            "context_precision": float,   # ✅ RAGAS 真实评估（AP 加权）
            "context_recall": float,      # ✅ RAGAS 真实评估
            "f1_score": float,            # ✅ 笔记 calc_f1
        }
    """
    print(f"\n{'─'*50}")
    print(f"  实验: 策略 {strategy}")
    print(f"{'─'*50}")

    # ── 1. 重建索引 ──
    rebuild_result = rebuild_index(chunk_strategy=strategy)
    total_chunks = rebuild_result.get("total_chunks", 0)
    ingestion_ms = rebuild_result.get("ingestion_time_ms", 0)
    print(f"  重建索引: {total_chunks} chunk, 耗时 {ingestion_ms}ms")

    if total_chunks == 0:
        print(f"  ⚠ 策略 {strategy} 未产生任何 chunk，跳过评估")
        return {
            "strategy": strategy,
            "total_chunks": 0,
            "avg_retrieval_ms": 0,
            "ingestion_time_ms": ingestion_ms,
            "faithfulness": 0,
            "answer_relevancy": 0,
            "context_precision": 0,
            "context_recall": 0,
            "f1_score": 0,
        }

    # ── 2. 使用 QAEvaluator 进行真实 RAGAS 评估 ──
    # ✅ Phase 1: 替代旧版启发式评分（faith_scores / relevancy_scores 等）
    if evaluator is None:
        evaluator = QAEvaluator()

    # 逐条生成答案
    questions, answers, contexts_list, ground_truths = evaluator.generate_answers(gt_data)

    # 调用 RAGAS 真实评估
    metrics = evaluator.evaluate(questions, answers, contexts_list, ground_truths)

    # ── 3. 统计检索延迟 ──
    # 从 QAEvaluator 的 generate_answers 之后重新快速跑一遍测延迟
    # （evaluate 步骤的计时在 ragas_eval 内部完成）
    from src.pipeline import query_pipeline
    retrieval_times = []
    for item in gt_data[:5]:  # 抽样 5 条测延迟
        try:
            result = query_pipeline(item["question"])
            retrieval_times.append(result.get("response_time_ms", 0))
        except Exception:
            pass

    avg_retrieval_ms = int(sum(retrieval_times) / max(len(retrieval_times), 1)) if retrieval_times else 0

    # ── 4. 组装结果 ──
    return {
        "strategy": strategy,
        "total_chunks": total_chunks,
        "avg_retrieval_ms": avg_retrieval_ms,
        "ingestion_time_ms": ingestion_ms,
        "faithfulness": metrics["faithfulness"],
        "answer_relevancy": metrics["answer_relevancy"],
        "context_precision": metrics["context_precision"],
        "context_recall": metrics["context_recall"],
        "f1_score": metrics["f1_score"],  # ✅ Phase 1
    }


def run_separator_sensitivity(
    gt_data: List[Dict],
    evaluator: Optional[QAEvaluator] = None,
) -> Dict:
    """
    ✅ 新增: 分隔符敏感性测试（笔记 §4 核心发现）。

    笔记 §4：默认分隔符 vs 调整后分隔符，context_precision 从 0.9044 降到 0.3301。
    此实验验证分隔符对结果的"高杠杆"影响。
    """
    print(f"\n{'─'*50}")
    print(f"  实验: 分隔符敏感性（笔记 §4）")
    print(f"{'─'*50}")

    from src.splitter import split_documents, _create_recursive_splitter
    from src.embedder import create_vectorstore, ingest_documents, clear_vectorstore
    from langchain_community.document_loaders import PyPDFLoader

    # 使用 chunk_size=128 作为基线（笔记中表现最优）
    # 默认分隔符
    result_default = run_single_experiment("128", gt_data, evaluator)

    print(f"\n  --- 切换到调整后分隔符 ---")

    # 手动重建索引，使用调整后的分隔符
    vectorstore = create_vectorstore()
    clear_vectorstore(vectorstore)

    # 加载文档并重新分块（使用调整后的分隔符）
    from src.loader import load_all_documents
    docs = load_all_documents()
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    adjusted_splitter = RecursiveCharacterTextSplitter(
        chunk_size=128,
        chunk_overlap=20,
        separators=["\n\n", "\n", ".", "。", " "],
        length_function=len,
    )
    chunks = adjusted_splitter.split_documents(docs)
    ingest_documents(chunks, vectorstore=vectorstore)

    # 评估
    questions, answers, contexts_list, ground_truths = evaluator.generate_answers(gt_data)
    result_adjusted = evaluator.evaluate(questions, answers, contexts_list, ground_truths)

    print(f"\n  默认分隔符 CP: {result_default['context_precision']:.4f}")
    print(f"  调整分隔符 CP: {result_adjusted['context_precision']:.4f}")
    if result_default['context_precision'] > 0:
        ratio = result_adjusted['context_precision'] / result_default['context_precision']
        print(f"  降幅: {1-ratio:.1%}")

    return {
        "default_cp": result_default["context_precision"],
        "adjusted_cp": result_adjusted["context_precision"],
        "cp_ratio": round(ratio, 2) if result_default["context_precision"] > 0 else 0,
    }


def run_all_experiments(
    include_separator_sensitivity: bool = False,
) -> List[Dict]:
    """
    依次运行 4 种策略的对比实验。

    Args:
        include_separator_sensitivity: 是否包含分隔符敏感性测试（默认 False，节省时间）

    Returns:
        实验结果列表，按 F1 分数降序

    ✅ Phase 1: 使用 F1 排序（笔记 §4）替代旧版 composite_score 排序
    """
    gt_data = load_ground_truth()

    # 复用同一个 QAEvaluator 实例（避免重复初始化 LLM 和 Embedding）
    evaluator = QAEvaluator()

    strategies = ["128", "256", "512"]
    # 语义分块仅在 langchain_experimental 可用时加入
    try:
        from langchain_experimental.text_splitter import SemanticChunker
        strategies.append("semantic")
    except ImportError:
        print("⚠ SemanticChunker 不可用，跳过语义分块实验")

    results = []
    for strategy in strategies:
        result = run_single_experiment(strategy, gt_data, evaluator)
        results.append(result)

    # ✅ Phase 1: 按 F1 分数排序（笔记 §4）
    results.sort(key=lambda x: x.get("f1_score", 0), reverse=True)

    # 分隔符敏感性测试（可选）
    if include_separator_sensitivity:
        print(f"\n{'='*70}")
        print("  分隔符敏感性测试（笔记 §4）")
        print(f"{'='*70}")
        sep_result = run_separator_sensitivity(gt_data, evaluator)
        # 将结果附加到每个 strategy result 中
        for r in results:
            r["separator_sensitivity"] = sep_result

    return results


def print_experiment_report(results: List[Dict]) -> None:
    """打印实验报告到控制台。✅ Phase 1: 含 F1 列。"""
    print(f"\n\n{'='*80}")
    print("  🏦 分块策略对比实验报告（v2.0 — RAGAS 真实评估）")
    print(f"{'='*80}\n")

    # ── 汇总表格（含 F1） ──
    header = (
        f"{'策略':<12} {'Chunk数':>8} {'入库(s)':>8} {'检延(ms)':>8} "
        f"{'Faith':>7} {'Relev':>7} {'Prec':>7} {'Recall':>7} {'F1':>7}"
    )
    print(header)
    print("-" * 80)

    for r in results:
        line = (
            f"{r['strategy']:<12} {r['total_chunks']:>8} "
            f"{r['ingestion_time_ms']/1000:>7.1f}s "
            f"{r['avg_retrieval_ms']:>8} "
            f"{r['faithfulness']:>6.2%} {r['answer_relevancy']:>6.2%} "
            f"{r['context_precision']:>6.2%} {r['context_recall']:>6.2%} "
            f"{r['f1_score']:>6.2%}"  # ✅ Phase 1: F1
        )
        if r == results[0]:
            line += "  ⭐ 最佳"
        print(line)

    # ── 推荐结论 ──
    best = results[0]
    print(f"\n--- 推荐结论（按 F1 排序）---")
    print(f"推荐策略: {best['strategy']}")
    print(f"F1 分数:   {best['f1_score']:.4f}")
    print(f"理由: Faith={best['faithfulness']:.2%}, Relev={best['answer_relevancy']:.2%}, "
          f"CP={best['context_precision']:.2%}, CR={best['context_recall']:.2%}")

    # 分隔符敏感性
    if results and "separator_sensitivity" in results[0]:
        sep = results[0]["separator_sensitivity"]
        print(f"\n--- 分隔符敏感性（笔记 §4）---")
        print(f"默认分隔符 CP: {sep['default_cp']:.4f}")
        print(f"调整分隔符 CP: {sep['adjusted_cp']:.4f}")
        print(f"降幅:        {1-sep['cp_ratio']:.1%}")

    print(f"\n{'='*80}\n")


def save_experiment_report(results: List[Dict]) -> str:
    """保存 Markdown + CSV 实验报告。✅ Phase 1: 含 F1 列。"""
    output_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "docs", "experiment_report.md",
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    lines = [
        "# 分块策略对比实验报告",
        f"\n> 实验时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"\n> 模型: {config.llm_model_name}",
        f"\n> Embedding: {config.embedding_model_name}",
        f"\n> 评估方式: RAGAS v2 (LangchainLLMWrapper)",
        "",
        "## 一、对比结果",
        "",
        "| 策略 | Chunk数 | 入库耗时(s) | 检索延迟(ms) | Faith | Relev | CP | CR | F1 |",
        "|------|---------|------------|-------------|-------|-------|------|------|-----|",
    ]

    for r in results:
        lines.append(
            f"| {r['strategy']} | {r['total_chunks']} | "
            f"{r['ingestion_time_ms']/1000:.1f} | {r['avg_retrieval_ms']} | "
            f"{r['faithfulness']:.4f} | {r['answer_relevancy']:.4f} | "
            f"{r['context_precision']:.4f} | {r['context_recall']:.4f} | "
            f"{r['f1_score']:.4f} |"
        )

    best = results[0]
    lines.extend([
        "",
        "## 二、推荐策略",
        "",
        f"**推荐策略: {best['strategy']}**（按 F1 分数排序）",
        "",
        f"- F1 检索平衡: {best['f1_score']:.4f}",
        f"- Faithfulness: {best['faithfulness']:.4f}",
        f"- Answer Relevancy: {best['answer_relevancy']:.4f}",
        f"- Context Precision: {best['context_precision']:.4f}",
        f"- Context Recall: {best['context_recall']:.4f}",
        "",
        "## 三、结论分析",
        "",
        "- **chunk_size=128**: 分块最细，检索精度通常最高（笔记 §4 中 F1=0.8773 为最优）",
        "- **chunk_size=256**: 平衡方案，适合大多数场景",
        "- **chunk_size=512**: 保留更多上下文，适合对比型和条件型问题",
        "- **语义分块**: 按语义边界切分，理论上最优但依赖 Embedding 质量",
    ])

    # 分隔符敏感性
    if results and "separator_sensitivity" in results[0]:
        sep = results[0]["separator_sensitivity"]
        lines.extend([
            "",
            "## 四、分隔符敏感性（笔记 §4）",
            "",
            f"| 分隔符 | Context Precision |",
            f"|--------|-------------------|",
            f"| 默认（完整中文分隔符） | {sep['default_cp']:.4f} |",
            f"| 调整后（简化分隔符） | {sep['adjusted_cp']:.4f} |",
            f"| **降幅** | **{1-sep['cp_ratio']:.1%}** |",
        ])

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # CSV 导出
    csv_path = output_path.replace(".md", ".csv")
    import csv
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["strategy", "total_chunks", "ingestion_time_ms",
                          "avg_retrieval_ms", "faithfulness", "answer_relevancy",
                          "context_precision", "context_recall", "f1_score"])
        for r in results:
            writer.writerow([
                r["strategy"], r["total_chunks"], r["ingestion_time_ms"],
                r["avg_retrieval_ms"], r["faithfulness"], r["answer_relevancy"],
                r["context_precision"], r["context_recall"], r["f1_score"],
            ])

    print(f"实验报告已保存: {output_path}")
    print(f"CSV 已导出: {csv_path}")
    return output_path


# ═════════════════════════════════════════════════════════════════════════════
# 入口
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 80)
    print("  分块策略对比实验（v2.0 — RAGAS 真实评估）")
    print(f"  策略: 128 / 256 / 512 / semantic")
    print(f"  评估 LLM: {config.llm_model_name} (DeepSeek API, temperature=0)")
    print(f"  文档目录: {config.documents_dir}")
    if not config.deepseek_api_key:
        print("  ⚠ 未设置 DEEPSEEK_API_KEY，评估将失败！")
    print("=" * 80)

    start = time.time()
    results = run_all_experiments(include_separator_sensitivity=False)
    elapsed = time.time() - start

    if results:
        print_experiment_report(results)
        save_experiment_report(results)
        print(f"总耗时: {elapsed:.0f} 秒")
    else:
        print("实验未能执行，请检查文档目录和 Ground Truth 数据。")
