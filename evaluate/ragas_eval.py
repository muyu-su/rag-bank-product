"""
=============================================================================
银行产品智能问答 RAG 系统 — RAGAS 自动化评估脚本（v2.0 — Phase 1 修复版）
=============================================================================

评估维度（对应 TECH_01 §3.3 及「掌握RAG应用评估技能和工具」笔记）：
1. Faithfulness      — 生成答案是否忠于检索到的上下文（目标 ≥ 90%）
2. Answer Relevancy  — 答案是否直接回应问题（目标 ≥ 85%）
3. Context Precision — 检索到的文档是否相关（Average Precision 加权，目标 ≥ 80%）
4. Context Recall    — 所有相关文档是否被检索到（目标 ≥ 80%）
5. **F1 分数**       — 检索器平衡指标 = 2*P*R/(P+R)

**v2.0 Phase 1 修复：**
- ✅ 注入 LangchainLLMWrapper + LangchainEmbeddingsWrapper（笔记 §7.2）
- ✅ 上下文不再截断，使用完整 page_content
- ✅ 移除启发式降级评估，改为真实 RAGAS 评估
- ✅ 添加 F1 分数计算（笔记 §2.5, §7.3）
- ✅ 封装 QAEvaluator 类（笔记 §7.3）
- ✅ raise_exceptions=False（笔记 §7.2）

评估流程：
1. 加载 ground_truth.json（30 条标准 QA 对）
2. QAEvaluator 逐条执行 query_pipeline，收集 answer + contexts
3. 调用 RAGAS evaluate() 计算四项指标（使用 DeepSeek API 作为评估 LLM）
4. 计算 F1 分数
5. 输出评估报告（控制台 + Markdown + CSV）

对应测试用例：H-1 ~ H-6（效果评估测试）

参考文档：
- TECH_01 §3.3
- PRD §六 成功指标
- 「16-17.掌握RAG应用评估技能和工具-完整笔记.md」§7.2 医疗评估.py
"""

import json
import os
import sys
import time
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import Dataset

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

from src.config import config
from src.pipeline import query_pipeline
from src.generator import _create_llm
from src.embedder import create_embedding_model


# ═════════════════════════════════════════════════════════════════════════════
# F1 分数计算（笔记 §2.5, §7.3 calc_f1）
# ═════════════════════════════════════════════════════════════════════════════

def calc_f1(context_precision_score: float, context_recall_score: float) -> float:
    """
    计算检索器的 F1 分数（精确度和召回率的调和平均）。

    F1 = (2 × Precision × Recall) / (Precision + Recall)

    笔记 §2.5：F1 同时考虑精确度和召回率，是评估检索器综合性能的平衡指标。
    笔记 §4：分块实验中 F1 从 0.8773 (chunk=128) 降到 0.8241 (chunk=512)。
    笔记 §5：检索器对比中 FAISS 的 F1=0.8664 优于混合检索器。

    Args:
        context_precision_score: 平均 Context Precision
        context_recall_score:    平均 Context Recall

    Returns:
        F1 分数 [0, 1]
    """
    denom = context_precision_score + context_recall_score
    if denom == 0:
        return 0.0
    return round(2 * context_precision_score * context_recall_score / denom, 4)


# ═════════════════════════════════════════════════════════════════════════════
# QAEvaluator — 封装评估流程（笔记 §7.3）
# ═════════════════════════════════════════════════════════════════════════════

class QAEvaluator:
    """
    RAG 质量评估器（笔记 §7.3 QAEvaluator 模式）。

    职责分离：
        generate_answers() → 逐条执行 RAG Pipeline，收集 answer + contexts
        evaluate()        → 调用 RAGAS 计算四项指标 + F1

    笔记 §7.6 automobile_handbook.py 中相同模式用于检索器对比。
    """

    def __init__(self):
        """初始化评估 LLM 和 Embedding 的 RAGAS Wrapper。"""
        # 获取 DeepSeek API 客户端（temperature=0 确保评估一致性）
        llm = _create_llm()
        # 获取 BGE Embedding 模型
        embeddings = create_embedding_model()

        # RAGAS Wrapper — 笔记 §7.2 第 477-478 行
        self.vllm = LangchainLLMWrapper(llm)
        self.vllm_e = LangchainEmbeddingsWrapper(embeddings)

    def generate_answers(self, ground_truth_data: List[Dict]) -> tuple:
        """
        逐条执行 RAG Pipeline，生成答案和上下文。

        笔记 §7.2 第 501-510 行标准模式：
        ```
        for question in questions:
            response = self.chain.invoke({"input": question})
            answers.append(response["answer"])
            contexts.append([doc.page_content for doc in response["context"]])
        ```

        Args:
            ground_truth_data: Ground Truth 列表

        Returns:
            (questions, answers, contexts_list, ground_truths) 四元组
        """
        questions = []
        answers = []
        contexts_list = []
        ground_truths = []

        total = len(ground_truth_data)

        for i, item in enumerate(ground_truth_data):
            question = item["question"]
            gt_answer = item.get("ground_truth_answer", "")

            print(f"[{i+1}/{total}] 评估中: {question[:60]}...")

            try:
                result = query_pipeline(question)
            except Exception as exc:
                print(f"  ⚠ 查询失败: {exc}，使用空结果")
                result = {"answer": "（查询失败）", "sources": [], "response_time_ms": 0}

            # ✅ Phase 1 修复：使用完整 page_content，不再截断为 200 字符
            # 笔记 §7.6 第 859 行：[doc.page_content for doc in response["source_documents"]]
            contexts = [
                s.get("text", "") for s in result.get("sources", [])
            ]

            questions.append(question)
            answers.append(result["answer"])
            contexts_list.append(contexts)
            ground_truths.append(gt_answer)

        return questions, answers, contexts_list, ground_truths

    def evaluate(
        self,
        questions: List[str],
        answers: List[str],
        contexts_list: List[List[str]],
        ground_truths: List[str],
    ) -> dict:
        """
        执行 RAGAS 真实评估。

        ✅ Phase 1 修复：
        - 传入 LangchainLLMWrapper(vllm) 和 LangchainEmbeddingsWrapper(vllm_e)
        - raise_exceptions=False 避免单条异常中断整体评估
        - 计算 F1 分数

        笔记 §7.2 第 482-493 行标准实现：
        ```
        result = evaluate(
            dataset=dataset,
            llm=vllm,          # LangchainLLMWrapper
            embeddings=vllm_e,  # LangchainEmbeddingsWrapper
            metrics=[...],
            raise_exceptions=False,
        )
        ```

        Returns:
            {"faithfulness": float, "answer_relevancy": float,
             "context_precision": float, "context_recall": float,
             "f1_score": float}
        """
        dataset = Dataset.from_dict({
            "question": questions,
            "answer": answers,
            "contexts": contexts_list,
            "ground_truth": ground_truths,
        })

        print(f"\n{'='*60}")
        print(f"开始 RAGAS 真实评估（使用 DeepSeek API 作为评估 LLM）...")
        print(f"评估条数: {len(questions)}")

        start = time.time()

        score = evaluate(
            dataset=dataset,
            llm=self.vllm,             # ✅ Phase 1: 注入评估 LLM
            embeddings=self.vllm_e,     # ✅ Phase 1: 注入评估 Embedding
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            ],
            raise_exceptions=False,     # ✅ Phase 1: 单条失败不中断
        )

        elapsed = time.time() - start

        # 提取分数
        faith = round(float(score.get("faithfulness", 0)), 4)
        relevancy = round(float(score.get("answer_relevancy", 0)), 4)
        precision = round(float(score.get("context_precision", 0)), 4)
        recall = round(float(score.get("context_recall", 0)), 4)
        f1 = calc_f1(precision, recall)  # ✅ Phase 1: F1 分数

        print(f"评估耗时: {elapsed:.1f} 秒")

        return {
            "faithfulness": faith,
            "answer_relevancy": relevancy,
            "context_precision": precision,
            "context_recall": recall,
            "f1_score": f1,             # ✅ Phase 1
        }

    def run_full_evaluation(
        self,
        ground_truth_data: List[Dict],
        verbose: bool = True,
    ) -> Dict:
        """
        完整评估流程：generate_answers → evaluate → 汇总。

        Returns:
            完整的评估结果字典，包含指标 + 元数据 + 逐条详情
        """
        # Step 1: 生成答案
        questions, answers, contexts_list, ground_truths = self.generate_answers(
            ground_truth_data
        )

        # Step 2: RAGAS 评估
        total_time = time.time()
        metrics = self.evaluate(questions, answers, contexts_list, ground_truths)
        eval_elapsed = time.time() - total_time

        # Step 3: 汇总
        result = {
            **metrics,
            "total_queries": len(questions),
            "eval_time_seconds": round(eval_elapsed, 1),
            "per_query": [
                {
                    "id": ground_truth_data[i].get("id", f"Q{i}"),
                    "type": ground_truth_data[i].get("type", "未分类"),
                    "question": questions[i][:60],
                    "answer_length": len(answers[i]),
                    "context_count": len(contexts_list[i]),
                }
                for i in range(len(questions))
            ],
        }

        return result


# ═════════════════════════════════════════════════════════════════════════════
# 工具函数：加载 Ground Truth、打印报告
# ═════════════════════════════════════════════════════════════════════════════

def load_ground_truth(gt_path: str = None) -> List[Dict]:
    """
    加载 Ground Truth 评估数据集。

    Returns:
        JSON 解析后的字典列表
    """
    gt_path = gt_path or config.ground_truth_path

    if not os.path.exists(gt_path):
        raise FileNotFoundError(
            f"Ground Truth 文件不存在: {gt_path}\n"
            "请先准备评估数据集，参考 data/ground_truth.json。"
        )

    with open(gt_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    print(f"加载 Ground Truth: {len(raw_data)} 条 QA 对")
    return raw_data


def print_report(result: Dict) -> None:
    """
    打印格式化的评估报告到控制台。

    笔记 §3.2 标准：含四项指标 + F1 + 目标对比条状图。
    """
    print(f"\n{'='*60}")
    print("  🏦 银行产品智能问答 RAG 系统 — RAGAS 效果评估报告")
    print(f"{'='*60}\n")

    targets = {
        "faithfulness":       (0.90, "忠实度"),
        "answer_relevancy":   (0.85, "答案相关性"),
        "context_precision":  (0.80, "上下文精确度"),
        "context_recall":     (0.80, "上下文召回率"),
        "f1_score":           (0.80, "F1 检索平衡"),  # ✅ Phase 1
    }

    for metric, (target, label) in targets.items():
        value = result.get(metric, 0)
        status = "✅ 达标" if value >= target else "❌ 未达标"
        bar = "█" * int(value * 20) + "░" * (20 - int(value * 20))
        print(f"  {label:12s} ({metric:20s}): {value:7.2%} [{bar}] 目标≥{target:.0%} {status}")

    print(f"\n  评估条数: {result['total_queries']}")
    print(f"  评估耗时: {result['eval_time_seconds']} 秒")

    # 逐条类型统计
    print(f"\n  --- 按问题类型统计 ---")
    type_stats = {}
    for q in result.get("per_query", []):
        t = q.get("type", "未分类")
        if t not in type_stats:
            type_stats[t] = {"count": 0, "total_ctx": 0}
        type_stats[t]["count"] += 1
        type_stats[t]["total_ctx"] += q.get("context_count", 0)

    for t, s in type_stats.items():
        avg = s["total_ctx"] / max(s["count"], 1)
        print(f"  {t}: {s['count']} 条, 平均检索 {avg:.1f} 条上下文")

    print(f"\n{'='*60}\n")


def save_report(result: Dict, output_path: str = None) -> str:
    """
    保存 Markdown + CSV 评估报告。

    笔记建议同时输出 Markdown（可读）和 CSV（量化分析）。
    """
    output_path = output_path or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "docs", "eval_result.md",
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    targets = {
        "faithfulness":       (0.90, "忠实度"),
        "answer_relevancy":   (0.85, "答案相关性"),
        "context_precision":  (0.80, "上下文精确度"),
        "context_recall":     (0.80, "上下文召回率"),
        "f1_score":           (0.80, "F1 检索平衡"),
    }

    lines = [
        "# RAGAS 效果评估报告",
        f"\n> 评估时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"\n> 评估条数: {result['total_queries']}",
        f"\n> LLM: {config.llm_model_name}",
        f"\n> Embedding: {config.embedding_model_name}",
        f"\n> 评估耗时: {result['eval_time_seconds']} 秒",
        "",
        "## 一、RAGAS 指标",
        "",
        "| 指标 | 分数 | 目标 | 状态 |",
        "|------|------|------|------|",
    ]

    for metric, (target, label) in targets.items():
        value = result.get(metric, 0)
        status = "✅" if value >= target else "❌"
        lines.append(f"| {label} | {value:.4f} | {target:.0%} | {status} |")

    lines.extend([
        "",
        "## 二、按问题类型统计",
        "",
        "| 类型 | 数量 | 平均上下文数 |",
        "|------|------|------------|",
    ])

    type_stats = {}
    for q in result.get("per_query", []):
        t = q.get("type", "未分类")
        type_stats.setdefault(t, {"count": 0, "total_ctx": 0})
        type_stats[t]["count"] += 1
        type_stats[t]["total_ctx"] += q.get("context_count", 0)

    for t, s in type_stats.items():
        avg = s["total_ctx"] / max(s["count"], 1)
        lines.append(f"| {t} | {s['count']} | {avg:.1f} |")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # 同时导出 CSV（笔记建议）
    csv_path = output_path.replace(".md", ".csv")
    import csv
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "type", "question", "answer_length", "context_count"])
        for q in result.get("per_query", []):
            writer.writerow([
                q["id"], q["type"], q["question"],
                q["answer_length"], q["context_count"],
            ])

    print(f"评估报告已保存: {output_path}")
    print(f"逐条数据已导出: {csv_path}")
    return output_path


# ═════════════════════════════════════════════════════════════════════════════
# 入口
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  银行产品智能问答 RAG 系统 — RAGAS 效果评估 (v2.0)")
    print(f"  LLM: {config.llm_model_name}")
    print(f"  Embedding: {config.embedding_model_name}")
    print(f"  评估 LLM: DeepSeek API (temperature=0)")
    if not config.deepseek_api_key:
        print("  ⚠ 未设置 DEEPSEEK_API_KEY，评估将失败！")
    print("=" * 60)

    # 1. 加载 Ground Truth
    gt = load_ground_truth()

    # 2. 初始化评估器 + 执行完整评估
    evaluator = QAEvaluator()
    result = evaluator.run_full_evaluation(gt, verbose=True)

    # 3. 输出报告
    print_report(result)
    save_report(result)
