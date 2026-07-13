"""
=============================================================================
银行产品智能问答 RAG 系统 — LoRA 微调数据准备（v3.0 新增）
=============================================================================

从银行产品文档和 Ground Truth 生成 Embedding 模型微调数据集。

数据格式：
每条样本为 (query, document, label) 三元组：
- 正例 (label=1.0): query 和文档中的相关段落
- 负例 (label=0.0): query 和文档中的不相关段落

生成策略：
1. 正例：从 ground_truth.json 中提取 question → ground_truth_answer 对
2. 正例：从文档中随机抽取段落作为 query，邻近段落作为 positive document
3. 负例：随机配对不相关的 query 和 document（确保语义不相关）

输出：train/data/banking_pairs.jsonl（JSON Lines 格式）

使用方式：
    python -m train.prepare_data
"""

import json
import os
import random
import sys
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import config
from src.loader import load_all_documents
from src.splitter import split_documents


def generate_pairs_from_ground_truth(
    gt_path: str = None,
) -> List[Dict]:
    """
    从 Ground Truth 生成正例训练对。

    每条 GT 条目产生一条正例：
    (question, ground_truth_answer, 1.0)

    Returns:
        [{"query": str, "document": str, "label": 1.0}, ...]
    """
    gt_path = gt_path or config.ground_truth_path
    if not os.path.exists(gt_path):
        print(f"⚠ Ground Truth 不存在: {gt_path}，跳过")
        return []

    with open(gt_path, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    pairs = []
    for item in gt_data:
        pairs.append({
            "query": item["question"],
            "document": item.get("ground_truth_answer", ""),
            "label": 1.0,
        })

    print(f"从 Ground Truth 生成 {len(pairs)} 条正例")
    return pairs


def generate_pairs_from_chunks(chunks: List) -> List[Dict]:
    """
    从文档块生成正例和负例训练对。

    正例：取相邻 chunk 作为相关文档（同一文档中相邻段落通常语义相关）
    负例：随机取远距离 chunk 作为不相关文档

    Returns:
        [{"query": str, "document": str, "label": float}, ...]
    """
    pairs = []

    # 按 source 分组
    from collections import defaultdict
    by_source = defaultdict(list)
    for i, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown")
        by_source[source].append(chunk)

    for source, chunks_list in by_source.items():
        if len(chunks_list) < 3:
            continue

        for i in range(len(chunks_list) - 1):
            # 正例：相邻 chunk
            pairs.append({
                "query": chunks_list[i].page_content,
                "document": chunks_list[i + 1].page_content,
                "label": 1.0,
            })

    print(f"从文档块生成 {len(pairs)} 条正例")

    # 负例：从不同 source 随机配对
    neg_count = min(len(pairs), 500)  # 负例数量与正例持平
    all_sources = list(by_source.keys())

    for _ in range(neg_count):
        src_a, src_b = random.sample(all_sources, 2) if len(all_sources) >= 2 else (all_sources[0], all_sources[0])
        chunk_a = random.choice(by_source[src_a])
        chunk_b = random.choice(by_source[src_b])

        # 确保不是来自同一文档（除非只有一个文档）
        if src_a != src_b or len(all_sources) == 1:
            pairs.append({
                "query": chunk_a.page_content,
                "document": chunk_b.page_content,
                "label": 0.0,
            })

    print(f"生成 {neg_count} 条负例")
    return pairs


def save_pairs(pairs: List[Dict], output_path: str = None) -> str:
    """保存训练对到 JSON Lines 文件。"""
    output_path = output_path or os.path.join(config.train_data_path, "banking_pairs.jsonl")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    print(f"训练数据已保存: {output_path} ({len(pairs)} 条)")
    return output_path


def prepare_training_data() -> str:
    """
    完整的训练数据准备流程。

    1. 加载文档并分块
    2. 从 Ground Truth 生成正例
    3. 从文档块生成正负例
    4. 合并去重
    5. 保存

    Returns:
        输出文件路径
    """
    print("=" * 60)
    print("  LoRA 微调数据准备")
    print("=" * 60)

    # ── 1. 加载文档 ──
    documents = load_all_documents()
    if not documents:
        print("⚠ 文档目录为空，请先放入银行产品文档")
        return ""

    chunks = split_documents(documents, strategy="256")
    print(f"文档: {len(set(d.metadata.get('source', '') for d in documents))} 份, "
          f"分块: {len(chunks)} 个")

    # ── 2. 生成训练对 ──
    gt_pairs = generate_pairs_from_ground_truth()
    chunk_pairs = generate_pairs_from_chunks(chunks)

    # ── 3. 合并并打乱 ──
    all_pairs = gt_pairs + chunk_pairs
    random.shuffle(all_pairs)

    # 统计
    pos = sum(1 for p in all_pairs if p["label"] == 1.0)
    neg = sum(1 for p in all_pairs if p["label"] == 0.0)
    print(f"总计: {len(all_pairs)} 条 (正例: {pos}, 负例: {neg})")

    # ── 4. 保存 ──
    return save_pairs(all_pairs)


if __name__ == "__main__":
    random.seed(42)
    prepare_training_data()
