# 银行产品智能问答 RAG 系统 — 评估报告

> 基于「16-17.掌握RAG应用评估技能和工具-完整笔记」中的评估方法论
> 评估对象：`rag-bank-product/` 项目（v1.0）
> 评估日期：2026-07-01
> 评估人：基于课程评估框架的自动化审查

---

## 一、评估框架概述

本报告依据「16-17.掌握RAG应用评估技能和工具-完整笔记」中确立的 RAG 评估目标、指标体系、实验设计方法论和代码实现规范，对银行产品智能问答 RAG 系统进行全面审查。评估覆盖以下对照维度：

| 维度 | 来源章节 | 权重 |
|------|---------|------|
| **A. 评估数据集完整度** | 笔记 §1.3, §3.1 | 20% |
| **B. RAGAS 指标实现正确性** | 笔记 §2.1~§2.5 | 25% |
| **C. 分块策略评估** | 笔记 §4 | 20% |
| **D. 检索器质量评估** | 笔记 §5 | 15% |
| **E. 评估集成与工程实践** | 笔记 §7.2~§7.8 | 20% |

---

## 二、逐项评估

---

### A. 评估数据集完整度

**笔记要求：** 评估数据集须包含四个核心列表 — `question`, `answer`, `contexts`, `ground_truth`（笔记 §1.3）。

**项目现状：**

| 检查项 | 状态 | 详情 |
|--------|------|------|
| question 列表 | ✅ 已完成 | `data/ground_truth.json` 含 30 条问题，覆盖事实型(10)/条件型(8)/对比型(7)/边界型(5) |
| answer 列表 | ✅ 运行时生成 | `ragas_eval.py` 逐条调用 `query_pipeline()` 生成 |
| contexts 列表 | ⚠️ 截断 | 仅取 `sources[].text[:200]`，200 字符截断会丢失完整上下文 |
| ground_truth 列表 | ✅ 已完成 | 每条含 `ground_truth_answer` 和 `relevant_keywords` |
| 数据集规模 | ⚠️ 偏小 | 30 条。笔记中的医疗数据集为 10 条小规模示例，但实际生产评估建议 ≥50 条 |

**contexts 截断问题详解：**

```python
# ragas_eval.py 第 140-142 行 — 当前实现
contexts = [
    s.get("text", "")[:200] for s in result.get("sources", [])
]
```

笔记 §3.1 中的标准做法是将检索到的完整文档片段作为 contexts：

```python
# 笔记中 automobile_handbook.py 的标准实现
contexts.append([doc.page_content for doc in response["context"]])
```

截断为 200 字符会导致 RAGAS 评估器无法正确评估 Faithfulness 和 Context Precision——因为提供给评估器的上下文是不完整的，可能缺少支撑答案的关键信息。**这是一个中等严重度的问题。**

**评分：80/100**

---

### B. RAGAS 指标实现正确性

**笔记要求（§2.1~§2.5）：**
1. Context Precision 使用 Average Precision（AP）算法，考虑排名位置加权
2. Context Recall 对比 ground_truth 与 contexts 覆盖度
3. Faithfulness 分解答案到 claims 并与 contexts 逐条验证
4. Answer Relevancy 反向生成问题并计算相似度
5. 需计算 F1 分数 = (2 × precision × recall) / (precision + recall)

**项目现状逐项分析：**

#### B-1: ragas_eval.py — 真实 RAGAS 路径

```python
# 第 165-173 行 — 当前实现
score = evaluate(
    eval_dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ],
)
```

| 检查项 | 状态 | 说明 |
|--------|------|------|
| 使用 ragas.evaluate() | ✅ | 正确导入 |
| 四项核心指标 | ✅ | faithfulness, answer_relevancy, context_precision, context_recall |
| 传入 LangchainLLMWrapper | ❌ 缺失 | 笔记 §7.2 明确要求 `vllm = LangchainLLMWrapper(llms)` 传入 evaluate()。不传则 ragas 降级使用默认评估器，准确性降低 |
| 传入 LangchainEmbeddingsWrapper | ❌ 缺失 | 同上，笔记要求 `vllm_e = LangchainEmbeddingsWrapper(embeddings)` |
| raise_exceptions=False | ❌ 缺失 | 笔记设置此参数避免单条数据异常中断整体评估 |
| F1 分数计算 | ❌ 缺失 | 笔记 §2.5 和 §7.3 明确要求计算 F1 |

**严重度分析：缺少 LangchainLLMWrapper/LangchainEmbeddingsWrapper** 是一个高严重度问题。笔记中的标准实现：

```python
# 笔记 §7.2 医疗评估.py 的标准实现
vllm = LangchainLLMWrapper(llms)
vllm_e = LangchainEmbeddingsWrapper(embeddings)
result = evaluate(
    dataset=dataset,
    llm=vllm,           # ← 缺失
    embeddings=vllm_e,  # ← 缺失
    metrics=[...],
    raise_exceptions=False,  # ← 缺失
)
```

RAGAS 依赖 LLM 来评估 Faithfulness（判断每个 claim 是否可被 context 支撑）和 Answer Relevancy（生成反向问题）。不传入 LLM 会导致 RAGAS 自动尝试使用默认模型，这在 DeepSeek API 场景下可能失败并触发 `_fallback_evaluation()` 降级路径。

#### B-2: _fallback_evaluation()—降级路径

```python
# 第 240-275 行 — 降级评估
def _fallback_evaluation(eval_dataset):
    # Faithfulness 代理：答案非空且不拒绝 → 0.8
    # Answer Relevancy 代理：答案长度合理性 → 0.2~0.9
    # Context Precision 代理：上下文非空 → 0.8 或 0.1
    # Context Recall 代理：上下文数量 → 0.1~0.8
```

| 问题 | 严重度 |
|------|--------|
| 使用启发式规则替代 RAGAS LLM 评估 → 失去评估的科学性 | 🔴 高 |
| Context Precision 二进制（0.1/0.8）而非 AP 加权 → 无法区分排序质量 | 🔴 高 |
| Faithfulness 仅检查"非空"而非"可被 context 支撑" → 完全丧失忠实度评估意义 | 🔴 高 |
| experiment_runner.py 使用相同的降级逻辑 → 分块实验的数据不可信 | 🟡 中 |

#### B-3: experiment_runner.py — 分块实验评估

```python
# 第 101-128 行 — 近似指标计算
# Faithfulness: 答案非空且不拒绝 → 1.0 or 0.5 or 0.0
# Answer Relevancy: 答案长度在 50~500 → 1.0, else 0.6/0.2
# Context Precision: 有检索结果 → 1.0, else 0.0
# Context Recall: 来源数 ≥3 → 1.0, ≥1 → 0.5, else 0.0
```

与笔记 §4 的分块评估对比：笔记使用 `ragas.evaluate()` + `LangchainLLMWrapper` 进行真实评估，并通过 `calc_f1()` 计算 F1 分数作为综合检索指标。当前项目的启发式近似完全无法捕捉：

- 不同分块策略下 **检索出的文档片段是否真正与问题相关**（这需要 LLM 评估 verdict）
- 答案是否 **真正忠于检索到的上下文**（而非仅检查"非空"）
- 排名位置的影响（AP 计算要求逐位置加权）

**评分：45/100**

---

### C. 分块策略评估

**笔记要求（§4）：**
1. 至少测试 3 种 chunk_size（笔记测试了 128/256/512）
2. 区分默认分隔符 vs 调整分隔符的效果
3. 使用 F1 分数而非简单平均
4. 分析 chunk_size 与 overlap 的关系（overlap = chunk_size × 0.20）

**项目现状：**

| 检查项 | 状态 | 笔记参考 | 差距 |
|--------|------|---------|------|
| chunk_size 梯度 | ✅ | 测试 128/256/512 | 一致 |
| overlap 比例 | ⚠️ | 笔记: 20% of chunk_size | 项目: 固定值 (20/40/50) 而非比例 |
| 语义分块 | ✅ | 笔记未涉及 | 项目的增量贡献 |
| 分隔符对比 | ❌ | 笔记 §4 核心发现：分隔符对 context_precision 影响极大（0.90→0.33） | 未测试 |
| F1 分数 | ❌ | 笔记明确要求 | 使用 composite_score（四项简单平均）替代 |
| 真实 RAGAS 评估 | ❌ | 笔记使用 LangchainLLMWrapper | 使用启发式近似 |

**分隔符敏感性缺失的影响：** 笔记 §4 的核心发现是——默认分隔符 (`\n\n`, `\n`, ` `, ``) 与调整后分隔符相比，context_precision 从 0.9044 降到 0.3301。这意味着分隔符选择是"高杠杆参数"，但项目未覆盖此项评估。

**评分：50/100**

---

### D. 检索器质量评估

**笔记要求（§5）：**
1. 对比至少 3 种检索器（FAISS / BM25 / 混合 / 上下文压缩）
2. 测试 topK 对性能的影响（topK=4/7/10/14）
3. 使用 F1 分数作为检索器综合指标
4. 重排序（Rerank）性能评估（笔记 §6）

**项目现状：**

| 检查项 | 状态 | 详情 |
|--------|------|------|
| 向量检索器 | ✅ | Chroma 语义检索，已实现 |
| BM25 全文检索器 | ❌ | 未实现，笔记 §5 和 §7.6 中 BM25 是核心对比基线 |
| 混合检索器 (EnsembleRetriever) | ❌ | 未实现，笔记测试了多种权重组合 |
| 上下文压缩检索器 | ❌ | 未实现 |
| 重排序 (Rerank) | ❌ | 笔记 §6 有专门的 rerank 实验 |
| topK 敏感性分析 | ❌ | 未测试 |
| 检索器 F1 对比 | ❌ | 无 |

**笔记 §5 的核心结论：** FAISS 向量检索在 F1 上（0.8664）意外优于混合检索器（~0.55），而上下文压缩检索器精确度最高（0.8293）。BM25 单独使用的基线数据在笔记代码中虽未跑全，但 EnsembleRetriever 证明了混合策略的价值。项目目前仅实现了 Chroma 单一检索器，缺乏对比基线。

**评分：15/100**

---

### E. 评估集成与工程实践

**笔记要求（§7.2~§7.8）：**

| 检查项 | 状态 | 详情 |
|--------|------|------|
| QAEvaluator 封装类 | ⚠️ 部分 | 笔记封装了 `generate_answers()` + `evaluate()` 的完整类，项目函数化但未封装 |
| 评估报告持久化（CSV） | ⚠️ 部分 | 项目保存 Markdown 报告，但笔记建议 CSV 便于量化分析 |
| per-query 详细结果 | ✅ | `ragas_eval.py` 的 `per_query` 字段 |
| temperature=0 评估 | ✅ | `config.llm_temperature = 0.0` |
| 向量库缓存复用 | ❌ | 笔记使用 `FAISS.load_local()` 避免重复构建，项目每次 rebuild |
| 异常处理 | ⚠️ 部分 | 有 try/except + _fallback 但降级路径质量不足 |
| Ground Truth 文件格式 | ✅ | JSON 格式，四条完整列表 |

**评分：60/100**

---

## 三、综合评分

| 维度 | 满分 | 得分 | 权重 | 加权 |
|------|------|------|------|------|
| A. 评估数据集完整度 | 100 | 80 | 20% | 16.0 |
| B. RAGAS 指标实现正确性 | 100 | 45 | 25% | 11.3 |
| C. 分块策略评估 | 100 | 50 | 20% | 10.0 |
| D. 检索器质量评估 | 100 | 15 | 15% | 2.3 |
| E. 评估集成与工程实践 | 100 | 60 | 20% | 12.0 |
| **加权总分** | — | — | — | **51.6 / 100** |

---

## 四、问题清单（按严重度排序）

### 🔴 高严重度（阻塞性）

| # | 问题 | 影响 | 修复参考 |
|---|------|------|---------|
| 1 | **ragas_eval.py 缺少 LangchainLLMWrapper/LangchainEmbeddingsWrapper** | RAGAS 无法使用 LLM 进行真实评估，降级到启发式 | 笔记 §7.2 第 477-478 行 |
| 2 | **_fallback_evaluation() 使用启发式规则替代 RAGAS** | 所有指标失去有效性，特别是 Faithfulness 完全失效 | 笔记 §7.2 第 482-493 行 |
| 3 | **experiment_runner.py 使用同样的降级逻辑** | 4 策略对比实验结果不可信 | 笔记 §7.3 第 648-654 行 |
| 4 | **contexts 截断为 200 字符** | RAGAS 评估器看到的上下文不完整 | 笔记 §7.6 第 859 行用完整 `doc.page_content` |

### 🟡 中严重度（影响评估完整度）

| # | 问题 | 影响 | 修复参考 |
|---|------|------|---------|
| 5 | **未实现 F1 分数计算** | 丢失检索器性能的平衡指标 | 笔记 §2.5, §7.3 calc_f1() |
| 6 | **未实现 BM25 + 混合检索器对比** | 无法评估检索器选型的相对优劣 | 笔记 §7.6 第 907-911 行 |
| 7 | **未测试 topK 对性能的影响** | 默认 topK=5 未经过调优验证 | 笔记 §5.2 |
| 8 | **未测试分隔符对 context_precision 的影响** | 笔记发现分隔符影响可达 3 倍差异 | 笔记 §4 实验数据 |

### 🟢 低严重度（改进建议）

| # | 问题 | 建议 |
|---|------|------|
| 9 | experiment_runner 每次重建索引 | 可缓存向量库，通过切换 collection 避免重复 embedding |
| 10 | 未封装 QAEvaluator 类 | 参考笔记 §7.3 提取可复用评估器 |
| 11 | 评估结果未导出 CSV | 增加 CSV 导出便于量化分析 |
| 12 | 未实现 Rerank 评估 | 参考笔记 §7.7 增加重排序对比实验 |

---

## 五、修复路线图

### Phase 1：修复核心评估逻辑（预计 2 人天）

**目标：** 让 RAGAS 评估能够真正工作，消除所有降级路径。

1. **修改 `ragas_eval.py`：**
   - 导入 `LangchainLLMWrapper` 和 `LangchainEmbeddingsWrapper`
   - 从 generator.py 的 `_create_llm()` 获取 ChatOpenAI 实例，从 embedder.py 的 `create_embedding_model()` 获取 HuggingFaceEmbeddings 实例
   - 创建 wrapped 实例并传入 `evaluate()`
   - 添加 `raise_exceptions=False`
   - 移除 contexts 的 200 字符截断，使用完整 `page_content`

2. **修改 `experiment_runner.py`：**
   - 删除 `run_single_experiment()` 中的 4 个启发式评分数组（faith_scores 等）
   - 改为调用更新后的 `ragas_eval.run_evaluation()` 获取真实 RAGAS 指标
   - 添加 `calc_f1()` 函数计算每个策略的 F1 分数

3. **添加 F1 分数到评估报告：**
   ```python
   def calc_f1(cp_score, cr_score):
       return 2 * cp_score * cr_score / (cp_score + cr_score + 1e-10)
   ```

### Phase 2：扩展评估维度（预计 3 人天）

**目标：** 补齐缺失的评估维度，达到笔记中的完整度。

4. **添加检索器对比：**
   - 实现 `BM25Retriever`（依赖 `langchain_community.retrievers`）
   - 实现 `EnsembleRetriever`（BM25 + Chroma 混合，测试 weights=[0.5,0.5], [0.2,0.8], [0.8,0.2]）
   - 新建 `evaluate/retriever_compare.py`，对 3 种检索器分别跑 RAGAS

5. **添加 topK 敏感性分析：**
   - 测试 top_k ∈ {3, 5, 7, 10, 15} 下的 Context Precision 和 Context Recall
   - 绘制 precision-recall trade-off 曲线

6. **添加分隔符对比：**
   - 在 `experiment_runner.py` 中增加 `separators` 参数
   - 对比默认分隔符 vs. 中文专用分隔符的效果差异

7. **添加 BM25 + Rerank 实验（可选）：**
   - 如需接入阿里 DashScope Rerank，参考笔记 §7.7 实现

### Phase 3：工程优化（预计 1 人天）

8. **封装 QAEvaluator 类** — 统一 `generate_answers()` + `evaluate()` 接口
9. **向量库缓存** — 避免重复 embedding 计算
10. **CSV 导出** — 增加 per-query 详细结果 CSV 输出

---

## 六、当前可执行的评估

尽管存在上述问题，当前项目**可以直接执行评估**（在 DeepSeek API Key 已配置且向量库已入库的前提下）：

```bash
# 1. 确保 DeepSeek API Key 已设置
export DEEPSEEK_API_KEY=sk-xxxxxxxx

# 2. 入库
python -c "from src.pipeline import ingest_pipeline; print(ingest_pipeline())"

# 3. 运行 RAGAS 评估（当前版本，会触发降级路径）
python evaluate/ragas_eval.py

# 4. 运行分块实验（当前版本，使用启发式近似指标）
python evaluate/experiment_runner.py
```

**注意：** 当前版本的评估结果（特别是 Faithfulness、Context Precision）在降级路径下的数值**不具备参考意义**，建议优先完成 Phase 1 修复后再执行正式评估。

---

## 七、总结

银行产品智能问答 RAG 系统在**评估框架搭建**方面做得较好——有 30 条 Ground Truth、4 项 RAGAS 指标配置、分块策略对比实验框架和 Markdown 报告输出。但笔记中的 RAG 评估方法论揭示了几个关键缺失：

最核心的问题是 **RAGAS 评估器缺少 LLM/Embedding 注入**，导致 Faithfulness（幻觉检测）和 Context Precision（AP 排序评估）完全失效——这两个恰好是 RAG 评估中最重要的指标。笔记中的医疗数据集评估结果清楚展示了：即使 context_precision=1.0 且 context_recall=1.0（检索完美），faithfulness 仍可能低至 0.176，因为 LLM 可能在回答中添加上下文之外的信息。当前项目的降级路径完全无法检测这类问题。

建议优先完成 **Phase 1（2 人天）** — 修复 LangchainLLMWrapper 注入、移除 contexts 截断和降级逻辑——即可让评估系统产生有效结果。然后投入 **Phase 2（3 人天）** 补齐检索器对比、topK 分析和 F1 计算，使评估完整度达到笔记中的水平。

---

> **参考文档**
> - 评估方法论：`16-17.掌握RAG应用评估技能和工具-完整笔记.md`
> - 项目需求文档：`PRD_01_银行产品智能问答RAG系统.md` §六 成功指标
> - 项目技术文档：`TECH_01_银行产品智能问答RAG系统.md` §3.3 评估方案
> - 项目测试案例：`TEST_01_银行产品智能问答RAG系统_测试案例.md` §H 效果评估测试
