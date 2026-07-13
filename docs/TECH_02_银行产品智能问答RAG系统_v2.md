# 技术文档：银行产品智能问答 RAG 系统

> 对应 PRD：PRD_02 | 版本：v2.0 | 日期：2026-07-08 | 状态：已实施

---

## 一、系统架构（v2.0）

```
┌──────────────────────────────────────────────────────────────┐
│                    用户交互层                                  │
│         Gradio Web UI（三 Tab：问答+溯源+反馈+文档管理）         │
└──────────────────────┬───────────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────────┐
│                    编排层                                      │
│   LangChain Pipeline：                                         │
│   Document Loader → Splitter → Embedder → Retriever            │
│   ┌─────────────────────────────────────────────────────┐    │
│   │  多检索器：                                           │    │
│   │  · Chroma 向量检索（默认）                            │    │
│   │  · BM25 全文检索                                     │    │
│   │  · Ensemble 混合（BM25+Chroma，可配置权重）             │    │
│   │  · 上下文压缩（LLMChainExtractor）                     │    │
│   └─────────────────────────────────────────────────────┘    │
│   Prompt Template → DeepSeek API → 答案 + 来源标注             │
└──────────────────────┬───────────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────────┐
│                   数据层                                       │
│   ┌──────────┐  ┌───────────┐  ┌─────────────────────────┐  │
│   │ 文档存储  │  │ Chroma 向量库│  │ 评估标注数据集           │  │
│   │ (本地目录)│  │ (持久化模式) │  │ (JSON GroundTruth 30条) │  │
│   └──────────┘  └───────────┘  └─────────────────────────┘  │
│                                                                 │
│   ┌──────────────────────────────────────────────────────┐    │
│   │  评估层（v2.0 新增）                                    │    │
│   │  · ragas_eval.py        — 核心效果评估 + F1 + CSV    │    │
│   │  · experiment_runner.py — 分块对比 + 分隔符敏感性     │    │
│   │  · retriever_compare.py — 检索器对比 + topK 分析      │    │
│   └──────────────────────────────────────────────────────┘    │
└──────────────────────────────────────────────────────────────┘
```

---

## 二、技术选型（v2.0）

| 组件 | v1.0 选型 | v2.0 选型 | 变更理由 |
|------|----------|----------|---------|
| 编排框架 | LangChain | LangChain | 不变 |
| **LLM** | Qwen2.5:7b (Ollama 本地) | **DeepSeek-V3 / DeepSeek-R1 (API)** | 消除本地 GPU 依赖，模型能力更强，运维更简单 |
| Embedding | BGE-large-zh-v1.5 | BGE-large-zh-v1.5 | 不变，1024 维，本地部署 |
| 向量库 | Chroma | Chroma | 不变 |
| **检索器** | Chroma 单一检索 | **Chroma + BM25 + Ensemble + 上下文压缩** | 笔记 §5 检索器质量评估体系 |
| 评估 | RAGAS（基本调用） | **RAGAS v2（LangchainLLMWrapper + F1 + topK + 分隔符敏感性）** | 笔记标准化评估方法论 |
| UI | Gradio | Gradio | 不变 |
| 测试 | — | **pytest（114 条，13 类）** | 新增 |
| **文档格式** | PDF/Word | **PDF/Word/Markdown/TXT** | 扩展支持 |

---

## 三、核心技术方案（v2.0）

### 3.1 文档处理 Pipeline

```python
# 核心调用链（src/pipeline.py ingest_pipeline）
from src.loader import load_document, load_all_documents  # 支持 PDF/Word/MD/TXT
from src.splitter import split_documents                   # 4 种策略：128/256/512/semantic
from src.embedder import create_vectorstore, ingest_documents  # BGE → Chroma

# 1. 加载
documents = load_all_documents()  # 批量模式，或 load_document(path) 单文件模式

# 2. 分块（策略可切换）
chunks = split_documents(documents, strategy="256")  # 默认 256，中文适配分隔符

# 3. 向量化入库
vectorstore = create_vectorstore()
ingest_documents(chunks, vectorstore=vectorstore)
```

**异常处理矩阵：**

| 场景 | 行为 | 异常类型 | 日志级别 |
|------|------|---------|---------|
| 有效文档 | 正常加载，返回 Document 列表 | — | INFO |
| 扫描型 PDF（无文字层） | 返回空内容，不崩溃 | — | WARNING |
| 不支持格式（.png/.exe） | 拒绝加载 | UnsupportedFormatError | ERROR |
| 空文件（0 字节） | 返回空列表 | — | INFO |
| 文件不存在 | 拒绝加载 | FileNotFoundError | ERROR |
| 大文件（50 页+） | 正常加载 | — | INFO（含耗时） |

**分块策略对比实验设计：**

| 策略 | chunk_size | overlap | 适用场景 |
|------|-----------|---------|----------|
| 128 | 128 | 20 | 精确检索短句，笔记 §4 F1=0.8773（最优） |
| 256 | 256 | 40 | 平衡方案（默认），笔记 §4 F1=0.8295 |
| 512 | 512 | 50 | 保留更多上下文，笔记 §4 F1=0.8241 |
| Semantic | 自动 | 自动 | 按语义边界切分，依赖 Embedding 质量 |

**分隔符敏感性（笔记 §4 关键发现）：**
- 默认分隔符（`\n\n` → `\n` → `。` → `！` → `？` → `；` → `，` → `.` → `!` → `?` → `;` → `,` → ` ` → ``）：Context Precision 基准
- 调整后分隔符（简化版）：笔记中 Context Precision 从 0.9044 降至 0.3301（降幅 63.5%）
- 本项目的 `experiment_runner.py` 已内置此项测试

### 3.2 多检索器架构（v2.0 新增）

**检索器工厂（src/retriever.py）：**

```python
# 1. Chroma 向量检索器（默认，笔记 §5 FAISS 等价）
retriever = create_chroma_retriever(chroma_store, k=5)

# 2. BM25 全文检索器（笔记 §7.6 第 907 行）
retriever = create_bm25_retriever(documents, k=5)

# 3. Ensemble 混合检索器（笔记 §7.6 第 910 行）
retriever = create_ensemble_retriever(
    chroma_store, documents, weights=[0.5, 0.5], k=5
)

# 4. 上下文压缩检索器（笔记 §7.6 第 915-922 行）
compressor = LLMChainExtractor.from_llm(llm)
retriever = ContextualCompressionRetriever(
    base_compressor=compressor, base_retriever=mix_retriever
)
```

**检索器评估（evaluate/retriever_compare.py，笔记 §5 完整实现）：**

| 评估项 | 内容 | 笔记参考 |
|--------|------|---------|
| 检索器对比 | Chroma / BM25 / Ensemble×3 / 上下文压缩 | §5 表 |
| topK 敏感性 | k ∈ {3, 5, 7, 10, 15} | §5.2 |
| 指标 | RAGAS 4 项 + F1 | §2.5, §7.3 calc_f1() |
| 评估 LLM | DeepSeek API（temperature=0，LangchainLLMWrapper 注入） | §7.2 |

**检索与生成链：**

```
用户问题 → Embedding（BGE）→
    ├── Chroma 向量相似度搜索 + BM25 关键词匹配
    │       └── Ensemble 加权融合（RRF）
    │               └── LLMChainExtractor 提取关键句（可选）
    │                       └── 拼接 Context
    │                               └── Prompt Template
    │                                       └── DeepSeek API
    │                                               └── 答案 + 来源标注 + 置信度
```

### 3.3 LLM 生成方案（v2.0）

**DeepSeek API 集成（OpenAI 兼容协议）：**

```python
# src/generator.py — _create_llm()
from langchain_openai import ChatOpenAI

return ChatOpenAI(
    model="deepseek-chat",             # DeepSeek-V3，或 deepseek-reasoner（R1）
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com/v1",
    temperature=0,                     # 0 = 确定性输出，适合事实型查询
    max_tokens=1024,
)
```

**Prompt 模板设计：**

```
系统 Prompt：
你是一位专业的银行产品知识专家。你的任务是基于提供的银行产品文档信息，准确、清晰地回答用户问题。

请严格遵守以下规则：
1. 仅依据文档回答：只使用下方「相关产品文档」中提供的信息。
   如果文档信息不足以回答问题，请明确回复"根据现有资料无法确定……"，不要猜测。
2. 答案结构清晰：关键信息使用原文数据，不要修改。
3. 对比问题时使用表格呈现。
4. 标注信息来源：答案末尾标注文档名称和页码。
5. 安全提示：贷款/理财类答案添加风险提示。
6. 不做超出范围的分析：不提供投资建议、法律意见或税务咨询。

用户 Prompt：
相关产品文档：
{context}
--
用户问题：{question}
请给出准确的回答：
```

**置信度估算（启发式，与 RAGAS Faithfulness 互补）：**

| 因素 | 权重 |
|------|------|
| 答案非空 + 未含"无法确定" | +0.4 |
| 有引用来源 | +0.2 |
| 来源 ≥ 2 | +0.1 |
| 最高相似度 ≥ 0.7 | +0.2 |
| 最高相似度 ≥ 0.5 | +0.1 |
| 答案字数 50~500 | +0.1 |

### 3.4 评估方案（v2.0 — 笔记标准化）

**RAGAS v2 评估指标（evaluate/ragas_eval.py）：**

| 指标 | 含义 | 计算方式 | 目标 |
|------|------|----------|------|
| Faithfulness | 答案是否忠于上下文 | LLM 分解 answers → 逐条判断是否可被 contexts 支撑 | ≥ 90% |
| Answer Relevancy | 答案是否直接回应问题 | LLM 反向生成问题 → 与原问题 Embedding 相似度 | ≥ 85% |
| Context Precision | 检索文档是否相关（含排名） | Average Precision：逐位置加权，相关文档越靠前分越高 | ≥ 80% |
| Context Recall | 所有相关文档是否被检索 | contexts 覆盖 ground_truth 中信息的比例 | ≥ 80% |
| **F1 分数** | 检索器平衡指标 | F1 = 2×CP×CR / (CP+CR) | ≥ 0.80 |

**QAEvaluator 封装类（笔记 §7.3）：**

```python
# evaluate/ragas_eval.py
class QAEvaluator:
    def __init__(self):
        # 获取 DeepSeek API 客户端 + BGE Embedding 模型
        llm = _create_llm()
        embeddings = create_embedding_model()
        # RAGAS Wrapper（笔记 §7.2 第 477-478 行）
        self.vllm = LangchainLLMWrapper(llm)
        self.vllm_e = LangchainEmbeddingsWrapper(embeddings)

    def generate_answers(self, ground_truth_data):
        # 逐条调用 query_pipeline → 收集 questions/answers/contexts/ground_truths
        ...

    def evaluate(self, questions, answers, contexts_list, ground_truths):
        # 调用 ragas.evaluate() → Faithfulness/Relevancy/Precision/Recall/F1
        return evaluate(
            dataset=dataset,
            llm=self.vllm,          # LangchainLLMWrapper 注入
            embeddings=self.vllm_e, # LangchainEmbeddingsWrapper 注入
            metrics=[...],
            raise_exceptions=False,
        )
```

**Ground Truth 数据集（30 条）：**

| 类型 | 数量 | 示例 |
|------|------|------|
| 事实型 | 10 | "三年期大额存单的年利率是多少？" |
| 条件型 | 8 | "申请小微企业贷款需要满足哪些基本条件？" |
| 对比型 | 7 | "大额存单和普通定期存款有什么区别？" |
| 边界型 | 5 | "大额存单提前支取会有什么损失？" |

---

## 四、数据流

```
┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐
│  PDF    │───▶│ 文档加载 │───▶│  分块   │───▶│ 向量化  │
│  Word   │    │ (PyPDF) │    │(Splitter)│   │ (BGE)  │
│  MD     │    │(Docx2txt)│   │4种策略   │   │        │
│  TXT    │    │(Unstruct)│   │          │   │        │
└─────────┘    └─────────┘    └─────────┘    └────┬────┘
                                                   │
                                              ┌────▼────┐
                                              │  Chroma │
                                              │ 向量库   │
                                              └────┬────┘
                                                   │
┌─────────┐    ┌─────────┐    ┌─────────┐    ┌────▼────────────┐
│ 用户    │───▶│ Embedding│───▶│ 多检索器│───▶│ Prompt 拼接     │
│ 问题    │    │  (BGE)  │    │ (Chroma │    │ {context}+       │
└─────────┘    └─────────┘    │ +BM25   │    │ {question}       │
                              │ +Ensemble)│   └────┬────────────┘
                              └─────────┘        │
                                            ┌────▼────┐
                                            │DeepSeek │
                                            │  API    │
                                            └────┬────┘
                                                 │
┌─────────┐    ┌─────────┐                 ┌────▼────┐
│ 反馈    │◀───│ 答案 +  │◀────────────────│ 后处理   │
│ 收集    │    │ 来源    │                  │ 溯源     │
│(JSONL)  │    │+置信度   │                  │         │
└─────────┘    └─────────┘                  └─────────┘
```

---

## 五、部署架构（v2.0）

```
┌─────────────────────────────────────────────┐
│             用户计算机                        │
│                                               │
│  ┌─────────┐                                 │
│  │ Gradio  │  Browser: http://localhost:7860  │
│  │ Web UI  │                                 │
│  └────┬────┘                                 │
│       │                                       │
│  ┌────▼──────────────────────────────────┐   │
│  │        LangChain 编排层                 │   │
│  │  · loader.py    · splitter.py          │   │
│  │  · embedder.py  · retriever.py         │   │
│  │  · generator.py · pipeline.py          │   │
│  └────┬──────────────────────────────────┘   │
│       │                                       │
│  ┌────▼────┐        ┌──────────────┐         │
│  │ Chroma  │        │ BGE Embedding│         │
│  │ 本地向量库│       │  (本地 CPU)   │         │
│  └─────────┘        └──────────────┘         │
│                                               │
│  ─ ─ ─ ─ ─ ─ ─ ─ ─ 网络边界 ─ ─ ─ ─ ─ ─ ─  │
│       │                                       │
│  ┌────▼──────────────────────────────┐       │
│  │       DeepSeek API（HTTPS）         │       │
│  │  https://api.deepseek.com/v1       │       │
│  │  · deepseek-chat (V3)  通用对话     │       │
│  │  · deepseek-reasoner (R1) 深度推理  │       │
│  └────────────────────────────────────┘       │
└───────────────────────────────────────────────┘
```

**安全边界：**
- 向量库（Chroma）和 Embedding 模型（BGE）完全在本地运行，**数据不出本机**
- 仅将检索到的文本片段（contexts）通过 HTTPS 发送给 DeepSeek API 用于生成答案
- 原始文档文件不离开本机
- API Key 通过环境变量注入，不硬编码

---

## 六、接口定义

### 6.1 问答接口

```
POST /ask (query_pipeline)
Request: {
  "question": "小微企业贷款需要什么条件？",
  "top_k": 5,
  "custom_retriever": null  // v2.0 新增：可选 BaseRetriever 实例
}
Response: {
  "answer": "根据我行小微企业贷款产品规定...",
  "sources": [
    {
      "doc": "小微企业贷款产品介绍.txt",
      "page": "无",
      "text": "小微速贷·科创贷...最高1000万元...",
      "similarity_score": 0.92
    }
  ],
  "confidence": 0.9,
  "response_time_ms": 2340,
  "model": "deepseek-chat"
}
```

### 6.2 文档管理接口

```
POST /upload (ingest_pipeline)
Request: multipart/form-data { file: "product.pdf" }
Response: {
  "status": "ok",
  "files_loaded": 1,
  "chunks": 47,
  "ingestion_time_ms": 8200,
  "strategy": "256"
}

POST /rebuild_index (rebuild_index)
Request: { "splitter": "512", "chunk_size": 512 }
Response: {
  "status": "ok",
  "total_chunks": 1230,
  "strategy": "512",
  "ingestion_time_ms": 15000
}
```

### 6.3 评估接口（v2.0 新增）

```python
# 1. 核心效果评估
from evaluate.ragas_eval import QAEvaluator, load_ground_truth
evaluator = QAEvaluator()
result = evaluator.run_full_evaluation(load_ground_truth())
# → {faithfulness, answer_relevancy, context_precision, context_recall, f1_score}

# 2. 分块策略对比
from evaluate.experiment_runner import run_all_experiments
results = run_all_experiments(include_separator_sensitivity=True)
# → [{"128": F1=0.8773}, {"256": F1=0.8295}, ...]

# 3. 检索器质量评估
from evaluate.retriever_compare import build_retrievers, evaluate_retriever
retrievers = build_retrievers(chunks)
metrics = evaluate_retriever("Chroma 向量检索", retrievers["Chroma 向量检索"], ...)
# → Chroma / BM25 / Ensemble×3 / 上下文压缩 + topK 敏感性
```

---

## 七、测试计划

| 测试类型 | 用例数 | 内容 | 通过标准 |
|---------|--------|------|----------|
| A. 单元测试 — 文档加载 | 8 | PDF/Word/MD 加载、扫描件检测、空文件、格式校验 | 100% 通过 |
| B. 单元测试 — 分块策略 | 10 | 4 种策略、空文本、overlap 验证、metadata 透传 | 100% 通过 |
| C. 单元测试 — Embedding | 6 | 维度=1024、语义相似度、批量编码、Chroma 读写 | 100% 通过 |
| D. 单元测试 — 检索 | 8 | Top-K、相似度分数、空查询、filter、延迟 | 100% 通过 |
| E. 单元测试 — 生成 | 7 | 正常生成、拒绝猜测、来源标注、置信度 | 100% 通过 |
| F. 集成测试 | 12 | 端到端 PDF→问答→溯源、多档混合、连续查询 | 10 条全通过 |
| G. 用户故事验收 | 5 | US-01 ~ US-05 | 全通过 |
| H. RAGAS 效果评估 | 30 | Ground Truth + LangchainLLMWrapper 真实评估 | Faithfulness ≥ 90% |
| I. 分块策略对比 | 4 | 4 种策略量化对比 + F1 排序 | 输出实验报告 |
| J. 性能测试 | 6 | 单次延迟 ≤ 5s、连续 10 次无 OOM、P95 < 8s | 通过 |
| K. 安全合规 | 6 | Prompt Injection、文件白名单、参数校验 | 通过 |
| L. UI 验收 | 7 | 问答交互、来源展示、反馈闭环 | 通过 |
| M. 文档管理 | 5 | 上传、去重、重建索引、参数校验 | 通过 |
| **N. 检索器质量评估（v2.0）** | **6 检索器** | Chroma/BM25/Ensemble×3/压缩 + topK 分析 | **F1 达标** |
| **合计** | **114 + 6 检索器** | — | — |

**运行方式：**
```bash
# 全部单元测试 + 集成测试
pytest tests/ -v

# 核心 RAGAS 评估
python evaluate/ragas_eval.py

# 分块策略对比
python evaluate/experiment_runner.py

# 检索器质量评估
python evaluate/retriever_compare.py
```

---

## 八、目录结构（v2.0）

```
rag-bank-product/
├── README.md                       # 项目说明 + 快速启动指南
├── requirements.txt                # Python 依赖（langchain-openai 替代 langchain-ollama）
├── .gitignore
├── data/
│   ├── documents/                  # 银行产品文档（7 份：存款/贷款/理财/信用卡/外汇/存款保险/住房贷款）
│   └── ground_truth.json           # 30 条评估标注 QA 对（4 种类型）
├── src/
│   ├── config.py                   # 全局配置（DeepSeek API + 4 策略参数 + 路径/安全参数）
│   ├── loader.py                   # 文档加载（PDF/Word/MD/TXT）+ 8 种异常处理
│   ├── splitter.py                 # 4 种分块策略 + 中文适配分隔符 + 语义分块降级
│   ├── embedder.py                 # BGE Embedding（1024 维）+ Chroma 持久化
│   ├── retriever.py                # Top-K 检索 + BM25/Ensemble/Chroma 检索器工厂
│   ├── generator.py                # DeepSeek API（OpenAI 兼容）+ Prompt 模板 + 置信度
│   ├── pipeline.py                 # 编排层（ingest/query/rebuild/feedback）+ custom_retriever
│   └── app.py                      # Gradio UI（三 Tab：问答/文档管理/使用说明）
├── evaluate/
│   ├── ragas_eval.py               # RAGAS v2（QAEvaluator + LangchainLLMWrapper + F1 + CSV）
│   ├── experiment_runner.py        # 分块实验 v2（RAGAS 真实评估 + F1 排序 + 分隔符敏感性）
│   └── retriever_compare.py        # 检索器对比 v2（BM25/Chroma/Ensemble + topK 分析）
├── tests/
│   ├── conftest.py                 # 共享 Fixtures（Document/QA对/临时文件）
│   ├── test_loader.py              # A. 文档加载测试（8 条）
│   ├── test_splitter.py            # B. 分块策略测试（10 条）
│   ├── test_embedder.py            # C. Embedding 测试（6 条）
│   ├── test_retriever_generator.py # D+E. 检索+生成测试（15 条）
│   ├── test_integration.py         # F. 集成测试（12 条）
│   └── test_performance_security.py# J+K. 性能+安全测试（12 条）
├── docs/
│   ├── PRD_02_银行产品智能问答RAG系统_v2.md   # 本文档（产品需求）
│   ├── TECH_02_银行产品智能问答RAG系统_v2.md  # 本文档（技术设计）
│   └── eval_report.md              # 评估报告（笔记对照）
├── chroma_db/                      # Chroma 持久化目录（gitignore）
├── logs/                           # 运行日志
└── screenshots/                    # Demo 截图
```

---

## 九、v1.0 → v2.0 变更清单

| 文件 | 变更类型 | 说明 |
|------|---------|------|
| `src/config.py` | 修改 | ollama_base_url → deepseek_api_key + deepseek_base_url；默认模型 deepseek-chat |
| `src/generator.py` | 重写 | ChatOllama → ChatOpenAI（OpenAI 兼容）；DeepSeek API 客户端 |
| `src/retriever.py` | 新增 | BM25/Ensemble/Chroma 检索器工厂 + 自定义检索接口 |
| `src/pipeline.py` | 修改 | query_pipeline() 增加 custom_retriever 参数 |
| `src/loader.py` | 修改 | 格式校验优先于文件存在性检查 |
| `evaluate/ragas_eval.py` | 重写 | 封装 QAEvaluator + LangchainLLMWrapper 注入 + F1 + CSV |
| `evaluate/experiment_runner.py` | 重写 | 使用 QAEvaluator 替代启发式 + F1 排序 + 分隔符敏感性 |
| `evaluate/retriever_compare.py` | 新增 | BM25/Chroma/Ensemble 对比 + topK 敏感性分析（笔记 §5） |
| `requirements.txt` | 修改 | langchain-ollama → langchain-openai + openai |
| `README.md` | 修改 | 部署说明更新为 DeepSeek API；增加评估命令 |
| `docs/eval_report.md` | 新增 | 对照笔记的完整评估报告 |
| `data/ground_truth.json` | 不变 | 30 条 QA 对 |
| `tests/*.py` | 不变 | 114 条测试用例 |
| `src/app.py` | 修改 | 使用说明更新；入口增加 API 状态检测 |
| `src/splitter.py` | 不变 | 4 策略 + 中文分隔符 |
| `src/embedder.py` | 不变 | BGE + Chroma 持久化 |
