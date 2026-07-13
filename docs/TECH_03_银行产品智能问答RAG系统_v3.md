# 技术文档：银行产品智能问答 RAG 系统

> 对应 PRD：PRD_03 | 版本：v3.0 | 日期：2026-07-14 | 状态：已实施

---

## 一、系统架构（v3.0）

```
┌──────────────────────────────────────────────────────────────────┐
│                    用户交互层                                      │
│         Gradio Web UI（三 Tab：问答+溯源+反馈+文档管理）             │
└──────────────────────┬───────────────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────────────┐
│                    编排层                                          │
│   LangChain Pipeline：                                             │
│                                                                     │
│   ┌─────────────────────────────────────────────────────────┐    │
│   │  单轮模式                      多轮模式（v3.0）           │    │
│   │  query_pipeline()              conversation_query_pipeline()│  │
│   │  ├─ retrieve                   ├─ retrieve（仅当前问题）     │  │
│   │  ├─ generate                   ├─ ConversationManager       │  │
│   │  └─ return answer              │     .get_history()          │  │
│   │                                ├─ generate_with_history()   │  │
│   │                                ├─ ConversationManager       │  │
│   │                                │     .add_turn()             │  │
│   │                                └─ return answer + session    │  │
│   └─────────────────────────────────────────────────────────┘    │
│                                                                     │
│   ┌─────────────────────────────────────────────────────────┐    │
│   │  LoRA 微调（v3.0）                                       │    │
│   │  train/prepare_data.py → BankingPairDataset               │    │
│   │  train/train_embedding_lora.py → ContrastiveLoss + AdamW │    │
│   │  输出 → train/output/checkpoint-best/                     │    │
│   └─────────────────────────────────────────────────────────┘    │
└──────────────────────┬───────────────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────────────┐
│                   数据层                                           │
│   ┌──────────┐  ┌───────────┐  ┌───────────────────┐             │
│   │ 文档存储  │  │ Chroma DB │  │ Ground Truth 30条 │             │
│   └──────────┘  └───────────┘  └───────────────────┘             │
│   ┌──────────────┐  ┌──────────────────────────────────┐        │
│   │ 会话持久化    │  │ 评估层（3 脚本 + QAEvaluator）    │        │
│   │ data/sessions│  │ ragas_eval / experiment / retriever│       │
│   │ (v3.0 新增)  │  └──────────────────────────────────┘        │
│   └──────────────┘                                                │
│                                                                     │
│   ┌──────────────────────────────────────────────────────────┐   │
│   │  硬件加速层（v3.0 新增）                                    │   │
│   │  get_device() → CUDA/MPS/CPU 自动检测                      │   │
│   │  get_torch_dtype() → fp16/bf16/fp32 混合精度              │   │
│   │  GPU 显存管理（config.gpu_memory_fraction）                │   │
│   └──────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────┘
```

---

## 二、技术选型（v3.0）

| 组件 | v2.0 | v3.0 | 变更理由 |
|------|------|------|---------|
| 编排框架 | LangChain | LangChain | 不变 |
| LLM | DeepSeek-V3 / R1 (API) | DeepSeek-V3 / R1 (API) | 不变 |
| Embedding | BGE-large-zh-v1.5 | BGE-large-zh-v1.5 **+ LoRA 微调** | 银行术语领域适配 |
| 向量库 | Chroma | Chroma | 不变 |
| 检索器 | Chroma + BM25 + Ensemble | Chroma + BM25 + Ensemble | 不变 |
| 评估 | RAGAS v2 | RAGAS v2 | 不变 |
| UI | Gradio | Gradio | 不变 |
| **多轮对话** | — | **ConversationManager** | PRD US-06 需求 |
| **微调框架** | — | **PEFT + LoRA + PyTorch** | PRD US-07 需求 |
| **硬件加速** | — | **CUDA/MPS 自动检测 + 混合精度** | 支撑本地训练和推理 |
| **会话存储** | — | **JSON 文件持久化** | 服务重启不丢失对话历史 |

---

## 三、核心技术方案（v3.0）

### 3.1 多轮对话引擎

**会话状态模型：**

```
Session (session_id, created_at, metadata)
  └── Turn[]
        ├── question, answer
        ├── sources (溯源引用)
        ├── confidence
        └── timestamp
```

**对话历史注入策略：** 历史对话注入 System Prompt，通过 LangChain Message 列表传递给 LLM。注入格式为"用户: [历史问题] / 助手: [历史回答摘要]"。

**历史不参与检索的决策：** 这是一个关键的架构决策。多轮对话中的历史上下文会影响 LLM 理解用户意图（解析"它"指什么），但不应污染检索信号。如果用户问"利率呢"，将整个对话历史作为检索 query 会导致向量检索命中大量无关内容（因为历史中可能混合了贷款、理财、信用卡等多种产品话题）。正确做法是：将"利率呢"结合历史推理出"大额存单利率"，使用推理后的独立 query 进行检索。

**当前实现：** `conversation_query_pipeline()` 中检索步骤使用原始 question（不做 query rewriting），历史仅注入 LLM 生成的 System Prompt。DeepSeek-V3 能力足够从上下文推理意图，无需在检索层面做额外处理。如果后续发现检索精度不够，可以在检索前增加一个轻量 LLM 调用做 query rewriting。

**Token 感知裁剪：**

| 机制 | 参数 | 说明 |
|------|------|------|
| 轮次限制 | max_conversation_rounds=10 | 超出后 FIFO 裁剪 |
| Token 限制 | max_context_tokens=4000 | 预留空间给检索上下文 |
| 历史压缩（可选） | enable_context_compression=False | 启用后超出的旧对话被 LLM 摘要替换 |

**会话持久化：** JSON 文件存储（`data/sessions/{session_id}.json`），启动时自动加载到内存缓存。活跃会话在内存中，不活跃会话仅在磁盘。

### 3.2 LoRA Embedding 微调

**微调目标：** 增强 BGE 模型对银行金融术语的语义理解。"利随本清""行内转让""容时还款""LPR 基准""存款保险"等术语在通用中文 BGE 中可能有语义偏移。

**为什么选择 LoRA 而非 Full Fine-tuning：**
- 全量微调 BGE-large（326M 参数）需要 ~2.6GB 显存存梯度。LoRA（rank=8）仅需 ~0.1% 参数，训练显存 <4GB（消费级 GPU 可用）
- LoRA 适配器权重仅 ~几 MB，便于版本管理和分发
- 推理时可 merge_and_unload 合并 LoRA 权重到基础模型，零额外延迟

**训练数据构建：**

| 来源 | 类型 | 数量 | label |
|------|------|------|-------|
| Ground Truth QA 对 | 正例 | ~30 条 | 1.0 |
| 同文档相邻 chunk | 正例 | 取决于文档量 | 1.0 |
| 跨文档随机配对 | 负例 | 与正例持平 | 0.0 |

**损失函数：** 基于余弦相似度的 Margin Ranking Loss。

```
Loss = max(0, margin - cos_sim(query, pos_doc) + cos_sim(query, neg_doc))
    + (正例惩罚) labels * (1 - cos_sim)
    + (负例惩罚) (1-labels) * max(0, cos_sim - margin)
```

**训练超参：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| lora_r | 8 | LoRA 秩 |
| lora_alpha | 16 | 缩放因子 |
| lora_dropout | 0.1 | Dropout 率 |
| lora_learning_rate | 2e-4 | AdamW 学习率 |
| lora_num_epochs | 3 | 训练轮数 |
| lora_batch_size | 8 | 批次大小 |
| torch_dtype | fp16 | 混合精度训练 |

### 3.3 Prompt 模板（v3.0 多轮版本）

```
系统 Prompt：
你是一位专业的银行产品知识专家。
[规则 1-6...]

对话历史:
[第1轮] 用户: 三年期大额存单利率是多少？
[第1轮] 助手: 根据产品说明书，三年期大额存单年利率为 2.00%...
[第2轮] 用户: 它能提前支取吗？
[第2轮] 助手: 可以提前支取，但按活期利率计息...
--
请结合以上对话历史理解用户的追问意图。用户可能使用代词（如"它"、"这个"）指代之前提到过的产品，请根据对话上下文正确解析。

用户 Prompt：
相关产品文档：
[检索到的 Top-K 上下文]
--
用户问题：起存金额呢？
请给出准确的回答：
```

### 3.4 评估方案（v3.0 — 四指标 + F1 + 多轮评估）

**核心 RAGAS 指标不变（继承 v2.0）：** Faithfulness / Answer Relevancy / Context Precision / Context Recall / F1

**v3.0 新增多轮评估维度：**

| 评估项 | 方法 | 目标 |
|--------|------|------|
| 代词指代准确率 | 5 场景 × 3 轮对话，人工评判第 3 轮答案是否正确关联第 1 轮的产品 | ≥ 80% |
| 历史注入延迟开销 | 对比 query_pipeline vs conversation_query_pipeline 的端到端延迟 | 额外 < 500ms |
| LoRA 语义提升 | 对比微调前后 BGE 对 20 个银行术语对的余弦相似度 | 均值提升 ≥ 5% |

---

## 四、目录结构（v3.0）

```
rag-bank-product/
├── README.md                       # 项目说明 + 快速开始 + v3.0 新功能
├── requirements.txt                # Python 依赖（peft/accelerate/bitsandbytes）
├── .env.example                    # 环境变量模板
├── .gitignore                      # 排除向量库/日志/LoRA权重/会话数据
├── LICENSE                         # MIT
├── setup_github.sh                 # Git 初始化 + 推送脚本
│
├── data/
│   ├── documents/                  # 银行产品文档（7 份示例 .md/.txt）
│   │   └── README.md
│   ├── ground_truth.json           # 30 条 Ground Truth QA 对
│   ├── feedback.json               # 用户反馈记录（运行时生成）
│   └── sessions/                   # 会话持久化（v3.0，运行时生成）
│
├── src/                            # 核心代码（11 个模块）
│   ├── config.py                   # 全局配置（DeepSeek/LoRA/对话/硬件 50+ 参数）
│   ├── loader.py                   # 文档加载（4 种格式，8 种异常处理）
│   ├── splitter.py                 # 分块策略（4 种 + 中文分隔符 + 语义降级）
│   ├── embedder.py                 # BGE Embedding（1024 维）+ Chroma 持久化
│   ├── retriever.py                # Chroma + BM25 + Ensemble 检索器工厂
│   ├── generator.py                # DeepSeek API + 单轮/多轮 Prompt 模板
│   ├── pipeline.py                 # 编排层（4 个入口：ingest/query/conversation/rebuild）
│   ├── conversation.py             # 多轮对话管理器（v3.0 新增）
│   ├── trainer.py                  # PyTorch + LoRA 训练封装（v3.0 新增）
│   └── app.py                      # Gradio Web UI（三 Tab）
│
├── evaluate/                       # 评估脚本（3 个）
│   ├── ragas_eval.py               # RAGAS v2（QAEvaluator + LLMWrapper + F1 + CSV）
│   ├── experiment_runner.py        # 分块实验（RAGAS 真实评估 + F1 + 分隔符敏感性）
│   └── retriever_compare.py        # 检索器对比（BM25/Chroma/Ensemble + topK）
│
├── train/                          # LoRA 微调模块（v3.0 新增）
│   ├── prepare_data.py             # 微调数据生成
│   ├── train_embedding_lora.py     # Embedding LoRA 微调主脚本
│   └── data/README.md
│
├── tests/                          # 测试（7 文件，114 条）
│   ├── conftest.py
│   ├── test_loader.py / test_splitter.py / test_embedder.py
│   ├── test_retriever_generator.py / test_integration.py
│   └── test_performance_security.py
│
└── docs/                           # 文档（5 份）
    ├── PRD_03_..._v3.md             # 产品需求文档 v3.0
    ├── TECH_03_..._v3.md            # 本文档
    ├── eval_report.md               # 评估报告（笔记对照）
    ├── INTERVIEW_...面试阐述.md     # 面试阐述文章（5000 字）
    └── RESUME_项目简历.md           # 简历格式
```

---

## 五、三种检索器架构对比

| 维度 | Chroma 向量检索 | BM25 全文检索 | Ensemble 混合 |
|------|----------------|--------------|--------------|
| 原理 | 余弦相似度（语义） | 词频-逆文档频率（关键词） | RRG 加权融合 |
| 适用场景 | 语义相近的查询 | 精确数字/关键词命中 | 综合场景 |
| 优点 | 理解"三年期"和"36个月"同义 | 精确匹配"利率 2.00%" | 互补优势 |
| 缺点 | 对数字/专有名词不敏感 | 不处理同义词 | 延迟略高 |
| 已实现 | ✅ | ✅ v2.0 | ✅ v2.0 |

---

## 六、v2.0 → v3.0 新增文件清单

| 文件 | 功能 | 行数 |
|------|------|------|
| `src/conversation.py` | ConversationManager 类 — Session/Turn 模型、会话 CRUD、对话历史格式化、Token 感知裁剪、JSON 持久化 | ~380 |
| `src/trainer.py` | PyTorch 设备管理（CUDA/MPS/CPU）、LoRA 配置工厂、BankingPairDataset、ContrastiveLoss、训练循环、检查点保存/加载 | ~370 |
| `train/prepare_data.py` | 从 Ground Truth + 文档块生成正负例训练数据 | ~160 |
| `train/train_embedding_lora.py` | 完整 LoRA 微调脚本（加载 BGE → 注入 LoRA → 数据加载 → 训练 → 保存） | ~130 |

| 文件 | 变更内容 |
|------|---------|
| `src/config.py` | +20 个参数：对话参数（3）+ LoRA 参数（10）+ 硬件参数（2）+ 路径配置（3） |
| `src/generator.py` | +`generate_answer_with_history()` 多轮生成函数 + 历史 Prompt 模板 |
| `src/pipeline.py` | +`conversation_query_pipeline()` 多轮问答 Pipeline |
| `requirements.txt` | +peft / accelerate / bitsandbytes / transformers |
| `README.md` | +v3.0 技术栈 / LoRA 微调命令 / 多轮对话示例 |
| `.gitignore` | +train/output/ / train/data/*.jsonl / data/sessions/ |

---

## 七、部署说明

### 环境变量

```bash
# 必需
export DEEPSEEK_API_KEY=sk-xxxxxxxx

# 可选 — LoRA 微调
export RAG_EMBED_MODEL=BAAI/bge-large-zh-v1.5    # 基础模型
export RAG_LLM_MODEL=deepseek-chat                # 或 deepseek-reasoner

# 可选 — PyTorch
export RAG_TORCH_DTYPE=fp16     # fp16 | bf16 | fp32
export RAG_EMBED_DEVICE=cuda    # cpu | cuda | mps
```

### 快速启动

```bash
pip install -r requirements.txt --break-system-packages

# 入库示例文档
python -c "from src.pipeline import ingest_pipeline; ingest_pipeline()"

# 启动 Web UI
python src/app.py  # → http://localhost:7860

# LoRA 微调
python -m train.prepare_data
python -m train.train_embedding_lora

# 评估
python evaluate/ragas_eval.py
python evaluate/retriever_compare.py
```
