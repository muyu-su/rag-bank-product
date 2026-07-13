# 银行产品智能问答 RAG 系统 — 从 0 到 2.0，以及那些面试官会追问的技术细节

> 如果面试中要阐述这个项目，以下是我会讲述的三个角度：项目本身、迭代演进、以及深水区的技术问题。

---

## 角度一：项目本身 — 解决什么问题，怎么解决的

### 为什么选这个场景

银行客服中心每天接到大量产品咨询电话。一个客服平均处理一通电话要 8 分钟，其中 5 分钟花在信息查询上——在 OA、邮件、共享盘、制度平台之间来回切换，翻 PDF 找条款。更糟的是，旧版产品说明书上的利率可能已经过时，客服不知道该以哪个口径为准。

这个场景的痛点是典型的"非结构化数据 + 分散存储 + 缺乏语义检索能力"。传统关键词搜索无法理解"三年期大额存单"和"36 个月定期大额存款凭证"指向同一个产品。RAG 天然适合这里——把文档向量化，让用户用自然语言提问，用语义检索找到相关段落，再由 LLM 融合生成答案。

### 技术架构

系统分四层。最上面是 Gradio Web UI，三 Tab：问答、文档管理、使用说明。中间是 LangChain 编排层，串联加载→分块→向量化→检索→生成。数据层是 Chroma 向量库加 BGE-large-zh-v1.5 Embedding 模型，全部本地运行。评估层是 v2.0 新增的，下面会细说。

核心 Pipeline 很简单：用户上传 PDF 或 Word → PyPDF/Docx2txt 按页加载 → RecursiveCharacterTextSplitter 分块 → BGE Embedding 编码 → 写入 Chroma。问答时，用户问题 → Embedding → Chroma 相似度检索 Top-K → 拼接 Prompt → DeepSeek API 生成 → 返回答案加来源标注。

### 和通用 RAG 的区别

这个项目不是跑通就完事的 Demo。它的测试覆盖了 13 个类别 114 条用例，从文档加载的 8 种异常场景（扫描件检测、空文件、不支持格式），到分块策略的 4 种对比实验，到 Prompt Injection 安全测试。评估体系直接对齐 RAGAS 标准化方法论，使用 DeepSeek API 作为评估 LLM 来计算 Faithfulness（忠实度）、Context Precision（上下文精确度，使用 Average Precision 加权算法）、Answer Relevancy（答案相关性）、Context Recall（上下文召回率）和 F1 分数。

---

## 角度二：v1.0 → v2.0 — 每一次迭代背后的技术决策

### 变更一：Ollama 本地部署 → DeepSeek API

这是最大的一次架构变更。v1.0 使用 Ollama 本地运行 Qwen2.5:7b，好处是数据不出本机、零 API 成本，但有几个痛点：

**为什么换？** 2025-2026 年的研究数据很明确——在 RAG Pipeline 中，超过 80% 的端到端延迟来自 LLM 生成步骤，而非 Embedding 或向量检索。Ollama 设计目标是单用户交互式使用，并发能力弱。有 benchmark 显示，Ollama 在 P99 延迟可达 12 秒以上，而 DeepSeek API 的 P99 约 1.8 秒且几乎不随负载增长。对于客服场景，每多等一秒客户体验就恶化一分。

**但代价呢？** 这是一个需要权衡的决策。向量库（Chroma）和 Embedding 模型（BGE）仍然在本地运行——这意味着原始文档数据不离开本机。只有检索到的文本片段通过 HTTPS 发送给 DeepSeek API 用于生成答案。这是"Embedding 本地 + LLM 云端"的混合架构模式，在 2025-2026 年的 RAG 部署实践中越来越常见。如果未来日均查询量增长到 API 成本超过自建 GPU 集群的拐点，架构也预留了迁移路径——代码中 `custom_retriever` 参数允许注入任意检索器，`pipeline.py` 的接口设计使替换 LLM 后端只需修改 `generator.py` 一个文件。

### 变更二：单一 Chroma 检索器 → 多检索器架构

v1.0 只用 Chroma 向量检索。问题是：什么情况下向量检索不够？

向量检索擅长语义相似度——"三年期大额存单"和"36 个月定期大额存款凭证"在你 Embedding 模型足够好的时候，余弦相似度能达到 0.85+。但银行产品文档里有大量精确数字——利率 2.00%、起存 20 万元、期限 30 年。语义检索对这些数字不敏感——"2.00%"和"2.10%"在向量空间里可能非常接近，但对客户来说差之毫厘谬以千里。

这就是为什么需要 BM25。BM25 是经典的词频-逆文档频率算法，对精确关键词匹配天然敏感。当用户问"三年期大额存单利率是多少"，BM25 能精准命中"2.00%"这个数字出现的段落。v2.0 增加的不是花活，而是让向量检索和全文检索互补——Ensemble 混合检索器用加权融合二者的结果。笔记中的实验数据也证实了这一点：BM25 + 向量检索的混合方案在特定场景下可以优于单一方案。

### 变更三：评估框架从"能用"到"可信"

这是最容易被忽视但最重要的一次变更。v1.0 的 `ragas_eval.py` 调用 `ragas.evaluate()` 时没有传入 `LangchainLLMWrapper`——这意味着 RAGAS 在内部尝试使用默认模型来评估 Faithfulness 和 Answer Relevancy，如果默认模型不可用（DeepSeek API 场景下大概率如此），就触发 `_fallback_evaluation()` 降级路径。

降级路径做了什么？它用启发式规则替代了 LLM 判定:"答案非空且不包含'无法确定'→ Faithfulness=0.8""有检索结果→ Context Precision=0.8"。这是完全不科学的。Faithfulness 的定义是"LLM 生成的答案是否完全基于检索到的上下文，有没有编造信息"——这必须由 LLM 将答案分解为 atomic claims，然后逐条判断每个 claim 是否可被 context 支撑。检查"答案是否非空"跟检查"有没有编造数据"是两回事。

v2.0 的修复对齐了 RAGAS 标准化方法论：注入 `LangchainLLMWrapper(llm)` 和 `LangchainEmbeddingsWrapper(embeddings)`，添加 `raise_exceptions=False`，封装 `QAEvaluator` 类将 `generate_answers()` 和 `evaluate()` 分离。同时增加了笔记中明确要求的 F1 分数计算（`F1 = 2×CP×CR/(CP+CR)`）、topK 敏感性分析和分隔符敏感性测试。

这个变更的教训是：**评估代码和业务代码一样需要审查**。一个"看起来能跑"的评估脚本，产生的结果可能完全不具备参考意义。

---

## 角度三：深水区 — 那些面试官可能会追问的技术问题

### 问题一：你们的分块策略选 256，但我看 2025 年的研究说 Adaptive Chunking 效果最好，为什么不用？

这是一个很好的问题。确实，2025 年 11 月发表在 *Bioengineering* 上的一项临床研究直接对比了四种策略在同一 RAG Pipeline 上的表现：Adaptive Chunking 的准确率达到 87%（vs. Fixed-Token 的 50%），F1 达到 0.64（vs. 0.24）。另外，基于 Kamradt 方法的 Growing Window Semantic Chunking 在 *Knowledge-Based Systems* 上的研究也显示约 4% 的答案质量提升。

但是我们项目当前选择了固定长度的 RecursiveCharacterTextSplitter（128/256/512），原因有三：

第一，**成本与收益的平衡**。Adaptive Chunking 需要 Embedding 计算每个句子之间的余弦相似度来决定分块边界，然后配合变长窗口和回溯机制。在 2000+ 条数据字典的场景下，这引入的计算开销不一定值得——特别是我们的分块实验框架（`experiment_runner.py`）已经内置了 F1 分数对比和分隔符敏感性测试，可以用数据而非假设来做决策。

第二，**分隔符敏感性的发现被低估了**。笔记中的实验数据很清楚：使用默认分隔符（`\n\n` → `\n` → `。` → ...）时 Context Precision=0.9044，而使用调整后的简化分隔符时 Context Precision 降到 0.3301——降幅 63.5%。这意味着**分隔符的选择对检索质量的影响可能比 chunk_size 本身更大**。我们的 `experiment_runner.py` 已经内置了此项测试。

第三，**分块策略是实验选择的结果，不是架构假设**。系统从设计上就支持通过配置文件切换策略，且 `experiment_runner.py` 提供了 4 种策略的量化对比框架。如果 Adaptive Chunking 在我们自己的数据集上确实表现更好，切换到它只需要修改配置——不需要改动任何 Pipeline 代码。

### 问题二：你们的评估体系已经很完整了，但 RAGAS 的 Faithfulness 真能检测出 LLM 的幻觉吗？

这是一个"看起来完整，但水很深"的问题。2026 年 RAG 评估领域的一个重要共识是：**answer-level 的 Faithfulness 评分会掩盖真实的幻觉率**。

具体来说，假设一个回答包含 5 个 claim，其中 1 个完全是被编造的，RAGAS 的 answer-level Faithfulness 可能仍然给出 0.8 分。Dashboard 上显示 0.92 的整体 Faithfulness，但实际每个回答的幻觉概率是 18%。这种"平均掩盖"效应是导致"指标好看但用户投诉不断"的根源。

更深层的问题是 **Cherry-Picking from Context**：模型从检索到的上下文中挑选一个支持自己想法的 chunk，却忽略了同一个检索结果中另一个矛盾的 chunk。Faithfulness 评分只看"模型引用的 chunk 是否支持答案"，不看"模型忽略的 chunk 是否与答案矛盾"。结果是 Faithfulness 通过，答案却是错的。

还有 **Omitted Qualifiers** 问题：上下文说"covers MRI **with prior auth**"，模型生成"covers MRI"。这 technically 是 entailed（上下文确实说了覆盖 MRI），但省略了关键的限定条件，对用户决策的误导性是实实在在的。

我们的应对策略是分层防御：第一层是用 Faithfulness + Context Precision + Context Recall + F1 的四指标框架确保基本的检索和生成质量；第二层是在 Prompt Template 中明确要求"仅依据文档回答，不要猜测"，这能减少（但不能消除）编造行为；第三层是 `_estimate_confidence()` 启发式置信度估算——虽然不能替代 LLM 级别的幻觉检测，但它给了用户一个快速判断答案可靠性的参考信号。

要彻底解决这个问题，业界的方向是 **claim-level faithfulness**：将每个回答拆解为原子 claim，逐条用 NLI（自然语言推理）判断是否可被 context 支撑，然后报告 per-claim 幻觉率而非 per-response 平均值。这是 v3.0 的演进方向。

### 问题三：你们从 Ollama 换成 DeepSeek API，数据安全怎么保证？

这是银行金融场景的核心关切。我们的架构是混合模式：

**留在本地的部分：** 原始文档 PDF/Word 存储在 `data/documents/`，向量库 Chroma 数据存储在 `chroma_db/`，Embedding 模型 BGE 在本地 CPU/GPU 运行。这些数据从不离开用户计算机。

**发送到云端的部分：** 只有检索到的文本片段（contexts）通过 HTTPS 发送给 DeepSeek API。这里的权衡是：发送的数据量很小（Top-5 个 chunk，每个几百字），敏感度取决于原始文档本身的内容。

如果这个项目要进入真正的银行生产环境（而非当前的 Demo/MVP 阶段），有几个合规路径：

- **路径一（渐进式）：** 使用 DeepSeek API 进行 MVP 验证和效果评估，数据使用脱敏后的公开产品文档。验证完成后，如果日均查询量达到 50M+ tokens/月，自建 GPU 集群部署 DeepSeek 全量模型，实现完全私有化。
- **路径二（混合路由）：** 高频、低敏感度的产品信息查询走 API（速度快），涉及客户案例或内部未公开产品的查询路由到本地部署的小模型（安全优先）。
- **路径三（推理引擎优化）：** 如果选择自建，使用 vLLM 或 SGLang 作为推理引擎——SGLang 的 RadixAttention 前缀缓存技术对 RAG 工作负载有显著优化，能实现 30-60% 的有效吞吐量提升。

最终，这是一个**成本-延迟-安全三者的三角权衡**。我们的架构设计预留了这三个方向的迁移能力：LLM 后端（`generator.py`）、检索器（`retriever.py`）、Embedding 模型（`embedder.py`）都可以独立替换，不需要改动 Pipeline 和 UI 层。

### 问题四：你们 Ground Truth 只有 30 条，够吗？

30 条对于当前 MVP 阶段是足够的——笔记中 RAGAS 官方的医疗数据集也只有 10 条示例。但走向生产确实需要扩展。

更关键的问题是 **Ground Truth 的质量，而非数量**。一个容易被忽视的事实是：RAGAS 的 Context Recall 指标要求 Ground Truth 中包含"所有应该检索到的信息"。如果人工标注的 Ground Truth 不够完整或存在偏差，Context Recall 分数就是失真的。在我们的项目中，30 条 Ground Truth 覆盖了 4 种问题类型（事实型/条件型/对比型/边界型），且每条的 `ground_truth_answer` 都标注了 `relevant_keywords` 用于辅助 Context Recall 计算——这是对质量的基本保证。

扩展策略是：将评估过程中发现的高质量问答对持续纳入 Ground Truth 集合（类似 continuous eval 的思路），同时在分块策略实验中引入 **synthetic data generation**——让 LLM 基于已入库的文档自动生成问答对，再由业务专家审核和修正。

### 问题五：你们的 F1 分数是检索器指标，但 RAG 最终的评估标准是"答案对不对"。这两者怎么统一？

Context Precision 和 Context Recall 的 F1 分数是**必要条件，但不是充分条件**。一个检索器可以 F1=1.0（所有相关文档都被准确检索到），但 LLM 生成步骤仍可能产生幻觉（Faithfulness <0.5）。反过来，检索质量差但 LLM 碰巧猜对了答案——这在标准评估指标下是检验不出来的。

我们的统一策略是**四指标联合评估**：

- **F1**（检索层）= 确保检索器本身的质量基线。它回答的问题是："如果答案错了，是检索没找到相关信息，还是找到了但 LLM 没用对？"
- **Faithfulness**（生成层）= 确保 LLM 没有编造。它回答的问题是："LLM 生成的每一句话，能不能在上下文中找到支撑？"
- **Answer Relevancy**（生成层）= 确保 LLM 没有跑题。它回答的问题是："回答是否直接回应了用户的问题？"
- **Context Recall**（检索层）= 确保关键信息没有被遗漏。它回答的问题是："Ground Truth 里应该覆盖的信息，上下文中都有吗？"

四者一起看，才能真正定位问题出在检索还是生成。F1 低 → 换检索器或调分块策略；Faithfulness 低 → 优化 Prompt 或换个幻觉控制更好的模型；Answer Relevancy 低 → 可能上下文噪音太多，需要精炼 Prompt 模板。

---

## 写在最后

如果面试官只有 5 分钟听我讲这个项目，我会说三句话：

第一句：这是一个银行产品 RAG 问答系统，解决的是客服查产品文档效率低、口径不一致的问题。技术栈是 LangChain + BGE + Chroma + DeepSeek API + RAGAS 评估。

第二句：v1.0 到 v2.0 的每一次变更——Ollama 换 DeepSeek、单一检索器扩展到多检索器、评估框架从能用到可信——都是有明确技术依据和数据支撑的，不是拍脑袋。

第三句：RAG 看起来简单（加载→分块→向量化→检索→生成），但真正做深了会发现，**评估体系的可信度**、**检索器的选择逻辑**、**分块策略的科学性**、**模型幻觉的深层检测**——这些才是拉开差距的地方。这个项目目前处于 MVP 验证通过、评估体系完备的阶段，下一步是生产化的三选一（成本优化/延迟优化/安全合规）。

---

> **项目相关文档**
> - PRD v2.0：[PRD_02_银行产品智能问答RAG系统_v2.md](computer://D:\0-claude project\project\rag-bank-product\docs\PRD_02_银行产品智能问答RAG系统_v2.md)
> - 技术设计 v2.0：[TECH_02_银行产品智能问答RAG系统_v2.md](computer://D:\0-claude project\project\rag-bank-product\docs\TECH_02_银行产品智能问答RAG系统_v2.md)
> - 评估报告：[eval_report.md](computer://D:\0-claude project\project\rag-bank-product\docs\eval_report.md)
> - 完整代码：[rag-bank-product/](computer://D:\0-claude project\project\rag-bank-product)

> **参考来源**
> - [Evaluating RAG Faithfulness: A 2026 Deep Dive](https://futureagi.com/blog/evaluating-rag-faithfulness-deep-dive-2026/)
> - [RAG Evaluation: Metrics, Tools, and the Context Gap (2026)](https://atlan.com/know/how-to-evaluate-rag-systems-explained/)
> - [Optimising retrieval performance in RAG systems: A new growing window semantic chunking strategy](https://www.sciencedirect.com/science/article/pii/S0950705125019343)
> - [Comparative Evaluation of Advanced Chunking for RAG in LLMs for Clinical Decision Support](https://www.mdpi.com/2306-5354/12/11/1194)
> - [SAGE: A Framework of Precise Retrieval for RAG](https://ieeexplore.ieee.org/document/11112897)
> - [DeepSeek R1本地化部署与RAG工作流全解析](https://developer.baidu.com/article/detail.html?id=3723166)
> - [Self-Hosting LLMs: Complete Guide (2026)](https://codersera.com/blog/self-hosting-llms-complete-guide-2026/)
> - [RAG Evaluation for Production AI | LayerLens](https://layerlens.ai/blog/rag-evaluation-framework-for-production-ai-systems)
