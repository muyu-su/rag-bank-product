"""
=============================================================================
银行产品智能问答 RAG 系统 — 全局配置模块
=============================================================================

集中管理所有可配置参数，包括：
- 模型选择（Embedding / LLM）
- 分块策略参数（chunk_size / overlap）
- 检索参数（top_k / 相似度阈值）
- 路径配置（数据目录 / 向量库持久化目录 / 评估数据）
- 日志配置

使用方式：
    from src.config import config
    print(config.embedding_model_name)
    print(config.get_chunk_params("256"))

参考文档：TECH_01 §二 技术选型
"""

import os
import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

# ── 项目根目录（rag-bank-product/）─────────────────────────────────────────
# 所有路径都相对于此目录解析
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ── 日志配置 ────────────────────────────────────────────────────────────────
def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """
    统一日志配置：同时输出到控制台和文件。
    日志文件路径：{PROJECT_ROOT}/logs/rag_system.log
    """
    log_dir = os.path.join(PROJECT_ROOT, "logs")
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger("rag_bank_product")
    logger.setLevel(level)

    # 避免重复添加 handler
    if not logger.handlers:
        fmt = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # 控制台 handler
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        logger.addHandler(console)

        # 文件 handler
        file_handler = logging.FileHandler(
            os.path.join(log_dir, "rag_system.log"), encoding="utf-8"
        )
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger


logger = setup_logging()


# ── 全局配置数据类 ──────────────────────────────────────────────────────────
@dataclass
class Config:
    """
    RAG 系统全局配置。

    所有字段均可通过环境变量覆盖（如 `export RAG_EMBED_MODEL=xxx`），
    方便在不同环境间切换而无需修改代码。
    """

    # === 模型配置 ===
    # Embedding 模型：BGE-large-zh-v1.5，中文语义检索 Benchmark 靠前，本地部署免费
    embedding_model_name: str = field(
        default_factory=lambda: os.environ.get(
            "RAG_EMBED_MODEL", "BAAI/bge-large-zh-v1.5"
        )
    )
    # Embedding 设备：优先 CUDA，其次 CPU
    embedding_device: str = field(
        default_factory=lambda: os.environ.get("RAG_EMBED_DEVICE", "cpu")
    )

    # DeepSeek API 配置（OpenAI 兼容协议）
    # API Key 通过环境变量 DEEPSEEK_API_KEY 注入，切勿硬编码
    deepseek_api_key: str = field(
        default_factory=lambda: os.environ.get("DEEPSEEK_API_KEY", "")
    )
    # DeepSeek 官方 API 地址（兼容 OpenAI SDK）
    deepseek_base_url: str = field(
        default_factory=lambda: os.environ.get(
            "DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"
        )
    )
    # LLM 模型：deepseek-chat（V3，通用对话）/ deepseek-reasoner（R1，深度推理）
    llm_model_name: str = field(
        default_factory=lambda: os.environ.get(
            "RAG_LLM_MODEL", "deepseek-chat"
        )
    )

    # === 路径配置 ===
    # 原始文档目录
    documents_dir: str = field(
        default_factory=lambda: os.path.join(PROJECT_ROOT, "data", "documents")
    )
    # Chroma 向量库持久化目录
    chroma_persist_dir: str = field(
        default_factory=lambda: os.path.join(PROJECT_ROOT, "chroma_db")
    )
    # Ground Truth 评估数据
    ground_truth_path: str = field(
        default_factory=lambda: os.path.join(PROJECT_ROOT, "data", "ground_truth.json")
    )
    # 反馈记录路径
    feedback_path: str = field(
        default_factory=lambda: os.path.join(PROJECT_ROOT, "data", "feedback.json")
    )

    # === 分块策略参数 ===
    # 4 种预设策略及其参数。chunk_size 对中文含义为"字符数"
    chunk_strategies: Dict[str, Dict] = field(default_factory=lambda: {
        "128": {
            "chunk_size": 128,
            "chunk_overlap": 20,
            "description": "精确检索短句 — 适合需要精准匹配的产品条款查询",
        },
        "256": {
            "chunk_size": 256,
            "chunk_overlap": 40,
            "description": "平衡方案 — 在上下文完整性与检索精度间取得平衡",
        },
        "512": {
            "chunk_size": 512,
            "chunk_overlap": 50,
            "description": "保留更多上下文 — 适合需要完整段落的对比型/条件型问题",
        },
        "semantic": {
            "chunk_size": None,      # 由模型自动决定
            "chunk_overlap": None,
            "description": "语义分块 — 按语义边界切分，避免句子中间截断",
        },
    })

    # 默认分块策略
    default_chunk_strategy: str = "256"

    # === 检索参数 ===
    # 默认返回 Top-K 条上下文
    default_top_k: int = 5
    # 相似度阈值（低于此值的上下文将被丢弃，避免引入噪音）
    similarity_threshold: float = 0.3

    # === 生成参数 ===
    # LLM 温度（0 = 确定性输出，适合事实型查询）
    llm_temperature: float = 0.0
    # LLM 最大输出 token 数
    llm_max_tokens: int = 1024

    # === 多轮对话参数（v3.0 新增） ===
    # 对话历史最大保留轮数（超过后按 FIFO 裁剪）
    max_conversation_rounds: int = 10
    # 是否启用对话上下文压缩（超出 max_rounds 时自动摘要旧对话）
    enable_context_compression: bool = False
    # 上下文窗口总 token 上限（用于裁剪历史消息）
    max_context_tokens: int = 4000

    # === LoRA 微调参数（v3.0 新增） ===
    # LoRA rank（低秩矩阵的秩，典型值: 4/8/16/32）
    lora_r: int = 8
    # LoRA alpha（缩放因子，通常 = 2 * r）
    lora_alpha: int = 16
    # LoRA dropout（防止过拟合）
    lora_dropout: float = 0.1
    # 微调目标模块（针对 BERT 类模型的 attention 层）
    lora_target_modules: Tuple[str, ...] = ("query", "key", "value", "dense")
    # 微调训练超参
    lora_learning_rate: float = 2e-4
    lora_num_epochs: int = 3
    lora_batch_size: int = 8
    lora_max_length: int = 512
    # 微调数据路径
    train_data_path: str = field(
        default_factory=lambda: os.path.join(PROJECT_ROOT, "train", "data")
    )
    # 微调模型输出路径
    lora_output_dir: str = field(
        default_factory=lambda: os.path.join(PROJECT_ROOT, "train", "output")
    )

    # === 硬件/性能 ===
    # PyTorch 混合精度（"fp16" | "bf16" | "no"，v3.0 新增）
    torch_dtype: str = field(
        default_factory=lambda: os.environ.get("RAG_TORCH_DTYPE", "fp16")
    )
    # GPU 内存使用上限比例（0~1，v3.0 新增）
    gpu_memory_fraction: float = 0.85

    # === 性能参数 ===
    # 文档加载超时（秒）
    load_timeout: int = 30
    # 最大上传文件大小（MB）
    max_upload_size_mb: int = 50

    # === 安全 ===
    # 允许上传的文档类型白名单（扩展名）
    allowed_extensions: Tuple[str, ...] = (".pdf", ".docx", ".doc", ".md", ".txt")

    # ── 辅助方法 ────────────────────────────────────────────────────────

    def get_chunk_params(self, strategy: Optional[str] = None) -> Dict:
        """
        获取指定分块策略的参数。

        Args:
            strategy: 策略名（"128" | "256" | "512" | "semantic"），
                      为 None 时使用默认策略。

        Returns:
            {"chunk_size": int|None, "chunk_overlap": int|None}

        Raises:
            ValueError: 策略名不在预定义列表中
        """
        name = strategy or self.default_chunk_strategy
        if name not in self.chunk_strategies:
            raise ValueError(
                f"未知分块策略: {name}，可选值: {list(self.chunk_strategies.keys())}"
            )
        return self.chunk_strategies[name]

    def resolve_document_path(self, filename: str) -> str:
        """
        将文档文件名解析为绝对路径。

        Args:
            filename: 文档文件名（如 "product_001.pdf"）

        Returns:
            文档的绝对路径
        """
        # 如果已经是绝对路径，直接返回
        if os.path.isabs(filename):
            return filename
        return os.path.join(self.documents_dir, filename)


# ── 全局单例 ────────────────────────────────────────────────────────────────
# 整个项目使用同一个 Config 实例，确保配置一致性
config = Config()
