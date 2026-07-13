"""
=============================================================================
银行产品智能问答 RAG 系统 — 文档分块策略模块
=============================================================================

支持 4 种分块策略（对应 TECH_01 §3.1 分块策略对比实验设计）：

策略A — chunk_size=128, overlap=20   精确检索短句
策略B — chunk_size=256, overlap=40   平衡方案（默认）
策略C — chunk_size=512, overlap=50   保留更多上下文
策略D — 语义分块（SemanticChunker） 按语义边界切分

核心设计：
- 所有策略通过统一的 split_documents() 接口调用
- 支持 metadata 透传（UT-SPLIT-009）
- RecursiveCharacterTextSplitter 使用中文适配的分隔符优先级
- 每个 chunk 可通过 chunk_id 追溯原始文档和页码

对应测试用例：
    UT-SPLIT-001 ~ UT-SPLIT-003: 各 chunk_size 分块
    UT-SPLIT-004: 语义分块
    UT-SPLIT-005: 空文本
    UT-SPLIT-006: 极短文本
    UT-SPLIT-007: 分隔符优先级
    UT-SPLIT-008: overlap 验证
    UT-SPLIT-009: metadata 传递
    UT-SPLIT-010: 中英文混合
"""

import logging
from typing import List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import config

logger = logging.getLogger("rag_bank_product.splitter")

# ── 中文适配的分隔符列表 ────────────────────────────────────────────────────
# RecursiveCharacterTextSplitter 按优先级尝试分隔符：
# 段落 > 句子 > 逗号 > 字符
# 中英文混合场景下，优先使用中文标点
_CHINESE_SEPARATORS = [
    "\n\n",      # 段落边界
    "\n",        # 换行
    "。",        # 中文句号
    "！",        # 中文感叹号
    "？",        # 中文问号
    "；",        # 中文分号
    "，",        # 中文逗号
    ".",         # 英文句号
    "!",         # 英文感叹号
    "?",         # 英文问号
    ";",         # 英文分号
    ",",         # 英文逗号
    " ",         # 空格
    "",          # 字符级切割
]


def _create_recursive_splitter(
    chunk_size: int,
    chunk_overlap: int,
) -> RecursiveCharacterTextSplitter:
    """
    创建固定长度递归分块器。

    使用中文适配的分隔符列表，优先在段落/句子边界处切分，
    避免在词语中间截断。

    Args:
        chunk_size:  每个 chunk 的目标大小（字符数）
        chunk_overlap: 相邻 chunk 的重叠字符数

    Returns:
        配置好的 RecursiveCharacterTextSplitter 实例

    对应 UT-SPLIT-007: 验证分隔符优先级
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=_CHINESE_SEPARATORS,
        length_function=len,           # 使用 Python len() 计数字符（中文按字符）
        is_separator_regex=False,
        add_start_index=True,          # 记录 chunk 在原文档中的起始位置
    )


def split_documents(
    documents: List[Document],
    strategy: Optional[str] = None,
) -> List[Document]:
    """
    对文档列表执行分块操作（统一接口）。

    根据 strategy 参数选择分块策略：
    - "128" / "256" / "512" → 固定长度递归分块（对应 UT-SPLIT-001~003）
    - "semantic"            → 语义分块（对应 UT-SPLIT-004）

    Args:
        documents: 待分块的 Document 列表
        strategy:  策略名，为 None 时使用 config.default_chunk_strategy

    Returns:
        分块后的 Document 列表，每个 Document 保留原始 metadata +
        新增 chunk_id（格式："{source}_chunk_{idx}"）

    Raises:
        ValueError: 策略名无效

    对应测试用例：
        UT-SPLIT-001: chunk_size=128
        UT-SPLIT-002: chunk_size=256
        UT-SPLIT-003: chunk_size=512
        UT-SPLIT-004: 语义分块
        UT-SPLIT-005: 空文本 → 返回空列表
        UT-SPLIT-006: 极短文本 → 返回 1 个 chunk
        UT-SPLIT-008: overlap 正确
        UT-SPLIT-009: metadata 透传
        UT-SPLIT-010: 中英文混合
    """
    # ── 参数校验 ──
    strategy = strategy or config.default_chunk_strategy

    if not documents:
        logger.info("输入文档列表为空，跳过分块")  # UT-SPLIT-005
        return []

    params = config.get_chunk_params(strategy)

    # ── 策略 A/B/C: 固定长度递归分块 ──
    if strategy in ("128", "256", "512"):
        chunk_size = params["chunk_size"]
        chunk_overlap = params["chunk_overlap"]

        logger.info(
            "使用固定长度分块: chunk_size=%d, chunk_overlap=%d",
            chunk_size, chunk_overlap
        )

        splitter = _create_recursive_splitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        chunks = splitter.split_documents(documents)

    # ── 策略 D: 语义分块 ──
    elif strategy == "semantic":
        logger.info("使用语义分块策略")

        try:
            # SemanticChunker 需要 Embedding 模型实例
            from langchain_experimental.text_splitter import SemanticChunker
            from .embedder import create_embedding_model

            embeddings = create_embedding_model()
            splitter = SemanticChunker(
                embeddings=embeddings,
                breakpoint_threshold_type="percentile",
            )
            chunks = splitter.split_documents(documents)
        except ImportError:
            logger.warning(
                "SemanticChunker 不可用（缺少 langchain_experimental），"
                "回退到 chunk_size=256 策略"
            )
            splitter = _create_recursive_splitter(chunk_size=256, chunk_overlap=40)
            chunks = splitter.split_documents(documents)

    else:
        raise ValueError(f"未知分块策略: {strategy}")

    # ── 注入 chunk_id ──
    # 格式: "{source_filename}_chunk_{index}"
    for idx, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown")
        chunk.metadata["chunk_id"] = f"{source}_chunk_{idx:04d}"
        chunk.metadata["chunk_index"] = idx
        chunk.metadata["split_strategy"] = strategy

    logger.info(
        "分块完成: %d 个文档 → %d 个 chunk（策略: %s）",
        len(set(d.metadata.get("source", "") for d in documents)),
        len(chunks),
        strategy,
    )
    return chunks


def get_splitter_for_strategy(
    strategy: Optional[str] = None,
) -> RecursiveCharacterTextSplitter:
    """
    获取指定策略的分块器实例。

    方便在外部直接使用分块器（如评估脚本中需要
    对同一份文本用多种策略分别分块）。

    Args:
        strategy: 策略名

    Returns:
        RecursiveCharacterTextSplitter 实例
    """
    strategy = strategy or config.default_chunk_strategy
    params = config.get_chunk_params(strategy)

    return _create_recursive_splitter(
        chunk_size=params["chunk_size"],
        chunk_overlap=params["chunk_overlap"],
    )
