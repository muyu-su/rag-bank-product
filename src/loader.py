"""
=============================================================================
银行产品智能问答 RAG 系统 — 文档加载与预处理模块
=============================================================================

支持的文档格式：
- PDF (.pdf)     — 使用 PyPDFLoader 按页加载
- Word (.docx)   — 使用 Docx2txtLoader 加载
- Markdown (.md) — 使用 TextLoader 加载
- 纯文本 (.txt)  — 使用 TextLoader 加载

异常处理策略（对应测试用例 UT-LOAD-001 ~ UT-LOAD-008）：
- 有效文档 → 返回 Document 对象列表
- 扫描型 PDF（无文字层）→ 返回空内容 + WARNING 日志
- 不支持格式 → 抛出 UnsupportedFormatError
- 空文件 → 返回空列表 + INFO 日志
- 大文件 → 正常加载 + 性能日志

参考文档：TECH_01 §3.1
"""

import os
import time
import logging
from typing import List, Optional

# LangChain 文档加载器
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)

from .config import config

logger = logging.getLogger("rag_bank_product.loader")

# ── 自定义异常 ──────────────────────────────────────────────────────────────


class UnsupportedFormatError(ValueError):
    """
    文档格式不支持异常。

    当用户上传的文件扩展名不在 config.allowed_extensions 白名单中时抛出。
    对应测试用例 UT-LOAD-005。
    """

    pass


class EmptyDocumentError(ValueError):
    """
    空文档异常。

    当文档解析后无有效文本内容时抛出（如扫描型 PDF 无文字层）。
    对应测试用例 UT-LOAD-003 / UT-LOAD-006。
    """

    pass


# ── 文档加载器工厂 ──────────────────────────────────────────────────────────


def _get_loader(file_path: str) -> object:
    """
    根据文件扩展名返回对应的 LangChain 加载器实例。

    扩展名 → 加载器映射：
        .pdf  → PyPDFLoader，支持按页拆分
        .docx → Docx2txtLoader，直接提取纯文本
        .md   → UnstructuredMarkdownLoader
        .txt  → TextLoader

    Args:
        file_path: 文件的绝对路径

    Returns:
        LangChain BaseLoader 实例

    Raises:
        UnsupportedFormatError: 文件扩展名不在白名单中
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext not in config.allowed_extensions:
        raise UnsupportedFormatError(
            f"不支持的文件格式: {ext}，"
            f"当前支持 {', '.join(config.allowed_extensions)}"
        )

    loaders = {
        ".pdf": PyPDFLoader,
        ".docx": Docx2txtLoader,
        ".doc": Docx2txtLoader,  # .doc 与 .docx 共用
        ".md": UnstructuredMarkdownLoader,
        ".txt": TextLoader,
    }
    return loaders[ext](file_path, encoding="utf-8")


# ── 核心加载函数 ────────────────────────────────────────────────────────────


def load_document(
    file_path: str,
) -> List[Document]:
    """
    加载单个文档文件，返回 LangChain Document 对象列表。

    处理流程：
    1. 校验文件是否存在、是否为空文件
    2. 根据扩展名选择加载器
    3. 调用加载器解析文档
    4. 检测扫描型 PDF（无文字层）
    5. 为所有 Document 注入 source metadata（文件名、路径、页码）

    Args:
        file_path: 文档文件的绝对路径或相对于 documents_dir 的文件名

    Returns:
        List[Document] — 每个 Document 代表一页（PDF）或一个段落（Word/MD）

        每个 Document.metadata 包含：
        - source: 原始文件名（如 "product_001.pdf"）
        - file_path: 绝对路径
        - page: 页码（PDF 特有，从 0 开始）
        - doc_type: 文档类型（"pdf" | "docx" | "md" | "txt"）

    Raises:
        FileNotFoundError: 文件不存在
        UnsupportedFormatError: 文件格式不支持
        EmptyDocumentError: 文件内容为空

    对应测试用例：
        UT-LOAD-001: PDF 正常加载
        UT-LOAD-002: Word 正常加载
        UT-LOAD-003: 扫描型 PDF 处理
        UT-LOAD-004: 大文件加载
        UT-LOAD-005: 格式不支持
        UT-LOAD-006: 空文件处理
        UT-LOAD-007: 特殊字符文件名
        UT-LOAD-008: 含表格/图片的 PDF
    """
    # ── 1. 路径解析 + 格式校验 ──
    logger.info("开始加载文档: %s", file_path)
    start_time = time.time()

    resolved_path = config.resolve_document_path(file_path)

    # ── 1a. 格式校验（优先于文件存在性检查，对应 UT-LOAD-005） ──
    ext = os.path.splitext(resolved_path)[1].lower()
    if ext not in config.allowed_extensions:
        raise UnsupportedFormatError(
            f"不支持的文件格式: {ext}，"
            f"当前支持 {' ,'.join(config.allowed_extensions)}"
        )

    # ── 1b. 文件存在性检查 ──
    if not os.path.exists(resolved_path):
        raise FileNotFoundError(f"文档不存在: {resolved_path}")

    # ── 2. 空文件检测 ──
    # 对应 UT-LOAD-006：空文件应返回空列表而非抛异常
    file_size = os.path.getsize(resolved_path)
    if file_size == 0:
        logger.info("文档为空（0 字节），跳过处理: %s", resolved_path)
        return []

    # ── 4. 加载文档 ──
    loader = _get_loader(resolved_path)
    try:
        raw_docs = loader.load()
    except Exception as exc:
        logger.error("文档加载失败: %s, 错误: %s", resolved_path, str(exc))
        raise RuntimeError(f"文档加载失败: {resolved_path}") from exc

    if not raw_docs:
        logger.info("文档无内容，跳过处理: %s", resolved_path)
        return []

    # ── 5. 扫描件检测 ──
    # 对应 UT-LOAD-003：如果所有 page_content 为空或极短
    # （如扫描型 PDF 无文字层），记录 WARNING 日志
    has_text = any(
        doc.page_content and len(doc.page_content.strip()) > 10
        for doc in raw_docs
    )
    if not has_text:
        logger.warning(
            "检测到扫描件（无文字层），建议使用 OCR 预处理: %s",
            resolved_path,
        )
        # 仍然返回空 content 的 Document，由上层决定如何处理

    # ── 6. 注入 metadata ──
    source_name = os.path.basename(resolved_path)
    doc_type = ext.lstrip(".")

    for doc in raw_docs:
        # 保留加载器自带的 metadata（如 PyPDF 的 page）
        doc.metadata["source"] = source_name
        doc.metadata["file_path"] = resolved_path
        doc.metadata["doc_type"] = doc_type

    elapsed = time.time() - start_time
    logger.info(
        "文档加载完成: %s → %d 个片段, 耗时 %.2f 秒",
        source_name, len(raw_docs), elapsed,
    )
    return raw_docs


def load_all_documents(
    documents_dir: Optional[str] = None,
) -> List[Document]:
    """
    加载 documents_dir 下的所有支持格式的文档文件。

    扫描整个目录，逐个调用 load_document()，
    跳过隐藏文件（以 . 开头）和临时文件（以 ~ 开头）。

    Args:
        documents_dir: 文档目录路径，为 None 时使用 config.documents_dir

    Returns:
        合并后的 Document 列表（所有文档的所有页面/片段）

    Usage:
        all_docs = load_all_documents()           # 使用默认目录
        all_docs = load_all_documents("/path/to/")  # 指定目录
    """
    target_dir = documents_dir or config.documents_dir

    if not os.path.isdir(target_dir):
        logger.warning("文档目录不存在: %s", target_dir)
        return []

    all_docs: List[Document] = []
    supported_exts = config.allowed_extensions

    for filename in sorted(os.listdir(target_dir)):
        # 跳过隐藏文件和临时文件
        if filename.startswith(".") or filename.startswith("~"):
            continue

        ext = os.path.splitext(filename)[1].lower()
        if ext not in supported_exts:
            logger.debug("跳过不支持格式: %s", filename)
            continue

        file_path = os.path.join(target_dir, filename)
        try:
            docs = load_document(file_path)
            all_docs.extend(docs)
        except Exception as exc:
            # 单个文件加载失败不应中断整个批量加载
            logger.error("跳过加载失败的文件: %s, 原因: %s", filename, str(exc))
            continue

    logger.info(
        "批量加载完成: %d 份文档 → %d 个片段",
        len(set(d.metadata.get("source", "") for d in all_docs)),
        len(all_docs),
    )
    return all_docs
