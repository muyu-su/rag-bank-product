"""
=============================================================================
银行产品智能问答 RAG 系统 — Gradio Web UI
=============================================================================

功能列表（对照 PRD §七 用户故事）：

1. 问答界面（US-01）：
   - 自然语言输入 → 答案 + 来源展示
   - 响应时间显示

2. 文档上传（US-02）：
   - 支持 PDF / Word / Markdown 拖拽上传
   - 上传后自动入库，显示进度

3. 来源溯源（US-03）：
   - 每个答案下方展示文档名 + 段落摘录 + 页码

4. 效果反馈（US-05）：
   - 点赞/点踩按钮
   - 点踩后弹出原因输入框

启动方式：
    python src/app.py
    然后浏览器打开 http://localhost:7860

对应测试用例：L-1 ~ L-7（UI / 前端验收测试）

参考文档：TECH_01 §一, §五
"""

import os
import sys
import time
import logging
from typing import List, Dict, Optional

# 确保项目根目录在 sys.path 中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr

from src.config import config
from src.pipeline import (
    ingest_pipeline,
    query_pipeline,
    save_feedback,
    get_vectorstore_stats,
)

logger = logging.getLogger("rag_bank_product.app")


# ═════════════════════════════════════════════════════════════════════════════
# 回调函数
# ═════════════════════════════════════════════════════════════════════════════


def handle_question(
    question: str,
    history: List[Dict],
) -> str:
    """
    处理用户问答请求。

    调用 query_pipeline 获取答案，格式化输出含来源和耗时信息。

    Args:
        question: 用户输入的问题
        history:  Gradio Chatbot 的历史消息（当前版本仅单轮）

    Returns:
        格式化的答案字符串（含来源和耗时）

    对应测试用例：UI-001, UI-002, IT-E2E-012
    """
    if not question or not question.strip():
        return "**请输入您的问题。**"

    start = time.time()
    result = query_pipeline(question, top_k=config.default_top_k)
    elapsed = result["response_time_ms"]

    answer = result["answer"]
    sources = result.get("sources", [])
    confidence = result.get("confidence", 0)

    # ── 格式化输出 ──
    output_parts = [answer]

    # 置信度标识
    if confidence >= 0.8:
        badge = "🟢 高置信度"
    elif confidence >= 0.5:
        badge = "🟡 中置信度"
    elif confidence > 0:
        badge = "🔴 低置信度"
    else:
        badge = "⚪ 无法确认"

    output_parts.append(f"\n---\n**置信度**: {badge} ({confidence:.0%})")

    # 来源标注
    if sources:
        output_parts.append("\n**参考资料：**")
        for s in sources:
            doc = s.get("doc", "未知")
            page = s.get("page", "无")
            score = s.get("similarity_score", 0)
            if isinstance(page, int):
                page_display = f"第 {page + 1} 页"
            else:
                page_display = str(page)
            output_parts.append(
                f"· *{doc}*，{page_display} （相关性: {score:.2f}）"
            )

    # 响应时间
    output_parts.append(f"\n⏱ 响应时间: {elapsed / 1000:.1f} 秒")

    # ── 保存问答对（供反馈使用） ──
    global _last_answer
    _last_answer = {
        "question": question,
        "answer": answer,
        "sources": sources,
    }

    return "\n".join(output_parts)


# 用于反馈的全局临时变量（简单实现，避免引入数据库）
_last_answer: Dict = {}


def handle_upload(file) -> str:
    """
    处理文档上传：保存文件到 documents_dir → 执行入库 Pipeline。

    Args:
        file: Gradio 上传的文件对象（含 name 和临时路径）

    Returns:
        入库结果摘要

    对应测试用例：UI-004, API-001
    """
    if file is None:
        return "**请选择要上传的文件。**"

    # ── 1. 校验文件格式 ──
    ext = os.path.splitext(file.name)[1].lower()
    if ext not in config.allowed_extensions:
        return f"**不支持的文件格式**: {ext}\n\n支持的格式: {', '.join(config.allowed_extensions)}"

    # ── 2. 保存到 documents_dir ──
    import shutil
    os.makedirs(config.documents_dir, exist_ok=True)
    dest = os.path.join(config.documents_dir, os.path.basename(file.name))
    shutil.copy2(file.name, dest)

    # ── 3. 执行入库 ──
    result = ingest_pipeline(file_path=dest)

    if result["status"] == "ok":
        return (
            f"✅ **上传成功！**\n\n"
            f"- 文件名: {os.path.basename(file.name)}\n"
            f"- 策略: {result['strategy']}\n"
            f"- 分块数: {result['chunks']}\n"
            f"- 入库耗时: {result['ingestion_time_ms'] / 1000:.1f} 秒"
        )
    else:
        return f"❌ **上传失败**: {result.get('errors', ['未知错误'])[0]}"


def handle_like():
    """处理点赞反馈。"""
    global _last_answer
    if not _last_answer:
        return "暂无反馈对象，请先提问。"
    save_feedback(
        question=_last_answer["question"],
        answer=_last_answer["answer"],
        rating="like",
    )
    return "👍 感谢您的反馈！"


def handle_dislike(reason: str):
    """处理点踩反馈。"""
    global _last_answer
    if not _last_answer:
        return "暂无反馈对象，请先提问。"
    save_feedback(
        question=_last_answer["question"],
        answer=_last_answer["answer"],
        rating="dislike",
        reason=reason,
    )
    return "👎 感谢您的反馈，我们会持续优化。"


def handle_stats():
    """查询向量库统计信息。"""
    try:
        stats = get_vectorstore_stats()
        return (
            f"**向量库状态**\n\n"
            f"- Collection: {stats['collection_name']}\n"
            f"- 文档片段数: {stats['total_chunks']}\n"
            f"- 存储路径: {stats['persist_directory']}"
        )
    except Exception as e:
        return f"**查询失败**: {str(e)}"


# ═════════════════════════════════════════════════════════════════════════════
# Gradio UI 构建
# ═════════════════════════════════════════════════════════════════════════════


def create_ui():
    """
    构建 Gradio Web 界面。

    布局结构：
    ┌───────────────────────────────────┐
    │  Tab 1: 智能问答                   │
    │  ┌─────────────────────────────┐  │
    │  │  输入框 + 发送按钮           │  │
    │  ├─────────────────────────────┤  │
    │  │  答案展示（Markdown）        │  │
    │  ├─────────────────────────────┤  │
    │  │  👍 点赞 | 👎 点踩 | 📊 统计 │  │
    │  └─────────────────────────────┘  │
    │                                    │
    │  Tab 2: 文档管理                   │
    │  ┌─────────────────────────────┐  │
    │  │  文件上传区域                 │  │
    │  ├─────────────────────────────┤  │
    │  │  上传状态输出                 │  │
    │  └─────────────────────────────┘  │
    └───────────────────────────────────┘
    """
    # Gradio 主题
    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="gray",
    )

    with gr.Blocks(
        title="银行产品智能问答 RAG 系统",
        theme=theme,
        css="""
        .feedback-row { margin-top: 10px; }
        .dislike-reason { margin-top: 5px; }
        """,
    ) as demo:
        gr.Markdown(
            """
            # 🏦 银行产品智能问答 RAG 系统

            基于检索增强生成（RAG）技术，支持银行存款、贷款、理财、信用卡等
            产品信息的自然语言问答，答案可溯源至原始文档。
            """
        )

        # ── Tab 1: 问答界面 ──
        with gr.Tab("💬 智能问答"):
            with gr.Row():
                with gr.Column(scale=4):
                    question_input = gr.Textbox(
                        label="请输入您的问题",
                        placeholder="例如：三年期大额存单利率是多少？小微企业贷款需要什么条件？",
                        lines=2,
                    )
                with gr.Column(scale=1):
                    ask_btn = gr.Button("🔍 查询", variant="primary", size="lg")
                    clear_btn = gr.Button("清空", size="lg")

            answer_output = gr.Markdown(
                value="*请输入问题并点击「查询」按钮*",
                label="答案",
                elem_id="answer-area",
            )

            # ── 反馈行 ──
            with gr.Row(elem_classes="feedback-row"):
                like_btn = gr.Button("👍 有帮助", size="sm")
                dislike_btn = gr.Button("👎 需改进", size="sm")
                stats_btn = gr.Button("📊 库状态", size="sm")

            dislike_reason = gr.Textbox(
                label="请告诉我们哪里需要改进（可选）",
                placeholder="例如：答案不准确、来源缺失...",
                visible=False,
                lines=2,
            )
            submit_dislike_btn = gr.Button(
                "提交反馈", size="sm", visible=False
            )
            feedback_msg = gr.Markdown("")

            # ── 事件绑定 ──
            ask_btn.click(
                fn=handle_question,
                inputs=[question_input],
                outputs=[answer_output],
            )
            question_input.submit(
                fn=handle_question,
                inputs=[question_input],
                outputs=[answer_output],
            )
            clear_btn.click(
                fn=lambda: ("", "*请输入问题并点击「查询」按钮*"),
                inputs=[],
                outputs=[question_input, answer_output],
            )

            like_btn.click(
                fn=handle_like,
                inputs=[],
                outputs=[feedback_msg],
            )

            # 点踩：先显示原因输入框
            dislike_btn.click(
                fn=lambda: (
                    gr.update(visible=True),
                    gr.update(visible=True),
                    "",
                ),
                inputs=[],
                outputs=[dislike_reason, submit_dislike_btn, feedback_msg],
            )

            submit_dislike_btn.click(
                fn=handle_dislike,
                inputs=[dislike_reason],
                outputs=[feedback_msg],
            ).then(
                fn=lambda: (
                    gr.update(visible=False),
                    gr.update(visible=False),
                ),
                inputs=[],
                outputs=[dislike_reason, submit_dislike_btn],
            )

            stats_btn.click(
                fn=handle_stats,
                inputs=[],
                outputs=[feedback_msg],
            )

        # ── Tab 2: 文档管理 ──
        with gr.Tab("📄 文档管理"):
            gr.Markdown(
                """
                ### 上传银行产品文档

                支持的格式：**PDF / Word (.docx) / Markdown (.md) / 纯文本 (.txt)**

                上传后系统将自动完成：文档解析 → 智能分块 → 向量化 → 入库。
                入库完成后即可在「智能问答」标签页进行查询。
                """
            )

            upload_input = gr.File(
                label="选择文档文件",
                file_types=[".pdf", ".docx", ".doc", ".md", ".txt"],
            )
            upload_btn = gr.Button("⬆️ 上传并入库", variant="primary")
            upload_output = gr.Markdown("*等待上传...*")

            upload_btn.click(
                fn=handle_upload,
                inputs=[upload_input],
                outputs=[upload_output],
            )

        # ── Tab 3: 使用说明 ──
        with gr.Tab("ℹ️ 使用说明"):
            gr.Markdown(
                """
                ### 使用说明

                **1. 准备工作**
                - 设置 DeepSeek API Key：`export DEEPSEEK_API_KEY=sk-xxxxx`
                - 已安装 Python 依赖（`pip install -r requirements.txt`）

                **2. 文档入库**
                - 切换到「文档管理」标签页
                - 上传银行产品文档（PDF / Word / Markdown）
                - 等待入库完成提示

                **3. 智能问答**
                - 切换到「智能问答」标签页
                - 输入自然语言问题
                - 查看答案和引用来源

                **4. 效果反馈**
                - 点击 👍 表示答案有帮助
                - 点击 👎 可以填写改进建议

                **注意事项**
                - 文档向量库存储在本地，不上传外部服务
                - 问答调用 DeepSeek API，需联网
                - 答案仅供参考，具体业务以银行网点工作人员答复为准
                - 当前版本为单轮对话，不支持上下文记忆
                """
            )

    return demo


# ═════════════════════════════════════════════════════════════════════════════
# 入口
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  银行产品智能问答 RAG 系统")
    print(f"  LLM: {config.llm_model_name}")
    print(f"  API Base: {config.deepseek_base_url}")
    print(f"  Embedding: {config.embedding_model_name}")
    print(f"  文档目录: {config.documents_dir}")
    if not config.deepseek_api_key:
        print("  ⚠ 未设置 DEEPSEEK_API_KEY 环境变量，API 调用将失败")
    print("=" * 60)

    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,  # 本地部署，不分享公网链接
    )
