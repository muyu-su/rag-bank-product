"""
=============================================================================
银行产品智能问答 RAG 系统 — LLM 生成与 Prompt 模块
=============================================================================

核心功能：
1. DeepSeek API 客户端封装（OpenAI 兼容协议）
2. Prompt 模板管理（支持中文银行术语 + 多轮对话历史）
3. 答案生成 + 来源标注
4. 幻觉抑制（信息不足时拒绝猜测）
5. 置信度估算

Prompt 设计原则（对应 TECH_01 §3.2）：
- 角色设定：银行产品知识专家
- 强制引用来源：答案末尾标注信息来源
- 拒绝猜测：context 不足时明确说明

对应测试用例：
    UT-GEN-001: 正常问答生成
    UT-GEN-002: 信息不足时拒绝猜测
    UT-GEN-003: 答案含来源标注
    UT-GEN-004: 多文档 context 拼接
    UT-GEN-005: 生成延迟
    UT-GEN-006: 回答长度控制
    UT-GEN-007: 特殊字符处理

参考文档：TECH_01 §3.2
"""

import logging
import time
import re
from typing import Dict, List, Optional, Tuple

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from .config import config

logger = logging.getLogger("rag_bank_product.generator")

# ── 系统 Prompt 模板 ─────────────────────────────────────────────────────────
# 系统 Prompt 定义 LLM 的角色和行为约束。
# 核心约束：忠于 context、拒绝猜测、标注来源。

_SYSTEM_PROMPT = """你是一位专业的银行产品知识专家。你的任务是基于提供的银行产品文档信息，准确、清晰地回答用户问题。

请严格遵守以下规则：

1. **仅依据文档回答**：只使用下方「相关产品文档」中提供的信息。如果文档信息不足以回答用户问题，请明确回复"根据现有资料无法确定，建议您拨打我行客服热线 955XX 或咨询就近网点的工作人员"，不要猜测或杜撰任何信息。

2. **答案结构清晰**：回答应简洁明了，关键信息（如利率、金额、期限等）使用原文数据，不要修改。

3. **对比问题时使用表格**：当用户询问两个或多个产品的区别时，请使用结构化对比方式呈现。

4. **标注信息来源**：每个回答末尾必须标注信息来源，格式为：
   ---
   参考资料：
   · [文档名称]，第X页

5. **安全提示**：对于贷款、理财等涉及风险的产品，请在回答末尾添加提示，如"理财非存款，投资须谨慎"或"具体贷款审批结果以银行实际审核为准"。

6. **不做超出范围的分析**：不提供投资建议、法律意见或税务咨询。

请务必遵循以上规则，现在开始回答用户问题。"""

# ── 用户 Prompt 模板 ─────────────────────────────────────────────────────────
# 用户 Prompt 注入检索到的上下文和用户原始问题。
# {context} 由 retriever.retrieve_as_context_string() 生成
# {question} 是用户的原始输入

_USER_PROMPT_TEMPLATE = """相关产品文档：
{context}

--
{history}
用户问题：{question}

请给出准确的回答："""

# ── 多轮对话 Prompt 模板中的历史部分 ─────────────────────────────────────────
# {history} 由 ConversationManager.format_history_as_text() 生成

_DIALOG_HISTORY_SECTION = """对话历史：
{history}
--"""


# ── LLM 客户端 ──────────────────────────────────────────────────────────────


def _create_llm() -> ChatOpenAI:
    """
    创建 DeepSeek API 客户端实例（通过 OpenAI 兼容协议）。

    DeepSeek 官方 API 完全兼容 OpenAI SDK 格式，因此可直接使用
    langchain-openai 的 ChatOpenAI 类，仅需替换 base_url 和 api_key。

    支持的模型：
    - deepseek-chat      → DeepSeek-V3（通用对话，速度快）
    - deepseek-reasoner  → DeepSeek-R1（深度推理，适合复杂对比问题）

    Returns:
        ChatOpenAI 实例（指向 DeepSeek API）
    """
    return ChatOpenAI(
        model=config.llm_model_name,
        api_key=config.deepseek_api_key,
        base_url=config.deepseek_base_url,
        temperature=config.llm_temperature,   # 0 = 确定性输出，适合事实型查询
        max_tokens=config.llm_max_tokens,
    )


# ── 答案置信度估算 ──────────────────────────────────────────────────────────


def _estimate_confidence(
    answer: str,
    sources: List[Dict],
) -> float:
    """
    基于启发式规则估算答案置信度。

    估算逻辑（权重累加）：
    - 答案非空 + 未包含"无法确定"表述 → 基础分 0.4
    - 有引用来源 → +0.2
    - 来源数量 ≥ 2 → +0.1
    - 最高相似度 ≥ 0.7 → +0.2
    - 最高相似度 ≥ 0.5 → +0.1
    - 答案字数在 50~500 之间 → +0.1

    Args:
        answer:  LLM 生成的答案文本
        sources: 检索到的来源列表

    Returns:
        置信度分数 [0.0, 1.0]
    """
    confidence = 0.0

    # 答案是否有效
    if answer and "无法确定" not in answer and "无法回答" not in answer:
        confidence += 0.4
    else:
        return 0.0  # 不确定的答案置信度为 0

    # 有来源
    if sources:
        confidence += 0.2
        if len(sources) >= 2:
            confidence += 0.1

        # 相似度
        top_sim = sources[0].get("similarity_score", 0)
        if top_sim >= 0.7:
            confidence += 0.2
        elif top_sim >= 0.5:
            confidence += 0.1

    # 答案长度适中
    length = len(answer)
    if 50 <= length <= 500:
        confidence += 0.1

    return round(min(confidence, 1.0), 2)


# ── 核心生成函数 ────────────────────────────────────────────────────────────


def generate_answer(
    question: str,
    context_str: str,
    sources: List[Dict],
) -> Dict:
    """
    基于检索到的上下文生成答案。

    调用链：构建 Prompt → DeepSeek API 推理 → 后处理 → 置信度估算。

    Args:
        question:    用户自然语言问题
        context_str: 格式化的上下文字符串（由 retriever 生成）
        sources:     结构化的来源列表

    Returns:
        {
            "answer": str,           # 生成的答案文本
            "sources": List[Dict],   # 引用来源列表
            "confidence": float,     # 置信度 [0, 1]
            "response_time_ms": int, # 生成耗时（毫秒）
            "model": str,            # 使用的 LLM 模型名
        }

    对应测试用例：
        UT-GEN-001: 正常生成（关键数据准确）
        UT-GEN-002: 信息不足时拒绝猜测
        UT-GEN-003: 答案含来源标注
        UT-GEN-004: 多文档 context 拼接
        UT-GEN-005: 延迟测量
        UT-GEN-006: 回答长度控制
        UT-GEN-007: 特殊字符处理
    """
    # ── 1. 输入校验 ──
    if not question or not question.strip():
        logger.warning("收到空问题，返回空答案")
        return {
            "answer": "",
            "sources": [],
            "confidence": 0.0,
            "response_time_ms": 0,
            "model": config.llm_model_name,
        }

    # ── 2. 构建 Prompt ──
    system_msg = SystemMessage(content=_SYSTEM_PROMPT)
    user_content = _USER_PROMPT_TEMPLATE.format(
        context=context_str or "（无相关文档信息）",
        question=question,
    )
    user_msg = HumanMessage(content=user_content)

    # ── 3. LLM 推理 ──
    logger.info("开始 LLM 生成: model=%s, question=%s", config.llm_model_name, question[:80])
    start_time = time.time()

    try:
        llm = _create_llm()
        response = llm.invoke([system_msg, user_msg])
        answer = response.content.strip()
    except Exception as exc:
        logger.error("LLM 推理失败: %s", str(exc))
        # 优雅降级：返回错误提示而非崩溃
        answer = f"抱歉，模型服务暂时不可用，请稍后重试。（错误: {type(exc).__name__}）"

    elapsed_ms = int((time.time() - start_time) * 1000)

    # ── 4. 后处理 ──
    # 移除可能的 "根据现有资料无法确定" 后的多余内容
    # 保证拒绝回答时简洁明了

    # ── 5. 置信度估算 ──
    confidence = _estimate_confidence(answer, sources)

    logger.info(
        "LLM 生成完成: %d 字符, 置信度 %.2f, 耗时 %d ms",
        len(answer), confidence, elapsed_ms,
    )

    return {
        "answer": answer,
        "sources": sources,
        "confidence": confidence,
        "response_time_ms": elapsed_ms,
        "model": config.llm_model_name,
    }


def build_generation_chain():
    """
    构造 LangChain 链式调用（用于 pipeline 层）。
    """
    from langchain_core.runnables import RunnableLambda

    def _chain_func(inputs: Dict) -> Dict:
        return generate_answer(
            question=inputs["question"],
            context_str=inputs.get("context_str", ""),
            sources=inputs.get("sources", []),
        )

    return RunnableLambda(_chain_func)


# ═════════════════════════════════════════════════════════════════════════════
# 多轮对话生成（v3.0 新增）
# ═════════════════════════════════════════════════════════════════════════════

def generate_answer_with_history(
    question: str,
    context_str: str,
    sources: List[Dict],
    conversation_history: str = "",
) -> Dict:
    """
    基于检索上下文 + 对话历史生成答案（多轮对话模式）。

    与 generate_answer() 的区别：
    - 在 Prompt 中注入 {history} 段落，让 LLM 理解对话上下文
    - 其他行为（来源标注、拒绝猜测、置信度估算）完全一致

    Args:
        question:             用户自然语言问题
        context_str:          检索到的上下文字符串
        sources:              结构化的来源列表
        conversation_history: 格式化的历史对话文本（由 ConversationManager 生成）

    Returns:
        同 generate_answer()，额外增加 "is_multiturn": True 标识

    Usage:
        from src.conversation import get_conversation_manager
        mgr = get_conversation_manager()
        history = mgr.format_history_as_text("session_001")
        result = generate_answer_with_history(
            question="那这个产品的利率呢？",
            context_str=context,
            sources=sources,
            conversation_history=history,
        )
    """
    # ── 1. 输入校验 ──
    if not question or not question.strip():
        logger.warning("收到空问题，返回空答案")
        return {
            "answer": "",
            "sources": [],
            "confidence": 0.0,
            "response_time_ms": 0,
            "model": config.llm_model_name,
            "is_multiturn": True,
        }

    # ── 2. 注入对话历史到 System Prompt ──
    # 在系统提示中加入"请结合对话历史理解用户的追问意图"
    system_content = _SYSTEM_PROMPT
    if conversation_history and conversation_history != "（无历史对话）":
        system_content += (
            "\n\n对话历史:\n{history}\n\n"
            "请结合以上对话历史理解用户的追问意图。"
            "用户可能使用代词（如'它'、'这个'）指代之前提到过的产品，"
            "请根据对话上下文正确解析。"
        ).format(history=conversation_history)

    system_msg = SystemMessage(content=system_content)

    # ── 3. 构建用户 Prompt ──
    # 多轮模式下历史已注入 System Prompt，这里用户 Prompt 保持简洁
    user_content = _USER_PROMPT_TEMPLATE.format(
        context=context_str or "（无相关文档信息）",
        history="" if conversation_history else "",  # 历史已在 System Prompt 中
        question=question,
    )
    user_msg = HumanMessage(content=user_content)

    # ── 4. LLM 推理 ──
    logger.info(
        "开始多轮 LLM 生成: model=%s, question=%s, history_len=%d",
        config.llm_model_name, question[:80], len(conversation_history),
    )
    start_time = time.time()

    try:
        llm = _create_llm()
        response = llm.invoke([system_msg, user_msg])
        answer = response.content.strip()
    except Exception as exc:
        logger.error("LLM 推理失败: %s", str(exc))
        answer = f"抱歉，模型服务暂时不可用，请稍后重试。（错误: {type(exc).__name__}）"

    elapsed_ms = int((time.time() - start_time) * 1000)

    # ── 5. 置信度估算 ──
    confidence = _estimate_confidence(answer, sources)

    logger.info(
        "多轮 LLM 生成完成: %d 字符, 置信度 %.2f, 耗时 %d ms",
        len(answer), confidence, elapsed_ms,
    )

    return {
        "answer": answer,
        "sources": sources,
        "confidence": confidence,
        "response_time_ms": elapsed_ms,
        "model": config.llm_model_name,
        "is_multiturn": True,
    }
