"""
=============================================================================
银行产品智能问答 RAG 系统 — 多轮对话管理模块（v3.0 新增）
=============================================================================

核心功能：
1. ConversationManager — 会话状态管理（创建/切换/删除会话）
2. 对话历史存储（每轮保存 question + answer + sources）
3. 上下文窗口裁剪（FIFO + Token 感知裁剪）
4. 对话历史格式化（注入 Prompt 时拼接历史摘要）
5. 会话持久化（JSON 序列化，重启恢复）

设计原则：
- 内存优先，磁盘兜底（每个活跃会话在内存中，不活跃序列化到磁盘）
- 对话历史不参与检索（只注入生成 Prompt，不混淆检索信号）
- 每次新问题仍执行完整 RAG 检索（历史对话只辅助 LLM 理解上下文）

使用方式：
    from src.conversation import ConversationManager

    mgr = ConversationManager()
    session = mgr.create_session("user_001")

    result = mgr.query_with_history(session.session_id, "第一个问题")
    result = mgr.query_with_history(session.session_id, "追问的问题")

参考文档：PRD §八 排期范围 — "后续版本：多轮对话（上下文记忆）"
"""

import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from .config import config

logger = logging.getLogger("rag_bank_product.conversation")


# ═════════════════════════════════════════════════════════════════════════════
# 数据模型
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class Turn:
    """单轮对话记录。"""
    question: str
    answer: str
    sources: List[Dict] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    confidence: float = 0.0


@dataclass
class Session:
    """一个对话会话，包含多轮 Turn。"""
    session_id: str
    created_at: float = field(default_factory=time.time)
    turns: List[Turn] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)  # 用户自定义元数据

    @property
    def turn_count(self) -> int:
        return len(self.turns)

    def last_n_turns(self, n: int) -> List[Turn]:
        """获取最近 n 轮对话。"""
        return self.turns[-n:] if n > 0 else []


# ═════════════════════════════════════════════════════════════════════════════
# 对话管理器
# ═════════════════════════════════════════════════════════════════════════════

class ConversationManager:
    """
    多轮对话管理器。

    负责：
    - 会话生命周期的创建/查询/删除
    - 对话历史的追加与裁剪
    - 历史注入 Prompt 的格式化

    线程安全：每个会话独立操作，不共享可变状态。
    """

    def __init__(self, persist_dir: Optional[str] = None):
        """
        Args:
            persist_dir: 会话持久化目录。为 None 时使用 {PROJECT_ROOT}/data/sessions/
        """
        self.persist_dir = persist_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "sessions",
        )
        os.makedirs(self.persist_dir, exist_ok=True)

        # 活跃会话缓存: {session_id: Session}
        self._sessions: Dict[str, Session] = {}
        # 加载已有会话
        self._load_existing_sessions()

    # ── 会话 CRUD ──────────────────────────────────────────────────────────

    def create_session(
        self,
        session_id: Optional[str] = None,
        metadata: Optional[Dict] = None,
    ) -> Session:
        """
        创建新会话。

        Args:
            session_id: 自定义 ID，为 None 时自动生成 UUID
            metadata:   附加元数据（如用户名、场景等）

        Returns:
            新创建的 Session 对象

        Usage:
            session = mgr.create_session(metadata={"user": "客服小李", "channel": "web"})
            print(session.session_id)  # → "abc123..."
        """
        sid = session_id or uuid.uuid4().hex[:12]
        if sid in self._sessions:
            logger.warning("会话 ID 冲突，生成新 ID: %s", sid)
            sid = f"{sid}_{uuid.uuid4().hex[:4]}"

        session = Session(session_id=sid, metadata=metadata or {})
        self._sessions[sid] = session
        self._persist(session)
        logger.info("创建会话: %s", sid)
        return session

    def get_session(self, session_id: str) -> Optional[Session]:
        """按 ID 获取会话。先从内存查，再尝试从磁盘加载。"""
        if session_id in self._sessions:
            return self._sessions[session_id]
        # 尝试从磁盘加载
        session = self._load_from_disk(session_id)
        if session:
            self._sessions[session_id] = session
        return session

    def get_or_create_session(self, session_id: str) -> Session:
        """获取已有会话，不存在则创建。"""
        session = self.get_session(session_id)
        if session is None:
            session = self.create_session(session_id=session_id)
        return session

    def delete_session(self, session_id: str) -> bool:
        """删除会话（内存 + 磁盘）。"""
        self._sessions.pop(session_id, None)
        path = self._session_path(session_id)
        if os.path.exists(path):
            os.remove(path)
            logger.info("删除会话: %s", session_id)
            return True
        return False

    def list_sessions(self) -> List[Dict]:
        """列出所有会话（摘要信息）。"""
        result = []
        for sid, s in self._sessions.items():
            result.append({
                "session_id": sid,
                "turn_count": s.turn_count,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(s.created_at)),
                "metadata": s.metadata,
            })
        return sorted(result, key=lambda x: x["created_at"], reverse=True)

    # ── 对话历史管理 ───────────────────────────────────────────────────────

    def add_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        sources: Optional[List[Dict]] = None,
        confidence: float = 0.0,
    ) -> Turn:
        """
        向会话追加一轮对话。

        Args:
            session_id: 会话 ID
            question:   用户问题
            answer:     系统答案
            sources:    引用来源
            confidence: 置信度

        Returns:
            新添加的 Turn 对象
        """
        session = self.get_or_create_session(session_id)

        turn = Turn(
            question=question,
            answer=answer,
            sources=sources or [],
            confidence=confidence,
        )

        # 追加并裁剪
        session.turns.append(turn)
        self._trim_history(session)
        self._persist(session)

        logger.debug(
            "会话 %s 新增轮次: %d 轮 → %d 轮（裁剪后）",
            session_id, session.turn_count - 1, session.turn_count,
        )
        return turn

    def get_history(
        self,
        session_id: str,
        max_rounds: Optional[int] = None,
    ) -> List[Turn]:
        """
        获取会话的对话历史。

        Args:
            session_id: 会话 ID
            max_rounds: 最大返回轮数，默认使用 config.max_conversation_rounds

        Returns:
            最近 N 轮的 Turn 列表
        """
        session = self.get_session(session_id)
        if session is None:
            return []

        n = max_rounds or config.max_conversation_rounds
        return session.last_n_turns(min(n, len(session.turns)))

    # ── 历史格式化（注入 Prompt） ─────────────────────────────────────────

    def format_history_for_prompt(
        self,
        session_id: str,
        max_rounds: Optional[int] = None,
    ) -> List:
        """
        将对话历史格式化为 LangChain Message 列表，用于注入 LLM 生成 Prompt。

        格式：
            HumanMessage("第一轮问题")
            AIMessage("第一轮答案（摘要）")
            HumanMessage("第二轮问题")
            AIMessage("第二轮答案（摘要）")
            ...

        Args:
            session_id: 会话 ID
            max_rounds: 最大历史轮数

        Returns:
            List[HumanMessage | AIMessage]

        Note:
            - 历史中的 answer 会截断到 200 字符（避免占用过多 token）
            - sources 不注入历史（只注入当前轮次的检索结果）
        """
        history = self.get_history(session_id, max_rounds=max_rounds)
        messages = []

        for turn in history:
            messages.append(HumanMessage(content=f"[历史问题] {turn.question}"))
            # 截断历史答案（避免 token 超限）
            summary = turn.answer[:300] + "..." if len(turn.answer) > 300 else turn.answer
            messages.append(AIMessage(content=f"[历史回答] {summary}"))

        return messages

    def format_history_as_text(
        self,
        session_id: str,
        max_rounds: Optional[int] = None,
    ) -> str:
        """
        将对话历史格式化为纯文本字符串（用于注入 Prompt Template）。

        Returns:
            格式化的历史文本，如：
            "用户: 第一个问题\n助手: 第一个答案\n用户: 第二个问题\n助手: 第二个答案"
        """
        history = self.get_history(session_id, max_rounds=max_rounds)
        if not history:
            return "（无历史对话）"

        lines = []
        for i, turn in enumerate(history, 1):
            lines.append(f"[第{i}轮]")
            lines.append(f"用户: {turn.question}")
            # 截断
            summary = turn.answer[:200] + "..." if len(turn.answer) > 200 else turn.answer
            lines.append(f"助手: {summary}")
            lines.append("")

        return "\n".join(lines)

    # ── 历史裁剪（Token 感知） ────────────────────────────────────────────

    def _trim_history(self, session: Session) -> None:
        """
        裁剪对话历史，确保不超出配置限制。

        策略：
        1. 按 config.max_conversation_rounds 保留最近 N 轮
        2. （可选）按 config.max_context_tokens 进行 token 感知裁剪

        如果启用 enable_context_compression，超出的旧对话会被
        替换为一条摘要（由 LLM 生成，TODO）。
        """
        max_rounds = config.max_conversation_rounds
        if len(session.turns) > max_rounds:
            overflow = len(session.turns) - max_rounds
            if config.enable_context_compression and overflow >= 3:
                # TODO: 触发 LLM 摘要压缩旧对话
                logger.info("对话历史超过 %d 轮，裁剪 %d 轮旧对话", max_rounds, overflow)
            session.turns = session.turns[-max_rounds:]

    # ── 持久化 ─────────────────────────────────────────────────────────────

    def _session_path(self, session_id: str) -> str:
        return os.path.join(self.persist_dir, f"{session_id}.json")

    def _persist(self, session: Session) -> None:
        """将会话序列化到磁盘。"""
        data = {
            "session_id": session.session_id,
            "created_at": session.created_at,
            "metadata": session.metadata,
            "turns": [
                {
                    "question": t.question,
                    "answer": t.answer,
                    "sources": t.sources,
                    "timestamp": t.timestamp,
                    "confidence": t.confidence,
                }
                for t in session.turns
            ],
        }
        with open(self._session_path(session.session_id), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _load_from_disk(self, session_id: str) -> Optional[Session]:
        """从磁盘加载会话。"""
        path = self._session_path(session_id)
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            session = Session(
                session_id=data["session_id"],
                created_at=data.get("created_at", time.time()),
                metadata=data.get("metadata", {}),
            )
            for t_data in data.get("turns", []):
                session.turns.append(Turn(
                    question=t_data["question"],
                    answer=t_data["answer"],
                    sources=t_data.get("sources", []),
                    timestamp=t_data.get("timestamp", time.time()),
                    confidence=t_data.get("confidence", 0.0),
                ))
            return session
        except Exception as exc:
            logger.error("加载会话失败: %s, 错误: %s", session_id, exc)
            return None

    def _load_existing_sessions(self) -> None:
        """启动时加载磁盘上已有的会话到缓存。"""
        if not os.path.isdir(self.persist_dir):
            return
        for filename in os.listdir(self.persist_dir):
            if filename.endswith(".json"):
                sid = filename[:-5]
                if sid not in self._sessions:
                    session = self._load_from_disk(sid)
                    if session:
                        self._sessions[sid] = session
        logger.info("已加载 %d 个历史会话", len(self._sessions))


# ═════════════════════════════════════════════════════════════════════════════
# 全局单例
# ═════════════════════════════════════════════════════════════════════════════

_default_manager: Optional[ConversationManager] = None


def get_conversation_manager() -> ConversationManager:
    """获取全局 ConversationManager 单例。"""
    global _default_manager
    if _default_manager is None:
        _default_manager = ConversationManager()
    return _default_manager
