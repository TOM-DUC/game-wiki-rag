"""会话记忆数据模型。

memory.json：对话级别的可持久状态（活跃实体、目标、约束、近期话题）。
turns.jsonl：逐轮记录（原始/补全 query、意图、用到的实体与 chunk、回答摘要）。
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ActiveEntity:
    name: str
    type: str = ""
    confidence: float = 1.0


@dataclass
class ConversationMemory:
    conversation_id: str
    kb_id: str
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    title: str = "新对话"
    active_entities: list[dict[str, Any]] = field(default_factory=list)
    active_goals: list[str] = field(default_factory=list)
    constraints: dict[str, Any] = field(default_factory=dict)
    recent_topics: list[str] = field(default_factory=list)
    # 滚动摘要（记忆压缩）：把较早的对话渐进式总结成一段紧凑文本，作为长期
    # 记忆随上下文传入，避免「逐字累积」导致上下文爆炸（对应「问题二」）。
    summary: str = ""
    # 摘要已覆盖到第几条消息（messages.jsonl 的下标，含），用于增量压缩。
    summary_upto: int = 0
    # 用户在对话中确立的稳定前提/事实（如「武器暴击率10%、战斗5级、侦察员」）。
    salient_facts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ConversationMemory":
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class Turn:
    turn_id: str
    user_query: str
    resolved_query: str
    intent: str = ""
    entities_used: list[str] = field(default_factory=list)
    chunks_used: list[str] = field(default_factory=list)
    answer_summary: str = ""
    feedback: Optional[str] = None
    created_at: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)
