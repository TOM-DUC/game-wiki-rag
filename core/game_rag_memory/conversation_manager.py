"""会话管理 + 记忆解析（指代消解）。

ConversationManager：新建/切换/删除对话，维护活跃实体（带衰减）。
MemoryResolver：把省略/指代型追问（「那雨天呢？」「她在哪？」）借助
活跃实体与约束补全成自包含 query，再交给检索。
"""
from __future__ import annotations

import re
import uuid
from typing import Optional

from .memory_store import MemoryStore
from .schema import ConversationMemory, Turn


class ConversationManager:
    def __init__(self, store: MemoryStore, kb_id: str,
                 decay: float = 0.85, max_active: int = 6):
        self.store = store
        self.kb_id = kb_id
        self.decay = decay
        self.max_active = max_active

    def new_conversation(self, title: str = "新对话") -> ConversationMemory:
        conv_id = "conv_" + uuid.uuid4().hex[:8]
        mem = ConversationMemory(conversation_id=conv_id, kb_id=self.kb_id,
                                 title=title)
        self.store.save_memory(mem)
        return mem

    def get(self, conv_id: str) -> Optional[ConversationMemory]:
        return self.store.load_memory(self.kb_id, conv_id)

    def list(self) -> list[dict]:
        return self.store.list_conversations(self.kb_id)

    def delete(self, conv_id: str) -> None:
        self.store.delete_conversation(self.kb_id, conv_id)

    # ----------------------- 更新活跃实体 ----------------------- #
    def update_after_turn(self, mem: ConversationMemory, analysis,
                          turn: Turn) -> None:
        from datetime import datetime, timezone
        # 旧实体衰减
        for ae in mem.active_entities:
            ae["confidence"] = round(ae.get("confidence", 1.0) * self.decay, 3)
        # 本轮命中实体置顶/增强
        existing = {ae["name"]: ae for ae in mem.active_entities}
        for name in analysis.entities:
            if name in existing:
                existing[name]["confidence"] = 1.0
            else:
                mem.active_entities.append(
                    {"name": name, "type": "", "confidence": 1.0})
        # 过滤低置信 + 截断
        mem.active_entities = [
            ae for ae in mem.active_entities if ae["confidence"] >= 0.2]
        mem.active_entities.sort(key=lambda x: x["confidence"], reverse=True)
        mem.active_entities = mem.active_entities[: self.max_active]

        # 约束 / 话题
        if analysis.seasons:
            mem.constraints["game_stage"] = analysis.seasons[0]
        topics = analysis.keywords[:3]
        mem.recent_topics = list(dict.fromkeys(topics + mem.recent_topics))[:8]
        mem.updated_at = datetime.now(timezone.utc).isoformat()
        if mem.title == "新对话" and turn.user_query:
            mem.title = turn.user_query[:18]
        self.store.save_memory(mem)
        self.store.append_turn(self.kb_id, mem.conversation_id, turn)


# 触发指代消解的信号
_PRONOUN = re.compile(r"她|他|它|他们|她们|这个|那个|这只|那只|这种")
_ELLIPSIS = re.compile(r"^(那|前期呢|雨天呢|呢)|呢[？?]?$|^(春季|夏季|秋季|冬季|前期|后期)$")


# 触发指代消解的信号
_PRONOUN = re.compile(r"她|他|它|他们|她们|这个|那个|这只|那只|这种|此")
_ELLIPSIS = re.compile(r"^(那|前期呢|雨天呢|呢)|呢[？?]?$|^(春季|夏季|秋季|冬季|前期|后期)$")
# 主语缺失/话题延续信号：以动词或属性词开头、无明确实体的短句
# （如「做成熏鱼划算不」「怎么钓」「在哪买」「多少钱」「划算吗」）。
_TOPIC_CONT = re.compile(
    r"^(做成|做法|怎么|如何|在哪|哪里|多少|价格|售价|划算|值不值|能不能|可以|有没有|要|用|送|钓|种|养|抓|挖)"
    r"|(划算|值得|怎么样|如何|多少钱|在哪|呢)[?？]?$")


class MemoryResolver:
    """把省略/指代/话题延续型追问借助会话记忆补全成自包含 query。

    优先用 LLM 做「对话式查询改写」(conversational query rewriting)：
    结合最近几轮对话 + 活跃实体 + 约束，把口语化追问改写为独立、完整、
    可直接检索的查询。LLM 不可用时回退到规则注入（把高置信活跃实体与季节
    约束并入 query）。这是问题「记忆形同虚设」的核心修复点。
    """

    def __init__(self, llm=None):
        self.llm = llm

    def resolve(self, query: str, mem: Optional[ConversationMemory]
                ) -> tuple[str, dict]:
        info = {"applied": False, "reason": "", "injected_entities": [],
                "injected_constraints": {}, "method": ""}
        if mem is None:
            return query, info

        top = [ae["name"] for ae in mem.active_entities
               if ae.get("confidence", 0) >= 0.3][:3]
        stage = mem.constraints.get("game_stage")
        has_context = bool(top or stage or mem.recent_topics)

        # 是否需要借助上下文：代词 / 省略 / 话题延续 / 短句 / 缺少自身实体
        q = query.strip()
        self_contained = self._has_explicit_entity(q, mem)
        needs = (bool(_PRONOUN.search(q)) or bool(_ELLIPSIS.search(q))
                 or bool(_TOPIC_CONT.search(q)) or len(q) <= 8
                 or not self_contained)
        if not needs or not has_context:
            return query, info

        # 1) LLM 对话式改写（最准确）
        if self.llm is not None and getattr(self.llm, "is_available",
                                            lambda: False)():
            rewritten = self._rewrite_with_llm(q, mem, top, stage)
            if rewritten and rewritten != q:
                info.update(applied=True, method="llm_rewrite",
                            reason="LLM 对话式查询改写",
                            injected_entities=top,
                            injected_constraints={"game_stage": stage}
                            if stage else {})
                return rewritten, info

        # 2) 规则兜底：把活跃实体 + 季节真正并入 query（而非仅括号标注）
        parts = []
        # 若 query 已含某实体则不重复注入
        inject_ents = [e for e in top if e and e not in q]
        if inject_ents:
            parts.append(inject_ents[0])           # 主语优先用最高置信实体
        if stage and stage not in q:
            parts.append(stage)
        if not parts:
            return query, info
        resolved = "".join(parts) + q
        info.update(applied=True, method="rule_merge",
                    reason="规则注入活跃实体/季节约束",
                    injected_entities=inject_ents,
                    injected_constraints={"game_stage": stage} if stage else {})
        return resolved, info

    @staticmethod
    def _has_explicit_entity(query: str, mem: ConversationMemory) -> bool:
        """query 是否已自带一个（记忆中的）实体作为主语。"""
        for ae in mem.active_entities:
            name = ae.get("name", "")
            if len(name) >= 2 and name in query:
                return True
        return False

    def _rewrite_with_llm(self, query: str, mem: ConversationMemory,
                          top: list[str], stage: Optional[str]) -> Optional[str]:
        try:
            recent = "；".join(mem.recent_topics[:5]) or "（无）"
            ents = "、".join(top) or "（无）"
            cons = stage or "（无）"
            raw = self.llm.chat([
                {"role": "system", "content":
                    "你是对话式检索的查询改写器。根据【对话上下文】把用户最新的"
                    "口语化、省略主语或含指代的追问，改写成一句**自包含、信息完整、"
                    "可直接用于检索**的查询：补全省略的主语/对象、代词指向、隐含的"
                    "季节或条件。只输出改写后的查询本身，不要解释，不要加引号。"
                    "若原句已完整，则原样输出。"},
                {"role": "user", "content":
                    f"【对话上下文】近期话题：{recent}；活跃对象：{ents}；"
                    f"已知约束：{cons}\n【用户追问】{query}"},
            ])
            out = (raw or "").strip().strip("\"'“”")
            # 防御：改写结果异常（太长/空）时放弃
            if out and 1 <= len(out) <= 60:
                return out
        except Exception:  # noqa: BLE001
            return None
        return None
