"""记忆压缩与上下文装配（对应「问题二」记忆系统重构）。

设计思路（借鉴对话式 Agent 的「分层记忆 / 渐进式摘要」做法）：

记忆分三层，按「近期完整 + 远期压缩」组织，既不丢关键信息、又不撑爆上下文：

1. **近期窗口（verbatim window）**：最近 K 轮对话**完整保留**（来自
   messages.jsonl，不截断），但整体受 `history_char_budget` 字数预算约束。

2. **滚动摘要（rolling summary）**：超出近期窗口的更早对话，用 LLM 做
   **渐进式摘要**（recursive / progressive summarization）：每次把
   「上一版摘要 + 新滑出窗口的几轮」喂给 LLM，更新出一版紧凑摘要，写回
   memory.summary。于是无论对话多长，传给模型的「远期记忆」始终是固定大小。

3. **稳定事实（salient facts）**：从用户消息里抽取「确立的前提/设定」
   （如『武器暴击率 10%、战斗 5 级、选了侦察员』），单独长期保留，避免它们
   在摘要里被稀释——多轮计算/追问类问题尤其依赖这些前提。

对外主要接口：
- ``build_brief(mem)``                 → 给工具 Agent 的「记忆速览」（摘要+实体+事实）。
- ``build_history(messages, budget)``  → 给确定性/离线作答的近期对话历史（预算内）。
- ``compress_if_needed(mem, messages, llm)`` → 渐进式更新滚动摘要（按需）。
"""
from __future__ import annotations

import logging
import re
from typing import Optional

from .schema import ConversationMemory

logger = logging.getLogger("game_rag.memory")


def _est_len(text: str) -> int:
    return len(text or "")


class MemoryCompressor:
    """分层记忆：近期完整 + 远期滚动摘要 + 稳定事实。"""

    def __init__(self, llm=None,
                 recent_turns: int = 3,
                 history_char_budget: int = 1600,
                 summary_char_budget: int = 600,
                 compress_trigger_turns: int = 4):
        self.llm = llm
        # 近期窗口保留的「轮」数（1 轮 = 1 user + 1 assistant）
        self.recent_turns = max(1, recent_turns)
        # 传给模型的近期历史总字数预算
        self.history_char_budget = history_char_budget
        # 滚动摘要的目标字数上限
        self.summary_char_budget = summary_char_budget
        # 超过近期窗口多少轮才触发一次压缩（攒一批再压，省调用）
        self.compress_trigger_turns = max(1, compress_trigger_turns)

    # ------------------------------------------------------------------ #
    # 1) 记忆速览：摘要 + 稳定事实 + 活跃实体 + 约束（喂给工具 Agent）
    # ------------------------------------------------------------------ #
    def build_brief(self, mem: Optional[ConversationMemory]) -> str:
        if not mem:
            return ""
        bits: list[str] = []
        if mem.summary:
            bits.append(f"【早期对话摘要】{mem.summary}")
        if mem.salient_facts:
            bits.append("【已确立的前提】" + "；".join(mem.salient_facts[:6]))
        ents = "、".join(e["name"] for e in mem.active_entities[:5]
                         if e.get("confidence", 0) >= 0.3)
        if ents:
            bits.append(f"【活跃对象】{ents}")
        cons = "；".join(f"{k}={v}" for k, v in mem.constraints.items())
        if cons:
            bits.append(f"【约束】{cons}")
        return "\n".join(bits)

    # ------------------------------------------------------------------ #
    # 2) 近期历史：从完整 messages 里取最近 K 轮，受字数预算约束
    # ------------------------------------------------------------------ #
    def build_history(self, messages: list[dict],
                      budget: Optional[int] = None) -> list[dict]:
        """从完整消息日志取近期对话（不截断单条，但整体受字数预算）。

        从最新往回累加，超预算即停；保证传入模型的是**完整的最近几轮**，
        而不是「每条都被砍到 100 多字」的残缺信息。
        """
        if not messages:
            return []
        budget = self.history_char_budget if budget is None else budget
        # 只取最近 recent_turns 轮（2*K 条）作为候选，再按预算收敛
        tail = messages[-(self.recent_turns * 2):]
        picked: list[dict] = []
        total = 0
        for m in reversed(tail):
            c = m.get("content", "") or ""
            if total + _est_len(c) > budget and picked:
                break
            picked.append({"role": m.get("role", "user"), "content": c})
            total += _est_len(c)
        picked.reverse()
        return picked

    def note_turn_facts(self, mem: ConversationMemory, question: str) -> bool:
        """每轮即时抽取用户在问题里确立的稳定前提（数值/设定型），并入记忆。

        这样多轮计算/追问类问题（如『暴击率10%、战斗5级、侦察员』）的前提，
        从下一轮起就能稳定出现在记忆速览里，而不必等到触发压缩才被记录。
        """
        changed = False
        for fact in self._extract_facts([{"role": "user", "content": question}]):
            if fact not in mem.salient_facts:
                mem.salient_facts.append(fact)
                changed = True
        if changed:
            mem.salient_facts = mem.salient_facts[-8:]
        return changed

    # ------------------------------------------------------------------ #
    # 渐进式压缩：把滑出近期窗口的更早对话折叠进 mem.summary
    # ------------------------------------------------------------------ #
    def compress_if_needed(self, mem: ConversationMemory,
                           messages: list[dict]) -> bool:
        """按需更新滚动摘要。返回是否发生了压缩（便于调用方决定是否落盘）。

        触发条件：尚未被摘要覆盖、且已滑出近期窗口的「早期消息」攒够了
        `compress_trigger_turns` 轮。把这些早期消息（连同上一版摘要）交给 LLM
        重新总结，得到新的紧凑摘要。
        """
        n = len(messages)
        recent_start = max(0, n - self.recent_turns * 2)
        # 待压缩区间：[summary_upto, recent_start)
        start = max(0, mem.summary_upto)
        if recent_start - start < self.compress_trigger_turns * 2:
            return False
        to_fold = messages[start:recent_start]
        if not to_fold:
            return False

        convo = self._format_messages(to_fold)
        new_summary = self._summarize(mem.summary, convo)
        if not new_summary:
            return False
        mem.summary = new_summary
        mem.summary_upto = recent_start
        # 顺带抽取/合并稳定事实（规则兜底，不依赖 LLM）
        for fact in self._extract_facts(to_fold):
            if fact not in mem.salient_facts:
                mem.salient_facts.append(fact)
        mem.salient_facts = mem.salient_facts[-8:]
        return True

    # ------------------------------------------------------------------ #
    # 内部：LLM 渐进式摘要（不可用时退化为「保留要点的拼接裁剪」）
    # ------------------------------------------------------------------ #
    def _summarize(self, prev_summary: str, convo: str) -> str:
        if self.llm is not None and getattr(self.llm, "is_available",
                                            lambda: False)():
            try:
                raw = self.llm.chat([
                    {"role": "system", "content":
                     "你是对话记忆压缩器。请把【既有摘要】与【新增对话】融合，"
                     "重写成一段**紧凑、客观、信息密度高**的对话记忆摘要，"
                     f"控制在 {self.summary_char_budget} 字以内。要求：保留用户"
                     "确立的前提/设定、已问过的问题与已给出的关键结论、仍在追踪"
                     "的对象与约束；删除寒暄与冗余。只输出摘要正文本身。"},
                    {"role": "user", "content":
                     f"【既有摘要】{prev_summary or '（无）'}\n\n"
                     f"【新增对话】\n{convo}"},
                ])
                out = (raw or "").strip()
                if out:
                    return out[: self.summary_char_budget * 2]
            except Exception:  # noqa: BLE001
                logger.debug("LLM 摘要失败，回退规则裁剪", exc_info=True)
        # 回退：把既有摘要 + 新对话的用户问句拼起来并裁剪
        merged = (prev_summary + " ").strip()
        for line in convo.split("\n"):
            if line.startswith("用户："):
                merged += line[3:].strip() + "；"
        return merged.strip("；")[: self.summary_char_budget]

    # ------------------------------------------------------------------ #
    # 内部：稳定事实抽取（规则）——抓取「数值/设定」型陈述
    # ------------------------------------------------------------------ #
    _FACT_RE = re.compile(
        r"[^，。；\n]*?\d+\s*(?:%|％|级|点|个|颗|金|g|秒|天|心|格)[^，。；\n]*")

    @classmethod
    def _extract_facts(cls, messages: list[dict]) -> list[str]:
        facts: list[str] = []
        for m in messages:
            if m.get("role") != "user":
                continue
            for hit in cls._FACT_RE.findall(m.get("content", "")):
                h = hit.strip()
                if 3 <= len(h) <= 40:
                    facts.append(h)
        return facts

    @staticmethod
    def _format_messages(messages: list[dict]) -> str:
        out = []
        for m in messages:
            role = "用户" if m.get("role") == "user" else "助手"
            out.append(f"{role}：{(m.get('content', '') or '').strip()}")
        return "\n".join(out)
