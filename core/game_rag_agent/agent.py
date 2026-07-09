"""Memory-aware RAG Agent —— 编排层（v0.4）。

本轮升级（对应需求 1/2/3/4）：
  1. 用 LLM 结构化意图识别（IntentRecognizer）替代规则拆分：一次调用同时完成
     多问题拆分、意图、实体、所属板块、约束识别。
  2. 把"所属板块(category_hint)"贯穿到检索：先定板块再向下找（agentic / 确定性）。
  3. 搜不到时用 DynamicClarifier 生成"承接检索线索"的针对性追问，而非固定话术。
  4. 检索侧引入多查询扩展 / HyDE / MMR / CRAG 分级（在 retriever / agentic 内）。

一轮问答流程：
  读记忆 → 结构化意图识别(多子问题) → 逐子问题{记忆消解 → 板块感知检索
  → CRAG 决策(作答/动态追问)} → 合并 → 写 turns / 更新 memory → 计时&trace 落盘。
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from game_rag_common.timing import StepTimer, TimingSink
from game_rag_memory.conversation_manager import (ConversationManager,
                                                  MemoryResolver)
from game_rag_memory.memory_store import MemoryStore
from game_rag_memory.schema import Turn

from .tool_agent import ToolCallingAgent
from .llm import LLMClient, build_llm
from .prompts import build_messages, offline_answer
from .tools import KBTools
from .trace import AgentTrace

logger = logging.getLogger("game_rag.agent")


@dataclass
class AgentAnswer:
    answer: str
    answer_with_citations: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    conversation_id: str = ""
    turn_id: str = ""
    used_llm: bool = False
    needs_clarification: bool = False
    debug: dict[str, Any] = field(default_factory=dict)


class RAGAgent:
    """绑定单个 KB；对话与记忆按 conversation_id 隔离。"""

    def __init__(self, kb_dir: str | Path,
                 memory_root: str | Path = "data/memory",
                 retrieval_cfg=None, memory_cfg=None,
                 llm: Optional[LLMClient] = None,
                 retriever=None, agentic: bool = True,
                 max_agent_steps: int = 12,
                 time_budget_s: float = 90.0,
                 max_no_tool_calls: int = 3,
                 timing_sink: Optional[TimingSink] = None):
        from game_rag_builder.config import MemoryCfg
        from game_rag_retrieval.retriever import Retriever
        from game_rag_nlu.intent_recognizer import IntentRecognizer
        from game_rag_nlu.clarifier import DynamicClarifier

        self.kb_dir = Path(kb_dir)
        self.kb_id = self._infer_kb_id()
        self.game_name = self._infer_game_name()
        self.llm = llm or build_llm()
        # 支持注入「预加载」好的 retriever（需求 2：启动即预热）
        self.retriever = retriever or Retriever(
            self.kb_dir, retrieval_cfg=retrieval_cfg, llm=self.llm)
        # 确保 retriever 拿到 llm（多查询扩展 / HyDE 需要）
        self.retriever.set_llm(self.llm)

        mcfg = memory_cfg or MemoryCfg()
        self.mem_store = MemoryStore(memory_root)
        self.memory_mgr = ConversationManager(
            self.mem_store, self.kb_id,
            decay=mcfg.active_entity_decay,
            max_active=mcfg.max_active_entities)
        # 记忆消解器接入 LLM：启用对话式查询改写（修复「记忆形同虚设」）
        self.resolver = MemoryResolver(llm=self.llm)
        # 分层记忆压缩器（问题二）：近期完整 + 远期滚动摘要 + 稳定事实
        from game_rag_memory.memory_compressor import MemoryCompressor
        self.compressor = MemoryCompressor(llm=self.llm)
        self.tools = KBTools(self.retriever, self.retriever.store,
                             self.memory_mgr)
        self.agentic = agentic
        self.max_agent_steps = max_agent_steps
        self.timing_sink = timing_sink or TimingSink()

        # 结构化意图识别 + 动态澄清（澄清器/agent 注入游戏名，杜绝串到其它游戏）
        self.intent = IntentRecognizer(
            llm=self.llm, known_entities=self.retriever.known_entities)
        self.clarifier = DynamicClarifier(
            self.retriever.fuzzy, llm=self.llm, game_name=self.game_name)
        # opencode 式 function-calling 自主检索 Agent（统一入口）。
        # 其内部自带「不支持 function-calling 时回退确定性检索」的能力，
        # 故旧的 JSON-action AgenticRetriever 已移除。
        self.tool_agent = ToolCallingAgent(
            self.retriever, self.llm, game_name=self.game_name,
            max_steps=max(max_agent_steps, 12), clarifier=self.clarifier,
            time_budget_s=time_budget_s, max_no_tool_calls=max_no_tool_calls)

    def _infer_kb_id(self) -> str:
        man = self.kb_dir / "manifest.json"
        if man.exists():
            try:
                return json.loads(man.read_text(encoding="utf-8")).get(
                    "kb_id", self.kb_dir.name)
            except Exception:  # noqa: BLE001
                pass
        return self.kb_dir.name

    def _infer_game_name(self) -> str:
        """从 manifest 读取游戏名（缺省回退星露谷物语）。用于约束追问范围。"""
        man = self.kb_dir / "manifest.json"
        if man.exists():
            try:
                d = json.loads(man.read_text(encoding="utf-8"))
                return d.get("game_name") or d.get("name") or "星露谷物语"
            except Exception:  # noqa: BLE001
                pass
        return "星露谷物语"

    def set_llm(self, llm: LLMClient) -> None:
        self.llm = llm
        self.retriever.set_llm(llm)
        self.tool_agent.llm = llm
        self.intent.llm = llm
        self.clarifier.llm = llm
        self.resolver.llm = llm
        self.compressor.llm = llm

    # ------------------------- 会话管理透传 ----------------------------- #
    def new_conversation(self, title: str = "新对话"):
        return self.memory_mgr.new_conversation(title)

    def list_conversations(self):
        return self.memory_mgr.list()

    def delete_conversation(self, conv_id: str):
        self.memory_mgr.delete(conv_id)

    def get_memory(self, conv_id: str):
        return self.memory_mgr.get(conv_id)

    # ----------------------------- 主流程 ------------------------------- #
    def answer(self, conv_id: str, question: str, progress_cb=None) -> AgentAnswer:
        """一次问答的对外入口。

        这里只做一件额外的事：开一个 Langfuse「根 span」把整轮问答包起来，
        使其下所有子步骤（意图识别 / 检索 / 工具调用 / 多次 LLM 生成）借助
        OTEL 上下文自动嵌套成一棵完整调用树，并在 span 上挂 session_id=会话，
        便于在看板按会话聚合。追踪未启用时该包装为 no-op，行为与从前完全一致。
        """
        from game_rag_obs import get_tracer
        with get_tracer().span(
                "agent.answer", input=question,
                session_id=conv_id or "",
                metadata={"kb": self.kb_id, "game": self.game_name}) as root:
            ans = self._answer_impl(conv_id, question, progress_cb)
            try:
                root.update(
                    output=ans.answer,
                    metadata={"used_llm": ans.used_llm,
                              "needs_clarification": ans.needs_clarification,
                              "n_citations": len(ans.citations),
                              "conversation_id": ans.conversation_id,
                              "total_ms": ans.debug.get("timing", {})
                              .get("total_ms")})
            except Exception:  # noqa: BLE001
                logger.debug("root span 更新失败", exc_info=True)
            return ans

    def _answer_impl(self, conv_id: str, question: str,
                     progress_cb=None) -> AgentAnswer:
        """progress_cb(event: dict)：可选，用于把思考/检索过程实时推给前端（需求 5）。"""
        def emit(**ev):
            if progress_cb:
                try:
                    progress_cb(ev)
                except Exception:  # noqa: BLE001
                    pass

        timer = StepTimer("answer", sink=self.timing_sink,
                          meta={"kb": self.kb_id, "q": question[:40]})
        trace = AgentTrace()

        mem = self.memory_mgr.get(conv_id)
        if mem is None:
            mem = self.memory_mgr.new_conversation()
            conv_id = mem.conversation_id

        # 结构化意图识别（LLM 优先）：拆分 + 意图 + 实体 + 板块 + 约束
        emit(phase="intent", note="理解并拆分问题")
        with timer.step("intent_recognition"):
            subqueries = self.intent.recognize(question)
        trace.add("intent", count=len(subqueries),
                  items=[s.to_dict() for s in subqueries])

        sub_results: list[dict[str, Any]] = []
        any_llm = False
        all_citations: list[dict[str, Any]] = []
        clarifications: list[str] = []
        first_trace: dict[str, Any] = {}

        for si, sq in enumerate(subqueries):
            with timer.step("memory_resolve", q=sq.text[:30]):
                rq, resolve_info = self.resolver.resolve(sq.text, mem)

            if len(subqueries) > 1:
                emit(phase="subquestion", index=si + 1, total=len(subqueries),
                     note=f"处理子问题 {si + 1}/{len(subqueries)}")
            emit(phase="retrieve", note="检索知识库并核对证据")
            with timer.step("retrieve", mode="agentic" if self.agentic
                            else "deterministic", category=sq.category_hint):
                try:
                    ans_body, cites, retr_trace, used_llm, ask = \
                        self._answer_subquestion(conv_id, sq, rq,
                                                 progress_cb=progress_cb)
                except Exception as e:  # noqa: BLE001
                    # 任意子问题检索/作答异常都不应让整轮问答崩溃（需求 2）
                    logger.warning("子问题处理失败，跳过：%s", e, exc_info=True)
                    emit(phase="error", note="该子问题检索失败，已跳过")
                    ans_body, cites, retr_trace, used_llm, ask = (
                        "", [], {"resolved_query": rq, "error": str(e)[:200]},
                        False, None)

            any_llm = any_llm or used_llm
            if si == 0:
                first_trace = retr_trace
            if ask:
                clarifications.append(ask)
                trace.add("clarify", sub=si, message=ask)
            else:
                base = len(all_citations)
                for c in cites:
                    c = dict(c)
                    c["index"] = base + c.get("index", 1)
                    all_citations.append(c)
                if ans_body:
                    sub_results.append({"q": sq.text, "answer": ans_body})

            try:
                analysis = self.retriever.analyzer.analyze(rq)
                # 用结构化识别到的实体补充（LLM 识别往往更全）
                for e in sq.entities:
                    if e not in analysis.entities:
                        analysis.entities.append(e)
                turns = self.mem_store.load_turns(self.kb_id, conv_id)
                turn = Turn(
                    turn_id=f"turn_{len(turns)+1:04d}",
                    user_query=sq.text, resolved_query=rq,
                    intent=sq.intent, entities_used=analysis.entities,
                    chunks_used=[c.get("chunk_id", "") for c in cites],
                    # 仅作 LLM 记忆上下文（非展示用）：放宽到 240 字，让追问
                    # 的指代/省略消解更可靠；界面历史回显改由 messages.jsonl 提供。
                    answer_summary=(ask or ans_body)[:240])
                with timer.step("update_memory", q=sq.text[:30]):
                    self.memory_mgr.update_after_turn(mem, analysis, turn)
            except Exception:  # noqa: BLE001
                logger.debug("记忆更新失败", exc_info=True)

        emit(phase="compose", note="整理最终答案")
        body = self._compose_final(sub_results, clarifications)
        from .llm import sanitize_answer, normalize_whitespace
        body = normalize_whitespace(sanitize_answer(body))

        # 持久化「展示用」完整消息（修复历史回答被截断 / 与展示不一致）：
        # 这里写入的是**用户原始问题**与**完整最终答案正文**，作为对话历史
        # 回显的唯一可靠来源；turns.jsonl 的摘要仅供 LLM 记忆上下文使用。
        try:
            self.mem_store.append_message(self.kb_id, conv_id, "user", question)
            self.mem_store.append_message(self.kb_id, conv_id, "assistant", body)
            # 渐进式记忆压缩（问题二）：把滑出近期窗口的早期对话折叠进滚动摘要，
            # 控制后续传给模型的上下文规模；按需触发，省调用。
            with timer.step("memory_compress"):
                self.compressor.note_turn_facts(mem, question)
                msgs = self.mem_store.load_messages(self.kb_id, conv_id)
                self.compressor.compress_if_needed(mem, msgs)
                self.mem_store.save_memory(mem)
        except Exception:  # noqa: BLE001
            logger.debug("展示消息落盘 / 记忆压缩失败", exc_info=True)
        from game_rag_retrieval.context_packer import format_citations
        cites_text = format_citations(all_citations)
        # 需求 3：正文（body）不再附引用清单，引用改由「引用来源」标签页查看。
        # answer_with_citations 仍保留拼接版本，供需要时使用。
        answer_with_cites = body
        if cites_text and "引用来源" not in body:
            answer_with_cites = f"{body}\n\n---\n{cites_text}"

        timing = timer.finish()
        trace.add("done", total_ms=timing["total_ms"])

        debug = {
            "conversation_id": conv_id,
            "memory": mem.to_dict(),
            "sub_questions": [s.to_dict() for s in subqueries],
            "retrieval_trace": first_trace or {"resolved_query": question},
            "agent_trace": trace.to_dict(),
            "timing": timing,
            "citations": all_citations,
            "clarifications": clarifications,
        }
        self._persist_trace(conv_id, question, debug, any_llm)

        return AgentAnswer(
            answer=body, answer_with_citations=answer_with_cites,
            citations=all_citations, conversation_id=conv_id,
            turn_id=f"turn_{len(self.mem_store.load_turns(self.kb_id, conv_id)):04d}",
            used_llm=any_llm,
            needs_clarification=bool(clarifications and not sub_results),
            debug=debug)

    # ------------------- 单个子问题的检索 + 作答 ------------------- #
    def _answer_subquestion(self, conv_id: str, sq, rq: str, progress_cb=None):
        """返回 (answer_body, citations, retr_trace, used_llm, ask_user)。

        sq: SubQuery（含 intent / entities / category_hint / constraints）。
        """
        mem_brief = self._mem_brief(conv_id)
        cat = sq.category_hint

        # 输入本身就太模糊：直接动态澄清，不浪费检索
        if sq.needs_clarification and len(rq.strip()) <= 4:
            ask = self.clarifier.build(rq, category_hint=cat,
                                       entities=sq.entities).message
            return "", [], {"resolved_query": rq, "mode": "clarify_first",
                            "category": cat}, False, ask

        if self.agentic:
            # 统一用 function-calling 自主检索（每次工具返回完整内容）；
            # tool_agent 内部在模型不支持 function-calling 时自动回退确定性检索。
            ar = self.tool_agent.run(rq, memory_brief=mem_brief,
                                     category_hint=cat, progress_cb=progress_cb)
            retr_trace = {"resolved_query": rq, "mode": "tool_agent",
                          "category": cat, "steps": ar.steps,
                          "context_preview": ar.context_preview,
                          "grade": ar.grade, "used_llm": ar.used_llm}
            if ar.ask_user:
                return "", ar.citations, retr_trace, ar.used_llm, ar.ask_user
            if ar.answer:
                return ar.answer, ar.citations, retr_trace, True, None
            # 无最终答案但有完整证据 → 据完整正文组织答案
            body = self._compose_from_context(rq, ar)
            return body, ar.citations, retr_trace, bool(ar.context_preview), None

        # 确定性模式：板块感知检索 + CRAG 决策
        res = self.retriever.retrieve(rq, category_hint=cat or None)
        retr_trace = res.trace
        crag = res.trace.get("relevance", {}).get("crag", {})
        label = crag.get("label", "wrong")
        if not res.context.used or label == "wrong":
            near = [c.get("title", "") for c in res.citations][:3]
            ask = self.clarifier.build(
                rq, category_hint=cat, entities=sq.entities,
                keywords=res.analysis.keywords, near_pages=near,
                grade=crag).message
            return "", [], retr_trace, False, ask

        history = self._recent_history(conv_id)
        used_llm = False
        if self.llm.is_available():
            try:
                body = self.llm.chat(build_messages(
                    rq, res.context.text, history))
                used_llm = True
            except Exception:  # noqa: BLE001
                body = offline_answer(rq, [c.text for c in res.context.used], "")
        else:
            body = offline_answer(rq, [c.text for c in res.context.used], "")
        return body, [dict(c) for c in res.citations], retr_trace, used_llm, None

    def _compose_from_context(self, rq: str, ar) -> str:
        if not ar.context_preview:
            return "知识库中未找到足够信息回答该问题。"
        # 有 LLM：据多跳已收集的证据直接组织答案（早停/超预算后的收敛作答）
        if self.llm and self.llm.is_available():
            try:
                return self.llm.chat(build_messages(
                    rq, ar.context_preview, ""))
            except Exception:  # noqa: BLE001
                pass
        return ("以下为检索到的相关片段：\n\n" + ar.context_preview)

    def _compose_final(self, sub_results: list[dict[str, Any]],
                       clarifications: list[str]) -> str:
        parts: list[str] = []
        if len(sub_results) > 1:
            for i, r in enumerate(sub_results, 1):
                parts.append(f"**问题{i}：{r['q']}**\n{r['answer']}")
        elif sub_results:
            parts.append(sub_results[0]["answer"])
        if clarifications:
            uniq = list(dict.fromkeys(clarifications))
            parts.append("\n".join(uniq))
        return "\n\n".join(parts) if parts else "（无回答）"

    # --------------------------- 辅助 --------------------------- #
    def _mem_brief(self, conv_id: str) -> str:
        """记忆速览（问题二）：滚动摘要 + 稳定事实 + 活跃实体 + 约束。"""
        mem = self.memory_mgr.get(conv_id)
        return self.compressor.build_brief(mem)

    def _recent_history(self, conv_id: str, n: int = 4) -> list[dict]:
        """近期对话历史（问题二）：取自**完整**消息日志、受字数预算约束，
        不再是被截断到 100 多字的残缺摘要。"""
        messages = self.mem_store.load_messages(self.kb_id, conv_id)
        if messages:
            return self.compressor.build_history(messages)
        # 向后兼容：没有 messages.jsonl 的旧对话，退回 turns 摘要
        out: list[dict] = []
        for t in self.mem_store.load_turns(self.kb_id, conv_id)[-n:]:
            out.append({"role": "user", "content": t.user_query})
            if t.answer_summary:
                out.append({"role": "assistant", "content": t.answer_summary})
        return out

    def _persist_trace(self, conv_id: str, question: str,
                       debug: dict, used_llm: bool) -> None:
        try:
            path = self.mem_store._conv_dir(self.kb_id, conv_id) / "trace.jsonl"
            rec = {"user_query": question, "used_llm": used_llm,
                   "retrieval_trace": debug.get("retrieval_trace"),
                   "agent_trace": debug.get("agent_trace"),
                   "timing": debug.get("timing"),
                   "citations": debug.get("citations"),
                   "clarifications": debug.get("clarifications")}
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001
            logger.debug("trace 落盘失败", exc_info=True)
