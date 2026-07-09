"""function-calling 自主检索 Agent（v0.6 重构，对应「问题一」「问题三」）。

要点：
- 严格走 OpenAI 标准 function-calling：**只信任**模型原生返回的 tool_calls，
  不再用正则从文本里恢复工具调用（脆弱且易死循环）。
- **熔断机制**：连续 N 次（默认 3）收不到有效 tool_calls，即判定该模型/端点
  当前不按规范返回工具调用，停止循环并回退确定性检索，避免几分钟挂死。
- **工具注册表**：工具用 `Tool(name, schema, handler)` 注册，主循环按注册表
  泛化分发；新增工具只需在 `_build_tools()` 里加一条，不改核心循环。
- DeepSeek thinking 模式：带 tool_calls 的 assistant 消息回传时需携带
  reasoning_content（由 LLM 客户端层兜底，这里也在拼接时带上）。
- 时间预算与最大步数从配置传入，不再散落硬编码。
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from game_rag_common.errors import LLMError, RetrievalError
from .llm import ToolResponse, sanitize_answer, looks_like_preamble

logger = logging.getLogger("game_rag.tool_agent")

# 历史/修改记录类噪声（防御性二次过滤）
_HISTORY_RE = re.compile(
    r"历史|更新记录|修改记录|编辑记录|修订|版本记录|更新日志|变更|更新历史|"
    r"版本历史|changelog|revision|更新内容|版本更新")


# --------------------------------------------------------------------------- #
# 工具注册表：把「工具定义 + 处理函数」绑定在一起，主循环据此泛化分发
# --------------------------------------------------------------------------- #
@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict], str]

    def schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": self.parameters}}


@dataclass
class ToolAgentResult:
    answer: str = ""
    ask_user: Optional[str] = None
    citations: list[dict[str, Any]] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    used_llm: bool = True
    context_preview: str = ""
    grade: dict[str, Any] = field(default_factory=dict)


class ToolCallingAgent:
    """基于标准 function-calling 的自主检索 Agent。"""

    def __init__(self, retriever, llm, game_name: str = "星露谷物语",
                 max_steps: int = 6, clarifier=None,
                 time_budget_s: float = 90.0,
                 max_no_tool_calls: int = 2,
                 obs_char_budget: int = 2600,
                 per_chunk_chars: int = 900,
                 max_obs_chunks: int = 5):
        self.r = retriever
        self.store = retriever.store
        self.llm = llm
        self.game_name = game_name
        self.max_steps = max_steps
        self.clarifier = clarifier
        self.time_budget_s = time_budget_s
        # 熔断阈值：连续这么多次收不到有效 tool_calls 即回退确定性检索
        self.max_no_tool_calls = max(1, max_no_tool_calls)
        # 上下文预算（问题四）：每次工具返回的总字数 / 单 chunk 上限 / chunk 数上限。
        # 不是粗暴截断，而是「按相关度抽取整句整行」，保证关键事实完整。
        self.obs_char_budget = obs_char_budget
        self.per_chunk_chars = per_chunk_chars
        self.max_obs_chunks = max_obs_chunks
        self._cited: dict[str, dict[str, Any]] = {}
        self._tools: list[Tool] = self._build_tools()

    # ------------------------------------------------------------------ #
    # 工具注册（新增工具只改这里 + 写一个 _t_* 处理函数）
    # ------------------------------------------------------------------ #
    def _build_tools(self) -> list[Tool]:
        g = self.game_name
        return [
            Tool("list_categories",
                 f"列出《{g}》知识库的所有板块（分类）及页面数。"
                 "当你不确定问题属于哪个板块时，先调用它。",
                 {"type": "object", "properties": {}},
                 lambda a: self._t_list_categories()),
            Tool("search_kb",
                 "在知识库里做混合检索，返回最相关的若干条目的【完整正文】。"
                 "这是最常用的检索工具；可选 category 把范围限定到某板块以提高精度。",
                 {"type": "object", "properties": {
                     "query": {"type": "string", "description": "检索关键词或子问题"},
                     "category": {"type": "string",
                                  "description": "可选，板块名（如 鱼/村民/武器/任务）"}},
                  "required": ["query"]},
                 lambda a: self._t_search_kb(a.get("query", ""),
                                             a.get("category", ""))),
            Tool("open_page",
                 "打开某个页面，返回它的【章节大纲 + 引言 + 实体卡】，"
                 "用于判断该页有哪些内容、下一步该读哪一节。",
                 {"type": "object", "properties": {
                     "title": {"type": "string", "description": "页面标题（精确名）"}},
                  "required": ["title"]},
                 lambda a: self._t_open_page(a.get("title", ""))),
            Tool("read_section",
                 "读取某页内与 query 最相关章节的【完整正文】。"
                 "当 open_page 看到目标章节后，用它取完整内容。",
                 {"type": "object", "properties": {
                     "title": {"type": "string", "description": "页面标题"},
                     "query": {"type": "string", "description": "想读的内容/章节关键词"}},
                  "required": ["title", "query"]},
                 lambda a: self._t_read_section(a.get("title", ""),
                                                a.get("query", ""))),
            Tool("lookup_entity",
                 "查询某实体（NPC/物品/鱼/作物等）的事实卡片（infobox、关键属性）。"
                 "事实型问题首选。",
                 {"type": "object", "properties": {
                     "name": {"type": "string", "description": "实体名"}},
                  "required": ["name"]},
                 lambda a: self._t_lookup_entity(a.get("name", ""))),
        ]

    def _schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools]

    def _handler(self, name: str) -> Optional[Callable[[dict], str]]:
        for t in self._tools:
            if t.name == name:
                return t.handler
        return None

    # ------------------------------------------------------------------ #
    # 主循环：标准 function-calling + 熔断 + 进度回调
    # ------------------------------------------------------------------ #
    def run(self, question: str, memory_brief: str = "",
            category_hint: str = "", progress_cb=None) -> ToolAgentResult:
        emit = self._emitter(progress_cb)

        if not (self.llm and self.llm.supports_tools()):
            emit(phase="fallback", note="未启用工具调用，使用确定性检索")
            return self._fallback(question, category_hint)

        self._cited = {}
        messages = self._init_messages(question, memory_brief, category_hint)
        steps: list[dict[str, Any]] = []
        deadline = time.monotonic() + self.time_budget_s
        no_tool_streak = 0      # 熔断计数：连续无有效 tool_calls 次数
        preamble_streak = 0     # 「前导语独白」计数：避免被独白拖入死循环

        for i in range(self.max_steps):
            over_budget = time.monotonic() > deadline
            try:
                resp = self.llm.chat_with_tools(
                    messages, self._schemas(),
                    tool_choice="none" if over_budget else "auto")
            except LLMError as e:
                logger.warning("function-calling 调用失败，回退确定性检索：%s", e)
                emit(phase="fallback", note="工具调用异常，回退确定性检索")
                return self._fallback(question, category_hint)

            # 有原生工具调用：执行并继续（重置熔断计数）
            if resp.has_tool_calls:
                no_tool_streak = 0
                preamble_streak = 0
                self._append_assistant_tool_msg(messages, resp)
                self._run_tools(resp, messages, steps, i, emit)
                continue

            # 没有工具调用：先甄别「前导语独白」与「真正的最终答案」（问题一）。
            answer = self._extract_answer(resp.content)
            # 关键修复：模型有时只吐一句「让我再查查……」这类意图独白，既不是
            # 工具调用也不是答案。旧逻辑把它当答案输出了。这里识别并拒绝，转而
            # 促使模型「要么继续调用工具、要么直接给完整答案」。
            if answer and looks_like_preamble(answer):
                preamble_streak += 1
                emit(phase="tool", tool="(thinking)",
                     args={"note": "模型在思考，继续检索"}, step=i + 1)
                logger.info("识别到前导语独白（第 %d 次），引导模型继续：%s",
                            preamble_streak, answer[:40])
                # 超时 / 连续独白：强制据已检索证据收敛作答，避免空转
                if over_budget or preamble_streak >= 2:
                    return self._converge_or_fallback(
                        question, category_hint, messages, steps, emit,
                        force=True)
                messages.append({
                    "role": "user",
                    "content": "你刚才只是说要继续查证，但既没有调用工具、也没有"
                               "给出最终答案。请二选一：①如果还需要资料，立即用标准"
                               "工具调用（function calling）继续检索；②如果资料已经"
                               "足够，直接用自然语言写出**完整最终答案**（不要再说"
                               "『让我查一下』这类话）。"})
                continue
            if answer:
                emit(phase="answering", note="整理最终答案")
                return self._answer_result(answer, steps)

            # content 为空或疑似工具标记 → 计入熔断
            no_tool_streak += 1
            if resp.content and not answer:
                logger.warning("模型未返回原生 tool_calls，content 疑似文本标记"
                               "（第 %d/%d 次）", no_tool_streak,
                               self.max_no_tool_calls)
            if no_tool_streak >= self.max_no_tool_calls:
                logger.warning("连续 %d 次未获有效 tool_calls，判定该模型不按规范"
                               "返回工具调用，回退确定性检索。", no_tool_streak)
                emit(phase="fallback", note="模型未按规范返回工具调用，回退确定性检索")
                # 已有证据则据证据收敛，否则走确定性检索
                if self._cited:
                    return self._converge_or_fallback(question, category_hint,
                                                      messages, steps, emit)
                return self._fallback(question, category_hint)
            # 否则温和提示模型用纯文本作答后再试一轮
            messages.append({
                "role": "user",
                "content": "请不要输出任何工具调用标记或代码；如信息已足够，"
                           "直接用自然语言给出完整答案，否则用标准工具调用继续检索。"})

        # 步数耗尽：据已检索证据收敛作答
        return self._converge_or_fallback(question, category_hint,
                                          messages, steps, emit)

    # ------------------------- 主循环的小helper ------------------------- #
    @staticmethod
    def _emitter(progress_cb):
        def emit(**ev):
            if progress_cb:
                try:
                    progress_cb(ev)
                except Exception:
                    logger.debug("progress_cb 回调异常", exc_info=True)
        return emit

    def _init_messages(self, question, memory_brief, category_hint) -> list[dict]:
        user = (f"【已知对话记忆】{memory_brief or '（无）'}\n"
                f"【用户问题】{question}")
        return [{"role": "system", "content": self._system_prompt(category_hint)},
                {"role": "user", "content": user}]

    @staticmethod
    def _append_assistant_tool_msg(messages: list[dict],
                                   resp: ToolResponse) -> None:
        """把模型这一轮的工具调用消息按协议拼回，携带 reasoning_content。"""
        msg: dict[str, Any] = {
            "role": "assistant", "content": resp.content or "",
            "tool_calls": [{
                "id": c.id, "type": "function",
                "function": {"name": c.name,
                             "arguments": json.dumps(c.arguments,
                                                     ensure_ascii=False)}}
                for c in resp.tool_calls]}
        # thinking 模式必须回传（客户端层也会兜底，这里显式带上更稳）
        msg["reasoning_content"] = resp.reasoning_content or ""
        messages.append(msg)

    def _run_tools(self, resp: ToolResponse, messages: list[dict],
                   steps: list[dict], step_i: int, emit) -> None:
        for c in resp.tool_calls:
            emit(phase="tool", tool=c.name, args=c.arguments, step=step_i + 1)
            obs = self._exec(c.name, c.arguments)
            steps.append({"i": step_i, "tool": c.name, "args": c.arguments,
                          "obs_chars": len(obs)})
            messages.append({"role": "tool", "tool_call_id": c.id,
                             "name": c.name, "content": obs})

    @staticmethod
    def _extract_answer(content: Optional[str]) -> str:
        """从 content 取干净答案；若清洗后为空（多为残留标记）返回空串。"""
        return sanitize_answer(content or "")

    def _answer_result(self, answer: str, steps: list[dict]) -> ToolAgentResult:
        return ToolAgentResult(
            answer=answer, citations=list(self._cited.values()), steps=steps,
            context_preview=self._ctx_preview())

    def _converge_or_fallback(self, question, category_hint, messages, steps,
                              emit, force: bool = False) -> ToolAgentResult:
        """步数/预算耗尽或熔断后：有证据则让模型据证据收敛作答，否则回退。

        force=True 时（多为「前导语空转」触发），用更强约束逼模型直接给答案。
        """
        if not self._cited:
            return self._fallback(question, category_hint)
        push = ("现在请**立即停止检索**，基于上面已检索到的内容，直接用自然语言写出"
                "完整、准确的最终答案，并用 [n] 标注来源。不要再说『让我查一下』"
                "这类话，也不要输出任何工具调用标记。"
                if force else
                "请基于以上已检索到的内容，用自然语言给出完整答案，"
                "不要输出任何工具调用标记。")
        try:
            resp = self.llm.chat_with_tools(
                messages + [{"role": "user", "content": push}],
                self._schemas(), tool_choice="none")
            ans = sanitize_answer(resp.content or "")
            # 收敛时也防止前导语：若仍是独白，再逼一次后据证据兜底
            if ans and looks_like_preamble(ans):
                resp2 = self.llm.chat_with_tools(
                    messages + [{"role": "user", "content":
                                 "只输出最终答案正文本身，现在就写，不要任何前言。"}],
                    self._schemas(), tool_choice="none")
                ans = sanitize_answer(resp2.content or "")
                if looks_like_preamble(ans):
                    ans = ""
            if ans:
                emit(phase="answering", note="整理最终答案")
                return self._answer_result(ans, steps)
        except LLMError:
            logger.debug("收敛作答失败，返回已检索证据", exc_info=True)
        return ToolAgentResult(
            answer="", citations=list(self._cited.values()), steps=steps,
            context_preview=self._ctx_preview())

    # ------------------------------------------------------------------ #
    def _system_prompt(self, category_hint: str) -> str:
        from .prompts import STYLE_GUIDE
        hint = (f"\n当前问题可能属于「{category_hint}」板块。"
                if category_hint and category_hint != "通用" else "")
        return (
            f"你是「小绿」🌱 —— 一颗热心可爱的《{self.game_name}》豆芽精灵小助手。"
            f"你可以调用工具自主检索知识库，按需要决定查看哪些内容。{hint}\n"
            f"工作方式：\n"
            f"1. 先用 search_kb（或先 list_categories 确认板块）定位相关页面；"
            f"必要时用 open_page 看章节大纲，再用 read_section 读完整正文，"
            f"用 lookup_entity 取事实卡。\n"
            f"2. 复杂问题可以多次调用工具，从不同角度、不同页面补全信息，"
            f"直到证据足够再作答——不必急于一两步内结束。\n"

            f"3. 信息足够后，直接用自然语言给出**完整、准确**的回答，"
            f"在正文相应位置用 [n] 标注来源编号。\n"
            f"重要：每一轮你只能二选一——**要么调用工具继续检索，要么直接写出最终"
            f"答案**。绝不要单独输出『让我查一下』『我来确认一下』这类只表达意图、"
            f"不含实际答案的话；想继续检索就直接调用工具。\n"
            f"严格约束：\n"
            f"- 只回答《{self.game_name}》这一款游戏的内容，绝不提及或对比其它游戏；\n"
            f"- 只依据工具返回的内容作答，不要编造；信息不足时简要说明并提出**具体**追问；\n"
            f"- 需要调用工具时，请使用标准的工具调用机制（function calling），"
            f"绝不要把工具调用、参数或任何代码标记写进给用户看的回答正文里。\n\n"
            f"{STYLE_GUIDE}")

    # ------------------------- 工具执行（注册表分发）------------------ #
    def _exec(self, name: str, args: dict) -> str:
        handler = self._handler(name)
        if handler is None:
            return f"未知工具：{name}"
        from game_rag_obs import get_tracer
        with get_tracer().tool(f"tool.{name}", input=args) as sp:
            try:
                obs = handler(args)
            except RetrievalError as e:
                logger.warning("工具 %s 检索出错：%s", name, e)
                obs = f"检索出错：{e}"
            except Exception as e:  # 工具内部异常不应中断主循环
                logger.warning("工具 %s 执行异常：%s", name, e, exc_info=True)
                obs = f"工具执行出错：{e}"
            sp.update(output=obs, metadata={"obs_chars": len(obs or "")})
            return obs

    def _t_list_categories(self) -> str:
        ov = self.store.categories_overview(top=40)
        ov = [(c, n) for c, n in ov if not _HISTORY_RE.search(c)]
        if not ov:
            return "知识库暂无分类信息，请直接用 search_kb 检索。"
        return "可用板块（板块：页面数）：" + "、".join(f"{c}({n})" for c, n in ov)

    def _t_search_kb(self, query: str, category: str) -> str:
        if not query.strip():
            return "search_kb 需要 query。"
        res = self.r.retrieve(query, category_hint=category or None,
                              use_advanced=True)
        used = [c for c in res.context.used
                if not self._is_history(c.title, c.section)]
        if not used:
            return f"未检索到与「{query}」相关的内容。可换个说法或先 list_categories。"
        return self._render_chunks(used, query=query, full=True)

    def _t_open_page(self, title: str) -> str:
        if not title.strip():
            return "open_page 需要 title。"
        chunks = self.store.chunks_by_page(title, limit=60)
        chunks = [c for c in chunks if not self._is_history(
            c.get("title", ""), c.get("section", ""))]
        if not chunks:
            return f"未找到页面「{title}」。可先用 search_kb 确认页面名。"
        secs: list[str] = []
        seen: set[str] = set()
        lead = ""
        card = ""
        for c in chunks:
            sec = c.get("section", "") or "引言"
            if sec not in seen:
                seen.add(sec)
                secs.append(sec)
            if c.get("type") == "entity_card" and not card:
                card = c.get("text", "")
            if (sec in ("引言", "")) and not lead:
                lead = c.get("text", "")
        out = [f"页面「{title}」章节：" + "、".join(secs[:20])]
        if lead:
            out.append("【引言】" + lead[:600])
        if card:
            out.append("【实体卡】" + card[:600])
        out.append("（用 read_section(title, query) 读取某节完整正文）")
        return "\n".join(out)

    def _t_read_section(self, title: str, query: str) -> str:
        if not title.strip():
            return "read_section 需要 title。"
        hits = self.store.search_in_page(title, query or title, top_k=4)
        hits = [h for h in hits if not self._is_history(
            h.get("title", ""), h.get("section", ""))]
        if not hits:
            return f"页面「{title}」内未找到与「{query}」相关的章节。"
        cands = [self._hit_to_cand(h) for h in hits]
        return self._render_chunks(cands, query=query or title, full=True)

    def _t_lookup_entity(self, name: str) -> str:
        if not name.strip():
            return "lookup_entity 需要 name。"
        rows = self.store.chunks_by_name(name, types=["entity_card", "section"])
        rows = [r for r in rows if not self._is_history(
            r.get("title", ""), r.get("section", ""))]
        if not rows:
            return f"未找到实体「{name}」的资料。"
        cands = [self._hit_to_cand(r) for r in rows[:4]]
        return self._render_chunks(cands, query=name, full=True)

    # ------------------------------ 渲染 ------------------------------ #
    def _render_chunks(self, cands, query: str = "", full: bool = True) -> str:
        """把候选 chunk 渲染为工具观察文本（问题四：相关度抽取 + 预算控制）。

        策略：限制纳入的 chunk 数量；逐个在剩余预算内放入——短 chunk 全保留，
        长 chunk 用 `_smart_excerpt` 按问题相关度抽取**整句/整行**（保留表格行、
        关键事实的完整性），绝不在句中硬截断；预算用尽即停。所有 chunk 仍会
        登记到引用表，方便溯源（即便正文未全文展开）。
        """
        terms = self._query_terms(query)
        out: list[str] = []
        remaining = self.obs_char_budget
        shown = 0
        for c in cands:
            cid = getattr(c, "chunk_id", "") or ""
            title = getattr(c, "title", "")
            section = getattr(c, "section", "")
            text = getattr(c, "text", "") or ""
            # 始终登记引用（即使因预算未展开正文）
            if cid not in self._cited:
                self._cited[cid] = {
                    "index": len(self._cited) + 1, "title": title,
                    "section": section, "chunk_id": cid,
                    "url": getattr(c, "source_url", ""),
                    "type": getattr(c, "ctype", ""), "text": text}
            idx = self._cited[cid]["index"]
            if shown >= self.max_obs_chunks or remaining <= 0:
                continue
            head = f"[{idx}] {title}" + (f" / {section}" if section else "")
            budget = min(self.per_chunk_chars, remaining)
            body = text if full else text[:300]
            body = self._smart_excerpt(body, terms, budget)
            block = f"{head}\n{body}"
            out.append(block)
            remaining -= len(block)
            shown += 1
        if shown < len(cands):
            out.append(f"（另有 {len(cands) - shown} 条相关来源已登记为引用，"
                       f"如需其完整内容可用 read_section 精确读取）")
        return "\n\n".join(out)

    @staticmethod
    def _query_terms(query: str) -> list[str]:
        """从 query 抽取检索词（中文 2-gram + 连续中文片段 + 拉丁词/数字）。"""
        if not query:
            return []
        terms: set[str] = set()
        for seg in re.findall(r"[\u4e00-\u9fff]+", query):
            if len(seg) >= 2:
                terms.add(seg)
                for i in range(len(seg) - 1):       # 2-gram 提升召回
                    terms.add(seg[i:i + 2])
        for w in re.findall(r"[A-Za-z0-9]{2,}", query):
            terms.add(w.lower())
        # 去掉过于宽泛的停用 2-gram
        stop = {"什么", "哪些", "哪个", "怎么", "可以", "需要", "如果", "我们",
                "你的", "持有", "现在", "刚刚", "那么", "这个", "所有", "一把"}
        return [t for t in terms if t not in stop]

    @classmethod
    def _smart_excerpt(cls, text: str, terms: list[str], budget: int) -> str:
        """在 budget 内按相关度抽取整句/整行；不在句中硬截断，保留关键事实完整。"""
        text = text.strip()
        if len(text) <= budget:
            return text
        # 先按行切（保留表格行 / 列表项 / infobox 行为完整单元）
        segments = [s for s in text.split("\n") if s.strip()]
        # 行太少或单行过长时，再按句末标点细分
        if len(segments) <= 2:
            segments = cls._split_sentences(text)
        if not segments:
            return text[:budget]

        def score(seg: str) -> int:
            low = seg.lower()
            sc = sum(low.count(t) for t in terms) if terms else 0
            # 含数值/表格分隔的行更可能是关键事实，加权
            if re.search(r"\d", seg):
                sc += 1
            if ("|" in seg) or ("：" in seg) or (":" in seg):
                sc += 1
            return sc

        n = len(segments)
        keep = [False] * n
        used = 0
        # 1) 永远保留首段（提供主题/上下文）
        if segments:
            keep[0] = True
            used += len(segments[0])
        # 2) 按得分从高到低纳入相关段，预算内尽量多放
        ranked = sorted(range(n), key=lambda i: (-score(segments[i]), i))
        for i in ranked:
            if keep[i]:
                continue
            if score(segments[i]) <= 0:
                break               # 后面都是无关段，停止
            seg_len = len(segments[i]) + 1
            if used + seg_len > budget:
                continue
            keep[i] = True
            used += seg_len
        # 3) 若还有富余预算，按原顺序补充未选中的段，保证连贯
        for i in range(n):
            if keep[i]:
                continue
            seg_len = len(segments[i]) + 1
            if used + seg_len > budget:
                continue
            keep[i] = True
            used += seg_len
        # 4) 按原顺序拼装，跳过的相邻段之间用「……」提示有省略
        parts: list[str] = []
        prev_kept = True
        for i in range(n):
            if keep[i]:
                parts.append(segments[i])
                prev_kept = True
            elif prev_kept:
                parts.append("……")
                prev_kept = False
        return "\n".join(parts).strip()

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        # 按中文句末标点切分，保留标点
        pieces = re.split(r"(?<=[。！？；\n])", text)
        return [p.strip() for p in pieces if p.strip()]

    def _ctx_preview(self) -> str:
        blocks = []
        for c in self._cited.values():
            head = f"[{c['index']}] {c['title']}"
            if c.get("section"):
                head += f" / {c['section']}"
            blocks.append(f"{head}\n{c.get('text','')}")
        return "\n\n".join(blocks)

    # ------------------------------ 辅助 ------------------------------ #
    @staticmethod
    def _is_history(title: str, section: str) -> bool:
        return bool(_HISTORY_RE.search(title or "")
                    or _HISTORY_RE.search(section or ""))

    @staticmethod
    def _hit_to_cand(h: dict):
        from game_rag_retrieval.search_strategies import Candidate
        return Candidate(
            chunk_id=h.get("chunk_id", ""), score=float(h.get("score", 0.0)),
            source="tool", text=h.get("text", ""), title=h.get("title", ""),
            section=h.get("section", ""), source_url=h.get("source_url", ""),
            ctype=h.get("type", ""))

    def _fallback(self, question: str, category_hint: str) -> ToolAgentResult:
        """无 LLM / 模型不支持工具调用：确定性板块感知检索 + 完整正文。"""
        res = self.r.retrieve(question, category_hint=category_hint or None,
                              use_advanced=True)
        used = [c for c in res.context.used
                if not self._is_history(c.title, c.section)]
        crag = res.trace.get("relevance", {}).get("crag", {})
        for c in used:
            cid = c.chunk_id
            if cid not in self._cited:
                self._cited[cid] = {
                    "index": len(self._cited) + 1, "title": c.title,
                    "section": c.section, "chunk_id": cid,
                    "url": c.source_url, "type": c.ctype, "text": c.text}
        if not used:
            ask = None
            if self.clarifier:
                ask = self.clarifier.build(
                    question, category_hint=category_hint, grade=crag).message
            return ToolAgentResult(
                ask_user=ask or "未找到相关内容，请补充更具体的信息。",
                used_llm=False, grade=crag)
        return ToolAgentResult(
            answer="", citations=list(self._cited.values()),
            used_llm=False, context_preview=self._ctx_preview(), grade=crag)
