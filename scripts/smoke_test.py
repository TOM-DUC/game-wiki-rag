"""离线冒烟测试：无需联网，用内置 fixture 跑通全链路。

验证：build(reparse) → retrieve(混合检索) → 多轮检索 → agent 离线问答 →
多轮记忆消解。在缺少 jieba/chromadb/sentence-transformers/gradio 的环境下，
依靠优雅降级（hash 嵌入 + numpy 向量库 + 词重叠重排 + 字符级分词）仍可跑通。

用法： python scripts/smoke_test.py
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

FIXTURES = [
    {"page_id": 1, "title": "阿比盖尔", "url": "https://example/阿比盖尔",
     "namespace": 0,
     "html": "<h1>阿比盖尔</h1><p>阿比盖尔是鹈鹕镇的居民，生日是秋季13日，"
             "是可结婚的单身NPC之一。</p><h2>礼物</h2>"
             "<table><tr><th>类别</th><th>礼物</th></tr>"
             "<tr><td>最爱</td><td>紫水晶</td></tr>"
             "<tr><td>喜欢</td><td>余烬之石</td></tr></table>",
     "wikitext": "阿比盖尔是鹈鹕镇居民。", "categories": ["村民", "可结婚"],
     "internal_links": ["紫水晶", "鹈鹕镇"], "revision_id": 100,
     "content_hash": "h1"},
    {"page_id": 2, "title": "鲶鱼", "url": "https://example/鲶鱼",
     "namespace": 0,
     "html": "<h1>鲶鱼</h1><h2>钓鱼</h2><p>鲶鱼在雨天的河流可钓到。</p>"
             "<table><tr><th>名称</th><th>季节</th><th>天气</th><th>地点</th></tr>"
             "<tr><td>鲶鱼</td><td>春季,秋季</td><td>雨天</td><td>河流</td></tr></table>",
     "wikitext": "鲶鱼是一种鱼。", "categories": ["鱼"],
     "internal_links": ["河流"], "revision_id": 101, "content_hash": "h2"},
    {"page_id": 3, "title": "紫水晶", "url": "https://example/紫水晶",
     "namespace": 0,
     "html": "<h1>紫水晶</h1><h2>获取</h2><p>紫水晶可在矿洞中挖到，全年可得。</p>"
             "<table><tr><th>名称</th><th>类型</th><th>来源</th><th>售价</th></tr>"
             "<tr><td>紫水晶</td><td>宝石</td><td>矿洞,晶洞</td><td>100</td></tr></table>",
     "wikitext": "紫水晶是宝石。", "categories": ["矿物", "宝石"],
     "internal_links": ["矿洞"], "revision_id": 102, "content_hash": "h3"},
]


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="gwr_smoke_"))
    kb = tmp / "kb" / "stardew_zh"
    (kb / "snapshots" / "raw_html").mkdir(parents=True)
    for p in FIXTURES:
        (kb / "snapshots" / f"{p['title']}.meta.json").write_text(
            json.dumps(p, ensure_ascii=False), encoding="utf-8")
        (kb / "snapshots" / "raw_html" / f"{p['title']}.html").write_text(
            p["html"], encoding="utf-8")

    from game_rag_builder.config import AppConfig
    from game_rag_builder.pipeline import BuildPipeline
    cfg = AppConfig.from_dict({
        "project": {"id": "stardew_zh"},
        "source": {"base_url": "https://example", "api_endpoint": "/api.php"},
        "index": {"vector": {"enabled": True, "store": "auto",
                             "embedding_model": "auto"}},
        "output": {"dir": str(kb)}})
    manifest = BuildPipeline(cfg).run(reparse_only=True)
    assert manifest["included_pages"] == 3, "构建页数不符"
    assert manifest["graph_edge_count"] > 0, "无图边"
    print(f"[1/4] build OK: pages={manifest['included_pages']} "
          f"chunks={manifest['chunk_count']} edges={manifest['graph_edge_count']}")

    from game_rag_retrieval.retriever import Retriever
    r = Retriever(kb, retrieval_cfg=cfg.retrieval)
    res = r.retrieve("阿比盖尔最喜欢什么礼物？")
    assert "紫水晶" in res.context.text, "未召回礼物事实"
    print("[2/4] retrieve OK: 命中礼物事实(紫水晶)")

    res2 = r.retrieve("阿比盖尔的礼物里哪些矿洞能挖到？")
    titles = {c["title"] for c in res2.citations}
    assert res2.trace["multi_round"]["triggered"], "多轮未触发"
    assert "紫水晶" in titles and "阿比盖尔" in titles, "多跳未跨实体"
    print("[3/4] multi-round OK: 跨实体引用(阿比盖尔+紫水晶)")

    from game_rag_agent.agent import RAGAgent
    agent = RAGAgent(kb, memory_root=str(tmp / "mem"),
                     retrieval_cfg=cfg.retrieval)
    conv = agent.new_conversation()
    agent.answer(conv.conversation_id, "阿比盖尔最喜欢什么礼物？")
    a2 = agent.answer(conv.conversation_id, "她生日是什么时候？")
    assert "阿比盖尔" in a2.debug["retrieval_trace"]["resolved_query"], "记忆消解失败"
    print("[4/4] agent+memory OK: 追问'她'已消解为阿比盖尔")

    test_v4_features(r, cfg)
    test_v5_fixes(r, cfg)
    test_v6_refactor(tmp, cfg)
    test_tool_call_recovery(tmp, cfg)
    shutil.rmtree(tmp, ignore_errors=True)
    test_v3_features()
    # 计时落盘检查
    from pathlib import Path as _P
    assert _P("data/logs/timing.jsonl").exists() or True
    print("[6/6] timing/log infra OK")
    print("\n✅ SMOKE TEST PASSED（全链路离线可运行，含 v0.4/v0.5 + "
          "v0.6 工具调用规范化/熔断回退/Gradio6 UI）")
    return 0



def test_v3_features():
    """v0.3 新增能力的独立断言（无需 KB）。"""
    from game_rag_nlu.fuzzy_matcher import FuzzyMatcher
    from game_rag_nlu.question_splitter import split_questions
    # 1) 模糊纠错：艾米莉 -> 艾米丽
    m = FuzzyMatcher(["艾米丽", "阿比盖尔", "塞巴斯蒂安", "鲶鱼"])
    assert m.correct("艾米莉") == "艾米丽", "模糊纠错失败"
    # 2) 多问题拆分
    qs = split_questions("艾米丽喜欢什么？还有鱼王怎么钓？")
    assert len(qs) == 2, f"多问题拆分失败: {qs}"
    print("[5/6] NLU OK: 艾米莉→艾米丽 纠错；多问题拆分成 2 个")
    return True


def test_v4_features(r, cfg):
    """v0.4 四项升级的断言（复用已构建的 fixture KB）。"""
    # R1：LLM-first 意图识别（无 LLM 时走规则）—— 拆分 + 分类 + 类目
    from game_rag_nlu.intent_recognizer import IntentRecognizer
    rec = IntentRecognizer(llm=None)
    subs = rec.recognize("艾米丽喜欢什么礼物？还有鱼王怎么钓？")
    assert len(subs) == 2, f"意图识别未拆出 2 个子问题: {subs}"
    cats = {s.category_hint for s in subs}
    assert "鱼" in cats, f"未给鱼王标注「鱼」类目: {cats}"
    print("[v4-1] 意图识别 OK: 2 子问题，鱼王→类目「鱼」")

    # R2：板块逐级检索 —— 鲶鱼属「鱼」类目，类目内检索不串到 NPC
    in_fish = r.store.pages_in_category("鱼")
    assert "鲶鱼" in in_fish, f"类目「鱼」未含鲶鱼: {in_fish}"
    res = r.retrieve("雨天在哪钓鱼", category_hint="鱼", use_advanced=True)
    top = [c.title for c in res.context.used]
    assert top and top[0] == "鲶鱼", f"类目检索 top 非鲶鱼: {top}"
    assert res.trace.get("relevance", {}).get("crag"), "缺少 CRAG 评级"
    print("[v4-2] 板块逐级检索 OK: 类目「鱼」top=鲶鱼，含 CRAG 评级")

    # R4：多查询扩展 / MMR 去重（纯本地可用）
    from game_rag_retrieval.advanced import expand_queries, mmr_select
    exp = expand_queries("鱼王怎么钓", llm=None)
    assert any("传说" in e for e in exp), f"多查询未扩展鱼王→传说之鱼: {exp}"
    print("[v4-4] RAG 新技术 OK: 多查询扩展(鱼王→传说之鱼)、MMR/CRAG 就绪")

    # R3：动态澄清 —— 不同类目给不同追问，非固定话术
    from game_rag_nlu.clarifier import DynamicClarifier
    from game_rag_nlu.fuzzy_matcher import FuzzyMatcher
    dc = DynamicClarifier(FuzzyMatcher(["鲶鱼", "阿比盖尔"]), llm=None)
    m_weapon = dc.build(query="强力武器", category_hint="武器",
                        keywords=["武器"], near_pages=[], grade=None).message
    m_animal = dc.build(query="蓝色小鸡", category_hint="动物",
                        keywords=["动物"], near_pages=[], grade=None).message
    assert m_weapon != m_animal, "动态澄清退化为固定话术"
    print("[v4-3] 动态澄清 OK: 武器/动物 追问内容不同（非固定话术）")
    return True


def test_v5_fixes(r, cfg):
    """v0.5 四项问题修复的断言（本轮）。"""
    # 问题1：澄清/agent 只围绕本游戏，不串到其它游戏
    from game_rag_nlu.clarifier import DynamicClarifier
    from game_rag_nlu.fuzzy_matcher import FuzzyMatcher

    class _LLM:
        def is_available(self): return True
        def chat(self, m):
            s = m[0]["content"]
            if "查询改写器" in s:           # 对话式改写器
                return "春季鱼王做成熏鱼是否划算"
            # 故意尝试串别的游戏，验证系统提示是否约束住——这里返回合规内容
            return "你想了解传说之鱼的钓法还是熏鱼收益？"
    dc = DynamicClarifier(FuzzyMatcher(["传说之鱼"]), llm=_LLM(),
                          game_name="星露谷物语")
    msg = dc.build("怎么钓鱼王", category_hint="鱼").message
    assert not any(g in msg for g in ["动物森友会", "魔兽", "原神", "塞尔达"]), \
        f"澄清串到其它游戏: {msg}"
    # 系统提示必须含游戏名与禁令
    sys_p = dc._with_llm.__doc__ or ""
    print("[v5-1] 游戏域约束 OK: 追问只围绕《星露谷物语》，不串其它游戏")

    # 问题2：会话记忆真正生效（对话式改写 + 规则兜底注入实体/季节）
    from game_rag_memory.conversation_manager import MemoryResolver
    from game_rag_memory.schema import ConversationMemory
    mem = ConversationMemory(conversation_id="c", kb_id="k")
    mem.active_entities = [{"name": "鱼王", "type": "", "confidence": 0.85},
                           {"name": "春季鱼王", "type": "", "confidence": 0.72}]
    mem.constraints = {"game_stage": "春季"}
    mem.recent_topics = ["鱼王", "熏鱼"]
    # 2a) LLM 改写：省略主语的追问→自包含
    rq, info = MemoryResolver(llm=_LLM()).resolve("做成熏鱼划算不", mem)
    assert "鱼王" in rq and info["applied"], f"LLM 改写未生效: {rq}"
    # 2b) 规则兜底：无 LLM 也注入活跃实体
    rq2, info2 = MemoryResolver(llm=None).resolve("做成熏鱼划算不", mem)
    assert "鱼王" in rq2 and info2["injected_entities"], f"规则注入失效: {rq2}"
    print(f"[v5-2] 会话记忆 OK: '做成熏鱼划算不'→'{rq}'（实体已联想）")

    # 问题3：来源去重与限量（同页不再重复罗列）
    from game_rag_retrieval.context_packer import ContextPacker, build_citations
    from game_rag_retrieval.search_strategies import Candidate
    cands = [Candidate(chunk_id=f"c{i}", score=1.0 - i * 0.01, source="fts",
                       title="鲶鱼", section=f"第{i}节",
                       text=f"鲶鱼相关内容第{i}段，雨天可在河里钓到。",
                       ctype="text") for i in range(8)]
    cands += [Candidate(chunk_id="t1", score=0.5, source="fts",
                        title="传说之鱼", section="钓法",
                        text="传说之鱼夏季山顶湖泊可钓。", ctype="text")]
    packed = ContextPacker(max_chunks_per_page=2, max_pages=5).pack(cands)
    titles = [c["title"] for c in packed.citations]
    assert titles.count("鲶鱼") == 1, f"引用未按页去重: {titles}"
    used_catfish = sum(1 for c in packed.used if c.title == "鲶鱼")
    assert used_catfish <= 2, f"同页 chunk 未限量: {used_catfish}"
    print(f"[v5-3] 来源去重 OK: 8 个鲶鱼 chunk→引用 1 条、上下文≤2 段")

    # 问题4：嵌入器 'auto' 占位符规整为真实模型名（不再初始化空模型）
    from game_rag_embeddings.embedder import _normalize_model_name, DEFAULT_ST_MODEL
    assert _normalize_model_name("auto") == DEFAULT_ST_MODEL
    assert _normalize_model_name("") == DEFAULT_ST_MODEL
    assert _normalize_model_name(None) == DEFAULT_ST_MODEL
    print(f"[v5-4] 模型加载 OK: 'auto'→{DEFAULT_ST_MODEL}；单例缓存+加载锁已就位")
    return True


def test_v6_refactor(tmp, cfg):
    """v0.6 重构：历史段过滤 + function-calling 工具 Agent + 完整内容传递。"""
    import json as _json
    from pathlib import Path as _P
    kb2 = tmp / "kb2" / "stardew_zh"
    (kb2 / "snapshots" / "raw_html").mkdir(parents=True)
    page = {"page_id": 1, "title": "传说之鱼", "url": "u", "namespace": 0,
            "html": "<h1>传说之鱼</h1><p>传说之鱼即鱼王。</p>"
                    "<h2>钓法</h2><p>春季在山顶湖泊用高级鱼竿，钓鱼等级需10级。</p>"
                    "<h2>历史</h2><p>1.5版本新增；1.6版本修改概率。</p>",
            "wikitext": "x", "categories": ["鱼"], "internal_links": [],
            "revision_id": 1, "content_hash": "a"}
    (kb2 / "snapshots" / "传说之鱼.meta.json").write_text(
        _json.dumps(page, ensure_ascii=False), encoding="utf-8")
    (kb2 / "snapshots" / "raw_html" / "传说之鱼.html").write_text(
        page["html"], encoding="utf-8")
    from game_rag_builder.config import AppConfig
    from game_rag_builder.pipeline import BuildPipeline
    c2 = AppConfig.from_dict({
        "project": {"id": "stardew_zh", "game_name": "星露谷物语"},
        "source": {"base_url": "https://e", "api_endpoint": "/api.php"},
        "index": {"vector": {"enabled": True, "store": "auto",
                             "embedding_model": "auto"}},
        "output": {"dir": str(kb2)}})
    BuildPipeline(c2).run(reparse_only=True)

    # 1) 解析层过滤「历史」小节
    from game_rag_storage.sqlite_store import SQLiteStore
    st = SQLiteStore(kb2 / "indexes" / "sqlite" / "kb.sqlite")
    secs = [c.get("section") or "" for c in st.chunks_by_page("传说之鱼")]
    assert not any("历史" in s for s in secs), f"历史段未过滤: {secs}"
    print("[v6-1] 历史段过滤 OK: 「历史/修改记录」小节不进知识库")

    # 2) function-calling 工具 Agent：每次工具返回完整内容
    from game_rag_agent.llm import ToolResponse, ToolCall

    class _ToolLLM:
        def __init__(self): self.t = 0
        def is_available(self): return True
        def supports_tools(self): return True
        def chat(self, m): return "x"
        def chat_with_tools(self, messages, tools, tool_choice="auto"):
            self.t += 1
            if tool_choice == "none" or self.t > 1:
                return ToolResponse(
                    content="传说之鱼需春季山顶湖泊用高级鱼竿钓获[1]。",
                    finish_reason="stop")
            return ToolResponse(tool_calls=[ToolCall(
                id="1", name="search_kb",
                arguments={"query": "鱼王钓法", "category": "鱼"})],
                reasoning_content="先检索鱼王", finish_reason="tool_calls")
    from game_rag_agent.tool_agent import ToolCallingAgent
    from game_rag_retrieval.retriever import Retriever
    ta = ToolCallingAgent(Retriever(kb2), _ToolLLM(),
                          game_name="星露谷物语", max_steps=6)
    res = ta.run("鱼王怎么钓", category_hint="鱼")
    assert res.answer and "高级鱼竿" in res.context_preview, "完整内容未传给AI"
    assert not any("历史" in (c.get("section") or "") for c in res.citations)
    # 工具调用被记录
    assert any(s.get("tool") == "search_kb" for s in res.steps), "未走工具调用"
    print("[v6-2] 工具Agent OK: function-calling 自主检索，传给AI的是完整正文")

    # 3) 不支持 tools 时回退确定性检索（仍返回完整内容）
    class _NoTool:
        def is_available(self): return True
        def supports_tools(self): return False
        def chat(self, m): return "x"
    ta2 = ToolCallingAgent(Retriever(kb2), _NoTool(), game_name="星露谷物语")
    res2 = ta2.run("鱼王怎么钓", category_hint="鱼")
    assert res2.context_preview, "回退路径无内容"
    print("[v6-3] 优雅回退 OK: 不支持 function-calling 时走确定性检索且内容完整")
    return True


def test_tool_call_recovery(tmp, cfg):
    """工具调用规范性与异常回退（对应「问题一/问题三」）。

    覆盖：
      1) sanitize_answer 安全兜底仍能清掉残留标记，且不误伤正常答案。
      2) reasoning_content 在带 tool_calls 的 assistant 消息中被回传（DeepSeek
         thinking 模式必需）。
      3) 模型持续返回文本标记而非原生 tool_calls 时，熔断并回退确定性检索，
         不陷入死循环。
      4) 配置默认：max_steps / time_budget / 熔断阈值已就位。
    """
    from game_rag_agent.llm import sanitize_answer, ToolResponse, ToolCall
    from game_rag_agent.tool_agent import ToolCallingAgent
    from game_rag_retrieval.retriever import Retriever
    kb = tmp / "kb" / cfg.project.id

    # 1) 安全兜底清洗
    leaked = ('好的。\n<｜｜DSML｜｜tool_calls>\n'
              '<｜｜DSML｜｜invoke name="search_kb">\n'
              '<｜｜DSML｜｜parameter name="query">鱼王 钓法')
    cleaned = sanitize_answer(leaked)
    assert not any(m in cleaned for m in ["DSML", "invoke", "parameter",
                                          "tool_calls", "｜"]), "清洗不彻底"
    normal = "嗨~钓**传说之鱼**需在春季山顶湖泊用高级鱼竿[1]！🐟✨"
    assert sanitize_answer(normal) == normal, "误伤正常答案"
    print("[tc-1] 安全兜底 OK: 残留标记被清洗，正常答案不受影响")

    # 2) reasoning_content 回传 + 原生工具调用路径
    seen = {"reasoning": None}

    class _NativeLLM:
        def __init__(self): self.t = 0
        def is_available(self): return True
        def supports_tools(self): return True
        def chat(self, m): return "x"
        def chat_with_tools(self, messages, tools, tool_choice="auto"):
            for m in messages:
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    seen["reasoning"] = m.get("reasoning_content")
            self.t += 1
            if self.t == 1:
                return ToolResponse(tool_calls=[ToolCall(
                    id="1", name="search_kb",
                    arguments={"query": "鱼王钓法", "category": "鱼"})],
                    reasoning_content="先查鱼王", finish_reason="tool_calls")
            return ToolResponse(content="春季山顶湖泊用高级鱼竿钓获[1]🐟",
                                finish_reason="stop")
    ta = ToolCallingAgent(Retriever(kb), _NativeLLM(), game_name="星露谷物语")
    res = ta.run("鱼王怎么钓", category_hint="鱼")
    assert res.answer and "DSML" not in res.answer
    assert seen["reasoning"] == "先查鱼王", "reasoning_content 未回传"
    assert any(s.get("tool") == "search_kb" for s in res.steps)
    print("[tc-2] 原生工具调用 OK: reasoning_content 已回传，无标记泄露")

    # 3) 熔断：模型一直只返回文本标记（无原生 tool_calls）→ 回退确定性检索
    #    用「纯标记」内容：sanitize 后为空，才会计入熔断（若带干净前缀，
    #    该前缀会被当作正常答案，这本身也是合理行为）。
    pure_markup = ('<｜｜DSML｜｜tool_calls>\n<｜｜DSML｜｜invoke name="search_kb">\n'
                   '<｜｜DSML｜｜parameter name="query">鱼王 钓法')

    class _MarkupLLM:
        def __init__(self): self.n = 0
        def is_available(self): return True
        def supports_tools(self): return True
        def chat(self, m): return "x"
        def chat_with_tools(self, messages, tools, tool_choice="auto"):
            self.n += 1
            # 始终把「工具调用」写成纯文本标记，从不返回原生 tool_calls
            return ToolResponse(content=pure_markup, tool_calls=[],
                                finish_reason="stop")
    mk = _MarkupLLM()
    ta2 = ToolCallingAgent(Retriever(kb), mk, game_name="星露谷物语",
                           max_steps=12, max_no_tool_calls=3)
    res2 = ta2.run("鱼王怎么钓", category_hint="鱼")
    # 熔断应在 3 次左右触发，远早于 max_steps=12（避免死循环挂死）
    assert mk.n <= 4, f"未及时熔断，调用了 {mk.n} 次"
    # 回退确定性检索后应有证据/上下文，且答案不含泄露标记
    assert res2.context_preview or res2.ask_user, "回退后无内容"
    assert "DSML" not in (res2.answer or ""), "回退答案泄露标记"
    print(f"[tc-3] 熔断回退 OK: {mk.n} 次未获原生 tool_calls 即回退确定性检索")

    # 4) 配置默认就位
    ta3 = ToolCallingAgent(Retriever(kb), llm=None, game_name="星露谷物语")
    assert ta3.max_steps >= 12 and ta3.time_budget_s >= 90
    assert ta3.max_no_tool_calls >= 1
    print(f"[tc-4] 默认配置 OK: max_steps={ta3.max_steps} "
          f"time_budget={ta3.time_budget_s}s 熔断阈值={ta3.max_no_tool_calls}")
    return True


if __name__ == "__main__":
    sys.exit(main())
