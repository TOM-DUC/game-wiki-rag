"""检索编排器。

把完整搜索流程串起来，并产出 trace 供 Debug / Inspector 展示：

  query -> (memory resolve, 由 agent 注入) -> analyze -> alias expand
        -> route -> [dense + fts + graph + table] -> RRF merge
        -> rerank -> context pack -> citations
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .alias_expander import AliasExpander
from .candidate_merger import reciprocal_rank_fusion
from .context_packer import ContextPacker, PackedContext
from .query_analyzer import QueryAnalysis, QueryAnalyzer
from .reranker import Reranker
from .search_router import SearchRouter
from .search_strategies import (Candidate, DenseSearch, FTSSearch, GraphSearch,
                                TableSearch)

# 「历史/修改记录」类噪声标记（标题或章节命中即视为版本变更记录，过滤）
_HISTORY_RE = re.compile(
    r"历史|更新记录|修改记录|编辑记录|修订|版本记录|更新日志|变更|更新历史|"
    r"版本历史|changelog|revision|更新内容|版本更新")


def _is_history_chunk(c: "Candidate") -> bool:
    return bool(_HISTORY_RE.search(getattr(c, "title", "") or "")
                or _HISTORY_RE.search(getattr(c, "section", "") or ""))


@dataclass
class RetrievalResult:
    query: str
    resolved_query: str
    analysis: QueryAnalysis
    context: PackedContext
    trace: dict[str, Any] = field(default_factory=dict)

    @property
    def citations(self):
        return self.context.citations


class Retriever:
    """加载某个 KB 的全部索引，提供 retrieve()。"""

    def __init__(self, kb_dir: str | Path, retrieval_cfg=None,
                 embedder=None, vector_store=None, store=None, llm=None):
        from game_rag_builder.config import AppConfig, RetrievalCfg
        from game_rag_storage.sqlite_store import SQLiteStore
        from game_rag_storage.vector_store import build_vector_store
        from game_rag_embeddings.embedder import build_embedder

        self.kb_dir = Path(kb_dir)
        self.cfg = retrieval_cfg or RetrievalCfg()
        # LLM 用于多查询扩展 / HyDE / 动态澄清（可为 None，离线降级）
        self.llm = llm

        # 读取 manifest 推断嵌入模型
        emb_model = "BAAI/bge-m3"
        man = self.kb_dir / "manifest.json"
        if man.exists():
            emb_model = json.loads(man.read_text(encoding="utf-8")).get(
                "embedding_model", emb_model)

        self.store = store or SQLiteStore(
            self.kb_dir / "indexes" / "sqlite" / "kb.sqlite")
        self.embedder = embedder or build_embedder("auto", emb_model)
        try:
            self.vector_store = vector_store or build_vector_store(
                "auto", str(self.kb_dir / "indexes" / "vector"))
        except Exception:  # noqa: BLE001
            self.vector_store = None

        known = self._load_known_entities()
        self.known_entities = known
        self.analyzer = QueryAnalyzer(known_entities=known)
        self.alias = AliasExpander(self.kb_dir / "aliases.json")
        # 模糊实体匹配：容忍错字/异体字（艾米莉→艾米丽）
        from game_rag_nlu.fuzzy_matcher import FuzzyMatcher
        alias_vocab = list(self.alias.reverse.keys())
        self.fuzzy = FuzzyMatcher(known + alias_vocab)
        self.router = SearchRouter()
        self.dense = DenseSearch(self.vector_store, self.embedder)
        self.fts = FTSSearch(self.store)
        self.graph = GraphSearch(self.store)
        self.table = TableSearch(self.store)
        # 启动期自检：向量索引维度 vs 当前嵌入模型维度（需求 2）。
        # 不一致是日志中「Collection expecting embedding with dimension of 256,
        # got 1024」崩溃的根因——通常是「构建索引时回退到 256 维 hash 嵌入，
        # 运行时却加载了 1024 维的 bge-m3」。此处提前发现并停用 dense，
        # 仅用 fts/graph/table，保证服务不崩、检索仍可用。
        self._check_dense_compat()
        self.reranker = Reranker(self.cfg.reranker_model,
                                 enabled=self.cfg.rerank_enabled)
        self.packer = ContextPacker(self.cfg.context_token_budget)
        from .corrective import RetrievalGrader
        self.grader = RetrievalGrader()

    def set_llm(self, llm) -> None:
        self.llm = llm

    def _check_dense_compat(self) -> None:
        """比对向量索引维度与嵌入模型维度；不一致则停用 dense 并打日志。"""
        import logging
        log = logging.getLogger("game_rag.retriever")
        self.dense_dim_ok = True
        if self.vector_store is None:
            self.dense.enabled = False
            self.dense_dim_ok = False
            return
        try:
            idx_dim = self.vector_store.expected_dim()
        except Exception:  # noqa: BLE001
            idx_dim = None
        emb_dim = getattr(self.embedder, "dim", None)
        if idx_dim and emb_dim and idx_dim != emb_dim:
            self.dense.enabled = False
            self.dense_dim_ok = False
            log.warning(
                "向量索引维度(%s)与当前嵌入模型维度(%s)不一致，已自动停用向量检索，"
                "改用关键词/图/表检索。建议用当前嵌入模型重建知识库以恢复语义检索："
                "python -m game_rag_cli.main build --config <你的配置.yaml>",
                idx_dim, emb_dim)
        else:
            log.info("向量检索自检通过（index_dim=%s, embed_dim=%s）",
                     idx_dim, emb_dim)

    def _load_known_entities(self) -> list[str]:
        names: list[str] = []
        ent_path = self.kb_dir / "entities.jsonl"
        if ent_path.exists():
            for line in ent_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        names.append(json.loads(line)["name"])
                    except (json.JSONDecodeError, KeyError):
                        continue
        return names

    # ------------------------------------------------------------------ #
    def retrieve(self, query: str, resolved_query: Optional[str] = None,
                 multi_round: Optional[bool] = None,
                 category_hint: Optional[str] = None,
                 use_advanced: Optional[bool] = None) -> RetrievalResult:
        """混合检索对外入口：包一层 Langfuse retriever span（未启用则 no-op）。"""
        from game_rag_obs import get_tracer
        with get_tracer().retrieval(
                "retrieve", input=resolved_query or query,
                metadata={"category_hint": category_hint}) as sp:
            res = self._retrieve_impl(query, resolved_query, multi_round,
                                      category_hint, use_advanced)
            try:
                sp.update(
                    output=[c.title for c in res.context.used][:8],
                    metadata={"n_used": len(res.context.used),
                              "intent": res.analysis.intent,
                              "context_chars": len(res.context.text)})
            except Exception:  # noqa: BLE001
                pass
            return res

    def _retrieve_impl(self, query: str, resolved_query: Optional[str] = None,
                       multi_round: Optional[bool] = None,
                       category_hint: Optional[str] = None,
                       use_advanced: Optional[bool] = None) -> RetrievalResult:
        rq = resolved_query or query
        analysis = self.analyzer.analyze(rq)

        # 模糊纠错：对疑似实体但未命中已知实体的 token，尝试纠正
        fuzzy_info = self._fuzzy_correct(rq, analysis)

        expanded = self.alias.expand(analysis.entities)
        if expanded != analysis.entities:
            analysis.entities = expanded
        plan = self.router.route(analysis)

        # ---- 现代 RAG 技术（需求 4）：多查询扩展 + HyDE ----
        adv = use_advanced if use_advanced is not None else (self.llm is not None)
        adv_info: dict[str, Any] = {"multi_query": [], "hyde": False}
        dense_queries = [rq]
        if adv:
            from .advanced import expand_queries, hyde_document
            variants = expand_queries(rq, llm=self.llm, n=3)
            adv_info["multi_query"] = variants
            dense_queries = list(dict.fromkeys(variants))
            hyde = hyde_document(rq, llm=self.llm)
            if hyde:
                adv_info["hyde"] = True
                dense_queries.append(hyde)

        ranked: dict[str, list[Candidate]] = {}
        if plan.use_dense:
            # 对每个查询变体各检索一次，合并（RAG-Fusion）
            dense_all: list[Candidate] = []
            seen_d: set[str] = set()
            for dq in dense_queries[:5]:
                for c in self.dense.search(dq, self.cfg.top_k_dense):
                    if c.chunk_id not in seen_d:
                        seen_d.add(c.chunk_id)
                        dense_all.append(c)
            ranked["dense"] = dense_all
        if plan.use_fts:
            ranked["fts"] = self.fts.search(rq, self.cfg.top_k_fts)
        if plan.use_graph:
            ranked["graph"] = self.graph.search(analysis, self.cfg.top_k_graph)
        if plan.use_table:
            ranked["table"] = self.table.search(analysis, self.cfg.top_k_table)

        # ---- 板块感知召回（需求 2）：先定板块，再向下检索 ----
        cat = category_hint or self._infer_category(analysis, rq)
        cat_info: dict[str, Any] = {"category": cat, "in_category": 0}
        if cat and cat != "通用":
            cat_hits = self.store.search_in_category(
                cat, rq, top_k=self.cfg.top_k_fts)
            if cat_hits:
                ranked["category"] = [self._hit_to_cand(h, "category", i)
                                      for i, h in enumerate(cat_hits)]
                cat_info["in_category"] = len(cat_hits)

        weights = dict(plan.weights)
        weights["category"] = 1.6   # 板块内命中给高权重（向下检索的结果更可信）
        weights["round2"] = 1.2
        merged = reciprocal_rank_fusion(ranked, weights, k=self.cfg.rrf_k)

        # 中心化过滤「历史/修改记录」类噪声：这类内容只存版本变更，与攻略无关，
        # 是日志中「总是率先搜到历史板块」的根源。所有检索路径都受益。
        merged = [c for c in merged if not _is_history_chunk(c)]

        # 板块软过滤：把"不属于推测板块"的候选轻微降权，而非直接丢弃（鲁棒）
        if cat and cat != "通用":
            merged = self._apply_category_bias(merged, cat)
            merged.sort(key=lambda c: c.score, reverse=True)

        # ---- 第二轮（多轮迭代检索）----
        # 触发条件：multi_hop 意图，或带约束(季节/天气/地点)的 NPC 礼物类问题，
        # 单轮难以把"实体的关联物"与"约束"对齐，需借图邻居做第二跳聚焦检索。
        second: dict[str, Any] = {"triggered": False}
        do_second = (multi_round if multi_round is not None
                     else self._needs_second_round(analysis))
        if do_second:
            bridge = self._bridge_entities(analysis)
            second = {"triggered": True, "bridge_entities": bridge,
                      "added": 0}
            if bridge:
                extra = self._second_hop(bridge, analysis)
                if extra:
                    # 把第二轮候选并入融合池：用 RRF 再融合一次
                    ranked["round2"] = extra
                    w2 = dict(weights)
                    w2["round2"] = 1.2     # 桥接证据给较高权重
                    merged = reciprocal_rank_fusion(ranked, w2,
                                                    k=self.cfg.rrf_k)
                    if cat and cat != "通用":
                        merged = self._apply_category_bias(merged, cat)
                        merged.sort(key=lambda c: c.score, reverse=True)
                    second["added"] = len(extra)

        rerank_pool = merged[: max(self.cfg.final_top_k * 5, 25)]
        reranked = self.reranker.rerank(rq, rerank_pool,
                                        max(self.cfg.final_top_k * 2, 12))
        # 重排后再施加一次板块偏置：词重叠重排器（无 cross-encoder 时）容易被
        # "钓"等共现字误导，板块偏置能把"鱼"板块内的相关页面稳定地拉回前列。
        if cat and cat != "通用":
            reranked = self._apply_category_bias(reranked, cat)
            reranked.sort(key=lambda c: c.score, reverse=True)
        # MMR 去重：在相关性与多样性间平衡，避免返回大量近重复片段（需求 4）
        if adv or len(reranked) > self.cfg.final_top_k:
            from .advanced import mmr_select
            reranked = mmr_select(rq, reranked, self.cfg.final_top_k,
                                  lambda_=0.7)
        else:
            reranked = reranked[: self.cfg.final_top_k]
        context = self.packer.pack(reranked)

        # 相关性评估：用「query 与 top 结果的字符重叠/实体命中」判断是否真的相关，
        # 解决「搜到一堆无关内容」的问题（需求 3/5）。
        relevance = self._assess_relevance(rq, analysis, reranked)
        # CRAG 式分级：correct / ambiguous / wrong，供上层决定作答或追问（需求 4）
        grade = self.grader.grade(rq, analysis.entities, reranked,
                                  category_hint=cat, store=self.store)
        relevance["crag"] = {"label": grade.label, "score": grade.score,
                             "reason": grade.reason,
                             "category_match": grade.category_match}

        trace = {
            "query": query, "resolved_query": rq,
            "fuzzy_correction": fuzzy_info,
            "analysis": {
                "intent": analysis.intent, "entities": analysis.entities,
                "seasons": analysis.seasons, "weathers": analysis.weathers,
                "locations": analysis.locations, "keywords": analysis.keywords,
                "is_followup": analysis.is_followup},
            "alias_expansion": expanded,
            "route": {"weights": weights,
                      "use": {"dense": plan.use_dense, "fts": plan.use_fts,
                              "graph": plan.use_graph, "table": plan.use_table}},
            "category_search": cat_info,
            "advanced": adv_info,
            "multi_round": second,
            "relevance": relevance,
            "search_counts": {k: len(v) for k, v in ranked.items()},
            "dense_top": _brief(ranked.get("dense", [])),
            "fts_top": _brief(ranked.get("fts", [])),
            "graph_top": _brief(ranked.get("graph", [])),
            "table_top": _brief(ranked.get("table", [])),
            "round2_top": _brief(ranked.get("round2", [])),
            "merged_top": _brief(merged[:10]),
            "reranked": _brief(reranked),
            "context_tokens_used": sum(
                len(c.text) for c in context.used),
            "context_preview": context.text[:1200],
            "citations": context.citations,
        }
        return RetrievalResult(query=query, resolved_query=rq,
                               analysis=analysis, context=context, trace=trace)

    # ---------------------- 板块感知辅助（需求 2）---------------------- #
    def _infer_category(self, analysis, query: str) -> str:
        """无显式 category_hint 时，用规则从 query 推断所属板块。"""
        from game_rag_nlu.intent_recognizer import _CATEGORY_RULES
        for pat, cat in _CATEGORY_RULES:
            if re.search(pat, query):
                return cat
        return "通用"

    def _hit_to_cand(self, h: dict, source: str, rank: int) -> Candidate:
        return Candidate(
            chunk_id=h["chunk_id"], score=float(h.get("score", 1.0)),
            source=source, rank=rank, text=h.get("text", ""),
            title=h.get("title", ""), section=h.get("section", ""),
            source_url=h.get("source_url", ""), ctype=h.get("type", ""))

    def _apply_category_bias(self, cands: list[Candidate],
                             category: str) -> list[Candidate]:
        """属于推测板块的候选轻微提分，不属于的轻微降分（软过滤，鲁棒）。"""
        for c in cands:
            try:
                in_cat = self.store.title_matches_category(c.title, category)
            except Exception:  # noqa: BLE001
                in_cat = False
            c.score = c.score * (1.25 if in_cat else 0.85)
        return cands

    # ---------------------- 模糊纠错 ---------------------- #
    def _fuzzy_correct(self, query: str, analysis) -> dict:
        """对疑似实体却未命中的片段做模糊纠正，就地修改 analysis.entities。

        返回 {applied, corrections:[{from,to,score,reason}], suggestions:[...]}。
        """
        info = {"applied": False, "corrections": [], "suggestions": []}
        known_set = set(self.known_entities)
        # 候选片段：关键词 + 原始 query 的 2~4 字滑窗（兼容无 jieba 的退化场景）
        cand: list[str] = [t for t in (analysis.entities + analysis.keywords)
                           if len(t) >= 2 and t not in known_set]
        q = re.sub(r"[\s，。、？?！!,.]", "", query)
        for n in (4, 3, 2):
            for i in range(len(q) - n + 1):
                seg = q[i:i + n]
                if seg not in known_set:
                    cand.append(seg)

        seen = set(analysis.entities)
        corrected_segs: set[str] = set()
        for tok in dict.fromkeys(cand):
            if tok in corrected_segs:
                continue
            hit = self.fuzzy.correct(tok, threshold=0.65)
            if hit and hit not in seen:
                canon = self.alias.canonical(hit)
                if canon not in analysis.entities:
                    analysis.entities.append(canon)
                seen.add(hit)
                corrected_segs.add(tok)
                info["applied"] = True
                info["corrections"].append(
                    {"from": tok, "to": canon, "via": hit})
            elif len(tok) >= 2:
                for h in self.fuzzy.best(tok, top_k=2, min_score=0.6):
                    if h.name not in info["suggestions"] \
                            and h.name not in analysis.entities:
                        info["suggestions"].append(h.name)
        info["suggestions"] = info["suggestions"][:5]
        return info


    # ---------------------- 相关性评估 ---------------------- #
    def _assess_relevance(self, query: str, analysis, reranked) -> dict:
        """判断 top 结果是否与 query 真的相关，避免返回一堆无关内容。

        判据：① 命中已识别实体；② query 字符 bigram 与结果文本重叠度。
        若都很弱，则 low_confidence=True，供上层转为澄清追问。
        """
        if not reranked:
            return {"top_score": 0.0, "num_results": 0,
                    "overlap": 0.0, "entity_hit": False,
                    "low_confidence": True}
        top = reranked[0]
        text = (top.title + " " + top.section + " " + top.text)
        ents = analysis.entities or []
        entity_hit = any(e and e in text for e in ents)

        def bigrams(s):
            s = re.sub(r"[\s，。、？?！!,.]", "", s)
            return {s[i:i+2] for i in range(len(s)-1)}
        qb, tb = bigrams(query), bigrams(text)
        overlap = (len(qb & tb) / len(qb)) if qb else 0.0

        # 低置信：既没命中实体，重叠也很低
        low = (not entity_hit) and overlap < 0.18
        return {"top_score": round(float(top.score), 4),
                "num_results": len(reranked),
                "overlap": round(overlap, 3), "entity_hit": entity_hit,
                "low_confidence": low}
    def _needs_second_round(self, analysis) -> bool:
        if analysis.intent == "multi_hop":
            return True
        # 带约束的 NPC 类问题：实体 + (季节/天气/地点) 同时出现
        has_constraint = bool(analysis.seasons or analysis.weathers
                              or analysis.locations)
        return bool(analysis.entities) and has_constraint and \
            analysis.intent in ("fact", "guide")

    def _bridge_entities(self, analysis, limit: int = 8) -> list[str]:
        """从 query 实体出发，取图邻居作为第二跳的桥接实体。"""
        bridges: list[str] = []
        seen: set[str] = set()
        for name in analysis.entities:
            node = self.store.find_node(name)
            if not node:
                continue
            for nb in self.store.neighbors(node["node_id"], limit=limit * 2):
                nm = nb.get("name", "").strip()
                if nm and nm not in seen and nm not in analysis.entities:
                    seen.add(nm)
                    bridges.append(nm)
                if len(bridges) >= limit:
                    break
        return bridges

    def _second_hop(self, bridge: list[str], analysis) -> list[Candidate]:
        """对桥接实体做聚焦检索：拉它们的卡片/表格行，并按约束加权。"""
        out: list[Candidate] = []
        seen: set[str] = set()
        for i, name in enumerate(bridge):
            for ch in self.store.chunks_by_name(
                    name, types=["entity_card", "table_row", "section"]):
                cid = ch["chunk_id"]
                if cid in seen:
                    continue
                seen.add(cid)
                st = ch.get("structured", {}) or {}
                boost = 1.0
                if analysis.seasons and set(analysis.seasons) & set(
                        st.get("season", [])):
                    boost += 1.0
                if analysis.locations and any(
                        loc in ch.get("text", "")
                        for loc in analysis.locations):
                    boost += 0.5
                out.append(Candidate(
                    chunk_id=cid, score=boost, source="round2", rank=i,
                    text=ch.get("text", ""), title=ch.get("title", ""),
                    section=ch.get("section", ""),
                    source_url=ch.get("source_url", ""),
                    ctype=ch.get("type", ""),
                    meta={"bridge": name, "structured": st}))
        return out


def _brief(cands: list[Candidate], n: int = 8) -> list[dict[str, Any]]:
    return [{"chunk_id": c.chunk_id, "score": round(c.score, 4),
             "source": c.source, "type": c.ctype,
             "title": c.title, "section": c.section,
             "snippet": c.text[:80]} for c in cands[:n]]
