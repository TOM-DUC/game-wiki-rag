"""各路搜索策略 + 候选数据结构。

  - dense_search : 向量语义检索
  - fts_search   : SQLite FTS5 (BM25) 关键词检索
  - graph_search : 图关系扩展（关系/多跳）
  - table_search : 结构化表格过滤（季节/天气/地点精确命中）

各路返回统一的 Candidate 列表，交由 candidate_merger 用 RRF 融合。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .query_analyzer import QueryAnalysis


@dataclass
class Candidate:
    chunk_id: str
    score: float
    source: str                       # dense / fts / graph / table
    text: str = ""
    title: str = ""
    section: str = ""
    source_url: str = ""
    ctype: str = ""
    rank: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
class DenseSearch:
    def __init__(self, vector_store, embedder):
        self.vs = vector_store
        self.embedder = embedder
        self.enabled = True          # 由 Retriever 在自检后决定是否启用
        self._warned = False

    def search(self, query: str, top_k: int) -> list[Candidate]:
        if self.vs is None or not self.enabled:
            return []
        try:
            vec = self.embedder.embed_one(query)
            hits = self.vs.query(vec, top_k=top_k)
        except Exception as e:  # noqa: BLE001
            # 最常见：向量索引维度与当前嵌入模型不一致（如索引按 256 维 hash 构建，
            # 运行时却用 bge-m3 的 1024 维）。这类错误绝不能让整轮问答崩溃，
            # 降级为「无 dense 结果」，由 fts/graph/table 兜底。
            import logging
            if not self._warned:
                logging.getLogger("game_rag.search").warning(
                    "向量检索不可用，已自动降级为关键词/图/表检索：%s", e)
                self._warned = True
            self.enabled = False
            return []
        out = []
        for i, h in enumerate(hits):
            out.append(Candidate(
                chunk_id=h["chunk_id"], score=float(h.get("score", 0.0)),
                source="dense", rank=i, text=h.get("text", ""),
                title=h.get("title", ""), section=h.get("section", ""),
                source_url=h.get("source_url", ""), ctype=h.get("type", "")))
        return out


class FTSSearch:
    def __init__(self, store):
        self.store = store

    def search(self, query: str, top_k: int) -> list[Candidate]:
        hits = self.store.fts_search(query, top_k=top_k)
        out = []
        for i, h in enumerate(hits):
            out.append(Candidate(
                chunk_id=h["chunk_id"], score=float(h.get("score", 0.0)),
                source="fts", rank=i, text=h.get("text", ""),
                title=h.get("title", ""), section=h.get("section", ""),
                source_url=h.get("source_url", ""), ctype=h.get("type", "")))
        return out


class TableSearch:
    """利用 table_row chunk 的 structured 字段做精确过滤。"""

    def __init__(self, store):
        self.store = store

    def search(self, analysis: QueryAnalysis, top_k: int) -> list[Candidate]:
        if not (analysis.entities or analysis.seasons or analysis.locations):
            return []
        out: list[Candidate] = []
        names = analysis.entities or []
        rows: list[dict[str, Any]] = []
        for name in names:
            rows += self.store.chunks_by_name(name, types=["table_row"])
        # 没有实体命中时退化为关键词召回 table_row
        if not rows and analysis.keywords:
            for h in self.store.fts_search(" ".join(analysis.keywords), top_k * 2):
                if h.get("type") == "table_row":
                    rows.append(h)
        for i, h in enumerate(rows[:top_k]):
            st = h.get("structured", {}) or {}
            boost = 1.0
            if analysis.seasons and set(analysis.seasons) & set(st.get("season", [])):
                boost += 1.0
            if analysis.weathers and set(analysis.weathers) & set(st.get("weather", [])):
                boost += 1.0
            out.append(Candidate(
                chunk_id=h["chunk_id"], score=boost, source="table", rank=i,
                text=h.get("text", ""), title=h.get("title", ""),
                section=h.get("section", ""), source_url=h.get("source_url", ""),
                ctype="table_row", meta={"structured": st}))
        return out


class GraphSearch:
    """图关系扩展。

    单跳：实体 -> 关系邻居（NPC_LOVES_GIFT 等），取对应实体卡片/表格行。
    多跳：实体 A 的邻居与 query 槽位（季节等）求交，回到证据 chunk。
    """

    RELATION_BY_INTENT = {
        "fact": ["NPC_LOVES_GIFT", "NPC_LIKES_GIFT", "AVAILABLE_IN_SEASON",
                 "FOUND_AT_LOCATION", "ITEM_USED_IN_BUNDLE", "ITEM_USED_IN_RECIPE"],
        "multi_hop": None,    # 不限关系，全展开
    }

    def __init__(self, store):
        self.store = store

    def search(self, analysis: QueryAnalysis, top_k: int) -> list[Candidate]:
        out: list[Candidate] = []
        relations = self.RELATION_BY_INTENT.get(analysis.intent, None)
        seen: set[str] = set()
        for name in analysis.entities:
            node = self.store.find_node(name)
            if not node:
                continue
            neighbors = self.store.neighbors(
                node["node_id"], relations=relations, limit=top_k)
            for nb in neighbors:
                nb_name = nb.get("name", "")
                for ch in self.store.chunks_by_name(
                        nb_name, types=["entity_card", "table_row"]):
                    if ch["chunk_id"] in seen:
                        continue
                    seen.add(ch["chunk_id"])
                    out.append(Candidate(
                        chunk_id=ch["chunk_id"],
                        score=float(nb.get("weight", 1.0)), source="graph",
                        text=ch.get("text", ""), title=ch.get("title", ""),
                        section=ch.get("section", ""),
                        source_url=ch.get("source_url", ""),
                        ctype=ch.get("type", ""),
                        meta={"relation": nb.get("relation", ""),
                              "via": name,
                              "evidence": nb.get("evidence", "")}))
            # 实体自身卡片也纳入
            for ch in self.store.chunks_by_name(name, types=["entity_card"]):
                if ch["chunk_id"] not in seen:
                    seen.add(ch["chunk_id"])
                    out.append(Candidate(
                        chunk_id=ch["chunk_id"], score=2.0, source="graph",
                        text=ch.get("text", ""), title=ch.get("title", ""),
                        ctype="entity_card", source_url=ch.get("source_url", ""),
                        meta={"via": name, "relation": "SELF"}))
        return out[:top_k]
