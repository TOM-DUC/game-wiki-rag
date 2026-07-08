"""SQLite 本地存储适配层。

承担：元数据 / 图关系 / BM25(FTS5) / chunks。
关键点：SQLite FTS5 默认分词器对中文无词边界，这里用 jieba 预分词后
存入 tokens 列，检索时同样对 query 分词，从而获得可用的中文 BM25 效果。
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Optional

try:
    import jieba
    jieba.setLogLevel(20)
except ImportError:  # pragma: no cover
    jieba = None


def tokenize_zh(text: str) -> str:
    """中文 + 英文混合分词，输出空格分隔的 token 串供 FTS5 使用。"""
    if not text:
        return ""
    if jieba is not None:
        toks = [t for t in jieba.cut(text) if t.strip()]
        return " ".join(toks)
    # 回退：按字符切中文，按词切英文
    parts = re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", text)
    return " ".join(parts)


class SQLiteStore:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        c = self.conn
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS pages(
                page_id INTEGER, title TEXT PRIMARY KEY, url TEXT,
                namespace INTEGER, categories TEXT, revision_id INTEGER,
                content_hash TEXT, fetched_at TEXT);
            CREATE TABLE IF NOT EXISTS sections(
                section_id TEXT PRIMARY KEY, page_title TEXT, heading TEXT,
                level INTEGER, path TEXT, url TEXT);
            CREATE TABLE IF NOT EXISTS tables_meta(
                table_id TEXT PRIMARY KEY, page_title TEXT, section TEXT,
                caption TEXT, headers TEXT, url TEXT);
            CREATE TABLE IF NOT EXISTS chunks(
                chunk_id TEXT PRIMARY KEY, type TEXT, title TEXT, section TEXT,
                text TEXT, source_url TEXT, entities TEXT, structured TEXT,
                facts TEXT, entity_type TEXT, name TEXT, page_id INTEGER);
            CREATE TABLE IF NOT EXISTS graph_nodes(
                node_id TEXT PRIMARY KEY, node_type TEXT, name TEXT, props TEXT);
            CREATE TABLE IF NOT EXISTS graph_edges(
                edge_id TEXT PRIMARY KEY, src TEXT, dst TEXT, relation TEXT,
                weight REAL, evidence TEXT);
            CREATE INDEX IF NOT EXISTS idx_edge_src ON graph_edges(src);
            CREATE INDEX IF NOT EXISTS idx_edge_dst ON graph_edges(dst);
            CREATE INDEX IF NOT EXISTS idx_edge_rel ON graph_edges(relation);
            CREATE INDEX IF NOT EXISTS idx_node_name ON graph_nodes(name);
            CREATE INDEX IF NOT EXISTS idx_chunk_type ON chunks(type);
            CREATE INDEX IF NOT EXISTS idx_chunk_name ON chunks(name);
            """
        )
        # FTS5 全文索引（external content 关联 chunks）
        try:
            c.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5("
                "chunk_id UNINDEXED, tokens, title, "
                "tokenize='unicode61')")
            self.fts_enabled = True
        except sqlite3.OperationalError:
            self.fts_enabled = False
        c.commit()

    # --------------------------- 写入 --------------------------- #
    def upsert_page(self, p) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO pages VALUES(?,?,?,?,?,?,?,?)",
            (p.page_id, p.title, p.url, p.namespace,
             json.dumps(p.categories, ensure_ascii=False),
             p.revision_id, p.content_hash, p.fetched_at))

    def upsert_section(self, s) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO sections VALUES(?,?,?,?,?,?)",
            (s.section_id, s.page_title, s.heading, s.level,
             json.dumps(s.path, ensure_ascii=False), s.url))

    def upsert_table(self, t) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO tables_meta VALUES(?,?,?,?,?,?)",
            (t.table_id, t.page_title, t.section, t.caption,
             json.dumps(t.headers, ensure_ascii=False), t.url))

    def upsert_chunk(self, ch) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO chunks VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (ch.chunk_id, ch.type, ch.title, ch.section, ch.text, ch.source_url,
             json.dumps(ch.entities, ensure_ascii=False),
             json.dumps(ch.structured, ensure_ascii=False),
             json.dumps(ch.facts, ensure_ascii=False),
             ch.entity_type, ch.name, ch.page_id))
        if self.fts_enabled:
            self.conn.execute(
                "INSERT INTO chunks_fts(chunk_id, tokens, title) VALUES(?,?,?)",
                (ch.chunk_id, tokenize_zh(ch.text + " " + ch.title),
                 tokenize_zh(ch.title)))

    def upsert_node(self, n) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO graph_nodes VALUES(?,?,?,?)",
            (n.node_id, n.node_type, n.name,
             json.dumps(n.props, ensure_ascii=False)))

    def upsert_edge(self, e) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO graph_edges VALUES(?,?,?,?,?,?)",
            (e.edge_id, e.src, e.dst, e.relation, e.weight,
             json.dumps(e.evidence, ensure_ascii=False)))

    def commit(self) -> None:
        self.conn.commit()

    # --------------------------- 检索 --------------------------- #
    def fts_search(self, query: str, top_k: int = 30) -> list[dict[str, Any]]:
        if not self.fts_enabled:
            return self._like_search(query, top_k)
        tokens = tokenize_zh(query)
        if not tokens.strip():
            return []
        match = " OR ".join(f'"{t}"' for t in tokens.split() if t)
        try:
            rows = self.conn.execute(
                "SELECT c.*, bm25(chunks_fts) AS score FROM chunks_fts "
                "JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id "
                "WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?",
                (match, top_k)).fetchall()
        except sqlite3.OperationalError:
            return self._like_search(query, top_k)
        # bm25 越小越相关 -> 转成正向分数
        return [self._row_to_hit(r, -float(r["score"])) for r in rows]

    def _like_search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        toks = tokenize_zh(query).split()[:5]
        if not toks:
            return []
        where = " OR ".join(["text LIKE ?"] * len(toks))
        params = [f"%{t}%" for t in toks] + [top_k]
        rows = self.conn.execute(
            f"SELECT * FROM chunks WHERE {where} LIMIT ?", params).fetchall()
        return [self._row_to_hit(r, 1.0) for r in rows]

    def get_chunk(self, chunk_id: str) -> Optional[dict[str, Any]]:
        r = self.conn.execute(
            "SELECT * FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        return self._row_to_hit(r, 0.0) if r else None

    def get_chunks(self, chunk_ids: Iterable[str]) -> list[dict[str, Any]]:
        out = []
        for cid in chunk_ids:
            ch = self.get_chunk(cid)
            if ch:
                out.append(ch)
        return out

    def chunks_by_name(self, name: str, types: Optional[list[str]] = None
                       ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM chunks WHERE (name=? OR title=?)"
        params: list[Any] = [name, name]
        if types:
            sql += f" AND type IN ({','.join('?'*len(types))})"
            params += types
        rows = self.conn.execute(sql, params).fetchall()
        return [self._row_to_hit(r, 1.0) for r in rows]

    def chunks_by_page(self, title: str, types: Optional[list[str]] = None,
                       limit: int = 50) -> list[dict[str, Any]]:
        """取某个页面（按页标题）下的所有 chunk，供 agentic open_page 使用。"""
        sql = "SELECT * FROM chunks WHERE title=?"
        params: list[Any] = [title]
        if types:
            sql += f" AND type IN ({','.join('?'*len(types))})"
            params += types
        sql += " LIMIT ?"
        params.append(limit)
        rows = self.conn.execute(sql, params).fetchall()
        return [self._row_to_hit(r, 1.0) for r in rows]

    def search_in_page(self, title: str, query: str,
                       top_k: int = 8) -> list[dict[str, Any]]:
        """在单个页面内做关键词过滤，供 agentic search_in_page 使用。"""
        toks = tokenize_zh(query).split()[:6]
        rows = self.conn.execute(
            "SELECT * FROM chunks WHERE title=?", (title,)).fetchall()
        scored: list[tuple[float, Any]] = []
        for r in rows:
            text = (r["text"] or "") + " " + (r["section"] or "")
            hit = sum(1 for t in toks if t in text)
            if hit or not toks:
                scored.append((hit + (1.0 if r["type"] == "table_row" else 0),
                               r))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [self._row_to_hit(r, float(s)) for s, r in scored[:top_k]]

    def list_page_titles(self, limit: int = 5000) -> list[str]:
        rows = self.conn.execute(
            "SELECT DISTINCT title FROM chunks WHERE title<>'' LIMIT ?",
            (limit,)).fetchall()
        return [r["title"] for r in rows]

    # --------------------- 板块 / 分类感知检索（需求 2）--------------------- #
    # 思路：chunks.title 即页面标题，pages.categories 存该页所属分类。
    # 通过 title→categories 把"页面级分类"映射到 chunk，实现"先定板块再向下找"。
    _page_cat_cache: Optional[dict[str, list[str]]] = None

    def page_categories(self) -> dict[str, list[str]]:
        """返回 {页面标题: [分类...]}，带缓存。"""
        if self._page_cat_cache is not None:
            return self._page_cat_cache
        out: dict[str, list[str]] = {}
        try:
            for r in self.conn.execute(
                    "SELECT title, categories FROM pages").fetchall():
                cats = r["categories"]
                if isinstance(cats, str):
                    try:
                        cats = json.loads(cats)
                    except (json.JSONDecodeError, TypeError):
                        cats = []
                out[r["title"]] = cats or []
        except sqlite3.OperationalError:
            pass
        self._page_cat_cache = out
        return out

    def categories_overview(self, top: int = 30) -> list[tuple[str, int]]:
        """返回 [(分类, 页面数)]，按页面数降序，用于 LLM 了解有哪些板块。"""
        from collections import Counter
        counter: Counter = Counter()
        for cats in self.page_categories().values():
            for c in cats:
                counter[c] += 1
        return counter.most_common(top)

    def pages_in_category(self, category: str, limit: int = 500) -> list[str]:
        """返回某分类下的页面标题列表。

        采用「前缀匹配」而非任意子串：category='鱼' 可匹配 '鱼'/'鱼类'，但**不会**
        把 '钓鱼' 误判进来（否则'鱼王怎么钓'又会召回'钓鱼经验值表'）。
        """
        out: list[str] = []
        for title, cats in self.page_categories().items():
            if any(self._cat_match(category, c) for c in cats):
                out.append(title)
                if len(out) >= limit:
                    break
        return out

    @staticmethod
    def _cat_match(query_cat: str, page_cat: str) -> bool:
        if not query_cat or not page_cat:
            return False
        if query_cat == page_cat:
            return True
        # 前缀关系：'鱼'↔'鱼类'、'村民'↔'村民列表'；排除'钓鱼'这类后缀含字情况
        return page_cat.startswith(query_cat) or query_cat.startswith(page_cat)

    def title_matches_category(self, title: str, category: str) -> bool:
        cats = self.page_categories().get(title, [])
        return any(self._cat_match(category, c) for c in cats)

    def search_in_category(self, category: str, query: str,
                           top_k: int = 20) -> list[dict[str, Any]]:
        """在某板块（分类）内做 FTS 检索：先全库召回，再按分类成员过滤/截断。

        这是"先定板块、再向下检索"的核心：把检索范围收敛到相关板块的页面，
        避免"鱼王怎么钓"命中"钓鱼经验值表"这类跨板块的无关内容。
        """
        member = set(self.pages_in_category(category))
        if not member:
            return []
        # 召回更多，再按板块成员过滤
        hits = self.fts_search(query, top_k=max(top_k * 4, 60))
        out = [h for h in hits if h.get("title") in member]
        # 不足则用 LIKE 兜底（无 FTS 或召回偏少时）
        if len(out) < top_k:
            placeholders = ",".join("?" * len(member)) if member else "''"
            toks = tokenize_zh(query).split()[:5]
            if toks and member:
                where = " OR ".join(["text LIKE ?"] * len(toks))
                params: list[Any] = list(member) + [f"%{t}%" for t in toks]
                rows = self.conn.execute(
                    f"SELECT * FROM chunks WHERE title IN ({placeholders}) "
                    f"AND ({where}) LIMIT ?", params + [top_k]).fetchall()
                seen = {h["chunk_id"] for h in out}
                for r in rows:
                    h = self._row_to_hit(r, 0.5)
                    if h["chunk_id"] not in seen:
                        out.append(h)
        return out[:top_k]

    # --------------------------- 图查询 --------------------------- #
    def find_node(self, name: str) -> Optional[dict[str, Any]]:
        r = self.conn.execute(
            "SELECT * FROM graph_nodes WHERE name=? LIMIT 1", (name,)).fetchone()
        return dict(r) if r else None

    def neighbors(self, node_id: str, relations: Optional[list[str]] = None,
                  limit: int = 50) -> list[dict[str, Any]]:
        sql = ("SELECT e.relation, e.weight, e.evidence, n.* "
               "FROM graph_edges e JOIN graph_nodes n ON n.node_id = e.dst "
               "WHERE e.src=?")
        params: list[Any] = [node_id]
        if relations:
            sql += f" AND e.relation IN ({','.join('?'*len(relations))})"
            params += relations
        sql += " ORDER BY e.weight DESC LIMIT ?"
        params.append(limit)
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def edges_from(self, node_id: str, relations: Optional[list[str]] = None
                   ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM graph_edges WHERE src=?"
        params: list[Any] = [node_id]
        if relations:
            sql += f" AND relation IN ({','.join('?'*len(relations))})"
            params += relations
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    # --------------------------- 统计 --------------------------- #
    def counts(self) -> dict[str, int]:
        def n(table: str) -> int:
            return self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        return {
            "pages": n("pages"), "sections": n("sections"),
            "tables": n("tables_meta"), "chunks": n("chunks"),
            "graph_nodes": n("graph_nodes"), "graph_edges": n("graph_edges"),
        }

    @staticmethod
    def _row_to_hit(r: sqlite3.Row, score: float) -> dict[str, Any]:
        d = dict(r)
        for key in ("entities", "structured", "facts"):
            if isinstance(d.get(key), str):
                try:
                    d[key] = json.loads(d[key])
                except (json.JSONDecodeError, TypeError):
                    d[key] = [] if key in ("entities", "facts") else {}
        d["score"] = score
        return d

    def close(self) -> None:
        self.conn.close()
