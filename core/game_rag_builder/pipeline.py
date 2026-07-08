"""全量构建管线。

阶段：Discovery -> Fetch+Snapshot -> Parse -> Entity -> Graph ->
Chunk -> Index -> Manifest/Checksums/Report。

所有中间产物以 JSONL 落盘，支持从 snapshot 重建（reparse），并产出
可复现的 manifest。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Iterable

from .chunkers import (chunk_entity_cards, chunk_sections, chunk_table_rows)
from .config import AppConfig
from .connectors.mediawiki import MediaWikiConnector
from .entities.extractor import EntityExtractor
from .graph.graph_builder import GraphBuilder
from .manifest import write_build_report, write_checksums, write_manifest
from .parsers.page_parser import PageParser
from .schema import FetchedPage, PageRecord


def _log(msg: str) -> None:
    print(f"[build] {msg}", file=sys.stderr, flush=True)


class JsonlWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = path.open("w", encoding="utf-8")
        self.count = 0

    def write(self, obj) -> None:
        line = obj.to_json() if hasattr(obj, "to_json") else \
            json.dumps(obj, ensure_ascii=False)
        self.f.write(line + "\n")
        self.count += 1

    def close(self) -> None:
        self.f.close()


class BuildPipeline:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.kb = cfg.kb_dir
        self.kb.mkdir(parents=True, exist_ok=True)
        (self.kb / "snapshots" / "raw_html").mkdir(parents=True, exist_ok=True)
        (self.kb / "snapshots" / "raw_wikitext").mkdir(parents=True, exist_ok=True)
        (self.kb / "indexes" / "sqlite").mkdir(parents=True, exist_ok=True)
        (self.kb / "indexes" / "vector").mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    def run(self, reparse_only: bool = False) -> dict[str, Any]:
        cfg = self.cfg
        (self.kb / "config_snapshot.yaml").write_text(
            cfg.snapshot_yaml(), encoding="utf-8")

        if not reparse_only:
            records = self._discover()
            self._fetch(records)
        else:
            _log("reparse 模式：跳过发现与抓取，使用已有 snapshot")

        stats = self._parse_and_build()
        manifest = write_manifest(cfg, stats)
        write_checksums(cfg)
        write_build_report(cfg, manifest, stats)
        _log(f"构建完成：{manifest['included_pages']} 页 / "
             f"{manifest['chunk_count']} chunk / "
             f"{manifest['graph_edge_count']} 边")
        return manifest

    # ------------------------ Discovery ------------------------ #
    def _discover(self) -> list[PageRecord]:
        _log("阶段 1/7：页面发现 (allpages + category + link crawl)")
        connector = MediaWikiConnector(self.cfg)
        writer = JsonlWriter(self.kb / "page_registry.jsonl")
        records: list[PageRecord] = []
        for rec in connector.discover_pages():
            writer.write(rec)
            records.append(rec)
        writer.close()
        included = [r for r in records if r.included]
        _log(f"发现 {len(records)} 页，纳入 {len(included)} 页")
        self._discovery_stats = {
            "discovered": len(records), "included": len(included),
            "excluded": len(records) - len(included)}
        return included

    # ------------------------ Fetch ------------------------ #
    def _fetch(self, records: list[PageRecord]) -> None:
        _log(f"阶段 2/7：抓取 {len(records)} 个页面")
        connector = MediaWikiConnector(self.cfg)
        html_dir = self.kb / "snapshots" / "raw_html"
        wt_dir = self.kb / "snapshots" / "raw_wikitext"
        for i, rec in enumerate(records, 1):
            try:
                page = connector.fetch_page(rec)
            except Exception as e:  # noqa: BLE001
                _log(f"  跳过 {rec.title}: {e}")
                continue
            safe = _safe_name(rec.title)
            if self.cfg.fetch.save_html and page.html:
                (html_dir / f"{safe}.html").write_text(page.html, encoding="utf-8")
            if self.cfg.fetch.save_wikitext and page.wikitext:
                (wt_dir / f"{safe}.wiki").write_text(page.wikitext, encoding="utf-8")
            (html_dir.parent / f"{safe}.meta.json").write_text(
                json.dumps(page.to_dict(), ensure_ascii=False), encoding="utf-8")
            if i % 25 == 0:
                _log(f"  已抓取 {i}/{len(records)}")

    # ------------------------ Parse + Build ------------------------ #
    def _parse_and_build(self) -> dict[str, int]:
        from game_rag_storage.sqlite_store import SQLiteStore
        cfg = self.cfg
        _log("阶段 3/7：解析页面")

        parser = PageParser(keep_tables=cfg.parse.keep_tables,
                            keep_infobox=cfg.parse.keep_infobox)
        extractor = EntityExtractor()
        graph = GraphBuilder()
        store = SQLiteStore(self.kb / "indexes" / "sqlite" / "kb.sqlite")

        pages_w = JsonlWriter(self.kb / "pages.jsonl")
        sec_w = JsonlWriter(self.kb / "sections.jsonl")
        tbl_w = JsonlWriter(self.kb / "tables.jsonl")
        chunk_w = JsonlWriter(self.kb / "chunks.jsonl")

        all_chunks_count = 0
        sec_count = tbl_count = 0

        for page in self._iter_snapshots():
            parsed, sections, tables = parser.parse(page)
            store.upsert_page(page)
            pages_w.write(parsed)
            for s in sections:
                sec_w.write(s)
                store.upsert_section(s)
            for t in tables:
                tbl_w.write(t)
                store.upsert_table(t)
            sec_count += len(sections)
            tbl_count += len(tables)

            extractor.extract(parsed, sections, tables)
            if cfg.graph.enabled:
                graph.add_page(parsed, sections, tables)

            # section + table chunks
            for ch in chunk_sections(parsed, sections, cfg.chunk.max_tokens,
                                     cfg.chunk.overlap_tokens, cfg.chunk.min_chars):
                chunk_w.write(ch)
                store.upsert_chunk(ch)
                all_chunks_count += 1
            for ch in chunk_table_rows(parsed, tables):
                chunk_w.write(ch)
                store.upsert_chunk(ch)
                all_chunks_count += 1
        store.commit()

        # 实体 + 实体卡片 chunk
        _log("阶段 4/7：实体抽取")
        entities, aliases = extractor.finalize()
        JsonlWriter_ = JsonlWriter(self.kb / "entities.jsonl")
        for e in entities:
            JsonlWriter_.write(e)
        JsonlWriter_.close()
        (self.kb / "aliases.json").write_text(
            json.dumps(aliases, ensure_ascii=False, indent=2), encoding="utf-8")

        for ch in chunk_entity_cards(entities):
            chunk_w.write(ch)
            store.upsert_chunk(ch)
            all_chunks_count += 1
        store.commit()

        # 图谱
        _log("阶段 5/7：图谱构建")
        if cfg.graph.enabled:
            graph.add_entities(entities)
            nodes, edges = graph.finalize()
            gn_w = JsonlWriter(self.kb / "graph_nodes.jsonl")
            ge_w = JsonlWriter(self.kb / "graph_edges.jsonl")
            for n in nodes:
                gn_w.write(n)
                store.upsert_node(n)
            for e in edges:
                ge_w.write(e)
                store.upsert_edge(e)
            gn_w.close()
            ge_w.close()
            store.commit()
            node_count, edge_count = len(nodes), len(edges)
        else:
            node_count = edge_count = 0

        for w in (pages_w, sec_w, tbl_w, chunk_w):
            w.close()

        # 向量索引
        _log("阶段 6/7：向量索引")
        if cfg.index.vector.enabled:
            self._build_vector_index()

        _log("阶段 7/7：写出 manifest / checksums / report")
        store_counts = store.counts()
        store.close()

        stats = getattr(self, "_discovery_stats",
                        {"discovered": store_counts["pages"],
                         "included": store_counts["pages"], "excluded": 0})
        stats.update({
            "sections": sec_count, "tables": tbl_count,
            "entities": len(entities), "chunks": all_chunks_count,
            "graph_nodes": node_count, "graph_edges": edge_count,
            "embedding_dim": getattr(self, "_emb_dim_used", 0),
            "embedding_backend_used": getattr(self, "_emb_backend_used", "")})
        return stats

    def _build_vector_index(self) -> None:
        from game_rag_embeddings.embedder import build_embedder
        from game_rag_storage.vector_store import build_vector_store
        cfg = self.cfg.index.vector
        embedder = build_embedder(cfg.embedding_backend, cfg.embedding_model,
                                  cfg.batch_size)
        backend_name = type(embedder).__name__
        # 记录实际维度/后端，供 manifest 与运行时自检使用（需求 2）
        self._emb_dim_used = getattr(embedder, "dim", 0)
        self._emb_backend_used = backend_name
        # 若期望用 sentence-transformers/bge-m3，却回退到了 256 维 hash 嵌入，
        # 那么本次构建的向量索引在运行时（加载真实 bge-m3=1024 维）必然维度不匹配，
        # 这正是崩溃根因——构建期就高声告警，避免「构建成功但运行时崩」。
        if backend_name == "HashEmbedder" and \
                str(cfg.embedding_backend).lower() in ("auto", "sentence_transformers"):
            _log("⚠️ 警告：嵌入模型回退到 HashEmbedder(256 维)。若运行时改用 "
                 "bge-m3(1024 维) 将导致向量检索维度不匹配。请确认已安装 "
                 "sentence-transformers/torch 并能加载模型后再重建知识库。")
        vstore = build_vector_store(
            cfg.store, str(self.kb / "indexes" / "vector"))

        batch_ids, batch_text, batch_meta = [], [], []
        n = 0
        for line in (self.kb / "chunks.jsonl").read_text(
                encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ch = json.loads(line)
            batch_ids.append(ch["chunk_id"])
            batch_text.append(ch["text"])
            batch_meta.append({
                "text": ch["text"], "type": ch["type"],
                "title": ch["title"], "section": ch.get("section", ""),
                "source_url": ch.get("source_url", ""),
                "name": ch.get("name", "")})
            if len(batch_ids) >= cfg.batch_size:
                vstore.add(batch_ids, embedder.embed(batch_text), batch_meta)
                n += len(batch_ids)
                batch_ids, batch_text, batch_meta = [], [], []
        if batch_ids:
            vstore.add(batch_ids, embedder.embed(batch_text), batch_meta)
            n += len(batch_ids)
        _log(f"  已嵌入 {n} 个 chunk（backend={type(embedder).__name__}）")

    # ------------------------ snapshot 迭代 ------------------------ #
    def _iter_snapshots(self) -> Iterable[FetchedPage]:
        meta_dir = self.kb / "snapshots"
        for meta_path in sorted(meta_dir.glob("*.meta.json")):
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            yield FetchedPage.from_dict(data)


def _safe_name(title: str) -> str:
    import re
    return re.sub(r"[^\w\u4e00-\u9fff-]", "_", title)[:120]
