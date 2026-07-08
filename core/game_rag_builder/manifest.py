"""manifest / checksums / build_report 生成。

满足可复现要求：每次构建生成统计 manifest（数字由脚本实际计算）、
artifact 校验和、人类可读构建报告。
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import BUILDER_VERSION, AppConfig


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(cfg: AppConfig, stats: dict[str, int]) -> dict[str, Any]:
    manifest = {
        "kb_id": cfg.project.id,
        "game_name": getattr(cfg.project, "game_name", "") or cfg.project.name,
        "source_url": cfg.source.base_url,
        "source_type": cfg.source.type,
        "build_time": datetime.now(timezone.utc).isoformat(),
        "builder_version": BUILDER_VERSION,
        "config_hash": cfg.config_hash(),
        "total_discovered_pages": stats.get("discovered", 0),
        "included_pages": stats.get("included", 0),
        "excluded_pages": stats.get("excluded", 0),
        "section_count": stats.get("sections", 0),
        "table_count": stats.get("tables", 0),
        "entity_count": stats.get("entities", 0),
        "chunk_count": stats.get("chunks", 0),
        "graph_node_count": stats.get("graph_nodes", 0),
        "graph_edge_count": stats.get("graph_edges", 0),
        "embedding_model": cfg.index.vector.embedding_model,
        # 记录构建时实际使用的嵌入后端与维度。若 embedding_dim 与运行时
        # 嵌入模型维度不一致，即为检索崩溃的根因（需求 2）。
        "embedding_dim": stats.get("embedding_dim", 0),
        "embedding_backend_used": stats.get("embedding_backend_used", ""),
        "indexes": [n for n, on in [
            ("vector", cfg.index.vector.enabled),
            ("fts", cfg.index.fulltext_enabled),
            ("graph", cfg.index.graph_enabled),
            ("metadata", True)] if on],
    }
    (cfg.kb_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def write_checksums(cfg: AppConfig) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for p in sorted(cfg.kb_dir.rglob("*.jsonl")):
        rel = str(p.relative_to(cfg.kb_dir))
        checksums[rel] = "sha256:" + file_sha256(p)
    for name in ("manifest.json", "aliases.json"):
        fp = cfg.kb_dir / name
        if fp.exists():
            checksums[name] = "sha256:" + file_sha256(fp)
    (cfg.kb_dir / "checksums.json").write_text(
        json.dumps(checksums, ensure_ascii=False, indent=2), encoding="utf-8")
    return checksums


def write_build_report(cfg: AppConfig, manifest: dict[str, Any],
                       stats: dict[str, int]) -> None:
    lines = [
        f"# 构建报告 - {cfg.project.name}", "",
        f"- KB ID: `{manifest['kb_id']}`",
        f"- 构建时间: {manifest['build_time']}",
        f"- Builder 版本: {manifest['builder_version']}",
        f"- 配置哈希: `{manifest['config_hash']}`",
        f"- 数据源: {manifest['source_url']}", "",
        "## 覆盖统计", "",
        f"- 发现页面: {manifest['total_discovered_pages']}",
        f"- 纳入页面: {manifest['included_pages']}",
        f"- 排除页面: {manifest['excluded_pages']}",
        f"- 章节: {manifest['section_count']}",
        f"- 表格: {manifest['table_count']}",
        f"- 实体: {manifest['entity_count']}",
        f"- Chunk: {manifest['chunk_count']}",
        f"- 图节点: {manifest['graph_node_count']}",
        f"- 图边: {manifest['graph_edge_count']}", "",
        f"## 索引", "", f"- {', '.join(manifest['indexes'])}", "",
        f"嵌入模型: `{manifest['embedding_model']}`",
    ]
    (cfg.kb_dir / "build_report.md").write_text(
        "\n".join(lines), encoding="utf-8")
