"""核心数据模型。

构建管线各阶段产物（page_registry / pages / sections / tables /
entities / chunks / graph nodes & edges）的统一定义。所有结构都可
序列化为 JSONL，保证可复现与可追踪。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Optional


def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def stable_id(*parts: str) -> str:
    """根据语义部件生成稳定、可读且确定的 chunk/edge id。"""
    raw = "::".join(p for p in parts if p)
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    return f"{raw}#{digest}" if raw else digest


def content_hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


class JsonlMixin:
    """提供 dataclass <-> dict <-> jsonl 行的统一序列化能力。"""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict[str, Any]):
        field_names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in field_names})


# --------------------------------------------------------------------------- #
# 页面发现 / 抓取
# --------------------------------------------------------------------------- #
@dataclass
class PageRecord(JsonlMixin):
    page_id: int
    title: str
    url: str
    namespace: int = 0
    discovered_by: list[str] = field(default_factory=list)
    included: bool = True
    exclude_reason: Optional[str] = None


@dataclass
class FetchedPage(JsonlMixin):
    page_id: int
    title: str
    url: str
    namespace: int
    html: str = ""
    wikitext: str = ""
    categories: list[str] = field(default_factory=list)
    internal_links: list[str] = field(default_factory=list)
    revision_id: Optional[int] = None
    fetched_at: str = field(default_factory=_now_iso)
    content_hash: str = ""

    def compute_hash(self) -> str:
        self.content_hash = content_hash(self.wikitext or self.html)
        return self.content_hash


# --------------------------------------------------------------------------- #
# 解析产物
# --------------------------------------------------------------------------- #
@dataclass
class Section(JsonlMixin):
    page_id: int
    page_title: str
    section_id: str          # 形如 "page:钓鱼#section:基础"
    heading: str
    level: int
    path: list[str]          # 章节面包屑
    text: str
    url: str = ""


@dataclass
class TableData(JsonlMixin):
    page_id: int
    page_title: str
    table_id: str
    section: str
    caption: str
    headers: list[str]
    rows: list[list[str]]    # 每行是单元格字符串列表
    url: str = ""


@dataclass
class PageParsed(JsonlMixin):
    page_id: int
    title: str
    url: str
    namespace: int
    section_tree: list[dict[str, Any]] = field(default_factory=list)
    infobox: dict[str, str] = field(default_factory=dict)
    categories: list[str] = field(default_factory=list)
    internal_links: list[str] = field(default_factory=list)
    aliases: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# 实体 / 图
# --------------------------------------------------------------------------- #
@dataclass
class Entity(JsonlMixin):
    entity_id: str
    name: str
    entity_type: str
    aliases: list[str] = field(default_factory=list)
    source_pages: list[str] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)
    discovered_by: list[str] = field(default_factory=list)


@dataclass
class GraphNode(JsonlMixin):
    node_id: str
    node_type: str           # Page / Entity / Section / Table / NPC ...
    name: str
    props: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge(JsonlMixin):
    edge_id: str
    src: str
    dst: str
    relation: str
    weight: float = 1.0
    evidence: dict[str, Any] = field(default_factory=dict)   # 来源页面/表格/行，可溯源


# --------------------------------------------------------------------------- #
# Chunk
# --------------------------------------------------------------------------- #
@dataclass
class Chunk(JsonlMixin):
    chunk_id: str
    type: str                # section / table_row / entity_card
    title: str
    text: str
    source_url: str = ""
    section: str = ""
    entities: list[str] = field(default_factory=list)
    structured: dict[str, Any] = field(default_factory=dict)
    facts: list[list[str]] = field(default_factory=list)
    entity_type: str = ""
    name: str = ""
    page_id: Optional[int] = None
    token_estimate: int = 0
