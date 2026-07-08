"""上下文打包 + 引用构建。

context_packer：在 token 预算内拼装送入 LLM 的上下文，去重、按相关性
排序、每段标注来源编号 [n]，便于 LLM 生成可溯源回答。

citation_builder：把最终使用到的 chunk 整理成「页面标题 / 章节 / URL」
引用列表，供 Chat 回答末尾展示与 Debug 面板核对。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .search_strategies import Candidate


@dataclass
class PackedContext:
    text: str
    used: list[Candidate] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    dropped: int = 0


def _est_tokens(text: str) -> int:
    zh = len(re.findall(r"[\u4e00-\u9fff]", text))
    return zh + (len(text) - zh) // 4


class ContextPacker:
    def __init__(self, token_budget: int = 3000,
                 max_chunks_per_page: int = 2, max_pages: int = 5):
        self.budget = token_budget
        # 同一页面最多保留几个 chunk（避免「鲶鱼×8」式重复来源）
        self.max_chunks_per_page = max_chunks_per_page
        # 上下文最多纳入几个不同页面（控制来源数量，聚焦最相关）
        self.max_pages = max_pages

    def pack(self, candidates: list[Candidate]) -> PackedContext:
        blocks: list[str] = []
        used: list[Candidate] = []
        total = 0
        seen_text: set[str] = set()
        per_page: dict[str, int] = {}
        pages_order: list[str] = []
        for c in candidates:
            sig = c.text.strip()[:80]
            title = c.title or ""
            if sig in seen_text or not c.text.strip():
                continue
            # 同页 chunk 限量
            if per_page.get(title, 0) >= self.max_chunks_per_page:
                continue
            # 不同页面总数限量（新页面且已达上限则跳过）
            if title not in per_page and len(pages_order) >= self.max_pages:
                continue
            t = _est_tokens(c.text)
            if total + t > self.budget and used:
                break
            seen_text.add(sig)
            if title not in per_page:
                pages_order.append(title)
            per_page[title] = per_page.get(title, 0) + 1
            # 正文编号按「页面」而非「chunk」，与去重后的引用列表一一对应
            idx = pages_order.index(title) + 1
            header = f"[{idx}] {c.title}"
            if c.section:
                header += f" / {c.section}"
            blocks.append(f"{header}\n{c.text}")
            used.append(c)
            total += t
        return PackedContext(
            text="\n\n".join(blocks), used=used,
            citations=build_citations(used),
            dropped=len(candidates) - len(used))


def build_citations(candidates: list[Candidate]) -> list[dict[str, Any]]:
    """按页面标题去重的引用列表：同一页只保留一条（合并其章节），
    保持首次出现顺序。避免来源面板里同一页反复罗列。"""
    by_title: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for c in candidates:
        title = c.title or ""
        if title not in by_title:
            order.append(title)
            by_title[title] = {
                "index": len(order), "title": title,
                "section": c.section or "", "url": c.source_url or "",
                "chunk_id": c.chunk_id, "type": c.ctype,
                "sections": [c.section] if c.section else []}
        else:
            if c.section and c.section not in by_title[title]["sections"]:
                by_title[title]["sections"].append(c.section)
    cites: list[dict[str, Any]] = []
    for title in order:
        d = by_title[title]
        secs = [s for s in d.pop("sections", []) if s]
        if secs:
            d["section"] = "、".join(secs[:3])
        cites.append(d)
    return cites


def format_citations(cites: list[dict[str, Any]]) -> str:
    if not cites:
        return ""
    lines = ["引用来源："]
    for c in cites:
        parts = [c["title"]]
        if c["section"]:
            parts.append(c["section"])
        if c["url"]:
            parts.append(c["url"])
        lines.append(f"{c['index']}. " + " / ".join(parts))
    return "\n".join(lines)
