"""关系抽取规则。

从结构化来源（页面链接、章节、表格、infobox）抽取带证据的图谱边。
每条边都携带 evidence（来源页面/表格/行），保证「graph edge 保存
evidence」的可复现要求，并支持 Debug 面板溯源。
"""
from __future__ import annotations

import re
from typing import Any, Iterable

from ..schema import GraphEdge, PageParsed, Section, TableData, stable_id


def _edge(src: str, dst: str, rel: str, evidence: dict[str, Any],
          weight: float = 1.0) -> GraphEdge:
    return GraphEdge(
        edge_id=stable_id(f"edge:{src}", rel, f"dst:{dst}"),
        src=src, dst=dst, relation=rel, weight=weight, evidence=evidence)


def node_id(name: str) -> str:
    return stable_id(f"node:{name}")


# 表头关键词 -> 关系类型，用于把表格行转成关系边。
# 依据星露谷 Wiki 真实页面：NPC 礼物分五档；鱼/作物有季节/天气/地点/时间。
_TABLE_REL_HINTS: list[tuple[str, str]] = [
    (r"最爱|喜爱", "NPC_LOVES_GIFT"),
    (r"喜欢", "NPC_LIKES_GIFT"),
    (r"一般|普通|中立", "NPC_NEUTRAL_GIFT"),
    (r"不喜欢", "NPC_DISLIKES_GIFT"),
    (r"讨厌", "NPC_HATES_GIFT"),
    (r"季节", "AVAILABLE_IN_SEASON"),
    (r"天气", "AVAILABLE_IN_WEATHER"),
    (r"时间|时段", "AVAILABLE_AT_TIME"),
    (r"地点|位置|出没", "FOUND_AT_LOCATION"),
    (r"收集包|捆包|采集包", "ITEM_USED_IN_BUNDLE"),
    (r"食谱|材料|配方|原料", "ITEM_USED_IN_RECIPE"),
    (r"掉落|产出", "DROPS_ITEM"),
    (r"购买|售卖|出售", "SOLD_AT_SHOP"),
]


def rules_from_links(parsed: PageParsed) -> list[GraphEdge]:
    edges: list[GraphEdge] = []
    src = node_id(parsed.title)
    for link in parsed.internal_links:
        edges.append(_edge(src, node_id(link), "PAGE_LINKS_TO",
                           {"page": parsed.title}, weight=0.3))
    return edges


def rules_from_sections(parsed: PageParsed, sections: list[Section]
                        ) -> list[GraphEdge]:
    edges: list[GraphEdge] = []
    page = node_id(parsed.title)
    for s in sections:
        edges.append(_edge(page, s.section_id, "PAGE_HAS_SECTION",
                           {"page": parsed.title, "section": s.heading}))
    return edges


def rules_from_infobox(parsed: PageParsed) -> list[GraphEdge]:
    edges: list[GraphEdge] = []
    src = node_id(parsed.title)
    box = parsed.infobox

    # infobox 字段名 -> 关系类型（值可能是多项，按分隔符拆分）
    field_rel: list[tuple[tuple[str, ...], str, float]] = [
        (("最爱", "喜爱"), "NPC_LOVES_GIFT", 1.0),
        (("喜欢",), "NPC_LIKES_GIFT", 0.8),
        (("不喜欢",), "NPC_DISLIKES_GIFT", 0.5),
        (("讨厌",), "NPC_HATES_GIFT", 0.4),
        (("居住", "住址", "住在"), "NPC_LIVES_IN", 1.0),
        (("家庭", "家人", "亲属", "父", "母", "配偶"), "NPC_FAMILY_OF", 0.9),
        (("地点", "位置", "出没"), "FOUND_AT_LOCATION", 0.9),
        (("季节",), "AVAILABLE_IN_SEASON", 0.9),
        (("天气",), "AVAILABLE_IN_WEATHER", 0.8),
    ]
    for key, val in box.items():
        if not val:
            continue
        for names, rel, w in field_rel:
            if any(n in key for n in names):
                for tok in re.split(r"[、,，/\s]+", val):
                    tok = tok.strip()
                    if tok and tok != parsed.title:
                        edges.append(_edge(src, node_id(tok), rel,
                                           {"page": parsed.title,
                                            "field": key}, weight=w))
                break
    return edges


def rules_from_tables(parsed: PageParsed, tables: list[TableData]
                      ) -> list[GraphEdge]:
    edges: list[GraphEdge] = []
    page = node_id(parsed.title)

    # 礼物档位词 -> 关系。NPC 页常见的「档位 | 礼物」表，
    # 行首列是档位（最爱/喜欢/一般/不喜欢/讨厌），其余列是礼物。
    tier_rel = {
        "最爱": "NPC_LOVES_GIFT", "喜爱": "NPC_LOVES_GIFT",
        "喜欢": "NPC_LIKES_GIFT", "一般": "NPC_NEUTRAL_GIFT",
        "普通": "NPC_NEUTRAL_GIFT", "中立": "NPC_NEUTRAL_GIFT",
        "不喜欢": "NPC_DISLIKES_GIFT", "讨厌": "NPC_HATES_GIFT",
    }

    for tbl in tables:
        headers = tbl.headers
        if not tbl.rows:
            continue

        # 模式 A：礼物档位表（行首列是档位词）。以页面(NPC)为主体。
        is_tier_table = sum(
            1 for row in tbl.rows
            if row and row[0].strip() in tier_rel) >= 1
        if is_tier_table:
            for row in tbl.rows:
                if not row or not row[0]:
                    continue
                rel = tier_rel.get(row[0].strip())
                if not rel:
                    continue
                for cell in row[1:]:
                    for tok in re.split(r"[、,，/\s]+", cell or ""):
                        tok = tok.strip()
                        if tok and tok != parsed.title:
                            edges.append(_edge(
                                page, node_id(tok), rel,
                                {"page": parsed.title, "table": tbl.table_id,
                                 "tier": row[0]}))
            continue

        # 模式 B：普通关系表（按表头列推断关系），以行首列为主体。
        rel_cols: list[tuple[int, str]] = []
        for ci, h in enumerate(headers):
            for pat, rel in _TABLE_REL_HINTS:
                if re.search(pat, h):
                    rel_cols.append((ci, rel))
                    break
        if not rel_cols:
            continue
        for row in tbl.rows:
            if not row or not row[0]:
                continue
            subject = node_id(row[0])
            for ci, rel in rel_cols:
                if ci < len(row) and row[ci]:
                    for token in re.split(r"[、,，/\s]+", row[ci]):
                        token = token.strip()
                        if token and token != row[0]:
                            edges.append(_edge(
                                subject, node_id(token), rel,
                                {"page": parsed.title, "table": tbl.table_id,
                                 "row": row[0], "column": headers[ci]}))
    return edges
