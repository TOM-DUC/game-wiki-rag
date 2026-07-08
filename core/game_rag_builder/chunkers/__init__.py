"""Chunk 构建器。

三类核心 chunk：
  - section      : 普通正文攻略（长段落按 token 预算切分，带 overlap）
  - table_row    : 表格逐行事实，附带 structured 字段，便于精确过滤
  - entity_card  : 单实体汇总卡片，聚合 infobox / facts，事实型问答利器
"""
from __future__ import annotations

import re
from typing import Iterable

from ..schema import (Chunk, Entity, PageParsed, Section, TableData,
                      stable_id)


def estimate_tokens(text: str) -> int:
    """粗略 token 估算：中文按字符近似，英文按 ~4 字符/token。"""
    zh = len(re.findall(r"[\u4e00-\u9fff]", text))
    other = len(text) - zh
    return zh + other // 4


# --------------------------------------------------------------------------- #
# Section chunk
# --------------------------------------------------------------------------- #
def chunk_sections(parsed: PageParsed, sections: list[Section],
                   max_tokens: int = 450, overlap_tokens: int = 80,
                   min_chars: int = 20) -> list[Chunk]:
    chunks: list[Chunk] = []
    for s in sections:
        if len(s.text) < min_chars:
            continue
        pieces = _split_by_tokens(s.text, max_tokens, overlap_tokens)
        for i, piece in enumerate(pieces):
            suffix = f"#part{i}" if len(pieces) > 1 else ""
            chunks.append(Chunk(
                chunk_id=s.section_id + suffix,
                type="section", title=s.page_title,
                section="/".join(s.path), text=piece,
                source_url=s.url, page_id=s.page_id,
                entities=_mentions(piece, parsed),
                token_estimate=estimate_tokens(piece)))
    return chunks


def _split_by_tokens(text: str, max_tokens: int, overlap: int) -> list[str]:
    if estimate_tokens(text) <= max_tokens:
        return [text]
    paras = [p for p in re.split(r"\n+", text) if p.strip()]
    chunks, cur, cur_tok = [], [], 0
    for p in paras:
        pt = estimate_tokens(p)
        if cur and cur_tok + pt > max_tokens:
            chunks.append("\n".join(cur))
            # 保留尾部若干段作为 overlap
            keep, keep_tok = [], 0
            for q in reversed(cur):
                qt = estimate_tokens(q)
                if keep_tok + qt > overlap:
                    break
                keep.insert(0, q)
                keep_tok += qt
            cur, cur_tok = keep, keep_tok
        cur.append(p)
        cur_tok += pt
    if cur:
        chunks.append("\n".join(cur))
    return chunks


# --------------------------------------------------------------------------- #
# Table-row chunk
# --------------------------------------------------------------------------- #
_SEASON_RE = re.compile(r"春季?|夏季?|秋季?|冬季?")
_WEATHER_RE = re.compile(r"晴天?|雨天?|风|雪|暴风雨")


def chunk_table_rows(parsed: PageParsed, tables: list[TableData]
                     ) -> list[Chunk]:
    chunks: list[Chunk] = []
    for tbl in tables:
        for ri, row in enumerate(tbl.rows):
            if not row or not row[0]:
                continue
            entity = row[0]
            # 组装自然语言句 + 结构化字段
            kv = []
            structured: dict[str, list[str]] = {"entity": entity}
            for hi, header in enumerate(tbl.headers):
                if hi == 0 or hi >= len(row) or not row[hi]:
                    continue
                val = row[hi]
                kv.append(f"{header}：{val}")
                _fill_structured(structured, header, val)
            sentence = f"{tbl.caption or tbl.section} - {entity}。" + "；".join(kv)
            cid = stable_id(tbl.table_id, f"row:{entity}", str(ri))
            chunks.append(Chunk(
                chunk_id=cid, type="table_row", title=tbl.page_title,
                section=tbl.section or tbl.caption, text=sentence,
                source_url=tbl.url, page_id=tbl.page_id, name=entity,
                entities=[entity], structured=structured,
                token_estimate=estimate_tokens(sentence)))
    return chunks


def _fill_structured(structured: dict, header: str, val: str) -> None:
    seasons = _SEASON_RE.findall(val)
    weathers = _WEATHER_RE.findall(val)
    if seasons or "季节" in header:
        structured.setdefault("season", [])
        structured["season"] = list(dict.fromkeys(structured["season"] + seasons))
    if weathers or "天气" in header:
        structured.setdefault("weather", [])
        structured["weather"] = list(dict.fromkeys(structured["weather"] + weathers))
    if any(k in header for k in ("地点", "位置", "区域")):
        structured.setdefault("location", [])
        structured["location"].append(val)


# --------------------------------------------------------------------------- #
# Entity-card chunk
# --------------------------------------------------------------------------- #
def chunk_entity_cards(entities: list[Entity]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for e in entities:
        if not e.facts and len(e.source_pages) <= 0:
            continue
        fact_lines = [f"{k}：{v}" for k, v in e.facts.items()]
        text = f"{e.name}（{e.entity_type}）。" + "；".join(fact_lines)
        if not fact_lines:
            text = f"{e.name} 是 {e.entity_type} 类实体，相关页面：" \
                   + "、".join(e.source_pages[:3])
        chunks.append(Chunk(
            chunk_id=stable_id(f"entity:{e.name}", "card"),
            type="entity_card", title=e.name, name=e.name,
            entity_type=e.entity_type, text=text,
            facts=[[k, str(v)] for k, v in e.facts.items()],
            entities=[e.name], source_url="",
            token_estimate=estimate_tokens(text)))
    return chunks


def _mentions(text: str, parsed: PageParsed) -> list[str]:
    """轻量实体提及：命中页面内部链接标题即视为提及。"""
    found = [link for link in parsed.internal_links if link and link in text]
    return list(dict.fromkeys(found))[:10]
