"""CRAG 式检索质量分级与纠错（对应需求 4：Corrective RAG）。

参考 Corrective Retrieval-Augmented Generation 思路：检索后先给结果质量打分
（correct / ambiguous / wrong），据此决定下一步动作：

  correct   —— 证据充分，直接据此作答
  ambiguous —— 证据部分相关，触发查询改写/多查询后再试一次
  wrong     —— 证据基本无关，转"针对性澄清"（而非硬答或固定话术）

打分不依赖 LLM（可离线）：综合 top 相关性分、query↔证据字符重叠、实体命中、
板块一致性。LLM 可用时可进一步让其判定，但默认用确定性评估保证稳定。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Grade:
    label: str = "wrong"             # correct / ambiguous / wrong
    score: float = 0.0
    entity_hit: bool = False
    overlap: float = 0.0
    category_match: bool = False
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


def _bigrams(s: str) -> set:
    s = re.sub(r"[\s，。、？?！!,.]", "", s or "")
    return {s[i:i + 2] for i in range(len(s) - 1)}


class RetrievalGrader:
    """对一次检索的 top 结果做质量分级。"""

    def __init__(self, correct_th: float = 0.30, ambiguous_th: float = 0.12):
        self.correct_th = correct_th
        self.ambiguous_th = ambiguous_th

    def grade(self, query: str, entities: list[str], candidates: list,
              category_hint: str = "", store=None) -> Grade:
        if not candidates:
            return Grade(label="wrong", reason="无检索结果")

        top = candidates[0]
        text = f"{getattr(top,'title','')} {getattr(top,'section','')} {getattr(top,'text','')}"
        entity_hit = any(e and e in text for e in (entities or []))

        qb, tb = _bigrams(query), _bigrams(text)
        overlap = (len(qb & tb) / len(qb)) if qb else 0.0

        # 板块一致性：top 结果所在页面是否属于推测板块
        cat_match = False
        if category_hint and category_hint != "通用" and store is not None:
            try:
                cat_match = store.title_matches_category(
                    getattr(top, "title", ""), category_hint)
            except Exception:  # noqa: BLE001
                cat_match = False

        # 综合分：相关重叠为主，实体命中与板块一致各加成
        score = overlap + (0.25 if entity_hit else 0.0) + \
            (0.15 if cat_match else 0.0)

        if (entity_hit and overlap >= self.ambiguous_th) or score >= self.correct_th:
            label, reason = "correct", "实体命中或综合相关度足够"
        elif score >= self.ambiguous_th:
            label, reason = "ambiguous", "部分相关，建议改写后重试"
        else:
            label, reason = "wrong", "与问题基本无关"

        return Grade(label=label, score=round(score, 3), entity_hit=entity_hit,
                     overlap=round(overlap, 3), category_match=cat_match,
                     reason=reason,
                     details={"top_title": getattr(top, "title", ""),
                              "top_section": getattr(top, "section", "")})
