"""模糊实体匹配（对应需求 1、5：错字 / 异体字 / 表述模糊）。

真实案例：用户输入「艾米莉」，知识库实体是「艾米丽」（莉≠丽），子串匹配失败。
本模块用「编辑距离 + 字符 bigram 重叠 + 可选拼音」对未命中实体做近似匹配，
并能在检索为空时给出候选建议（供澄清模块追问）。

不依赖第三方库；若安装了 pypinyin，则额外用拼音提升对同音字的鲁棒性。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger("game_rag.fuzzy")

try:
    from pypinyin import lazy_pinyin  # 可选
except Exception:  # noqa: BLE001
    lazy_pinyin = None


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def _bigrams(s: str) -> set[str]:
    return {s[i:i + 2] for i in range(len(s) - 1)} or {s}


def _dice(a: str, b: str) -> float:
    A, B = _bigrams(a), _bigrams(b)
    if not A or not B:
        return 0.0
    return 2 * len(A & B) / (len(A) + len(B))


@dataclass
class FuzzyHit:
    name: str
    score: float
    reason: str


class FuzzyMatcher:
    """对一组已知实体名做模糊匹配。"""

    def __init__(self, vocab: list[str]):
        self.vocab = [v for v in dict.fromkeys(vocab) if v]
        self._pinyin: dict[str, str] = {}
        if lazy_pinyin is not None:
            for v in self.vocab:
                try:
                    self._pinyin[v] = "".join(lazy_pinyin(v))
                except Exception:  # noqa: BLE001
                    pass

    def best(self, token: str, top_k: int = 3,
             min_score: float = 0.5) -> list[FuzzyHit]:
        """返回与 token 最相近的若干实体（按综合分降序）。"""
        if not token or not self.vocab:
            return []
        tpy = "".join(lazy_pinyin(token)) if lazy_pinyin else ""
        hits: list[FuzzyHit] = []
        for v in self.vocab:
            if v == token:
                return [FuzzyHit(v, 1.0, "exact")]
            # 长度差距过大直接跳过（避免「鱼」匹配到长名）
            if abs(len(v) - len(token)) > max(2, len(token)):
                continue
            dice = _dice(token, v)
            ed = _edit_distance(token, v)
            ed_sim = 1 - ed / max(len(token), len(v))
            score = max(dice, ed_sim)
            reason = "字形相近"
            # 拼音同音加成（艾米莉/艾米丽 拼音相同）
            if tpy and self._pinyin.get(v) == tpy and tpy:
                score = max(score, 0.92)
                reason = "拼音相同"
            if score >= min_score:
                hits.append(FuzzyHit(v, round(score, 3), reason))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    def correct(self, token: str, threshold: float = 0.65) -> Optional[str]:
        """若有「足够相近且主导」的实体，返回纠正后的规范名，否则 None。

        主导判定：最佳候选分数达阈值，且（拼音相同 / 高分 / 明显领先次优），
        以降低同音字误纠（莉↔丽 应纠正，红↔绿 不应纠正——靠拼音区分）。
        """
        hits = self.best(token, top_k=2, min_score=threshold)
        if not hits:
            return None
        top = hits[0]
        if top.reason == "拼音相同" or top.score >= 0.85:
            return top.name
        # 无拼音信息时：要求明显领先次优，避免在多个等距候选间瞎选
        if len(hits) == 1 or (top.score - hits[1].score) >= 0.08:
            return top.name
        return None
