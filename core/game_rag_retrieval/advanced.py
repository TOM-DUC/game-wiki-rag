"""现代 RAG 增强技术（对应需求 4：引入新技术解决当前不足）。

包含三项可独立开关、且都能离线降级的技术：

1. Multi-Query Expansion（多查询改写）
   用 LLM 把一个 query 改写成若干语义等价/互补的查询，分别检索后用 RRF 融合，
   缓解"用词不匹配"导致的召回缺失（如"鱼王"vs"传说之鱼"）。无 LLM 时用同义词
   词典做轻量扩展。

2. HyDE（Hypothetical Document Embeddings）
   先让 LLM 生成一段"假设答案"，用它的向量去检索。攻略型问题（怎么做/如何获得）
   往往与文档措辞差异大，用假设答案检索比用问题本身更贴近文档分布，召回更准。
   无 LLM 时跳过（返回原 query）。

3. MMR（Maximal Marginal Relevance）
   在打包上下文时兼顾"相关性"与"多样性"，避免返回 8 条几乎重复的片段
   （如多行"钓鱼经验值表"），让有限预算覆盖更多角度。纯本地、无需 LLM。

参考：Gao et al. 2022 (HyDE)；Carbonell & Goldstein 1998 (MMR)；
多查询改写为 RAG-Fusion 常见做法。
"""
from __future__ import annotations

import logging
import re
from typing import Any, Callable, Optional

logger = logging.getLogger("game_rag.advanced")

# 离线多查询扩展用的轻量同义词/别名词典（游戏术语）。
_SYNONYMS: dict[str, list[str]] = {
    "鱼王": ["传说之鱼", "传说", "Legend", "稀有鱼"],
    "赚钱": ["盈利", "经济", "金币", "收入"],
    "前期": ["新手", "初期", "第一年"],
    "强力武器": ["最强武器", "高级武器", "厉害的武器", "伽拉克西之剑"],
    "下矿": ["矿洞", "挖矿", "矿井"],
    "食物": ["料理", "菜肴", "餐点"],
    "送礼": ["礼物", "喜好", "喜欢的礼物"],
    "小鸡": ["鸡", "蓝色小鸡", "孵蛋"],
}


# --------------------------------------------------------------------------- #
# 1. 多查询扩展
# --------------------------------------------------------------------------- #
def expand_queries(query: str, llm=None, n: int = 3) -> list[str]:
    """返回包含原 query 的多个查询变体（首项为原 query）。"""
    variants = [query]
    if llm is not None and getattr(llm, "is_available", lambda: False)():
        try:
            raw = llm.chat([
                {"role": "system", "content":
                    "你是检索查询改写器。针对游戏《星露谷物语》Wiki 检索，"
                    "把用户问题改写成不同措辞但意图一致的检索查询，覆盖可能的"
                    "同义说法与官方术语。每行一个，最多给出 %d 个，不要编号，"
                    "不要解释。" % n},
                {"role": "user", "content": query},
            ])
            for line in (raw or "").splitlines():
                s = re.sub(r"^[\d\.\)、\-\*\s]+", "", line).strip()
                if s and s not in variants:
                    variants.append(s)
            return variants[: n + 1]
        except Exception as e:  # noqa: BLE001
            logger.debug("多查询扩展 LLM 失败，回退词典：%s", e)
    # 离线：用同义词词典扩展
    for key, syns in _SYNONYMS.items():
        if key in query:
            for s in syns:
                v = query.replace(key, s)
                if v not in variants:
                    variants.append(v)
    return variants[: n + 1]


# --------------------------------------------------------------------------- #
# 2. HyDE
# --------------------------------------------------------------------------- #
def hyde_document(query: str, llm=None) -> Optional[str]:
    """生成一段"假设答案"用于向量检索；无 LLM 返回 None。"""
    if llm is None or not getattr(llm, "is_available", lambda: False)():
        return None
    try:
        raw = llm.chat([
            {"role": "system", "content":
                "你是《星露谷物语》攻略写手。针对用户问题，写一段 2-3 句、"
                "像 Wiki 正文那样的假设性答案（即使你不确定也要按常见游戏知识"
                "写得具体），只输出答案正文，用于检索匹配，不要说明这是假设。"},
            {"role": "user", "content": query},
        ])
        return (raw or "").strip() or None
    except Exception as e:  # noqa: BLE001
        logger.debug("HyDE 生成失败：%s", e)
        return None


# --------------------------------------------------------------------------- #
# 3. MMR
# --------------------------------------------------------------------------- #
def _char_bigrams(text: str) -> set:
    t = re.sub(r"[\s，。、？?！!,.]", "", text or "")
    return {t[i:i + 2] for i in range(len(t) - 1)} or ({t} if t else set())


def _sim(a: str, b: str) -> float:
    A, B = _char_bigrams(a), _char_bigrams(b)
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)


def mmr_select(query: str, candidates: list, top_k: int,
               lambda_: float = 0.7,
               text_of: Callable[[Any], str] = lambda c: getattr(c, "text", ""),
               score_of: Callable[[Any], float] = lambda c: getattr(c, "score", 0.0)
               ) -> list:
    """MMR 选择：在相关性与多样性间平衡。

    MMR = λ · rel(d, q) − (1−λ) · max_{d'∈S} sim(d, d')
    λ 越大越偏相关性，越小越偏多样性。返回重排后的前 top_k。
    """
    if not candidates:
        return []
    pool = list(candidates)
    # 归一化相关性分到 [0,1]
    scores = [score_of(c) for c in pool]
    lo, hi = min(scores), max(scores)
    rng = (hi - lo) or 1.0
    rel = {id(c): (score_of(c) - lo) / rng for c in pool}

    selected: list = []
    while pool and len(selected) < top_k:
        best, best_val = None, -1e9
        for c in pool:
            div = max((_sim(text_of(c), text_of(s)) for s in selected),
                      default=0.0)
            val = lambda_ * rel[id(c)] - (1 - lambda_) * div
            if val > best_val:
                best_val, best = val, c
        selected.append(best)
        pool.remove(best)
    return selected
