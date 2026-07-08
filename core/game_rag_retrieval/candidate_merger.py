"""候选融合：Reciprocal Rank Fusion (RRF)。

不同检索器分数不可比，RRF 只用排名融合，鲁棒且无需归一化：

    RRF_score(d) = sum_over_retrievers ( w_r / (k + rank_r(d)) )

其中 rank 从 1 开始，k 为平滑常数（默认 60），w_r 为该路检索器在
当前意图下的权重（由 search_router 给出）。
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .search_strategies import Candidate


def reciprocal_rank_fusion(
        ranked_lists: dict[str, list[Candidate]],
        weights: dict[str, float],
        k: int = 60) -> list[Candidate]:
    fused: dict[str, float] = defaultdict(float)
    best: dict[str, Candidate] = {}
    sources: dict[str, set[str]] = defaultdict(set)

    for source, cands in ranked_lists.items():
        w = weights.get(source, 1.0)
        for rank, c in enumerate(cands, start=1):
            fused[c.chunk_id] += w / (k + rank)
            sources[c.chunk_id].add(source)
            # 保留信息最全的候选实例
            if c.chunk_id not in best or len(c.text) > len(best[c.chunk_id].text):
                best[c.chunk_id] = c

    merged: list[Candidate] = []
    for cid, score in fused.items():
        c = best[cid]
        c.score = score
        c.source = "+".join(sorted(sources[cid]))
        merged.append(c)
    merged.sort(key=lambda x: x.score, reverse=True)
    for i, c in enumerate(merged):
        c.rank = i
    return merged
