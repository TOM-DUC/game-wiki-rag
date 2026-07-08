"""搜索路由。

按 query 意图决定各路检索器的「是否启用 + RRF 权重」。
这是把「事实型 / 攻略型 / 多跳 / 追问」策略落到具体权重的地方，
也是后续调优 RAG 效果最常改的文件。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .query_analyzer import QueryAnalysis


@dataclass
class RoutePlan:
    use_dense: bool = True
    use_fts: bool = True
    use_graph: bool = False
    use_table: bool = False
    weights: dict[str, float] = field(default_factory=dict)


# 每种意图的检索器权重配置（可调）
_INTENT_WEIGHTS: dict[str, dict[str, float]] = {
    "fact": {"dense": 0.8, "fts": 1.0, "graph": 1.4, "table": 1.6},
    "guide": {"dense": 1.5, "fts": 1.0, "graph": 0.6, "table": 0.4},
    "multi_hop": {"dense": 0.7, "fts": 0.6, "graph": 1.8, "table": 1.2},
    "followup": {"dense": 1.2, "fts": 0.9, "graph": 1.0, "table": 0.8},
}


class SearchRouter:
    def route(self, analysis: QueryAnalysis) -> RoutePlan:
        weights = dict(_INTENT_WEIGHTS.get(analysis.intent,
                                           _INTENT_WEIGHTS["guide"]))
        plan = RoutePlan(weights=weights)
        plan.use_dense = True
        plan.use_fts = True
        plan.use_graph = bool(analysis.entities) and weights["graph"] > 0.5
        plan.use_table = bool(
            analysis.entities or analysis.seasons or analysis.locations)
        return plan
