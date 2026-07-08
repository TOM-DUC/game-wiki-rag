"""查询分析器。

输出结构化 query 分析：意图类型、识别到的实体、季节/天气/地点等槽位。
意图决定 search_router 的策略权重，槽位用于 table_search 的精确过滤。

意图类型：
  fact          —— 事实型（喜好、地点、属性）
  guide         —— 攻略型（怎么做、攻略、规划）
  multi_hop     —— 多跳关系型（A 适合送给 B）
  followup      —— 上下文追问（那雨天呢、她在哪）
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class QueryAnalysis:
    raw: str
    intent: str = "guide"
    entities: list[str] = field(default_factory=list)
    seasons: list[str] = field(default_factory=list)
    weathers: list[str] = field(default_factory=list)
    locations: list[str] = field(default_factory=list)
    is_followup: bool = False
    keywords: list[str] = field(default_factory=list)


_FACT_PAT = re.compile(r"喜欢|喜爱|最爱|讨厌|生日|在哪|哪里|多少|几天|价格|属性|什么时候|何时")
_GUIDE_PAT = re.compile(r"怎么|如何|攻略|推荐|规划|优先|前期|新手|赚钱|升级|流程")
_MULTIHOP_PAT = re.compile(r"哪些.*(适合|可以|能).*(送|给|用)|又.*又|既.*又|适合送给")
_FOLLOWUP_PAT = re.compile(r"^(那|呢|它|她|他|这个|那个|前期呢|雨天呢)|呢[？?]?$")

_SEASON = re.compile(r"春季?|夏季?|秋季?|冬季?")
_WEATHER = re.compile(r"晴天?|雨天?|下雨|风天?|雪|暴风雨")
_LOCATION = re.compile(r"河流|湖泊|海洋|矿洞|森林|镇|沙漠|山|下水道|海滩|池塘")


class QueryAnalyzer:
    def __init__(self, known_entities: Optional[list[str]] = None):
        # 已知实体名列表（来自知识库），用于最长匹配实体识别
        self.known = sorted(known_entities or [], key=len, reverse=True)

    def analyze(self, query: str) -> QueryAnalysis:
        a = QueryAnalysis(raw=query)
        a.seasons = list(dict.fromkeys(_SEASON.findall(query)))
        a.weathers = list(dict.fromkeys(_WEATHER.findall(query)))
        a.locations = list(dict.fromkeys(_LOCATION.findall(query)))
        a.entities = self._match_entities(query)
        a.is_followup = bool(_FOLLOWUP_PAT.search(query)) or len(query) <= 6
        a.intent = self._classify(query, a)
        a.keywords = self._keywords(query)
        return a

    def _match_entities(self, query: str) -> list[str]:
        found: list[str] = []
        used = [False] * len(query)
        for name in self.known:
            if len(name) < 2:
                continue
            idx = query.find(name)
            while idx != -1:
                if not any(used[idx:idx + len(name)]):
                    found.append(name)
                    for i in range(idx, idx + len(name)):
                        used[i] = True
                    break
                idx = query.find(name, idx + 1)
        return list(dict.fromkeys(found))

    @staticmethod
    def _classify(query: str, a: QueryAnalysis) -> str:
        if _MULTIHOP_PAT.search(query):
            return "multi_hop"
        if a.is_followup and len(a.entities) == 0:
            return "followup"
        if _GUIDE_PAT.search(query):
            return "guide"
        if _FACT_PAT.search(query):
            return "fact"
        return "guide"

    @staticmethod
    def _keywords(query: str) -> list[str]:
        from game_rag_storage.sqlite_store import tokenize_zh
        stop = {"的", "了", "是", "在", "怎么", "如何", "什么", "哪里",
                "可以", "需要", "呢", "吗", "和", "与", "请问"}
        toks = [t for t in tokenize_zh(query).split()
                if t not in stop and len(t) >= 2]
        return list(dict.fromkeys(toks))
