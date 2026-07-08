"""结构化意图识别 + 多问题拆分（对应需求 1：用 LLM 完成，更准更灵活）。

把"拆分 + 意图 + 实体 + 所属板块 + 约束"合并成**一次 LLM 调用**，输出结构化
`SubQuery` 列表，供下游做"按板块逐步向下检索"（需求 2）与"针对性追问"（需求 3）。

设计：
- LLM 优先：一次性返回 JSON（子问题、意图、实体、板块、约束、是否需澄清）。
- 规则兜底：无 LLM / 解析失败时，用正则做基础拆分与意图判定，保证可运行。
- 板块（category_hint）是本轮关键新增：它决定检索时先进入哪个板块再向下找。

意图取值：
  fact      —— 事实型（喜好/生日/价格/位置/属性）
  guide     —— 攻略型（怎么做/如何获得/流程）
  multi_hop —— 多跳（A 的关联物里满足 B 条件的）
  followup  —— 指代/省略追问（那雨天呢/她在哪）
  chitchat  —— 与知识库无关的闲聊
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger("game_rag.intent")

# 星露谷 Wiki 的板块体系（category_hint 的取值域）。
# 迁移到其它游戏时替换此表即可。
CATEGORY_VOCAB = [
    "村民", "鱼", "作物", "矿物", "武器", "工具", "烹饪", "怪物", "动物",
    "建筑", "地点", "任务", "收集包", "节日", "技能", "采集", "古物",
    "家具", "服饰", "商店", "通用",
]

# 规则兜底用的「关键词 -> 板块」表（顺序敏感）。
_CATEGORY_RULES: list[tuple[str, str]] = [
    (r"村民|结婚|配偶|好感|爱心|喜欢|喜爱|最爱|讨厌|送礼|礼物|生日|单身", "村民"),
    (r"鱼王|传说之鱼|钓鱼|鱼竿|鱼饵|鱼塘|钓|鱼", "鱼"),
    (r"作物|种子|庄稼|播种|成熟|浇水|收成|农作物", "作物"),
    (r"矿|宝石|矿石|晶石|地质|水晶|钻石", "矿物"),
    (r"武器|剑|匕首|大锤|盾|斩|战斗", "武器"),
    (r"镐|斧|锄|洒水壶|镰刀|工具|升级工具", "工具"),
    (r"料理|食谱|烹饪|菜|食物|吃|回复体力|增益", "烹饪"),
    (r"怪物|敌人|史莱姆|蝙蝠|骷髅|虫", "怪物"),
    (r"动物|牲畜|家禽|鸡|牛|猪|羊|鸭|兔|蓝色的?小鸡", "动物"),
    (r"建筑|谷仓|鸡舍|温室|小屋|马厩|升级房屋", "建筑"),
    (r"矿洞|矿井|社区中心|鹈鹕镇|沙滩|森林|沙漠|地图|区域|在哪|位置|地点", "地点"),
    (r"任务|委托|公告板", "任务"),
    (r"收集包|捆包|采集包|社区中心.*包", "收集包"),
    (r"节日|庆典|集市|展览会|蛋节|月光", "节日"),
    (r"技能|等级|专精|经验", "技能"),
    (r"采集|觅食|野生|野花", "采集"),
    (r"古物|文物|博物馆|捐赠", "古物"),
    (r"家具|装饰|墙纸|地板", "家具"),
    (r"帽子|鞋|戒指|衣服|服饰|裤", "服饰"),
    (r"商店|商人|购买|售卖|价格|多少钱", "商店"),
]

_SEASON = re.compile(r"春季?|夏季?|秋季?|冬季?")
_WEATHER = re.compile(r"晴天?|雨天?|下雨|风天?|雪|暴风雨")
_LOCATION = re.compile(r"河流|湖泊|海洋|矿洞|矿井|森林|镇|沙漠|山|下水道|海滩|池塘")

_HARD_SPLIT = re.compile(r"[?？;；\n]+")
_CONJ_SPLIT = re.compile(r"(?:还有|另外|此外|以及|并且|顺便|然后再?|，?还想问)")
_FACT_PAT = re.compile(r"喜欢|喜爱|最爱|讨厌|生日|在哪|哪里|多少|几天|价格|属性|什么时候|何时")
_GUIDE_PAT = re.compile(r"怎么|如何|攻略|推荐|规划|优先|前期|新手|赚钱|升级|流程|获得|得到")
_MULTIHOP_PAT = re.compile(r"哪些.*(适合|可以|能).*(送|给|用)|又.*又|既.*又|适合送给")


@dataclass
class SubQuery:
    """单个子问题的结构化理解。"""
    text: str                      # 子问题（已做轻量纠错）
    intent: str = "guide"
    entities: list[str] = field(default_factory=list)
    category_hint: str = "通用"     # 所属板块，决定先进入哪个板块向下检索
    constraints: dict[str, Any] = field(default_factory=dict)
    needs_clarification: bool = False
    raw: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "intent": self.intent,
                "entities": self.entities, "category_hint": self.category_hint,
                "constraints": self.constraints,
                "needs_clarification": self.needs_clarification}


_SYS_PROMPT = """你是游戏 Wiki 问答系统的查询理解模块。把用户输入解析为一个或多个相互独立的子问题，并为每个子问题给出结构化标注。

游戏为《星露谷物语》。可选「板块」(category)取值：
村民、鱼、作物、矿物、武器、工具、烹饪、怪物、动物、建筑、地点、任务、收集包、节日、技能、采集、古物、家具、服饰、商店、通用。

对每个子问题输出字段：
- text: 子问题文本（纠正明显错别字，补全省略，但不要臆造信息）
- intent: fact(事实) / guide(攻略) / multi_hop(多跳关系) / followup(指代追问) / chitchat(闲聊)
- entities: 涉及的游戏实体名（NPC、物品、鱼、地点等），数组
- category: 最可能所属板块（从上面列表选一个）
- constraints: 对象，可含 season/weather/location/time 等键，没有则空对象
- needs_clarification: 若问题本身太模糊无法检索则 true

只输出 JSON：{"questions": [ {…}, … ]}。不要输出多余文字。"""


class IntentRecognizer:
    """结构化意图识别。LLM 优先，规则兜底。"""

    def __init__(self, llm=None, known_entities: Optional[list[str]] = None,
                 max_q: int = 5):
        self.llm = llm
        self.known = known_entities or []
        self.max_q = max_q

    def recognize(self, text: str) -> list[SubQuery]:
        text = (text or "").strip()
        if not text:
            return []
        if self.llm is not None and getattr(self.llm, "is_available", lambda: False)():
            out = self._with_llm(text)
            if out:
                return out[: self.max_q]
        return self._with_rules(text)

    # ------------------------- LLM 路径 ------------------------- #
    def _with_llm(self, text: str) -> list[SubQuery]:
        try:
            raw = self.llm.chat([
                {"role": "system", "content": _SYS_PROMPT},
                {"role": "user", "content": text},
            ])
            data = self._extract_json(raw)
            qs = data.get("questions") if isinstance(data, dict) else None
            if not qs:
                return []
            out: list[SubQuery] = []
            for q in qs:
                if not isinstance(q, dict):
                    continue
                cat = str(q.get("category", "通用")).strip() or "通用"
                if cat not in CATEGORY_VOCAB:
                    cat = self._rule_category(str(q.get("text", "")))
                sq = SubQuery(
                    text=str(q.get("text", "")).strip() or text,
                    intent=str(q.get("intent", "guide")).strip() or "guide",
                    entities=[str(e).strip() for e in q.get("entities", [])
                              if str(e).strip()],
                    category_hint=cat,
                    constraints=q.get("constraints", {}) or {},
                    needs_clarification=bool(q.get("needs_clarification", False)),
                    raw=text)
                out.append(sq)
            return out
        except Exception as e:  # noqa: BLE001
            logger.warning("LLM 意图识别失败，回退规则：%s", e)
            return []

    @staticmethod
    def _extract_json(raw: str) -> dict:
        m = re.search(r"\{.*\}", raw or "", re.S)
        if not m:
            return {}
        try:
            return json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            return {}

    # ------------------------- 规则路径 ------------------------- #
    def _with_rules(self, text: str) -> list[SubQuery]:
        subs = self._split_rule(text)
        out: list[SubQuery] = []
        for s in subs:
            out.append(SubQuery(
                text=s, intent=self._rule_intent(s),
                entities=self._match_entities(s),
                category_hint=self._rule_category(s),
                constraints=self._rule_constraints(s),
                needs_clarification=len(s) <= 4,
                raw=text))
        return out[: self.max_q]

    def _split_rule(self, text: str) -> list[str]:
        # 序号列表优先
        if re.search(r"\d+[\.、\)]", text) and ("\n" in text or
                text.count("?") + text.count("？") > 1):
            parts = [re.sub(r"^\s*\d+[\.、\)]\s*", "", p).strip()
                     for p in re.split(r"\n+", text)]
            parts = [p for p in parts if len(p) >= 3]
            if len(parts) >= 2:
                return parts
        chunks: list[str] = []
        for seg in _HARD_SPLIT.split(text):
            seg = seg.strip()
            if not seg:
                continue
            for sub in _CONJ_SPLIT.split(seg):
                sub = (sub or "").strip()
                if len(sub) >= 3:
                    chunks.append(sub)
        chunks = list(dict.fromkeys(chunks))
        return chunks or [text]

    @staticmethod
    def _rule_intent(q: str) -> str:
        if _MULTIHOP_PAT.search(q):
            return "multi_hop"
        if len(q) <= 6 and re.search(r"^(那|呢|它|她|他|这|那个)", q):
            return "followup"
        if _GUIDE_PAT.search(q):
            return "guide"
        if _FACT_PAT.search(q):
            return "fact"
        return "guide"

    @staticmethod
    def _rule_category(q: str) -> str:
        for pat, cat in _CATEGORY_RULES:
            if re.search(pat, q):
                return cat
        return "通用"

    @staticmethod
    def _rule_constraints(q: str) -> dict:
        c: dict[str, Any] = {}
        s = _SEASON.findall(q)
        w = _WEATHER.findall(q)
        loc = _LOCATION.findall(q)
        if s:
            c["season"] = list(dict.fromkeys(s))
        if w:
            c["weather"] = list(dict.fromkeys(w))
        if loc:
            c["location"] = list(dict.fromkeys(loc))
        return c

    def _match_entities(self, q: str) -> list[str]:
        found = []
        for name in sorted(self.known, key=len, reverse=True):
            if len(name) >= 2 and name in q:
                found.append(name)
        return list(dict.fromkeys(found))[:5]
