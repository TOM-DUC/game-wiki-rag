"""实体抽取。

来源：页面标题、页面分类、infobox、表格首列、内部链接、章节标题、
手工规则。输出 entities.jsonl + aliases.json，供别名扩展与图谱构建使用。

实体类型判定采用「分类关键词 + 标题/章节关键词」的可配置规则表，
迁移到其它游戏时只需替换 TYPE_RULES。
"""
from __future__ import annotations

import re
from typing import Iterable

from ..schema import Entity, PageParsed, Section, TableData, stable_id

# 分类/标题关键词 -> 实体类型。顺序敏感（先匹配先生效）。
# 规则依据星露谷中文维基的真实导航类目与分类体系编写：
#   物品类：工具/武器/帽子/鞋类/戒指/采集/鱼/鱼饵/渔具/肥料/烹饪/打造/
#           树/秘密纸条/特殊/古物/矿物/家具/墙纸/地板
#   人物类：村民/可结婚对象/单身
#   地点类：鹈鹘镇/矿井/社区中心/沙滩 等
# 顺序：先判更具体的类型（NPC/鱼/作物/宝石…），最后兜底到 Item。
TYPE_RULES: list[tuple[str, str]] = [
    (r"村民|NPC|居民|可结婚|可攻略|单身|配偶|角色", "NPC"),
    (r"怪物|敌人|史莱姆|蝙蝠", "Monster"),
    (r"鱼类?|钓鱼|河鱼|湖鱼|海鱼", "Fish"),
    (r"鱼饵|渔具|鱼竿|蟹笼", "FishingGear"),
    (r"作物|种子|农作物|庄稼", "Crop"),
    (r"采集物?|觅食|野生", "Forage"),
    (r"宝石|矿物|矿石|晶石|地质", "Mineral"),
    (r"古物|文物|矿洞遗物", "Artifact"),
    (r"武器|剑|匕首|大锤|斧.*武器", "Weapon"),
    (r"工具|镐|斧|锄|洒水壶|镰刀", "Tool"),
    (r"帽子|鞋类|戒指|裤|衬衫|服饰|裤子", "Apparel"),
    (r"家具|墙纸|地板|装饰|摆设", "Furniture"),
    (r"烹饪|料理|食谱|菜肴|食物", "Cooking"),
    (r"工匠|打造|加工|机器", "Artisan"),
    (r"肥料|农家肥|混合肥", "Fertilizer"),
    (r"动物|牲畜|家禽|鸡|牛|猪", "Animal"),
    (r"树木?|果树|枫树|橡树", "Tree"),
    (r"收集包|捆包|采集包|Bundle", "Bundle"),
    (r"任务|委托|公告板", "Quest"),
    (r"节日|庆典|集市|展览会", "Festival"),
    (r"建筑|小屋|谷仓|鸡舍|温室", "Building"),
    (r"技能|等级|专精", "Skill"),
    (r"商店|商人|交易|售卖", "Shop"),
    (r"鹈鹕镇|矿井|矿洞|社区中心|沙滩|森林|农场|地图|区域|地点|场景", "Location"),
    (r"季节|春季|夏季|秋季|冬季", "Season"),
    (r"秘密纸条|信件|邮件", "Note"),
    (r"物品|道具|材料", "Item"),
]

# infobox 字段名关键词 -> 标准化事实键。
# 星露谷 Wiki NPC infobox 常见：生日、居住地、家庭、可结婚、最爱礼物…
# 鱼/作物 infobox 常见：季节、天气、地点、时间、售价、生长天数…
_INFOBOX_FACT_KEYS = {
    "生日": "birthday", "居住": "residence", "住址": "residence",
    "家庭": "family", "家人": "family", "亲属": "family",
    "可结婚": "marriageable", "婚": "marriageable",
    "最爱": "loves_gift", "喜爱": "loves_gift", "喜欢": "likes_gift",
    "季节": "season", "天气": "weather", "时间": "time",
    "地点": "location", "位置": "location", "出没": "location",
    "价格": "price", "售价": "sell_price", "卖价": "sell_price",
    "购买": "buy_price", "成熟": "grow_days", "生长": "grow_days",
    "来源": "source", "获得": "source", "产出": "produces",
    "用途": "used_in", "能量": "energy", "回血": "health",
}


# 表格首列常见的「非实体」噪声词：礼物反应类别、通用表头、占位符等。
# 这些词若被当成实体，会污染检索与会话记忆的活跃实体，故过滤。
_ENTITY_STOPWORDS: frozenset[str] = frozenset({
    "最爱", "喜欢", "中立", "不喜欢", "讨厌", "最讨厌", "反应",
    "类别", "种类", "名称", "名字", "类型", "分类", "礼物", "物品",
    "季节", "天气", "地点", "位置", "时间", "价格", "售价", "来源",
    "数量", "备注", "说明", "描述", "效果", "属性", "等级", "需求",
    "合计", "总计", "其他", "全部", "无", "未知", "—", "-", "/",
})


def _is_noise_entity(name: str) -> bool:
    name = name.strip()
    if not name or name in _ENTITY_STOPWORDS:
        return True
    # 纯数字 / 纯符号 / 纯标点不作为实体
    if re.fullmatch(r"[\d\s\.,，。、:：%/\-—()（）]+", name):
        return True
    return False


class EntityExtractor:
    def __init__(self):
        self._entities: dict[str, Entity] = {}

    def extract(self, parsed: PageParsed, sections: list[Section],
                tables: list[TableData]) -> None:
        # 1) 页面本身作为一个实体（页面标题）
        etype = self._infer_type(parsed.title, parsed.categories,
                                 [s.heading for s in sections])
        ent = self._upsert(parsed.title, etype, parsed.title, "page_title")
        ent.aliases = list(dict.fromkeys(ent.aliases + parsed.aliases))
        for k, fk in _INFOBOX_FACT_KEYS.items():
            for key, val in parsed.infobox.items():
                if k in key:
                    ent.facts.setdefault(fk, val)

        # 2) 表格首列作为候选实体
        for tbl in tables:
            for row in tbl.rows:
                if (row and row[0] and len(row[0]) <= 16
                        and not _is_noise_entity(row[0])):
                    self._upsert(row[0], self._infer_type(
                        row[0], tbl.headers, [tbl.section]), parsed.title, "table")

    def _upsert(self, name: str, etype: str, page: str, via: str) -> Entity:
        name = name.strip()
        eid = stable_id(f"entity:{name}")
        ent = self._entities.get(eid)
        if ent is None:
            ent = Entity(entity_id=eid, name=name, entity_type=etype,
                         source_pages=[page], discovered_by=[via])
            self._entities[eid] = ent
        else:
            if page not in ent.source_pages:
                ent.source_pages.append(page)
            if via not in ent.discovered_by:
                ent.discovered_by.append(via)
            if ent.entity_type == "Item" and etype != "Item":
                ent.entity_type = etype     # 更具体的类型优先
        return ent

    @staticmethod
    def _infer_type(title: str, categories: Iterable[str],
                    headings: Iterable[str]) -> str:
        haystack = " ".join([title, *categories, *headings])
        for pattern, etype in TYPE_RULES:
            if re.search(pattern, haystack):
                return etype
        return "Item"

    def finalize(self) -> tuple[list[Entity], dict[str, list[str]]]:
        entities = list(self._entities.values())
        aliases: dict[str, list[str]] = {}
        for e in entities:
            if e.aliases:
                aliases[e.name] = e.aliases
        return entities, aliases
