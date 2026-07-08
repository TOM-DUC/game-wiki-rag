"""动态澄清/追问生成（对应需求 3：针对性引导，而非固定话术）。

旧实现对所有"搜不到"都回同一句话。这里改为**根据本轮具体情况**生成追问：
  - 引用检索时落到的板块 / 最接近的页面，
  - 列出模糊匹配到的近似实体（你是不是指 X / Y），
  - 指出缺失的关键维度（季节 / 地点 / 对象 / 时间），
  - 有 LLM 时让其据"已检索到的线索"生成一句自然、具体的追问。

目标：让追问"承接上一步检索结果"，引导用户补全真正缺的信息。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from .fuzzy_matcher import FuzzyMatcher

logger = logging.getLogger("game_rag.clarifier")

# 各意图下最值得追问的维度（按板块/意图选）。
_DIMENSION_HINTS: dict[str, list[str]] = {
    "鱼": ["具体哪条鱼", "季节", "天气", "地点"],
    "作物": ["哪种作物", "季节"],
    "村民": ["哪位村民", "想了解礼物/日程/爱心事件中的哪一项"],
    "武器": ["想要的获取方式还是属性对比"],
    "烹饪": ["哪道菜", "想要配方还是增益效果"],
    "地点": ["哪个地点", "想了解里面的什么"],
    "动物": ["哪种动物", "想了解获取还是养殖"],
}


@dataclass
class Clarification:
    needed: bool = False
    message: str = ""
    suggestions: list[str] = field(default_factory=list)
    reason: str = ""


class DynamicClarifier:
    """根据检索线索生成针对性追问。"""

    def __init__(self, matcher: FuzzyMatcher, llm=None, game_name: str = ""):
        self.matcher = matcher
        self.llm = llm
        # 本游戏中文名：注入提示词以约束追问范围，杜绝串到其它游戏。
        self.game_name = game_name or "本游戏"

    def build(self, query: str, *, entities: list[str] | None = None,
              keywords: list[str] | None = None,
              category_hint: str = "通用",
              near_pages: list[str] | None = None,
              grade=None) -> Clarification:
        """综合线索产出一条追问。

        near_pages：检索时最接近的页面标题（来自 top 结果），用于"承接上一步"。
        grade：CRAG 分级结果（可选），用于措辞。
        """
        # 1) 收集近似实体建议（模糊匹配 query 中的疑似实体片段）
        sugg: list[str] = []
        probe = list(entities or []) + list(keywords or [])
        if not probe:
            probe = self._segments(query)
        for t in probe:
            for h in self.matcher.best(t, top_k=2, min_score=0.55):
                if h.name not in sugg:
                    sugg.append(h.name)
        sugg = sugg[:4]

        # near_pages 仅在"部分相关(ambiguous)"时才提及；"wrong"时它们是无关结果，
        # 提了反而误导，应改用板块维度 + 近似实体来引导。
        grade_label = (grade or {}).get("label", "") if isinstance(grade, dict) \
            else getattr(grade, "label", "")
        usable_near = near_pages if grade_label == "ambiguous" else []

        # 2) LLM 生成（把线索喂给它，让追问自然且具体）
        if self.llm is not None and getattr(self.llm, "is_available",
                                            lambda: False)():
            msg = self._with_llm(query, category_hint, sugg, usable_near)
            if msg:
                return Clarification(needed=True, message=msg,
                                     suggestions=sugg, reason="llm_dynamic")

        # 3) 规则兜底：也要"承接线索"，不是固定话术
        return Clarification(needed=True,
                             message=self._template(query, category_hint, sugg,
                                                     usable_near),
                             suggestions=sugg, reason="template_dynamic")

    # ------------------------------------------------------------------ #
    def _with_llm(self, query: str, category: str, sugg: list[str],
                  near_pages: list[str]) -> Optional[str]:
        try:
            clues = []
            if category and category != "通用":
                clues.append(f"问题大致属于「{category}」板块")
            if sugg:
                clues.append("知识库中相近的条目有：" + "、".join(sugg))
            if near_pages:
                clues.append("检索最接近的页面：" + "、".join(near_pages[:3]))
            clue_text = "；".join(clues) or "知识库中没有直接相关的内容"
            raw = self.llm.chat([
                {"role": "system", "content":
                    f"你是《{self.game_name}》这一款游戏的 Wiki 助手。"
                    f"知识库没能直接回答用户问题。请根据已有线索，生成一句自然、"
                    f"具体、有引导性的追问，帮助用户补全缺失的关键信息"
                    f"（如具体对象、季节、地点、想了解的方面）。"
                    f"可主动提供 2-3 个候选让用户选择。"
                    f"严格约束：只能围绕《{self.game_name}》这一款游戏来追问，"
                    f"绝对不要提及、列举或对比任何其它游戏。"
                    f"只输出这句追问，简洁、口语化、不要罗列要点，不要道歉式套话。"},
                {"role": "user", "content":
                    f"用户问题：{query}\n检索线索：{clue_text}"},
            ])
            return (raw or "").strip() or None
        except Exception as e:  # noqa: BLE001
            logger.debug("LLM 澄清失败：%s", e)
            return None

    def _template(self, query: str, category: str, sugg: list[str],
                  near_pages: list[str]) -> str:
        parts: list[str] = []
        dims = _DIMENSION_HINTS.get(category)
        if sugg:
            parts.append(f"我没找到完全对应的内容，你想问的是不是：{'、'.join(sugg)}？")
        elif near_pages:
            parts.append(
                f"我找到一些相近内容（{('、'.join(near_pages[:2]))}），但不确定是否对应。")
        elif category and category != "通用":
            parts.append(f"我在「{category}」相关内容里没找到确切答案。")
        else:
            parts.append("知识库里没找到和这个问题直接对应的内容。")

        if dims:
            parts.append("可以补充一下：" + "、".join(dims[:3]) + "？")
        else:
            parts.append("能再具体说说你想了解哪一方面吗？")
        return "".join(parts)

    @staticmethod
    def _segments(query: str) -> list[str]:
        import re
        q = re.sub(r"[\s，。、？?！!,.]", "", query)
        segs = []
        for n in (3, 2):
            for i in range(len(q) - n + 1):
                segs.append(q[i:i + n])
        return segs[:12]


# 向后兼容旧名（agent 可能仍 import Clarifier）
class Clarifier(DynamicClarifier):
    def for_empty_result(self, query: str, keywords: list[str]) -> Clarification:
        return self.build(query, keywords=keywords)
