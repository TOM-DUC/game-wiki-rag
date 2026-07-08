"""多问题拆分（对应需求 1：用户一句话里可能含多个问题）。

策略（无 LLM 也可用）：
- 先按显式分隔（问号、分号、换行、序号 1. 2.）切分；
- 再按中文并列连接词（还有 / 另外 / 以及 / 并且 / 顺便）切分；
- 过滤过短/空白片段，去重。

若提供 llm 客户端，可用更稳的语义拆分（fallback 到规则）。
"""
from __future__ import annotations

import re
from typing import Optional

_HARD_SPLIT = re.compile(r"[?？;；\n]+")
_CONJ_SPLIT = re.compile(r"(?:还有|另外|此外|以及|并且|顺便|然后再?|；|，?还想问)")
_NUM_PREFIX = re.compile(r"^\s*\d+[\.、\)]\s*")


def split_questions(text: str, llm=None, max_q: int = 5) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []

    # 含明显序号列表时优先按行/序号拆
    if re.search(r"\d+[\.、\)]", text) and ("\n" in text or
                                            text.count("?") + text.count("？") > 1):
        parts = re.split(r"\n+", text)
        cand = [_NUM_PREFIX.sub("", p).strip() for p in parts]
        cand = [c for c in cand if len(c) >= 3]
        if len(cand) >= 2:
            return cand[:max_q]

    if llm is not None and llm.is_available():
        out = _split_with_llm(text, llm, max_q)
        if out:
            return out

    return _split_rule(text, max_q)


def _split_rule(text: str, max_q: int) -> list[str]:
    chunks: list[str] = []
    for seg in _HARD_SPLIT.split(text):
        seg = seg.strip()
        if not seg:
            continue
        # 并列连接词进一步拆
        for sub in _CONJ_SPLIT.split(seg):
            sub = _NUM_PREFIX.sub("", (sub or "").strip())
            if len(sub) >= 3:
                chunks.append(sub)
    chunks = list(dict.fromkeys(chunks))
    return chunks[:max_q] if chunks else [text]


def _split_with_llm(text: str, llm, max_q: int) -> list[str]:
    import json
    prompt = [
        {"role": "system", "content":
            "你是问题拆分器。把用户输入拆成相互独立的子问题，"
            "保持原意、纠正明显错别字。只输出 JSON 数组，每项一个子问题字符串。"
            "若只有一个问题，数组就一个元素。"},
        {"role": "user", "content": text},
    ]
    try:
        raw = llm.chat(prompt)
        m = re.search(r"\[.*\]", raw, re.S)
        if m:
            arr = json.loads(m.group(0))
            out = [str(x).strip() for x in arr if str(x).strip()]
            return out[:max_q]
    except Exception:  # noqa: BLE001
        pass
    return []
