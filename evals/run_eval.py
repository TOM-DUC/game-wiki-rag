"""离线检索评测：对 stardew_zh.jsonl 跑检索，用关键词命中率粗评。

用法： python evals/run_eval.py --kb data/kb/stardew_zh \
           --eval evals/stardew_zh.jsonl

指标（轻量、可离线）：
- hit@context：expected_keywords 是否出现在最终 context 中（召回近似）。
- intent_acc：QueryAnalyzer 判定意图是否与标注一致。
这是「冒烟级」评测，用于快速回归；真正质量评估建议接 LLM 评分。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: str):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", required=True)
    ap.add_argument("--eval", default="evals/stardew_zh.jsonl")
    args = ap.parse_args()

    from game_rag_retrieval.retriever import Retriever
    r = Retriever(args.kb)

    n = 0
    hit_ctx = 0
    intent_ok = 0
    for case in load_jsonl(args.eval):
        n += 1
        res = r.retrieve(case["question"])
        ctx = res.context.text
        kws = case.get("expected_keywords", [])
        if kws:
            got = sum(1 for k in kws if k in ctx)
            if got > 0:
                hit_ctx += 1
        if case.get("intent") and res.analysis.intent == case["intent"]:
            intent_ok += 1
        print(f"[{case['id']}] intent={res.analysis.intent} "
              f"cites={len(res.citations)}  {case['question']}")

    if n:
        print(f"\n样本={n}  context关键词召回率={hit_ctx/n:.0%}  "
              f"意图准确率={intent_ok/n:.0%}")


if __name__ == "__main__":
    main()
