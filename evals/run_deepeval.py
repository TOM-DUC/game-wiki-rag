"""基于 deepeval 的 RAG 质量评测（替代/补强原关键词命中率评测）。

跑真实检索/问答流程，用 LLM-as-a-judge 打出量化质量分：

  检索侧（Retriever）           生成侧（Generator）
  ─ Contextual Relevancy       ─ Answer Relevancy
  ─ Contextual Precision*      ─ Faithfulness（是否忠于检索证据、无幻觉）
  ─ Contextual Recall*
  （*需数据集提供 expected_output，缺省自动跳过）

同时保留两个**零依赖、离线可跑**的确定性基线，便于快速回归与无 key 场景：
  ─ hit@context：expected_keywords 命中率（近似召回）
  ─ intent_acc：意图判定准确率

若配置了 Langfuse：每条用例的问答会形成一条 trace，评测分数（faithfulness 等）
自动回灌到该 trace，在看板上即可「按分数筛差样本 → 下钻看它的检索与工具轨迹」。

用法：
  # 全量（真实 agent 问答 + deepeval 指标，需 DEEPSEEK_API_KEY）
  python evals/run_deepeval.py --kb data/kb/stardew_zh

  # 仅检索侧指标（不生成答案，省 token）
  python evals/run_deepeval.py --kb data/kb/stardew_zh --mode retriever

  # 只跑离线确定性基线（无需任何 key）
  python evals/run_deepeval.py --kb data/kb/stardew_zh --baseline-only
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time as _time
from pathlib import Path
from typing import Any, Optional

# 让脚本方式运行也能 import 到 core/ 下的包
_CORE = Path(__file__).resolve().parent.parent / "core"
if str(_CORE) not in sys.path:
    sys.path.insert(0, str(_CORE))

logging.basicConfig(level=logging.WARNING,
                    format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("game_rag.run_deepeval")


# --------------------------------------------------------------------------- #
# 数据集
# --------------------------------------------------------------------------- #
def load_jsonl(path: str) -> list[dict]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


# --------------------------------------------------------------------------- #
# 确定性基线（离线、无需 key）：关键词命中率 + 意图准确率
# --------------------------------------------------------------------------- #
def deterministic_baseline(cases: list[dict], retriever) -> dict[str, Any]:
    n = hit = intent_ok = intent_total = 0
    per_case = []
    for c in cases:
        n += 1
        res = retriever.retrieve(c["question"])
        ctx = res.context.text
        kws = c.get("expected_keywords", [])
        got = sum(1 for k in kws if k in ctx) if kws else 0
        hit_flag = bool(kws) and got > 0
        if hit_flag:
            hit += 1
        i_ok = None
        if c.get("intent"):
            intent_total += 1
            i_ok = res.analysis.intent == c["intent"]
            if i_ok:
                intent_ok += 1
        per_case.append({"id": c.get("id"), "kw_hit": hit_flag,
                         "kw_got": got, "kw_total": len(kws),
                         "intent_pred": res.analysis.intent,
                         "intent_ok": i_ok})
    return {"n": n,
            "hit_at_context": round(hit / n, 4) if n else 0.0,
            "intent_acc": round(intent_ok / intent_total, 4)
            if intent_total else None,
            "per_case": per_case}


# --------------------------------------------------------------------------- #
# 运行一条用例的真实流程，产出 deepeval 需要的 (answer, retrieval_context)
# --------------------------------------------------------------------------- #
def run_agent_case(agent, question: str) -> tuple[str, list[str]]:
    conv = agent.new_conversation(title="eval")
    ans = agent.answer(conv.conversation_id, question)
    ctx = [c.get("text", "") for c in ans.citations if c.get("text")]
    return ans.answer or "", ctx


def run_retriever_case(retriever, question: str) -> tuple[str, list[str]]:
    from game_rag_agent.prompts import offline_answer
    res = retriever.retrieve(question)
    ctx = [c.text for c in res.context.used if c.text]
    # 生成侧指标需要非空 actual_output：无 LLM 时用确定性摘录兜底
    ans = offline_answer(question, ctx, "") if ctx else ""
    return ans, ctx


# --------------------------------------------------------------------------- #
# deepeval 指标构造
# --------------------------------------------------------------------------- #
def build_metrics(judge, mode: str, threshold: float, has_reference: bool):
    from deepeval.metrics import (AnswerRelevancyMetric, FaithfulnessMetric,
                                  ContextualRelevancyMetric,
                                  ContextualPrecisionMetric,
                                  ContextualRecallMetric)
    common = dict(model=judge, threshold=threshold, include_reason=True)
    metrics = []
    # 检索侧：始终可跑（只需 input + retrieval_context）
    metrics.append(("contextual_relevancy", ContextualRelevancyMetric(**common)))
    # 生成侧：需要 actual_output（agent 模式或 retriever 兜底摘录）
    metrics.append(("answer_relevancy", AnswerRelevancyMetric(**common)))
    metrics.append(("faithfulness", FaithfulnessMetric(**common)))
    # 参考型：仅当数据集带 expected_output 时启用
    if has_reference:
        metrics.append(("contextual_precision",
                        ContextualPrecisionMetric(**common)))
        metrics.append(("contextual_recall",
                        ContextualRecallMetric(**common)))
    return metrics


def eval_one(test_case, metrics) -> dict[str, Any]:
    """对单条用例逐指标 measure，返回 {metric: {score, reason, ok}}。"""
    out: dict[str, Any] = {}
    for name, metric in metrics:
        try:
            metric.measure(test_case)
            out[name] = {"score": round(float(metric.score or 0.0), 4),
                         "reason": (metric.reason or "")[:300],
                         "ok": bool(metric.is_successful())}
        except Exception as e:  # noqa: BLE001  单指标失败不影响整体
            logger.warning("指标 %s 计算失败：%s", name, e)
            out[name] = {"score": None, "reason": f"error: {e}", "ok": None}
    return out


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="deepeval RAG 评测")
    ap.add_argument("--kb", required=True, help="知识库目录，如 data/kb/stardew_zh")
    ap.add_argument("--eval", default="evals/stardew_zh.jsonl")
    ap.add_argument("--mode", choices=["agent", "retriever"], default="agent",
                    help="agent=真实多跳问答；retriever=仅检索（省 token）")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（调试用）")
    ap.add_argument("--baseline-only", action="store_true",
                    help="只跑离线确定性基线（无需任何 key / deepeval）")
    ap.add_argument("--report", default="data/logs/deepeval_report.json")
    args = ap.parse_args()

    cases = load_jsonl(args.eval)
    if args.limit > 0:
        cases = cases[:args.limit]

    print(f"▶ 加载检索器（首次较慢，包含模型加载）……")
    _t_retriever = _time.time()
    from game_rag_retrieval.retriever import Retriever
    retriever = Retriever(args.kb)
    print(f"  ✅ 检索器就绪（{_time.time() - _t_retriever:.0f}s）")

    # 1) 确定性基线（永远跑，作为无 key 场景的兜底 + 快速回归）
    _t_baseline = _time.time()
    print("▶ 计算离线确定性基线（关键词命中率 / 意图准确率）……")
    baseline = deterministic_baseline(cases, retriever)
    print(f"  ✅ 基线完成（{_time.time() - _t_baseline:.0f}s）")
    print(f"  hit@context={baseline['hit_at_context']:.0%}  "
          f"intent_acc="
          f"{'-' if baseline['intent_acc'] is None else f'{baseline['intent_acc']:.0%}'}"
          f"  (n={baseline['n']})")

    report: dict[str, Any] = {"kb": args.kb, "mode": args.mode,
                              "n": baseline["n"], "baseline": baseline,
                              "deepeval": None}

    if args.baseline_only:
        _write_report(args.report, report)
        return 0

    # 2) deepeval 量化质量分
    try:
        from deepeval.test_case import LLMTestCase
        from deepeval_judge import build_deepeval_model
    except Exception as e:  # noqa: BLE001
        print(f"\n⚠ 未启用 deepeval（{e}）。")
        print("  安装后可获得 faithfulness/answer_relevancy 等 LLM-as-a-judge 指标：")
        print('    pip install -e ".[eval]"')
        print("  当前已输出离线基线，报告见：", args.report)
        _write_report(args.report, report)
        return 0

    # 评判模型：复用项目 DeepSeek 客户端（单一 key）
    judge = build_deepeval_model()
    if not judge.load_model().is_available():
        print("\n⚠ 未检测到可用 LLM（DEEPSEEK_API_KEY 未配置）。")
        print("  deepeval 指标为 LLM-as-a-judge，需要 LLM；已输出离线基线。")
        _write_report(args.report, report)
        return 0

    # 问答/检索管线
    agent = None
    if args.mode == "agent":
        from game_rag_agent.agent import RAGAgent
        agent = RAGAgent(args.kb)

    has_reference = any("expected_output" in c for c in cases)
    metrics = build_metrics(judge, args.mode, args.threshold, has_reference)
    metric_names = [n for n, _ in metrics]
    print(f"\n▶ 运行 deepeval（mode={args.mode}，judge={judge.get_model_name()}）")
    print(f"  指标：{', '.join(metric_names)}"
          + ("" if has_reference else "（数据集无 expected_output，跳过 precision/recall）"))

    from game_rag_obs import get_tracer
    tracer = get_tracer()

    results: list[dict[str, Any]] = []
    _t_start = _time.time()
    _t_case = _t_start
    for idx, c in enumerate(cases, 1):
        q = c["question"]
        _now = _time.time()
        _elapsed = _now - _t_start
        _case_elapsed = _now - _t_case
        _remaining = _cases_left = len(cases) - idx + 1
        _avg = _elapsed / idx if idx > 1 else 0
        _eta = _avg * (len(cases) - idx) if _avg > 0 else 0
        _t_case = _now
        print(f"\n{'='*50}")
        print(f"[{idx}/{len(cases)}] {c.get('id','')}  {q}")
        print(f"  已用 {_elapsed:.0f}s | 上条 {_case_elapsed:.0f}s | 平均 {_avg:.0f}s/条 | 预计剩余 {_eta:.0f}s")
        # 用一条 span 包住「问答」，拿到 trace_id 以便回灌分数；
        # 指标计算放在 span 之外，避免评判模型的 LLM 调用污染该 trace。
        trace_id = ""
        try:
            with tracer.span("eval.case", input=q,
                             session_id="deepeval",
                             metadata={"id": c.get("id")}) as sp:
                if args.mode == "agent":
                    answer, ctx = run_agent_case(agent, q)
                else:
                    answer, ctx = run_retriever_case(retriever, q)
                sp.update(output=answer,
                          metadata={"n_ctx": len(ctx)})
                trace_id = sp.trace_id
        except Exception as e:  # noqa: BLE001
            print(f"  ✗ 管线执行失败：{e}")
            continue

        if not ctx:
            print("  ⚠ 未检索到上下文，跳过指标。")
            continue

        kwargs = dict(input=q, actual_output=answer, retrieval_context=ctx)
        if c.get("expected_output"):
            kwargs["expected_output"] = c["expected_output"]
        test_case = LLMTestCase(**kwargs)

        scored = eval_one(test_case, metrics)
        for name, sc in scored.items():
            s = sc["score"]
            print(f"    {name:22s} = "
                  f"{'ERR' if s is None else f'{s:.3f}'}  "
                  f"{'✓' if sc['ok'] else '✗' if sc['ok'] is False else ''}")
            # 回灌到 Langfuse trace（若启用）
            if s is not None and trace_id:
                tracer.score_trace(trace_id, name, s, sc["reason"][:200])
        results.append({"id": c.get("id"), "question": q,
                        "answer": answer[:500], "n_ctx": len(ctx),
                        "scores": scored})

    # 3) 汇总
    agg = _aggregate(results, metric_names)
    report["deepeval"] = {"threshold": args.threshold,
                          "judge": judge.get_model_name(),
                          "aggregate": agg, "per_case": results}
    print("\n==================== 汇总 ====================")
    print(f"样本={len(results)}   离线 hit@context={baseline['hit_at_context']:.0%}")
    for name in metric_names:
        a = agg.get(name, {})
        avg = a.get("avg")
        pr = a.get("pass_rate")
        print(f"  {name:22s} 平均={('-' if avg is None else f'{avg:.3f}')}"
              f"   通过率={('-' if pr is None else f'{pr:.0%}')}"
              f"   (n={a.get('n', 0)})")
    _write_report(args.report, report)
    tracer.flush()
    return 0


def _aggregate(results: list[dict], metric_names: list[str]) -> dict[str, Any]:
    agg: dict[str, Any] = {}
    for name in metric_names:
        scores = [r["scores"][name]["score"] for r in results
                  if r["scores"].get(name, {}).get("score") is not None]
        oks = [r["scores"][name]["ok"] for r in results
               if r["scores"].get(name, {}).get("ok") is not None]
        agg[name] = {
            "n": len(scores),
            "avg": round(sum(scores) / len(scores), 4) if scores else None,
            "pass_rate": round(sum(1 for o in oks if o) / len(oks), 4)
            if oks else None}
    return agg


def _write_report(path: str, report: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                 encoding="utf-8")
    print(f"\n📄 报告已写入：{p}")


if __name__ == "__main__":
    raise SystemExit(main())
