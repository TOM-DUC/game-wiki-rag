"""Debug / Inspector Tab（v0.3）。

展示最近一轮的：子问题拆分、模糊纠错、agentic 多跳步骤、检索 trace、
记忆、各步骤计时、引用、澄清建议、KB manifest 与统计。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    import gradio as gr
except Exception:  # noqa: BLE001
    gr = None


def _js(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False, indent=2)
    except Exception:  # noqa: BLE001
        return str(obj)


def _manifest_summary(kb_dir: str) -> dict:
    man = Path(kb_dir) / "manifest.json"
    if not man.exists():
        return {"warning": f"未找到 manifest.json：{man}"}
    try:
        d = json.loads(man.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    keys = ["kb_id", "source_url", "builder_version", "included_pages",
            "section_count", "table_count", "entity_count", "chunk_count",
            "graph_node_count", "graph_edge_count", "embedding_model"]
    return {k: d.get(k) for k in keys if k in d}


def build_debug_tab(session, shared, chat_ctx):
    if gr is None:
        return

    refresh = gr.Button("🔄 刷新调试信息", variant="primary", size="sm")

    with gr.Accordion("① 问题理解（拆分 / 模糊纠错 / 记忆）", open=True):
        split_box = gr.Code(label="子问题拆分 + 记忆", language="json")
        fuzzy_box = gr.Code(label="模糊纠错（错字/异体字）", language="json")

    with gr.Accordion("② AI 多跳检索过程（agentic steps）", open=True):
        steps_box = gr.Code(label="每步动作与观察", language="json")

    with gr.Accordion("③ 检索 trace（路由/各路/融合/相关性）", open=False):
        retr_box = gr.Code(label="retrieval trace", language="json")

    with gr.Accordion("④ 各步骤耗时（timing）", open=False):
        timing_box = gr.Code(label="timing（ms）", language="json")

    with gr.Accordion("⑤ 引用 / 澄清追问", open=False):
        cite_box = gr.Code(label="citations", language="json")
        clarify_box = gr.Code(label="clarifications", language="json")

    with gr.Accordion("⑥ 知识库 Manifest & 统计", open=False):
        manifest_box = gr.Code(label="manifest 摘要", language="json")
        stats_box = gr.Code(label="storage counts", language="json")

    def _kb_stats(kb_dir: str) -> dict:
        try:
            return session.get_agent(kb_dir).retriever.store.counts()
        except Exception as e:  # noqa: BLE001
            return {"error": str(e)[:200]}

    def on_refresh(state):
        state = state or {}
        kb_dir = state.get("kb_dir", "")
        dbg = state.get("debug", {}) or {}
        rt = dbg.get("retrieval_trace", {}) or {}
        split = {"sub_questions": dbg.get("sub_questions", []),
                 "memory": dbg.get("memory", {})}
        return (
            _js(split),
            _js(rt.get("fuzzy_correction", {})
                or {"note": "agentic 模式下纠错发生在工具层，见步骤"}),
            _js(rt.get("steps", []) or {"note": "确定性模式无 agentic 步骤"}),
            _js(rt),
            _js(dbg.get("timing", {})),
            _js(dbg.get("citations", [])),
            _js(dbg.get("clarifications", [])),
            _js(_manifest_summary(kb_dir)),
            _js(_kb_stats(kb_dir)),
        )

    refresh.click(on_refresh, [shared],
                  [split_box, fuzzy_box, steps_box, retr_box, timing_box,
                   cite_box, clarify_box, manifest_box, stats_box])
