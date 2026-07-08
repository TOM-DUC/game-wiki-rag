"""引用来源 Tab（需求 3）。

把引用从聊天答案里分离出来，单独成页按需查看：展示最近一轮回答用到的
来源（标题 / 章节 / 类型 / 可点击链接 / 片段预览）。点击「🔄 刷新」从共享
State 读取最新一轮的 citations 并渲染。
"""
from __future__ import annotations

from typing import Any

try:
    import gradio as gr
except Exception:  # noqa: BLE001
    gr = None


def _render_citations(cites: list[dict[str, Any]]) -> str:
    if not cites:
        return ("_本轮回答暂无引用来源。先在「💬 对话」里提问，再回到这里点击"
                "上方「🔄 刷新引用」即可查看本轮用到的知识库来源。_")
    lines = ["### 📚 本轮引用来源\n"]
    for c in cites:
        idx = c.get("index", "?")
        title = c.get("title", "") or "（无标题）"
        section = c.get("section", "")
        ctype = c.get("type", "") or c.get("ctype", "")
        url = c.get("url", "") or c.get("source_url", "")
        text = (c.get("text", "") or "").strip().replace("\n", " ")
        head = f"**[{idx}] {title}**"
        if section:
            head += f" · {section}"
        if ctype:
            head += f"　`{ctype}`"
        lines.append(head)
        if url:
            lines.append(f"🔗 [{url}]({url})")
        if text:
            preview = text[:220] + ("…" if len(text) > 220 else "")
            lines.append(f"> {preview}")
        lines.append("")
    return "\n".join(lines)


def build_citations_tab(session, shared):
    if gr is None:
        return

    refresh = gr.Button("🔄 刷新引用", variant="primary", size="sm")
    box = gr.Markdown(_render_citations([]), elem_classes="gwr-citations")

    def on_refresh(state):
        state = state or {}
        return _render_citations(state.get("citations", []) or [])

    refresh.click(on_refresh, [shared], [box])
    # 切到本 Tab 或页面加载时也尝试刷新一次（若已有数据）
    return {"refresh": refresh, "box": box, "on_refresh": on_refresh}
