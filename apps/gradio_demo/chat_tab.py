"""Chat Tab（v0.5 重设计）。

本次重设计要点（对应需求 3/4/5）：
- 需求 4：左侧历史对话栏**持续显示**（不再只在新建对话时出现），整体布局
  均衡（固定宽度侧栏 + 自适应主区）；自定义助手/用户头像（SVG，非 emoji）；
  发送后用「流式 + 思考过程面板」替代不合理的等待动画。
- 需求 5：把检索/思考过程实时显示在一个**默认折叠**的 <details> 面板里，
  只显示「当前在做什么」，不占用答案正文空间；通过后台线程 + 进度队列实现
  渐进式输出（流式）。
- 需求 3：聊天气泡只显示干净答案（不再内联引用清单），引用改到「引用来源」
  标签页查看；每轮把最近一次的引用与 debug 写入共享 State。
"""
from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Any

try:
    import gradio as gr
except Exception:  # noqa: BLE001
    gr = None

_ASSETS = Path(__file__).resolve().parent / "assets"
BOT_AVATAR = str(_ASSETS / "avatar_bot.svg")
USER_AVATAR = str(_ASSETS / "avatar_user.svg")

# 工具名 -> 友好中文标签（思考过程面板用）
_TOOL_LABELS = {
    "list_categories": "查看知识库板块",
    "search_kb": "检索知识库",
    "open_page": "打开页面",
    "read_section": "阅读章节",
    "lookup_entity": "查询实体卡",
}
_PHASE_LABELS = {
    "intent": "理解并拆分问题",
    "subquestion": "处理子问题",
    "retrieve": "检索知识库",
    "tool": "调用检索工具",
    "answering": "整理答案",
    "compose": "整理答案",
    "fallback": "确定性检索",
    "error": "检索遇到问题，继续尝试",
}


def _rel_time(iso: str) -> str:
    """把 ISO 时间转成「刚刚 / N分钟前 / N小时前 / N天前」相对标签。"""
    if not iso:
        return ""
    try:
        from datetime import datetime, timezone
        t = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        delta = datetime.now(timezone.utc) - t
        secs = int(delta.total_seconds())
    except (ValueError, TypeError):
        return ""
    if secs < 60:
        return "刚刚"
    if secs < 3600:
        return f"{secs // 60}分钟前"
    if secs < 86400:
        return f"{secs // 3600}小时前"
    return f"{secs // 86400}天前"


def _conv_choices(agent) -> list[tuple[str, str]]:
    """历史对话项：标题 + 相对时间标签（需求二：增加时间标签）。"""
    out = []
    for c in agent.list_conversations():
        title = c.get("title") or c.get("conversation_id", "对话")
        ts = _rel_time(c.get("updated_at", ""))
        label = f"{title}　· {ts}" if ts else title
        out.append((label, c["conversation_id"]))
    return out


def _short_args(args: dict) -> str:
    if not isinstance(args, dict) or not args:
        return ""
    bits = []
    for k in ("query", "title", "name", "category"):
        if args.get(k):
            bits.append(str(args[k]))
    return "：" + " / ".join(bits) if bits else ""


def _render_thinking(events: list[dict], done: bool) -> str:
    """把进度事件渲染成一个默认折叠的思考过程面板（需求 5）。"""
    if not events:
        cur = "正在思考…"
    else:
        last = events[-1]
        if last.get("phase") == "tool":
            cur = _TOOL_LABELS.get(last.get("tool", ""), "检索中")
            cur += _short_args(last.get("args", {}))
        else:
            cur = _PHASE_LABELS.get(last.get("phase", ""), "思考中")
    # 详细步骤列表（最多展示最近 12 条）
    lines = []
    for ev in events[-12:]:
        ph = ev.get("phase")
        if ph == "tool":
            label = _TOOL_LABELS.get(ev.get("tool", ""), ev.get("tool", ""))
            lines.append(f"- 🔎 {label}{_short_args(ev.get('args', {}))}")
        elif ph in ("intent", "retrieve", "compose", "answering",
                    "subquestion", "fallback", "error"):
            note = ev.get("note") or _PHASE_LABELS.get(ph, ph)
            lines.append(f"- {note}")
    detail = "\n".join(lines) or "- 正在准备…"
    summary = ("💭 思考过程（已完成，点击展开）" if done
               else f"💭 思考中 · {cur}")
    # 默认折叠：<details> 不带 open
    return (f"<details class='gwr-think'><summary>{summary}</summary>\n\n"
            f"{detail}\n\n</details>")


def _stream_agent_answer(agent, conv_id: str, message: str):
    """后台线程跑 agent.answer，前台经队列实时拿到进度事件（流式体验）。

    逐步 yield (events, done, result)；done=True 的那次带最终 result：
    result={"ans": AgentAnswer} 或 {"error": str}。把「后台线程 + 队列轮询」
    从 on_send 里抽出来，让 on_send 只关心 UI 拼装。
    """
    events: list[dict] = []
    result: dict[str, Any] = {}
    ev_q: "queue.Queue[dict]" = queue.Queue()

    def worker():
        try:
            result["ans"] = agent.answer(conv_id, message,
                                         progress_cb=ev_q.put)
        except Exception as e:  # 顶层兜底：worker 异常不应卡死前台
            result["error"] = str(e)
        finally:
            ev_q.put({"phase": "__done__"})

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    yield events, False, result      # 先出一帧「思考中」占位

    done = False
    while not done:
        try:
            ev = ev_q.get(timeout=0.4)
            if ev.get("phase") == "__done__":
                done = True
            else:
                events.append(ev)
        except queue.Empty:
            pass
        yield events, done, result
    th.join(timeout=1.0)


def _compose_final_message(events: list[dict], result: dict):
    """把最终答案组装为 (markdown, citations, debug)。

    思考过程默认折叠放在答案上方，不占正文空间；引用不进正文（需求 3）。
    """
    if "error" in result:
        final = ("抱歉，刚刚检索时出了点小问题，请再试一次或换个说法～\n\n"
                 f"<small>错误信息：{result['error'][:200]}</small>")
        return final, [], {"error": result["error"]}
    ans = result.get("ans")
    body = (getattr(ans, "answer", "") or "（暂时没有找到相关信息）")
    panel = _render_thinking(events, done=True)
    final = f"{panel}\n\n{body}"
    return final, (getattr(ans, "citations", None) or []), \
        (getattr(ans, "debug", None) or {})


def build_chat_tab(session, kbs: list[str], init_kb: str, shared, status_md):
    if gr is None:
        return {}

    # ---- 持续显示的历史对话：启动即拉取一次（需求 4）----
    try:
        init_choices = _conv_choices(session.get_agent(init_kb)) if init_kb else []
    except Exception:  # noqa: BLE001
        init_choices = []
    init_conv = init_choices[0][1] if init_choices else None

    with gr.Row(elem_classes="gwr-chat-row", equal_height=False):
        # ===== 左侧：持续显示的会话侧栏 =====
        with gr.Column(scale=0, min_width=248, elem_classes="gwr-sidebar"):
            gr.Markdown("#### 🌱 我的对话", elem_classes="gwr-side-title")
            new_btn = gr.Button("＋ 开始新对话", variant="primary",
                                size="sm", elem_classes="gwr-newbtn")
            conv_radio = gr.Radio(
                label="聊天记录", choices=init_choices, value=init_conv,
                elem_classes="gwr-convlist", interactive=True)
            del_btn = gr.Button("🗑 删除这条对话", variant="stop", size="sm")
            if len(kbs) > 1:
                kb_dd = gr.Dropdown(label="知识库", choices=kbs, value=init_kb)
            else:
                kb_dd = gr.Dropdown(label="知识库", choices=kbs or [init_kb],
                                    value=init_kb, visible=False)

        # ===== 右侧：聊天主区 =====
        with gr.Column(scale=1, min_width=420, elem_classes="gwr-main"):
            chatbot = gr.Chatbot(
                label="", height=560,
                avatar_images=(USER_AVATAR, BOT_AVATAR),
                elem_classes="gwr-chatbot", show_label=False,
                placeholder="嗨～我是小绿 🌱 关于《星露谷物语》的事，尽管问我吧！")
            with gr.Row(elem_classes="gwr-inputrow"):
                msg = gr.Textbox(
                    label="", scale=9, lines=1, autofocus=True,
                    container=False,
                    placeholder="想问点什么呀～可以一次问好几个问题，写错字也没关系哦")
                send_btn = gr.Button("发送 🌿", variant="primary", scale=1,
                                     elem_classes="gwr-sendbtn")
            gr.Markdown(
                "<small>🌸 试试问我：艾米丽喜欢什么礼物？　|　春天送阿比盖尔什么好？　|　"
                "雨天在哪儿能钓到鲶鱼？</small>", elem_classes="gwr-hint")

    cur_conv = gr.State(init_conv)

    def _agent(kb_dir):
        return session.get_agent(kb_dir)

    # ----------------------------- 事件 ----------------------------- #
    def on_new(kb_dir):
        a = _agent(kb_dir)
        mem = a.new_conversation()
        return (gr.update(choices=_conv_choices(a), value=mem.conversation_id),
                mem.conversation_id, [])

    def on_pick(conv_id, kb_dir):
        if not conv_id:
            return [], conv_id
        a = _agent(kb_dir)
        # 首选「展示用」完整消息日志：忠实、不截断（修复历史回答被截断）。
        msgs = a.mem_store.load_messages(a.kb_id, conv_id)
        if msgs:
            return msgs, conv_id
        # 向后兼容：旧对话没有 messages.jsonl 时，用 turns 摘要兜底回显。
        hist = []
        for t in a.mem_store.load_turns(a.kb_id, conv_id):
            hist.append({"role": "user", "content": t.user_query})
            if t.answer_summary:
                hist.append({"role": "assistant", "content": t.answer_summary})
        return hist, conv_id

    def on_delete(conv_id, kb_dir):
        a = _agent(kb_dir)
        if conv_id:
            a.delete_conversation(conv_id)
        ch = _conv_choices(a)
        val = ch[0][1] if ch else None
        return gr.update(choices=ch, value=val), val, []

    def on_kb_change(kb_dir, state):
        a = _agent(kb_dir)
        ch = _conv_choices(a)
        state = dict(state or {})
        state["kb_dir"] = kb_dir
        val = ch[0][1] if ch else None
        return (gr.update(choices=ch, value=val), val, [], state,
                session.status(kb_dir))

    # ---- 流式发送：后台线程跑 agent，前台渲染思考过程（需求 5）---- #
    def on_send(message, history, conv_id, kb_dir, state):
        history = history or []
        state = dict(state or {})
        state["kb_dir"] = kb_dir
        if not message.strip():
            yield history, "", conv_id, state, session.status(kb_dir), gr.update()
            return

        a = _agent(kb_dir)
        if not conv_id:
            conv_id = a.new_conversation().conversation_id
        state["conversation_id"] = conv_id

        # 用户气泡先显示；助手位用「思考过程」面板占位并随事件刷新（流式体验）
        history = history + [{"role": "user", "content": message}]
        status = session.status(kb_dir)

        for events, done, result in _stream_agent_answer(a, conv_id, message):
            if not done:
                panel = _render_thinking(events, done=False)
                cur = history + [{"role": "assistant", "content": panel}]
                yield cur, "", conv_id, state, status, gr.update()
                continue

            # 完成：组装最终答案（干净正文；引用进「引用来源」标签页，需求 3）
            final, cites, debug = _compose_final_message(events, result)
            state["debug"] = debug
            state["citations"] = cites
            final_hist = history + [{"role": "assistant", "content": final}]
            conv_update = gr.update(choices=_conv_choices(a), value=conv_id)
            yield final_hist, "", conv_id, state, status, conv_update

    # ----------------------------- 绑定 ----------------------------- #
    new_btn.click(on_new, [kb_dd], [conv_radio, cur_conv, chatbot])
    conv_radio.change(on_pick, [conv_radio, kb_dd], [chatbot, cur_conv])
    del_btn.click(on_delete, [cur_conv, kb_dd],
                  [conv_radio, cur_conv, chatbot])
    kb_dd.change(on_kb_change, [kb_dd, shared],
                 [conv_radio, cur_conv, chatbot, shared, status_md])
    send_btn.click(on_send, [msg, chatbot, cur_conv, kb_dd, shared],
                   [chatbot, msg, cur_conv, shared, status_md, conv_radio])
    msg.submit(on_send, [msg, chatbot, cur_conv, kb_dd, shared],
               [chatbot, msg, cur_conv, shared, status_md, conv_radio])

    # 暴露组件 + on_pick：供 app.py 在 demo.load 时回填「当前选中对话」的
    # 完整历史（修复启动时聊天框为空、需手动切换才显示历史的问题）。
    return {"cur_conv": cur_conv, "kb_dd": kb_dd, "conv_radio": conv_radio,
            "chatbot": chatbot, "on_pick": on_pick,
            "init_conv": init_conv, "init_kb": init_kb}
