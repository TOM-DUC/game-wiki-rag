"""Gradio 入口（v0.3 重设计）。

要点：
- 启动即**预加载**默认 KB 的模型与索引（需求 2），不必等用户首条消息。
- LLM 配置来自**本地 configs/llm.yaml / 环境变量**（需求 4），UI 不再让用户填
  api key / base url / model，只读地显示状态。
- 两个 Tab：Chat（干净）+ Debug（可观测）。顶部状态条显示 KB 统计与模型状态。
- 各步骤计时打印到日志并落盘 data/logs/timing.jsonl。
"""
from __future__ import annotations

import argparse
import logging
import threading
from pathlib import Path
from typing import Optional

try:
    import gradio as gr
except Exception:  # noqa: BLE001
    gr = None

from game_rag_common.llm_config import load_llm_config
from game_rag_common.logging_setup import setup_logging
from game_rag_common.timing import StepTimer, TimingSink
from game_rag_agent.agent import RAGAgent
from game_rag_agent.llm import build_llm

from .chat_tab import build_chat_tab
from .debug_tab import build_debug_tab
from .citations_tab import build_citations_tab

logger = logging.getLogger("game_rag.app")


def discover_kbs(kb_root: str = "data/kb") -> list[str]:
    root = Path(kb_root)
    if not root.exists():
        return []
    return [str(p) for p in sorted(root.iterdir())
            if p.is_dir() and (p / "manifest.json").exists()]


class AppSession:
    """缓存已加载的 Agent，并支持启动预加载。"""

    def __init__(self, memory_root: str = "data/memory",
                 llm_config_path: str = "configs/llm.yaml"):
        self.memory_root = memory_root
        self.timing_sink = TimingSink()
        self.llm_cfg = load_llm_config(llm_config_path)
        self._agents: dict[str, RAGAgent] = {}
        # 关键：加载锁，避免后台预加载线程与首个用户请求并发时
        # 各自完整加载一遍模型（日志中出现的"模型加载两次"即源于此）。
        self._load_lock = threading.Lock()

    def _build_llm(self):
        c = self.llm_cfg
        return build_llm(api_key=c.api_key, base_url=c.base_url,
                         model=c.model, temperature=c.temperature,
                         max_tokens=c.max_tokens, max_continue=c.max_continue,
                         thinking=c.thinking,
                         reasoning_effort=c.reasoning_effort)

    def get_agent(self, kb_dir: str) -> RAGAgent:
        # 双重检查锁定：已加载直接返回；未加载时在锁内只构建一次。
        if kb_dir in self._agents:
            return self._agents[kb_dir]
        with self._load_lock:
            if kb_dir in self._agents:      # 等锁期间别的线程可能已加载好
                return self._agents[kb_dir]
            timer = StepTimer("load_agent", sink=self.timing_sink,
                              meta={"kb": kb_dir})
            from game_rag_retrieval.retriever import Retriever
            with timer.step("load_retriever_indexes"):
                retr = Retriever(kb_dir)
            with timer.step("warmup_embedder"):
                try:
                    retr.embedder.embed(["预热"])
                except Exception:  # noqa: BLE001
                    logger.warning("嵌入预热失败", exc_info=True)
            with timer.step("build_agent"):
                self._agents[kb_dir] = RAGAgent(
                    kb_dir, memory_root=self.memory_root, retriever=retr,
                    llm=self._build_llm(),
                    agentic=self.llm_cfg.available,
                    max_agent_steps=self.llm_cfg.max_agent_steps,
                    time_budget_s=self.llm_cfg.time_budget_s,
                    max_no_tool_calls=self.llm_cfg.max_no_tool_calls,
                    timing_sink=self.timing_sink)
            timer.finish()
        return self._agents[kb_dir]

    def preload(self, kb_dir: str) -> None:
        """阻塞式预加载（在后台线程里调用）。"""
        try:
            self.get_agent(kb_dir)
            logger.info("✅ 预加载完成：%s", kb_dir)
        except Exception:  # noqa: BLE001
            logger.warning("预加载失败：%s", kb_dir, exc_info=True)

    def status(self, kb_dir: str) -> str:
        loaded = kb_dir in self._agents
        llm = self.llm_cfg.masked()
        model = (f"已配置（{llm['model']}）" if llm["available"]
                 else "未配置 → 离线检索摘录模式")
        stat = "✅ 已就绪" if loaded else "⏳ 加载中…"
        kb_name = Path(kb_dir).name if kb_dir else "(无)"
        return (f"知识库：**{kb_name}**　|　模型：{stat}　|　LLM：{model}　"
                f"|　检索：{'AI 自主多跳' if llm['available'] else '确定性多轮'}")


def _build_theme():
    """🌱「奶油田园 / Cozy Cottagecore」配色 —— 为休闲可爱的游戏助手定制。

    设计取向（参考 taste-skill 的 Soft Structuralism + 休闲消费风）：
    暖奶油底 + 薄荷抹茶绿主色 + 蜜桃珊瑚点缀；克制单一强调色（非「AI 紫」）、
    off-white/off-black、超柔扩散阴影、圆润 squircle、糖果胶囊按钮。
    Gradio 6.0：theme 经 gr.Blocks(theme=...) 传入（**不是** launch）。
    """
    try:
        return gr.themes.Soft(
            primary_hue=gr.themes.colors.emerald,
            secondary_hue=gr.themes.colors.orange,
            neutral_hue=gr.themes.colors.stone,
            font=[gr.themes.GoogleFont("Baloo 2"),
                  gr.themes.GoogleFont("Quicksand"),
                  gr.themes.GoogleFont("Noto Sans SC")],
            font_mono=[gr.themes.GoogleFont("JetBrains Mono")],
        ).set(
            body_background_fill="#fbf4e9",
            body_text_color="#3b352c",
            block_background_fill="#fffdf8",
            block_border_width="1px",
            block_border_color="#efe6d4",
            block_radius="22px",
            block_shadow="0 18px 44px -28px rgba(120,96,52,0.32)",
            block_label_text_color="#7a6f5b",
            button_primary_background_fill="#5fbf8e",
            button_primary_background_fill_hover="#4fae7e",
            button_primary_text_color="#ffffff",
            button_secondary_background_fill="#fff3e4",
            button_secondary_text_color="#a4632a",
            button_large_radius="9999px",
            button_small_radius="9999px",
            input_background_fill="#fffdf8",
            input_border_color="#ece2d0",
            input_radius="16px",
        )
    except Exception:  # noqa: BLE001
        return None


# 「奶油田园」可爱化样式：双层卡(Double-Bezel)、squircle、超柔扩散阴影、
# 糖果气泡、吉祥物浮动、按钮物理回弹微交互、滚动渐入、响应式窄屏折叠。
# Gradio 6.0：css 经 gr.Blocks(css=...) 传入（**不是** launch）。
GWR_CSS = """
:root{
  --gwr-accent:#5fbf8e; --gwr-accent-2:#8fd9b1; --gwr-accent-3:#f6a96a;
  --gwr-ink:#3b352c; --gwr-sub:#8a7f6b;
  --gwr-cream:#fbf4e9; --gwr-card:#fffdf8; --gwr-line:#efe6d4;
  --gwr-line-soft:#f3ecdd;
  --gwr-ease:cubic-bezier(0.34,1.56,0.64,1);   /* 带回弹的弹簧曲线 */
  --gwr-ease-soft:cubic-bezier(0.32,0.72,0,1);
}
footer{visibility:hidden;}

/* 柔和的纸纹噪点（固定层，不随滚动重绘，性能友好）*/
.gwr-app::before{
  content:""; position:fixed; inset:0; z-index:0; pointer-events:none;
  background-image:radial-gradient(rgba(150,120,70,.04) 1px,transparent 1px);
  background-size:7px 7px; opacity:.7;
}

/* ============ 顶部吉祥物头图 ============ */
.gwr-hero{
  display:flex; align-items:center; gap:16px;
  background:
    radial-gradient(120% 140% at 0% 0%, #eafaf0 0, transparent 55%),
    radial-gradient(120% 140% at 100% 0%, #fdeede 0, transparent 55%),
    var(--gwr-card);
  border:1px solid var(--gwr-line); border-radius:26px;
  padding:18px 22px; margin-bottom:14px;
  box-shadow:0 22px 50px -34px rgba(120,96,52,.4);
  position:relative; overflow:hidden;
}
.gwr-hero .gwr-mascot{
  width:64px; height:64px; flex:0 0 64px;
  filter:drop-shadow(0 8px 14px rgba(95,191,142,.45));
  animation:gwr-bob 3.6s ease-in-out infinite;
}
@keyframes gwr-bob{
  0%,100%{transform:translateY(0) rotate(-2deg);}
  50%{transform:translateY(-6px) rotate(2deg);}
}
.gwr-hero-txt h2{margin:0; font-weight:800; letter-spacing:-.01em; color:var(--gwr-ink);}
.gwr-hero-txt p{margin:4px 0 0; color:var(--gwr-sub); font-size:13.5px;}
.gwr-hero .gwr-eyebrow{
  display:inline-block; margin-bottom:6px; padding:3px 11px;
  background:#eafaf0; color:#2f8e5f; border:1px solid #d4efdf;
  border-radius:9999px; font-size:10px; font-weight:700;
  letter-spacing:.16em; text-transform:uppercase;
}

/* ============ 顶部状态条：糖果胶囊 ============ */
.gwr-status{
  background:linear-gradient(180deg,#f1faf3,#e9f5ec);
  border:1px solid #ddeede; border-radius:9999px;
  padding:8px 16px; font-size:13px; color:#3a463c; width:max-content;
  box-shadow:0 1px 0 rgba(255,255,255,.8) inset, 0 6px 16px -12px rgba(95,191,142,.5);
}

/* ============ 主行：固定侧栏 + 自适应主区 ============ */
.gwr-chat-row{gap:20px;}

/* ---- 侧栏：双层卡 + 柔影 ---- */
.gwr-sidebar{
  background:linear-gradient(180deg,#fffdf8,#fdf7ec);
  border:1px solid var(--gwr-line); border-radius:26px;
  padding:16px 14px; height:660px; overflow-y:auto;
  box-shadow:0 22px 50px -32px rgba(120,96,52,.32);
}
.gwr-sidebar::-webkit-scrollbar{width:8px;}
.gwr-sidebar::-webkit-scrollbar-thumb{
  background:#e8dcc6; border-radius:9999px;}
.gwr-side-title{margin:2px 6px 12px; color:var(--gwr-ink); font-weight:800;}
.gwr-newbtn button{
  width:100%; border-radius:9999px !important; font-weight:700;
  transition:transform .18s var(--gwr-ease), box-shadow .25s var(--gwr-ease-soft);
  box-shadow:0 10px 22px -10px rgba(95,191,142,.75);
}
.gwr-newbtn button:hover{transform:translateY(-2px) scale(1.01);}
.gwr-newbtn button:active{transform:translateY(1px) scale(.98);}
.gwr-convlist{margin-top:6px;}
/* 历史项做成柔和糖果卡片，hover 抬升 + 左侧出现小色条 */
.gwr-convlist label{
  border-radius:16px !important; border:1px solid transparent !important;
  position:relative; transition:background .22s var(--gwr-ease-soft),
    border-color .22s var(--gwr-ease-soft), transform .18s var(--gwr-ease);
}
.gwr-convlist label:hover{
  background:#f3faf4 !important; border-color:#dfeede !important;
  transform:translateX(2px);
}
.gwr-convlist label.selected, .gwr-convlist input:checked + *{
  background:#eafaf0 !important;
}

/* ---- 主区聊天框：双层卡 + 柔光晕 ---- */
.gwr-main{min-width:0;}
.gwr-chatbot{
  border:1px solid var(--gwr-line) !important; border-radius:26px !important;
  background:
    radial-gradient(1100px 360px at 100% -12%, #eef9f1 0, transparent 60%),
    radial-gradient(900px 320px at 0% -10%, #fdf0e1 0, transparent 60%),
    var(--gwr-card) !important;
  box-shadow:0 28px 64px -38px rgba(120,96,52,.4) !important;
  overflow:hidden;
}
/* 头像圆润 + 柔影 */
.gwr-chatbot img.avatar-image, .gwr-chatbot .avatar-container img{
  border-radius:16px !important;
  box-shadow:0 6px 14px -8px rgba(120,96,52,.5);
}
/* 对话气泡：糖果渐变 + 细边 + 进入动画（兼容多种 Gradio DOM 类名）*/
.gwr-chatbot .message.user, .gwr-chatbot .user .message-bubble-border,
.gwr-chatbot [data-testid="user"]{
  background:linear-gradient(180deg,#eafaf0,#dcf2e6) !important;
  border:1px solid #cfeeda !important; border-radius:20px !important;
}
.gwr-chatbot .message.bot, .gwr-chatbot .bot .message-bubble-border,
.gwr-chatbot [data-testid="bot"]{
  background:linear-gradient(180deg,#fffdf8,#fdf6ea) !important;
  border:1px solid var(--gwr-line) !important; border-radius:20px !important;
}
.gwr-chatbot .message, .gwr-chatbot .message-row{
  animation:gwr-pop .42s var(--gwr-ease) both;
}
/* 问题三：收紧气泡内段落 / 空行间距，避免空行造成过大纵向留白 */
.gwr-chatbot .message p, .gwr-chatbot .message-bubble-border p,
.gwr-chatbot [data-testid="bot"] p, .gwr-chatbot [data-testid="user"] p{
  margin:.28em 0 !important; line-height:1.62;
}
.gwr-chatbot .message p:first-child{margin-top:0 !important;}
.gwr-chatbot .message p:last-child{margin-bottom:0 !important;}
.gwr-chatbot .message p:empty{display:none !important;}
.gwr-chatbot .message ul, .gwr-chatbot .message ol{margin:.3em 0 !important;}
.gwr-chatbot .message li{margin:.12em 0 !important;}
.gwr-chatbot .message li>p{margin:.1em 0 !important;}
.gwr-chatbot .message br + br{display:none;}
.gwr-chatbot .message hr{margin:.5em 0 !important;}
@keyframes gwr-pop{
  from{opacity:0; transform:translateY(10px) scale(.98);}
  to{opacity:1; transform:translateY(0) scale(1);}
}

/* ---- 输入行 + 微交互 ---- */
.gwr-inputrow{margin-top:12px; gap:10px; align-items:center;}
.gwr-inputrow textarea, .gwr-inputrow input{
  border-radius:18px !important; border:1px solid var(--gwr-line) !important;
  background:var(--gwr-card) !important;
  transition:border-color .2s var(--gwr-ease-soft), box-shadow .2s var(--gwr-ease-soft);
}
.gwr-inputrow textarea:focus, .gwr-inputrow input:focus{
  border-color:var(--gwr-accent) !important;
  box-shadow:0 0 0 4px rgba(95,191,142,.18) !important;
}
.gwr-sendbtn button{
  border-radius:9999px !important; font-weight:700;
  transition:transform .18s var(--gwr-ease), box-shadow .25s var(--gwr-ease-soft);
  box-shadow:0 12px 24px -12px rgba(95,191,142,.85);
}
.gwr-sendbtn button:hover{transform:translateY(-2px) scale(1.02);}
.gwr-sendbtn button:active{transform:translateY(1px) scale(.97);}
.gwr-hint{opacity:.85; margin-top:8px;}

/* ---- 可折叠「思考过程」面板：低调、不抢正文 ---- */
.gwr-think{
  background:linear-gradient(180deg,#f4faf4,#eef6ef);
  border:1px solid #e0eede; border-radius:16px;
  padding:10px 14px; margin-bottom:10px; font-size:13px; color:#46554c;
}
.gwr-think>summary{
  cursor:pointer; list-style:none; font-weight:700; color:#2f8e5f;
  user-select:none;
}
.gwr-think>summary::-webkit-details-marker{display:none;}
.gwr-think[open]>summary{margin-bottom:6px;}
.gwr-citations{line-height:1.75;}

/* Tab 标签可爱化 */
.tab-nav button.selected, button.selected[role="tab"]{
  color:#2f8e5f !important; font-weight:700 !important;
}

/* ---- 响应式：窄屏侧栏折叠到上方 ---- */
@media (max-width: 820px){
  .gwr-chat-row{flex-direction:column;}
  .gwr-sidebar{height:auto; max-height:280px; width:auto;}
  .gwr-hero{flex-direction:column; text-align:center;}
}
@media (prefers-reduced-motion: reduce){
  .gwr-hero .gwr-mascot{animation:none;}
  .gwr-chatbot .message, .gwr-chatbot .message-row{animation:none;}
}
"""


# 顶部头图里的吉祥物（内联 SVG，免依赖 allowed_paths）：圆滚滚的豆芽小绿。
_MASCOT_SVG = """
<svg class="gwr-mascot" viewBox="0 0 96 96" xmlns="http://www.w3.org/2000/svg" aria-label="小绿">
  <defs>
    <linearGradient id="m-leaf" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#9be3b6"/><stop offset="1" stop-color="#5fbf8e"/>
    </linearGradient>
    <radialGradient id="m-cheek" cx="0.5" cy="0.5" r="0.5">
      <stop offset="0" stop-color="#ffc9a3"/><stop offset="1" stop-color="#ffc9a3" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <ellipse cx="48" cy="84" rx="24" ry="5" fill="#d9c8a6" opacity=".4"/>
  <path d="M48 78 C48 60 48 50 48 40" fill="none" stroke="#4fae7e" stroke-width="5" stroke-linecap="round"/>
  <path d="M48 54 C32 54 24 44 24 33 C39 33 48 41 48 54 Z" fill="url(#m-leaf)"/>
  <path d="M48 48 C64 48 72 38 72 27 C57 27 48 35 48 48 Z" fill="url(#m-leaf)"/>
  <circle cx="48" cy="34" r="15" fill="#bdecca"/>
  <circle cx="48" cy="34" r="15" fill="none" stroke="#7fd3a3" stroke-width="1.5"/>
  <circle cx="42.5" cy="34" r="2.1" fill="#2f4a3a"/>
  <circle cx="53.5" cy="34" r="2.1" fill="#2f4a3a"/>
  <circle cx="43.2" cy="33.2" r=".7" fill="#fff"/>
  <circle cx="54.2" cy="33.2" r=".7" fill="#fff"/>
  <path d="M45.5 38 q2.5 2.4 5 0" fill="none" stroke="#2f4a3a" stroke-width="1.4" stroke-linecap="round"/>
  <circle cx="38.5" cy="38" r="3.2" fill="url(#m-cheek)"/>
  <circle cx="57.5" cy="38" r="3.2" fill="url(#m-cheek)"/>
</svg>
"""

_HERO_HTML = (
    "<div class='gwr-hero'>" + _MASCOT_SVG +
    "<div class='gwr-hero-txt'>"
    "<span class='gwr-eyebrow'>Stardew Valley · 本地 RAG</span>"
    "<h2>嗨，我是小绿 🌱</h2>"
    "<p>你的星露谷小帮手 —— 礼物、钓鱼、种田、任务，问我就好啦～</p>"
    "</div></div>"
)


def build_demo(default_kb: Optional[str] = None,
               kb_root: str = "data/kb",
               memory_root: str = "data/memory"):
    if gr is None:
        raise RuntimeError("需要安装 gradio：pip install gradio")
    setup_logging()

    session = AppSession(memory_root=memory_root)
    kbs = discover_kbs(kb_root)
    if default_kb and default_kb not in kbs:
        kbs = [default_kb] + kbs
    init_kb = default_kb or (kbs[0] if kbs else "")

    # 启动即后台预加载默认 KB（需求 2）
    if init_kb:
        import threading
        threading.Thread(target=session.preload, args=(init_kb,),
                         daemon=True).start()

    theme = _build_theme()
    # Gradio 6.0：theme / css 在创建 Blocks 时传入（不再经 launch 传递）。
    with gr.Blocks(title="星露谷小绿 · 游戏 Wiki 助手",
                   theme=theme, css=GWR_CSS,
                   elem_classes="gwr-app") as demo:
        gr.HTML(_HERO_HTML)                       # 可爱吉祥物头图
        status_md = gr.Markdown(session.status(init_kb),
                                elem_classes="gwr-status")
        shared = gr.State({"debug": {}, "kb_dir": init_kb, "citations": []})

        with gr.Tabs():
            with gr.Tab("💬 对话"):
                chat_ctx = build_chat_tab(session, kbs, init_kb, shared,
                                          status_md)
            with gr.Tab("📚 引用来源"):
                build_citations_tab(session, shared)
            with gr.Tab("🔍 调试 / Inspector"):
                build_debug_tab(session, shared, chat_ctx)

        # 页面加载后刷新一次状态（预加载可能已完成）
        demo.load(lambda s: session.status(s.get("kb_dir", init_kb)),
                  inputs=[shared], outputs=[status_md])

        # 关键修复（需求 1）：启动时回填「当前选中对话」的完整历史，
        # 不必再手动切换对话框才出现历史消息。
        if chat_ctx.get("on_pick") is not None:
            demo.load(chat_ctx["on_pick"],
                      inputs=[chat_ctx["cur_conv"], chat_ctx["kb_dd"]],
                      outputs=[chat_ctx["chatbot"], chat_ctx["cur_conv"]])

    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description="游戏 Wiki 助手 Gradio")
    ap.add_argument("--kb", default=None)
    ap.add_argument("--kb-root", default="data/kb")
    ap.add_argument("--memory-root", default="data/memory")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    demo = build_demo(default_kb=args.kb, kb_root=args.kb_root,
                      memory_root=args.memory_root)
    from pathlib import Path as _P
    assets = str(_P(__file__).resolve().parent / "assets")
    # Gradio 6.0：theme / css 已在 build_demo 的 gr.Blocks(...) 中设置，
    # launch 不再接收 theme / css 参数（旧写法在新版会报错或被忽略）。
    demo.launch(server_port=args.port, share=args.share,
                allowed_paths=[assets])


if __name__ == "__main__":
    main()
