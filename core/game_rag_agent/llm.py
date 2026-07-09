"""LLM 客户端层（v0.6 重构，对应「问题一」「问题三」）。

设计目标：
- 严格遵循 OpenAI 标准 function-calling 协议：请求按标准传 ``tools``，
  响应**只信任**原生 ``message.tool_calls``，不再用正则从文本里「恢复」工具调用。
- DeepSeek thinking 模式适配：当一轮包含 tool_calls 时，``reasoning_content``
  必须在后续请求里回传给 API，否则报 400（官方文档明确要求）。本层在
  ``DeepSeekClient`` 内自动保证这一点（含历史消息补 ``reasoning_content=""``）。
- 分层可扩展：抽象 ``BaseLLMClient``，``DeepSeekClient`` / ``OpenAIClient`` 各为
  实现；``build_llm`` 按 base_url 自动选择。新增厂商只需再写一个子类。
- ``sanitize_answer`` 仅作为**安全兜底**清洗（万一模型把标记写进正文），
  不再是核心控制逻辑。

参考：
  https://api-docs.deepseek.com/zh-cn/guides/tool_calls
  https://api-docs.deepseek.com/zh-cn/guides/thinking_mode
  https://api-docs.deepseek.com/zh-cn/api/create-chat-completion/
"""
from __future__ import annotations

import json
import logging
import os
import re
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from game_rag_common.errors import LLMError

logger = logging.getLogger("game_rag.llm")

# --------------------------------------------------------------------------- #
# 安全兜底：清洗残留的工具调用/代码标记（不作为核心逻辑，仅防泄露）
#
# 背景：个别模型偶尔会把工具调用以「文本标记」写进 content（如 DSML：
#   <｜｜DSML｜｜invoke name="open_page"> ...）。本层**不**再据此恢复工具调用，
# 而是：(1) 用 _looks_like_tool_markup 仅作日志告警与熔断判定；
#        (2) 用 sanitize_answer 在最终展示前清掉这类标记，避免泄露给用户。
# --------------------------------------------------------------------------- #
_MARKUP_HINT_RE = re.compile(
    r"DSML|invoke\s+name|parameter\s+name|tool_calls|function_calls|"
    r"<｜|｜>|<\|", re.IGNORECASE)
_MARKUP_LINE_RE = re.compile(
    r"^\s*<?\s*/?\s*(?:DSML|invoke\b|parameter\b|tool_calls\b|"
    r"function_calls\b|antml:)", re.IGNORECASE)
_MARKUP_TOKEN_RE = re.compile(
    r"[＜<]?[｜|]{1,2}\s*DSML\s*[｜|]{1,2}[＞>]?|"
    r"[＜<][｜|]|[｜|][＞>]|<\|/?[\w:]*\|?>?")


def _looks_like_tool_markup(text: Optional[str]) -> bool:
    """content 是否疑似「被文本化的工具调用标记」（仅用于日志/熔断判定）。"""
    return bool(text) and bool(_MARKUP_HINT_RE.search(text))


# --------------------------------------------------------------------------- #
# 「前导语 / 思考独白」识别（对应「问题一」）
#
# 背景：function-calling 模型有时不返回 tool_calls，却在 content 里写一句
# 「让我再查查……」这类**意图独白**（既不是工具调用，也不是最终答案）。
# 旧逻辑把任何非空 content 当最终答案，于是这种独白被当成了答案输出。
#
# 这里用**保守**的启发式：只把「短、且无实质结论、且带明显意图措辞」的文本
# 判为前导语；带引用编号 [n]、或较长、或含结论性表述的文本一律当作正常答案，
# 从而避免误伤正确答案（不重蹈「强制 ANSWER 标识符导致降准」的覆辙）。
# --------------------------------------------------------------------------- #
_PREAMBLE_CUE_RE = re.compile(
    r"(让我|我来|我先|我再|我得先|我需要先|我去|这就|接下来我|下面我|稍等|"
    r"请稍|马上|容我|且慢)"
    r".{0,18}?"
    r"(查|检索|看看|看一下|确认|核实|核对|搜索|找一下|翻一下|读一下|了解一下|"
    r"梳理|整理|算一下|分析)"
    r"|(继续|进一步|再).{0,6}?(查|检索|确认|核实|搜索|找|读|翻)"
    r"|(让小绿|小绿先|小绿这就|小绿来).{0,10}?(查|看|确认|找)"
    r"|(还有|剩下|另外|还有几个|剩下几个).{0,12}?(确认|核实|验证|查|找|看)")
_CITATION_RE = re.compile(r"\[\d{1,3}\]")


def looks_like_preamble(text: Optional[str]) -> bool:
    """判断一段 content 是否是「意图独白 / 前导语」而非最终答案。

    判为前导语需同时满足：较短、无引用编号、且命中意图措辞。返回 True 时，
    调用方应**拒绝**把它当答案、并促使模型继续调用工具或直接作答。
    """
    if not text:
        return False
    t = text.strip()
    if not t:
        return False
    # 有引用编号 → 视为正常答案
    if _CITATION_RE.search(t):
        return False
    # 足够长（信息量大）→ 视为正常答案，避免误伤
    if len(t) >= 120:
        return False
    # 命中「意图独白」措辞 → 判为前导语
    return bool(_PREAMBLE_CUE_RE.search(t))


def sanitize_answer(text: Optional[str]) -> str:
    """安全兜底：剔除任何残留的工具调用/代码标记，绝不泄露给用户。"""
    if not text:
        return text or ""
    if not _MARKUP_HINT_RE.search(text):
        return normalize_whitespace(text)
    stripped = _MARKUP_TOKEN_RE.sub("", text)
    kept = [ln for ln in stripped.splitlines()
            if not _MARKUP_LINE_RE.match(ln)]
    cleaned = "\n".join(kept)
    return normalize_whitespace(cleaned)


def normalize_whitespace(text: Optional[str]) -> str:
    """归一化答案中的空白（问题 3：空行上下间距过大）。

    - 把每行行尾空白清掉；
    - 把「只含空白的行」视为真正的空行；
    - 把 3 个及以上连续换行压成 1 个空行（即最多保留一个空行作为段落间隔）；
    - 去掉首尾多余空白。
    这样模型偶发的多重空行不会在前端被渲染成过大的纵向留白。
    """
    if not text:
        return text or ""
    # 行尾空白 + 纯空白行规整
    lines = [ln.rstrip() for ln in text.splitlines()]
    cleaned = "\n".join(lines)
    # 连续 3+ 换行（含中间空行）压成一个空行
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


# --------------------------------------------------------------------------- #
# 结构化返回类型（取代旧的裸 dict，类型更清晰）
# --------------------------------------------------------------------------- #
@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResponse:
    """一次 chat_with_tools 的结构化返回。"""
    content: Optional[str] = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning_content: str = ""
    finish_reason: str = ""

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


@dataclass
class LLMConfig:
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-v4-flash"
    temperature: float = 0.2
    # 需求：放宽默认上限，避免长答案被截断；长度由提示词让模型自行决定。
    max_tokens: int = 8192
    timeout: float = 120.0
    # 因 max_tokens 触顶被截断时自动「续写」的最大次数。
    max_continue: int = 3
    # thinking 模式开关：None=用模型默认（V4 默认开启）；True/False=显式控制。
    thinking: Optional[bool] = None
    # 推理强度（DeepSeek thinking）：high / max；None=不显式传。
    reasoning_effort: Optional[str] = None


# --------------------------------------------------------------------------- #
# 抽象基类
# --------------------------------------------------------------------------- #
class BaseLLMClient(ABC):
    """LLM 客户端抽象接口。子类只需实现两个 ``_complete_*`` 原语。"""

    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg

    # ---- 能力判定 ---- #
    def is_available(self) -> bool:
        return bool(self.cfg.api_key and self.cfg.base_url and self.cfg.model)

    def supports_tools(self) -> bool:
        """是否可用 function-calling（有 key 即认为可用，运行期失败再回退）。"""
        return self.is_available()

    # ---- 公共能力：普通对话（含按 finish_reason 自动续写）---- #
    def chat(self, messages: list[dict]) -> str:
        if not self.is_available():
            raise LLMError("LLM 未配置（缺少 api_key / base_url / model）")
        full = ""
        convo = list(messages)
        for _ in range(max(1, self.cfg.max_continue + 1)):
            text, finish = self._complete_once(convo)
            full += text or ""
            if finish != "length":
                break
            convo = convo + [
                {"role": "assistant", "content": text or ""},
                {"role": "user",
                 "content": "你上一条回答因长度被截断了，请直接接着上次中断的位置"
                            "继续输出剩余内容，不要重复已经写过的部分，也不要加任何前言。"}]
        return full

    # ---- 公共能力：带工具的对话 ---- #
    def chat_with_tools(self, messages: list[dict], tools: list[dict],
                        tool_choice: Any = "auto") -> ToolResponse:
        if not self.is_available():
            raise LLMError("LLM 未配置")
        return self._complete_with_tools(messages, tools, tool_choice)

    # ---- 子类需实现的原语 ---- #
    @abstractmethod
    def _complete_once(self, messages: list[dict]) -> tuple[str, str]:
        """单次补全，返回 (文本, finish_reason)。"""

    @abstractmethod
    def _complete_with_tools(self, messages: list[dict], tools: list[dict],
                             tool_choice: Any) -> ToolResponse:
        """带工具的单次补全，返回结构化 ToolResponse（只信任原生 tool_calls）。"""

    # ---- 子类可复用的工具 ---- #
    @staticmethod
    def _parse_tool_calls(raw_calls: list) -> list[ToolCall]:
        """把 SDK/HTTP 的原生 tool_calls 解析为 ToolCall 列表。"""
        out: list[ToolCall] = []
        for tc in (raw_calls or []):
            # 兼容 SDK 对象与 HTTP dict 两种形态
            if isinstance(tc, dict):
                fn = tc.get("function", {}) or {}
                cid = tc.get("id", "")
                name = fn.get("name", "")
                raw_args = fn.get("arguments")
            else:
                fn = getattr(tc, "function", None)
                cid = getattr(tc, "id", "")
                name = getattr(fn, "name", "") if fn else ""
                raw_args = getattr(fn, "arguments", None) if fn else None
            try:
                args = json.loads(raw_args or "{}")
            except (json.JSONDecodeError, TypeError):
                args = {}
            if name:
                out.append(ToolCall(id=cid, name=name, arguments=args))
        return out


# --------------------------------------------------------------------------- #
# OpenAI 兼容实现（不处理 reasoning_content）
# --------------------------------------------------------------------------- #
class OpenAIClient(BaseLLMClient):
    """通用 OpenAI 兼容端点。优先用 openai SDK，缺失则回退原生 HTTP。"""

    # 子类可覆盖：把厂商特有参数注入请求体（如 DeepSeek 的 thinking）
    def _extra_body(self) -> dict[str, Any]:
        return {}

    # 子类可覆盖：发送前对 messages 做规整（如 DeepSeek 的 reasoning_content）
    def _prepare_messages(self, messages: list[dict]) -> list[dict]:
        return messages

    # ---- Langfuse 追踪辅助（无 langfuse / 未配置时全 no-op）---- #
    @staticmethod
    def _extract_usage(resp: Any) -> Optional[dict[str, int]]:
        """从 SDK 响应对象或 HTTP dict 里提取 token 用量，规整为 v3 usage_details。"""
        u = resp.get("usage") if isinstance(resp, dict) else getattr(
            resp, "usage", None)
        if not u:
            return None
        get = (lambda k: u.get(k)) if isinstance(u, dict) else (
            lambda k: getattr(u, k, None))
        pt, ct, tt = get("prompt_tokens"), get("completion_tokens"), \
            get("total_tokens")
        if pt is None and ct is None and tt is None:
            return None
        out: dict[str, int] = {}
        if pt is not None:
            out["input_tokens"] = int(pt)
        if ct is not None:
            out["output_tokens"] = int(ct)
        if tt is not None:
            out["total_tokens"] = int(tt)
        return out or None

    def _complete_once(self, messages: list[dict]) -> tuple[str, str]:
        msgs = self._prepare_messages(messages)
        from game_rag_obs import get_tracer
        with get_tracer().generation(
                "llm.chat", model=self.cfg.model, input=msgs) as gen:
            try:
                from openai import OpenAI
            except ImportError:
                text, finish, usage = self._http_once(msgs, _with_usage=True)
                gen.update(output=text, usage=usage)
                return text, finish
            try:
                client = OpenAI(api_key=self.cfg.api_key,
                                base_url=self.cfg.base_url)
                resp = client.chat.completions.create(
                    model=self.cfg.model, messages=msgs,
                    temperature=self.cfg.temperature,
                    max_tokens=self.cfg.max_tokens,
                    extra_body=self._extra_body() or None)
                choice = resp.choices[0]
                text = choice.message.content or ""
                gen.update(output=text, usage=self._extract_usage(resp))
                return (text, choice.finish_reason or "")
            except Exception as e:  # SDK/网络错误统一上抛 LLMError
                raise LLMError(f"chat 调用失败：{e}") from e

    def _complete_with_tools(self, messages, tools, tool_choice) -> ToolResponse:
        msgs = self._prepare_messages(messages)
        from game_rag_obs import get_tracer
        with get_tracer().generation(
                "llm.chat_with_tools", model=self.cfg.model, input=msgs,
                metadata={"tool_choice": tool_choice,
                          "tools": [t.get("function", {}).get("name")
                                    for t in (tools or [])]}) as gen:
            try:
                from openai import OpenAI
            except ImportError:
                tr = self._http_with_tools(msgs, tools, tool_choice,
                                           _with_usage=True)
                gen.update(output=tr.content or "", usage=tr._usage)
                return tr
            try:
                client = OpenAI(api_key=self.cfg.api_key,
                                base_url=self.cfg.base_url)
                resp = client.chat.completions.create(
                    model=self.cfg.model, messages=msgs, tools=tools,
                    tool_choice=tool_choice, temperature=self.cfg.temperature,
                    max_tokens=self.cfg.max_tokens,
                    extra_body=self._extra_body() or None)
                choice = resp.choices[0]
                msg = choice.message
                calls = self._parse_tool_calls(msg.tool_calls or [])
                gen.update(
                    output=(msg.content or "")
                    + (f"\n[tool_calls: {[c.name for c in calls]}]"
                       if calls else ""),
                    usage=self._extract_usage(resp))
                return ToolResponse(
                    content=msg.content,
                    tool_calls=calls,
                    reasoning_content=getattr(msg, "reasoning_content", "")
                    or "",
                    finish_reason=choice.finish_reason or "")
            except Exception as e:
                raise LLMError(f"chat_with_tools 调用失败：{e}") from e

    # ---- 原生 HTTP 回退（无 openai SDK 时）---- #
    def _http_post(self, payload: dict) -> dict:
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url, data=body, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.cfg.api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            raise LLMError(f"HTTP 调用失败：{e}") from e

    def _http_once(self, messages: list[dict], _with_usage: bool = False):
        payload = {"model": self.cfg.model, "messages": messages,
                   "temperature": self.cfg.temperature,
                   "max_tokens": self.cfg.max_tokens, **self._extra_body()}
        data = self._http_post(payload)
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        finish = choice.get("finish_reason") or ""
        if _with_usage:
            return text, finish, self._extract_usage(data)
        return text, finish

    def _http_with_tools(self, messages, tools, tool_choice,
                         _with_usage: bool = False) -> ToolResponse:
        payload = {"model": self.cfg.model, "messages": messages,
                   "tools": tools, "tool_choice": tool_choice,
                   "temperature": self.cfg.temperature,
                   "max_tokens": self.cfg.max_tokens, **self._extra_body()}
        data = self._http_post(payload)
        choice = data["choices"][0]
        msg = choice["message"]
        tr = ToolResponse(
            content=msg.get("content"),
            tool_calls=self._parse_tool_calls(msg.get("tool_calls") or []),
            reasoning_content=msg.get("reasoning_content") or "",
            finish_reason=choice.get("finish_reason") or "")
        # 附带 token 用量（供追踪层读取；不进入协议字段，故用私有属性承载）
        tr._usage = self._extract_usage(data) if _with_usage else None
        return tr


# --------------------------------------------------------------------------- #
# DeepSeek 实现（处理 thinking 模式 reasoning_content 回传）
# --------------------------------------------------------------------------- #
class DeepSeekClient(OpenAIClient):
    """DeepSeek（deepseek-v4-flash/pro）。继承 OpenAI 兼容实现，额外处理：

    1) thinking 模式：可经 extra_body 显式开/关；并支持 reasoning_effort。
    2) reasoning_content 回传：thinking 模式下，**带 tool_calls** 的 assistant
       消息在后续请求里必须携带 reasoning_content，否则 API 返回 400。
       这里在发送前对所有「带 tool_calls 的 assistant 消息」补齐该字段。
    """

    def _extra_body(self) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if self.cfg.thinking is not None:
            body["thinking"] = {"type": "enabled" if self.cfg.thinking
                                else "disabled"}
        if self.cfg.reasoning_effort:
            body["reasoning_effort"] = self.cfg.reasoning_effort
        return body

    def _prepare_messages(self, messages: list[dict]) -> list[dict]:
        prepared: list[dict] = []
        for m in messages:
            if (m.get("role") == "assistant" and m.get("tool_calls")
                    and "reasoning_content" not in m):
                m = {**m, "reasoning_content": ""}
            prepared.append(m)
        return prepared


# --------------------------------------------------------------------------- #
# 向后兼容别名：旧代码以 LLMClient 作类型标注
# --------------------------------------------------------------------------- #
LLMClient = BaseLLMClient


# --------------------------------------------------------------------------- #
# .env 加载与工厂
# --------------------------------------------------------------------------- #
def _load_env_from_file(path: str | Path) -> dict[str, str]:
    env: dict[str, str] = {}
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            env[key.strip()] = val.strip().strip("\"'")
    except OSError:
        pass
    return env


def _find_env_file() -> dict[str, str]:
    cwd = Path.cwd()
    for candidate in [cwd / ".env", cwd.parent / ".env"]:
        if candidate.exists():
            return _load_env_from_file(candidate)
    here = Path(__file__).resolve().parent
    for p in [here, here.parent, here.parent.parent, here.parent.parent.parent]:
        env_file = p / ".env"
        if env_file.exists():
            return _load_env_from_file(env_file)
    return {}


def build_llm(api_key: str = "", base_url: str = "",
              model: str = "", **kw) -> BaseLLMClient:
    """构建合适的 LLM 客户端：deepseek.com → DeepSeekClient，否则 OpenAIClient。

    取值优先级：传入参数 > .env > 系统环境变量 > 内置默认。
    """
    env = _find_env_file()
    final_key = (api_key or env.get("DEEPSEEK_API_KEY")
                 or env.get("OPENAI_API_KEY")
                 or os.environ.get("DEEPSEEK_API_KEY")
                 or os.environ.get("OPENAI_API_KEY") or "")
    final_base = (base_url or env.get("DEEPSEEK_BASE_URL")
                  or env.get("OPENAI_BASE_URL")
                  or os.environ.get("DEEPSEEK_BASE_URL")
                  or os.environ.get("OPENAI_BASE_URL")
                  or "https://api.deepseek.com")
    final_model = (model or env.get("DEEPSEEK_MODEL")
                   or env.get("OPENAI_MODEL")
                   or os.environ.get("DEEPSEEK_MODEL")
                   or os.environ.get("OPENAI_MODEL")
                   or "deepseek-v4-flash")

    cfg = LLMConfig(
        api_key=final_key, base_url=final_base, model=final_model,
        **{k: v for k, v in kw.items() if k in {
            "temperature", "max_tokens", "timeout", "max_continue",
            "thinking", "reasoning_effort"}})
    is_deepseek = "deepseek" in final_base.lower()
    client: BaseLLMClient = (DeepSeekClient(cfg) if is_deepseek
                             else OpenAIClient(cfg))
    logger.info("LLM 客户端：%s（model=%s base_url=%s）",
                type(client).__name__, final_model, final_base)
    return client
