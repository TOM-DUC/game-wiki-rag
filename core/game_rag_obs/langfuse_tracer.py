"""Langfuse 追踪适配层（对标 Langfuse Python SDK v3 / OTEL 架构）。

为什么要一层适配，而不是到处直接 `import langfuse`：
- **优雅降级**：langfuse 未安装、或未配置 key、或 `GAME_RAG_TRACING` 关闭时，
  本层全部退化为 no-op；业务侧无需任何 if 判断，主流程零感知。
- **版本/异常隔离**：SDK 升级或运行期异常都被本层吞掉（追踪绝不能拖垮问答）。
- **语义映射**：把项目里的「一次问答 / 一次 LLM 调用 / 一次检索 / 一次工具」
  映射到 Langfuse 的 span / generation / retriever / tool 观测类型。

用法（业务侧只依赖这几个上下文管理器）：

    from game_rag_obs import get_tracer
    tr = get_tracer()

    with tr.span("answer", input=question, session_id=conv_id) as root:
        with tr.generation("llm.chat", model=model, input=messages) as gen:
            text, usage = call_llm(...)
            gen.update(output=text, usage=usage)
        root.update(output=final_answer)
    tr.flush()   # 短生命周期进程（如评测脚本）结束前 flush

环境变量（与 Langfuse 官方一致）：
    LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST(或 LANGFUSE_BASE_URL)
    GAME_RAG_TRACING = 1/0   额外总开关（默认：只要配了 key 就开）
"""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

logger = logging.getLogger("game_rag.obs")

# 进程级单例
_TRACER: Optional["Tracer"] = None


# --------------------------------------------------------------------------- #
# .env 加载：把 LANGFUSE_* 从 .env 补进 os.environ（langfuse SDK 只读 os.environ）
# --------------------------------------------------------------------------- #
_LF_KEYS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
            "LANGFUSE_HOST", "LANGFUSE_BASE_URL", "GAME_RAG_TRACING")


def _load_langfuse_env() -> None:
    """从就近的 .env 文件把 LANGFUSE_* 补进 os.environ（已存在则不覆盖）。"""
    candidates: list[Path] = []
    cwd = Path.cwd()
    candidates += [cwd / ".env", cwd.parent / ".env"]
    here = Path(__file__).resolve()
    for p in list(here.parents)[:5]:
        candidates.append(p / ".env")
    seen: set[Path] = set()
    for c in candidates:
        if c in seen or not c.exists():
            continue
        seen.add(c)
        try:
            for line in c.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                key = key.strip()
                if key in _LF_KEYS and not os.environ.get(key):
                    os.environ[key] = val.strip().strip("\"'")
        except OSError:
            continue
    # 兼容：SDK v3 读 LANGFUSE_HOST；若用户只写了 LANGFUSE_BASE_URL 则映射过去
    if not os.environ.get("LANGFUSE_HOST") and os.environ.get("LANGFUSE_BASE_URL"):
        os.environ["LANGFUSE_HOST"] = os.environ["LANGFUSE_BASE_URL"]


def _tracing_enabled() -> bool:
    flag = os.environ.get("GAME_RAG_TRACING")
    if flag is not None:
        return flag.strip().lower() not in ("0", "false", "no", "off", "")
    # 未显式设置：只要配了 key 就默认开启
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY")
                and os.environ.get("LANGFUSE_SECRET_KEY"))


# --------------------------------------------------------------------------- #
# 观测句柄：真实句柄包一层 update/score；no-op 句柄什么都不做
# --------------------------------------------------------------------------- #
class _NullHandle:
    """no-op 句柄：langfuse 不可用时返回它，业务侧调用 update/score 全部无副作用。"""

    trace_id = ""  # 与真实句柄接口对齐，业务侧无需区分

    def update(self, **_kw: Any) -> None:  # noqa: D401
        return None

    def score(self, *_a: Any, **_kw: Any) -> None:
        return None


class _SpanHandle:
    """真实句柄：转调 Langfuse 观测对象的 update；score 打到「当前 trace」。"""

    def __init__(self, obs: Any, client: Any, trace_id: str = ""):
        self._obs = obs
        self._client = client
        self.trace_id = trace_id  # 供评测把 deepeval 分数回灌到本条 trace

    def update(self, output: Any = None, usage: Optional[dict] = None,
               metadata: Optional[dict] = None, **extra: Any) -> None:
        kw: dict[str, Any] = {}
        if output is not None:
            kw["output"] = output
        if usage:
            # v3 generation 用 usage_details 记录 token（input_tokens/output_tokens）
            kw["usage_details"] = usage
        if metadata:
            kw["metadata"] = metadata
        kw.update(extra)
        try:
            self._obs.update(**kw)
        except Exception:  # noqa: BLE001  追踪不得影响主流程
            logger.debug("span.update 失败", exc_info=True)

    def score(self, name: str, value: float,
              comment: str = "") -> None:
        """给「当前 trace」打一个数值分（供 deepeval 指标回灌 Langfuse）。"""
        _score_current_trace(self._client, name, value, comment)


def _score_current_trace(client: Any, name: str, value: float,
                         comment: str = "") -> None:
    """兼容不同 v3 小版本的打分 API，逐个尝试，全部失败则静默。"""
    if client is None:
        return
    payload = {"name": name, "value": float(value)}
    if comment:
        payload["comment"] = comment
    for meth in ("score_current_trace", "score_current_span"):
        fn = getattr(client, meth, None)
        if callable(fn):
            try:
                fn(**payload)
                return
            except Exception:  # noqa: BLE001
                logger.debug("%s 失败", meth, exc_info=True)
    # 最后兜底：create_score(需要 trace_id，取当前 trace)
    try:
        tid = client.get_current_trace_id()
        if tid:
            client.create_score(trace_id=tid, **payload)
    except Exception:  # noqa: BLE001
        logger.debug("create_score 兜底失败", exc_info=True)


# --------------------------------------------------------------------------- #
# Tracer：单例。持有 langfuse 客户端（或 None → 全 no-op）
# --------------------------------------------------------------------------- #
class Tracer:
    """对业务暴露的统一追踪接口。无 langfuse / 未配置时全部 no-op。"""

    def __init__(self, client: Any = None):
        self._client = client

    @property
    def enabled(self) -> bool:
        return self._client is not None

    # ---- 语义化观测：均为「当前上下文」的 context manager，自动父子嵌套 ---- #
    @contextmanager
    def span(self, name: str, input: Any = None,
             session_id: str = "", user_id: str = "",
             metadata: Optional[dict] = None) -> Iterator[Any]:
        """通用 span（一次问答的根节点 / 一个处理阶段）。"""
        yield from self._observe("span", name, input, metadata,
                                 session_id=session_id, user_id=user_id)

    @contextmanager
    def generation(self, name: str, model: str = "", input: Any = None,
                   metadata: Optional[dict] = None) -> Iterator[Any]:
        """LLM 调用（记录 model / 输入 / 输出 / token 用量）。"""
        yield from self._observe("generation", name, input, metadata,
                                 model=model)

    @contextmanager
    def retrieval(self, name: str, input: Any = None,
                  metadata: Optional[dict] = None) -> Iterator[Any]:
        """检索步骤（向量/关键词/图/表混合检索）。"""
        yield from self._observe("retriever", name, input, metadata)

    @contextmanager
    def tool(self, name: str, input: Any = None,
             metadata: Optional[dict] = None) -> Iterator[Any]:
        """工具调用（function-calling 的一次工具执行）。"""
        yield from self._observe("tool", name, input, metadata)

    # ---- 内部：统一的观测创建（吞异常，保证 no-op 语义）---- #
    def _observe(self, as_type: str, name: str, input: Any,
                 metadata: Optional[dict], model: str = "",
                 session_id: str = "", user_id: str = "") -> Iterator[Any]:
        if self._client is None:
            yield _NullHandle()
            return
        kw: dict[str, Any] = {"name": name}
        if input is not None:
            kw["input"] = input
        if metadata:
            kw["metadata"] = metadata
        if model:
            kw["model"] = model
        cm = None
        try:
            cm = self._client.start_as_current_observation(as_type=as_type, **kw)
        except TypeError:
            # 兼容个别 v3 版本：无 as_type 参数时退化为通用 span/generation 专用入口
            try:
                if as_type == "generation":
                    cm = self._client.start_as_current_generation(**kw)
                else:
                    cm = self._client.start_as_current_span(**kw)
            except Exception:  # noqa: BLE001
                cm = None
        except Exception:  # noqa: BLE001
            cm = None
        if cm is None:
            yield _NullHandle()
            return
        try:
            with cm as obs:
                # 根 span 上设置 trace 级属性（session/user），便于按会话聚合
                if session_id or user_id:
                    self._update_trace(session_id=session_id, user_id=user_id)
                tid = ""
                try:
                    tid = self._client.get_current_trace_id() or ""
                except Exception:  # noqa: BLE001
                    tid = ""
                yield _SpanHandle(obs, self._client, trace_id=tid)
        except Exception:  # noqa: BLE001  观测内部异常不外泄
            logger.debug("observe(%s/%s) 异常", as_type, name, exc_info=True)
            yield _NullHandle()

    def _update_trace(self, session_id: str = "", user_id: str = "") -> None:
        kw: dict[str, Any] = {}
        if session_id:
            kw["session_id"] = session_id
        if user_id:
            kw["user_id"] = user_id
        if not kw:
            return
        try:
            self._client.update_current_trace(**kw)
        except Exception:  # noqa: BLE001
            logger.debug("update_current_trace 失败", exc_info=True)

    def score_trace(self, trace_id: str, name: str, value: float,
                    comment: str = "") -> None:
        """给指定 trace 打分（评测阶段把 deepeval 指标回灌到对应问答 trace）。"""
        if self._client is None or not trace_id:
            return
        try:
            payload: dict[str, Any] = {"trace_id": trace_id, "name": name,
                                       "value": float(value)}
            if comment:
                payload["comment"] = comment
            self._client.create_score(**payload)
        except Exception:  # noqa: BLE001
            logger.debug("score_trace 失败", exc_info=True)

    def flush(self) -> None:
        """短生命周期进程（评测脚本 / CLI）退出前调用，确保事件送达。"""
        if self._client is None:
            return
        try:
            self._client.flush()
        except Exception:  # noqa: BLE001
            logger.debug("flush 失败", exc_info=True)


# --------------------------------------------------------------------------- #
# 单例工厂
# --------------------------------------------------------------------------- #
def _build_client() -> Any:
    """构建 Langfuse 客户端；任何缺失/失败都返回 None（→ 全 no-op）。"""
    _load_langfuse_env()
    if not _tracing_enabled():
        logger.info("Langfuse 追踪未启用（未配置 key 或 GAME_RAG_TRACING=0）。")
        return None
    try:
        from langfuse import get_client  # SDK v3
    except Exception:  # noqa: BLE001  未安装 langfuse
        logger.info("未安装 langfuse，追踪退化为 no-op（pip install -e \".[obs]\"）。")
        return None
    try:
        client = get_client()
        # v3 提供 auth_check()：连通性/鉴权自检（失败不致命，仅告警）
        ok = True
        try:
            ok = bool(client.auth_check())
        except Exception:  # noqa: BLE001  个别版本无该方法
            ok = True
        if not ok:
            logger.warning("Langfuse 鉴权自检未通过，请检查 key / host；暂按启用处理。")
        logger.info("Langfuse 追踪已启用（host=%s）。",
                    os.environ.get("LANGFUSE_HOST", "cloud"))
        return client
    except Exception:  # noqa: BLE001
        logger.warning("Langfuse 初始化失败，追踪退化为 no-op。", exc_info=True)
        return None


def get_tracer(force_reload: bool = False) -> Tracer:
    """返回进程级 Tracer 单例。force_reload=True 时重建（测试/改配置后）。"""
    global _TRACER
    if _TRACER is None or force_reload:
        _TRACER = Tracer(_build_client())
    return _TRACER
