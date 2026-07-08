"""本地 LLM 配置加载（集中配置，对应「问题三：配置集中化」）。

取值优先级（从高到低，加载时打印明确来源日志）：
  1. configs/llm.yaml 的 llm.* 字段
  2. 环境变量（DEEPSEEK_* 优先，其次 OPENAI_*）
  3. 代码内置默认

把 LLM 端点与 agent 运行参数统一在本地配置里；UI 只读地展示状态。
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

try:
    import yaml
except ImportError:
    yaml = None

logger = logging.getLogger("game_rag.llm_config")


@dataclass
class ResolvedLLM:
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-v4-flash"
    temperature: float = 0.2
    # 放宽默认上限，避免长答案被截断；具体长度由提示词让模型自行把控。
    max_tokens: int = 8192
    # 触顶截断时自动续写的最大次数
    max_continue: int = 3
    # thinking 模式开关：None=用模型默认；True/False=显式控制
    thinking: Optional[bool] = None
    # 推理强度（DeepSeek thinking）：high / max
    reasoning_effort: Optional[str] = None
    # agentic 多跳检索的最大步数
    max_agent_steps: int = 12
    # 单轮检索的时间预算（秒）
    time_budget_s: float = 90.0
    # 熔断阈值：连续多少次收不到有效 tool_calls 即回退确定性检索
    max_no_tool_calls: int = 2

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)

    def masked(self) -> dict:
        k = self.api_key
        shown = (k[:4] + "…" + k[-2:]) if len(k) > 6 else ("已配置" if k else "")
        return {"base_url": self.base_url, "model": self.model,
                "api_key": shown, "available": self.available,
                "max_agent_steps": self.max_agent_steps}


def _source(yaml_val: Any, env_keys: list[str]) -> str:
    """判断某项配置的来源，用于打印优先级日志。"""
    if yaml_val not in (None, ""):
        return "yaml"
    for k in env_keys:
        if os.getenv(k):
            return f"env:{k}"
    return "default"


def load_llm_config(path: str | Path = "configs/llm.yaml") -> ResolvedLLM:
    cfg = ResolvedLLM()
    p = Path(path)
    data: dict = {}
    if p.exists() and yaml is not None:
        try:
            data = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get(
                "llm", {}) or {}
        except (OSError, ValueError) as e:
            logger.warning("读取 %s 失败（%s），改用环境变量/默认", p, e)

    key_env = ["DEEPSEEK_API_KEY", "OPENAI_API_KEY"]
    base_env = ["DEEPSEEK_BASE_URL", "OPENAI_BASE_URL"]
    model_env = ["DEEPSEEK_MODEL", "OPENAI_MODEL"]

    def env_first(keys: list[str]) -> str:
        for k in keys:
            v = os.getenv(k)
            if v:
                return v
        return ""

    cfg.api_key = (data.get("api_key") or env_first(key_env) or "").strip()
    cfg.base_url = (data.get("base_url") or env_first(base_env)
                    or cfg.base_url).strip()
    cfg.model = (data.get("model") or env_first(model_env) or cfg.model).strip()
    cfg.temperature = float(data.get("temperature", cfg.temperature))
    cfg.max_tokens = int(data.get("max_tokens", cfg.max_tokens))
    cfg.max_continue = int(data.get("max_continue", cfg.max_continue))
    cfg.max_agent_steps = int(data.get("max_agent_steps", cfg.max_agent_steps))
    cfg.time_budget_s = float(data.get("time_budget_s", cfg.time_budget_s))
    cfg.max_no_tool_calls = int(data.get("max_no_tool_calls",
                                         cfg.max_no_tool_calls))
    if "thinking" in data:
        cfg.thinking = bool(data.get("thinking"))
    if data.get("reasoning_effort"):
        cfg.reasoning_effort = str(data["reasoning_effort"])

    # 明确的优先级来源日志（问题三：配置加载有明确优先级日志）
    logger.info("LLM 配置来源 → api_key:%s | base_url:%s | model:%s",
                _source(data.get("api_key"), key_env),
                _source(data.get("base_url"), base_env),
                _source(data.get("model"), model_env))
    if cfg.available:
        logger.info("LLM 已配置：model=%s base_url=%s max_tokens=%d "
                    "thinking=%s effort=%s", cfg.model, cfg.base_url,
                    cfg.max_tokens, cfg.thinking, cfg.reasoning_effort)
    else:
        logger.info("LLM 未配置 api_key，将走离线兜底（仅检索摘录）")
    return cfg
