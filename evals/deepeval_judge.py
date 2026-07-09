"""把项目自带的 LLM 客户端封装成 deepeval 的评判模型（DeepEvalBaseLLM）。

为什么要自定义评判模型：
- deepeval 的指标（Faithfulness / AnswerRelevancy / ContextualRelevancy…）本质是
  「LLM-as-a-judge」，默认用 OpenAI。本项目已经配了 DeepSeek，直接**复用同一套
  key / 客户端**当评判模型，评测端无需再申请 OpenAI key，一把钥匙跑通全流程。
- deepeval 新版会给 `generate` 传一个 pydantic `schema` 要求结构化输出；这里做了
  稳健的 JSON 解析与 schema 校验（兼容 pydantic v1/v2），解析失败再降级为纯文本。

使用：
    from deepeval_judge import build_deepeval_model
    judge = build_deepeval_model()          # 复用 .env 里的 DEEPSEEK_*
    metric = FaithfulnessMetric(model=judge, threshold=0.7)
"""
from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Optional

# 让脚本方式运行也能 import 到 core/ 下的包
_CORE = Path(__file__).resolve().parent.parent / "core"
if str(_CORE) not in sys.path:
    sys.path.insert(0, str(_CORE))

logger = logging.getLogger("game_rag.deepeval_judge")

try:
    from deepeval.models import DeepEvalBaseLLM  # type: ignore
    _HAS_DEEPEVAL = True
except Exception:  # noqa: BLE001  未安装 deepeval
    DeepEvalBaseLLM = object  # type: ignore
    _HAS_DEEPEVAL = False


def _extract_json(text: str) -> str:
    """从模型输出里抠出第一个完整 JSON 对象（去掉 ```json 围栏、前后废话）。"""
    if not text:
        return "{}"
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.IGNORECASE).strip()
    # 若仍夹带前后文字，截取第一个 { 到与之匹配的 }
    start = t.find("{")
    if start == -1:
        return t
    depth = 0
    for i in range(start, len(t)):
        if t[i] == "{":
            depth += 1
        elif t[i] == "}":
            depth -= 1
            if depth == 0:
                return t[start:i + 1]
    return t[start:]


def _validate_schema(schema: Any, data: dict) -> Any:
    """把 dict 塞进 deepeval 传来的 pydantic schema（兼容 v1/v2）。"""
    if hasattr(schema, "model_validate"):       # pydantic v2
        return schema.model_validate(data)
    if hasattr(schema, "parse_obj"):            # pydantic v1
        return schema.parse_obj(data)
    return schema(**data)                       # 兜底


class DeepSeekJudge(DeepEvalBaseLLM):  # type: ignore[misc]
    """基于项目 LLMClient 的 deepeval 评判模型。"""

    def __init__(self, llm: Any = None, model_name: str = ""):
        from game_rag_agent.llm import build_llm
        self._llm = llm or build_llm()
        self._model_name = model_name or getattr(
            getattr(self._llm, "cfg", None), "model", "deepseek-judge")
        super().__init__()

    # ---- DeepEvalBaseLLM 接口 ---- #
    def load_model(self) -> Any:
        return self._llm

    def get_model_name(self) -> str:
        return f"{self._model_name} (project LLMClient)"

    def _chat(self, prompt: str, schema: Optional[Any] = None) -> str:
        sys_msg = "你是严谨的评测助手。"
        if schema is not None:
            sys_msg += "只输出一个 JSON 对象，不要任何解释、不要 Markdown 代码块。"
        return self._llm.chat([
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt},
        ])

    def generate(self, prompt: str, schema: Optional[Any] = None) -> Any:
        text = self._chat(prompt, schema)
        if schema is None:
            return text
        try:
            data = json.loads(_extract_json(text))
            return _validate_schema(schema, data)
        except Exception:  # noqa: BLE001  解析失败：再要求一次纯 JSON
            logger.debug("首次 JSON 解析失败，重试一次", exc_info=True)
            retry = self._chat(
                prompt + "\n\n请严格只返回一个合法 JSON 对象。", schema)
            data = json.loads(_extract_json(retry))
            return _validate_schema(schema, data)

    async def a_generate(self, prompt: str, schema: Optional[Any] = None) -> Any:
        # 项目 LLMClient 为同步实现；deepeval 的 async_mode 下用线程池避免阻塞事件循环
        import asyncio
        return await asyncio.to_thread(self.generate, prompt, schema)


def build_deepeval_model(llm: Any = None) -> Any:
    """返回可传给 deepeval 指标 `model=` 的评判模型；未装 deepeval 时抛错提示。"""
    if not _HAS_DEEPEVAL:
        raise RuntimeError(
            "未安装 deepeval，请先 `pip install -e \".[eval]\"`。")
    return DeepSeekJudge(llm=llm)
