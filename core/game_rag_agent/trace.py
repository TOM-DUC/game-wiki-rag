"""Agent 执行轨迹（trace）收集器，供 Debug / Inspector 面板展示。

把一轮问答里发生的每一步（读记忆、指代消解、检索、组 prompt、调 LLM、
写记忆）按顺序记下来，最终序列化为 dict。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentTrace:
    steps: list[dict[str, Any]] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)

    def add(self, name: str, **data: Any) -> None:
        self.steps.append({
            "step": name,
            "t_ms": round((time.time() - self.started_at) * 1000, 1),
            **data,
        })

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_ms": round((time.time() - self.started_at) * 1000, 1),
            "steps": self.steps,
        }
