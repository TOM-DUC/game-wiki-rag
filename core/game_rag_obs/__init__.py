"""可观测性（Observability）包 —— 全链路 Langfuse 追踪。

设计目标（与全项目「优雅降级」一致）：
- **零侵入**：业务代码只依赖本包暴露的 `get_tracer()` + 上下文管理器，
  不直接 import langfuse；未安装 / 未配置时自动退化为 no-op，主流程行为不变。
- **单一入口**：`get_tracer()` 返回进程级单例 `Tracer`；它内部持有（或没有）
  一个真实的 Langfuse 客户端。
- **语义化 span**：`span / generation / retrieval / tool` 分别映射到 Langfuse
  的 span / generation / retriever / tool 观测类型，便于在看板按类型过滤。

对外只暴露 `get_tracer` 与 `Tracer`；其余为实现细节。
"""
from __future__ import annotations

from .langfuse_tracer import Tracer, get_tracer

__all__ = ["Tracer", "get_tracer"]
