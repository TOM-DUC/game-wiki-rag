"""项目级异常类型（对应「问题三：错误处理规范化」）。

统一异常层级，便于上层按粒度捕获并打结构化日志，避免到处散落
`except Exception  # noqa: BLE001`。各层只抛出本模块定义的语义化异常，
最外层（agent / app）统一兜底。

层级：
    GameRagError                所有项目异常的基类
      ├── LLMError              LLM 调用相关（网络/鉴权/协议）
      │     └── ToolCallError   工具调用协议相关（function-calling）
      ├── RetrievalError        检索相关（向量/关键词/图/表）
      └── ConfigError           配置加载/校验相关
"""
from __future__ import annotations


class GameRagError(Exception):
    """所有项目异常的基类。"""


class LLMError(GameRagError):
    """LLM 调用失败（网络、鉴权、超时、返回体异常等）。"""


class ToolCallError(LLMError):
    """function-calling 协议层面的错误（模型不按规范返回 tool_calls 等）。"""


class RetrievalError(GameRagError):
    """检索层错误（向量维度不匹配、索引缺失、查询失败等）。"""


class ConfigError(GameRagError):
    """配置加载或校验错误。"""
