"""Agent 工具集。

按计划文档，Agent 只保留以下轻量工具，均为本地、只读或仅写记忆：
  search_kb / search_graph / lookup_entity / read_memory / update_memory /
  answer_with_citations

这里把它们实现为对 Retriever / SQLiteStore / MemoryStore 的薄封装。
当前 Agent 主流程（agent.py）以「固定编排」方式调用这些工具，而不依赖
LLM 的 function-calling，以保证在任意模型/离线场景下都稳定可用。
若将来要接 function-calling，可直接复用这里的函数与 TOOL_SPECS。
"""
from __future__ import annotations

from typing import Any, Optional


class KBTools:
    def __init__(self, retriever, store, memory_mgr):
        self.retriever = retriever
        self.store = store
        self.memory_mgr = memory_mgr

    # --- 检索类 ---------------------------------------------------------- #
    def search_kb(self, query: str, resolved_query: Optional[str] = None):
        """混合检索，返回 RetrievalResult（含 context / citations / trace）。"""
        return self.retriever.retrieve(query, resolved_query)

    def search_graph(self, node_id: str,
                     relations: Optional[list[str]] = None,
                     limit: int = 20) -> list[dict[str, Any]]:
        """按图关系查邻居（如 NPC 的 loves_gift 边）。"""
        try:
            return self.store.neighbors(node_id, relations, limit)
        except Exception:  # noqa: BLE001
            return []

    def lookup_entity(self, name: str) -> list[dict[str, Any]]:
        """按实体名取其 entity_card / 相关 chunk。"""
        try:
            return self.store.chunks_by_name(name)
        except Exception:  # noqa: BLE001
            return []

    # --- 记忆类 ---------------------------------------------------------- #
    def read_memory(self, conv_id: str):
        return self.memory_mgr.get(conv_id)

    def update_memory(self, mem, analysis, turn) -> None:
        self.memory_mgr.update_after_turn(mem, analysis, turn)


# OpenAI function-calling 规格（预留，主流程暂不强依赖）
TOOL_SPECS: list[dict[str, Any]] = [
    {"type": "function", "function": {
        "name": "search_kb",
        "description": "在游戏 Wiki 知识库中做混合检索，返回相关上下文与引用。",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "检索问题"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "search_graph",
        "description": "按图关系查询实体邻居，如某 NPC 喜爱的礼物。",
        "parameters": {"type": "object", "properties": {
            "node_id": {"type": "string"},
            "relations": {"type": "array", "items": {"type": "string"}}},
            "required": ["node_id"]}}},
    {"type": "function", "function": {
        "name": "lookup_entity",
        "description": "按实体名查其汇总卡片与相关片段。",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string"}}, "required": ["name"]}}},
]
