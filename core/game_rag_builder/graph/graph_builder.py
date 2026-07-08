"""图谱构建器。

聚合各类节点（Page / Section / Table / Entity）与关系规则产出的边，
去重后输出 graph_nodes.jsonl / graph_edges.jsonl。
"""
from __future__ import annotations

from ..schema import (Entity, GraphEdge, GraphNode, PageParsed, Section,
                      TableData)
from . import relation_rules as rr


class GraphBuilder:
    def __init__(self):
        self._nodes: dict[str, GraphNode] = {}
        self._edges: dict[str, GraphEdge] = {}

    def _add_node(self, node_id: str, node_type: str, name: str, **props):
        if node_id not in self._nodes:
            self._nodes[node_id] = GraphNode(
                node_id=node_id, node_type=node_type, name=name, props=props)

    def add_page(self, parsed: PageParsed, sections: list[Section],
                 tables: list[TableData]) -> None:
        pid = rr.node_id(parsed.title)
        self._add_node(pid, "Page", parsed.title, url=parsed.url)
        for s in sections:
            self._add_node(s.section_id, "Section", s.heading, page=parsed.title)
        for t in tables:
            self._add_node(t.table_id, "Table", t.caption or t.section,
                           page=parsed.title)

        for fn in (rr.rules_from_links, rr.rules_from_sections,
                   rr.rules_from_infobox):
            for e in fn(parsed) if fn is not rr.rules_from_sections \
                    else fn(parsed, sections):
                self._add_edge(e)
        for e in rr.rules_from_tables(parsed, tables):
            self._add_edge(e)

    def add_entities(self, entities: list[Entity]) -> None:
        for ent in entities:
            nid = rr.node_id(ent.name)
            self._add_node(nid, ent.entity_type, ent.name,
                           entity_id=ent.entity_id)
            for alias in ent.aliases:
                aid = rr.node_id(alias)
                self._add_node(aid, "Alias", alias)
                self._add_edge(GraphEdge(
                    edge_id=f"alias:{alias}->{ent.name}",
                    src=aid, dst=nid, relation="ENTITY_ALIAS_OF",
                    evidence={"entity": ent.name}))

    def _add_edge(self, edge: GraphEdge) -> None:
        cur = self._edges.get(edge.edge_id)
        if cur is None:
            self._edges[edge.edge_id] = edge
        else:                       # 同关系重复出现 -> 增强权重
            cur.weight = min(cur.weight + edge.weight, 5.0)

    def finalize(self) -> tuple[list[GraphNode], list[GraphEdge]]:
        # 为所有边端点补桩节点：关系规则可能指向尚未建节点的实体
        # （如礼物表里的礼物名未被登记为实体）。若缺节点，neighbors 的
        # JOIN 会丢掉这些边，导致图检索/多轮桥接失效。
        for e in self._edges.values():
            for nid in (e.src, e.dst):
                if nid not in self._nodes:
                    # 从 node_id 反解名字：形如 "node:紫水晶#abcd1234"
                    name = nid.split(":", 1)[-1].split("#", 1)[0]
                    self._add_node(nid, "Ref", name)
        return list(self._nodes.values()), list(self._edges.values())
