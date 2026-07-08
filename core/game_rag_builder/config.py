"""配置加载与配置哈希。

所有构建参数来自 YAML；加载后会计算 config_hash（用于 manifest），
保证「同一配置 + 同一 snapshot + 同一 builder 版本 = 一致结果」。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

BUILDER_VERSION = "0.2.0"


@dataclass
class ProjectCfg:
    id: str = "stardew_zh"
    name: str = "Stardew Valley Wiki 中文"
    language: str = "zh"
    domain: str = "game_wiki"
    # 游戏中文名：用于澄清追问/agent 提示词，约束模型只在本游戏范围内作答，
    # 避免反问时串到其它游戏（如动森/魔兽）。
    game_name: str = "星露谷物语"


@dataclass
class SourceCfg:
    type: str = "mediawiki"
    # 数据源：官方星露谷中文维基。
    base_url: str = "https://zh.stardewvalleywiki.com"
    entry_page: str = "Stardew Valley Wiki" # 站点主页（link-crawl 种子）
    api_endpoint: str = "/mediawiki/api.php" # 官方 Wiki API 路径


@dataclass
class DiscoveryCfg:
    mode: str = "full"
    use_allpages: bool = True
    use_categorymembers: bool = True
    use_internal_links: bool = True
    seed_categories: list[str] = field(default_factory=list)
    namespaces_include: list[int] = field(default_factory=lambda: [0])
    exclude_title_patterns: list[str] = field(default_factory=lambda: [
        r"^用户:", r"^用户讨论:", r"^讨论:", r"^文件:", r"^File:",
        r"^模板:", r"^Template:", r"^分类:", r"^Category:",
        r"^帮助:", r"^Help:", r"^特殊:", r"^Special:", r"^MediaWiki:",
    ])
    max_link_crawl_depth: int = 2
    max_pages: int = 0          # 0 = 不限（全量）。开发期可设小值


@dataclass
class FetchCfg:
    save_html: bool = True
    save_wikitext: bool = True
    save_revision: bool = True
    delay_seconds: float = 1.0
    user_agent: str = "GameWikiRAG/0.2 (contact@example.com)"
    maxlag: int = 5
    batch_size: int = 20
    timeout: int = 30
    max_retries: int = 3


@dataclass
class ParseCfg:
    keep_sections: bool = True
    keep_tables: bool = True
    keep_infobox: bool = True
    keep_links: bool = True


@dataclass
class GraphCfg:
    enabled: bool = True
    store: str = "sqlite"


@dataclass
class ChunkCfg:
    strategies: list[str] = field(
        default_factory=lambda: ["section", "table_row", "entity_card"])
    max_tokens: int = 450
    overlap_tokens: int = 80
    min_chars: int = 20


@dataclass
class VectorIndexCfg:
    enabled: bool = True
    store: str = "auto"        # auto / chroma / numpy
    embedding_model: str = "BAAI/bge-m3"
    embedding_backend: str = "auto"   # auto / sentence_transformers / openai / hash
    batch_size: int = 64


@dataclass
class IndexCfg:
    vector: VectorIndexCfg = field(default_factory=VectorIndexCfg)
    fulltext_enabled: bool = True
    graph_enabled: bool = True


@dataclass
class MemoryCfg:
    store: str = "local_json"
    isolate_by_conversation: bool = True
    active_entity_decay: float = 0.85    # 每轮实体置信度衰减
    max_active_entities: int = 6


@dataclass
class RetrievalCfg:
    top_k_dense: int = 30
    top_k_fts: int = 30
    top_k_graph: int = 20
    top_k_table: int = 20
    rrf_k: int = 60
    final_top_k: int = 8
    rerank_enabled: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    context_token_budget: int = 3000


@dataclass
class AppConfig:
    project: ProjectCfg = field(default_factory=ProjectCfg)
    source: SourceCfg = field(default_factory=SourceCfg)
    discovery: DiscoveryCfg = field(default_factory=DiscoveryCfg)
    fetch: FetchCfg = field(default_factory=FetchCfg)
    parse: ParseCfg = field(default_factory=ParseCfg)
    graph: GraphCfg = field(default_factory=GraphCfg)
    chunk: ChunkCfg = field(default_factory=ChunkCfg)
    index: IndexCfg = field(default_factory=IndexCfg)
    memory: MemoryCfg = field(default_factory=MemoryCfg)
    retrieval: RetrievalCfg = field(default_factory=RetrievalCfg)
    output_dir: str = "data/kb/stardew_zh"

    # --------------------------- 加载 / 序列化 --------------------------- #
    @classmethod
    def from_yaml(cls, path: str | Path) -> "AppConfig":
        if yaml is None:
            raise RuntimeError("需要安装 pyyaml：pip install pyyaml")
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AppConfig":
        cfg = cls()
        cfg.project = _merge(ProjectCfg(), raw.get("project", {}))
        cfg.source = _merge(SourceCfg(), raw.get("source", {}))

        disc = dict(raw.get("discovery", {}) or {})
        ns = disc.pop("namespaces", None)
        cfg.discovery = _merge(DiscoveryCfg(), disc)
        if ns and isinstance(ns, dict) and "include" in ns:
            cfg.discovery.namespaces_include = ns["include"]

        cfg.fetch = _merge(FetchCfg(), raw.get("fetch", {}))
        cfg.parse = _merge(ParseCfg(), raw.get("parse", {}))
        cfg.graph = _merge(GraphCfg(), raw.get("graph", {}))
        cfg.chunk = _merge(ChunkCfg(), raw.get("chunk", {}))
        cfg.memory = _merge(MemoryCfg(), raw.get("memory", {}))
        cfg.retrieval = _merge(RetrievalCfg(), raw.get("retrieval", {}))

        idx = raw.get("index", {}) or {}
        vec = idx.get("vector", {}) or {}
        cfg.index = IndexCfg(
            vector=_merge(VectorIndexCfg(), vec),
            fulltext_enabled=(idx.get("fulltext", {}) or {}).get("enabled", True),
            graph_enabled=(idx.get("graph", {}) or {}).get("enabled", True),
        )
        out = raw.get("output", {}) or {}
        cfg.output_dir = out.get("dir", cfg.output_dir)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return {
            "project": dataclasses.asdict(self.project),
            "source": dataclasses.asdict(self.source),
            "discovery": dataclasses.asdict(self.discovery),
            "fetch": dataclasses.asdict(self.fetch),
            "parse": dataclasses.asdict(self.parse),
            "graph": dataclasses.asdict(self.graph),
            "chunk": dataclasses.asdict(self.chunk),
            "index": {
                "vector": dataclasses.asdict(self.index.vector),
                "fulltext": {"enabled": self.index.fulltext_enabled},
                "graph": {"enabled": self.index.graph_enabled},
            },
            "memory": dataclasses.asdict(self.memory),
            "retrieval": dataclasses.asdict(self.retrieval),
            "output": {"dir": self.output_dir},
        }

    def config_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def snapshot_yaml(self) -> str:
        if yaml is None:
            return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)
        return yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False)

    @property
    def kb_dir(self) -> Path:
        return Path(self.output_dir)


def _merge(obj, overrides: dict[str, Any]):
    """把 dict 覆盖到 dataclass 实例上，忽略未知字段。"""
    if not overrides:
        return obj
    valid = {f.name for f in dataclasses.fields(obj)}
    for k, v in overrides.items():
        if k in valid:
            setattr(obj, k, v)
    return obj
