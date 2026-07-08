"""重排器。

优先使用 cross-encoder（BAAI/bge-reranker-v2-m3）对 query-chunk 对
精排；模型不可用时回退到词重叠 + 类型先验的轻量打分，保证可运行。
"""
from __future__ import annotations

import logging
import os
from typing import Optional

from .search_strategies import Candidate

logger = logging.getLogger("game_rag.reranker")

# 进程级 CrossEncoder 单例：同一模型只加载一次（预加载线程 + 首个请求并发安全）
_CROSS_ENCODER_CACHE: dict[str, object] = {}


def _load_cross_encoder(model_name: str):
    if model_name in _CROSS_ENCODER_CACHE:
        logger.info("复用已加载重排模型 %s", model_name)
        return _CROSS_ENCODER_CACHE[model_name]
    from sentence_transformers import CrossEncoder
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    local_path = Reranker._resolve_local_path(model_name)
    logger.info("加载重排模型 %s（device=%s, source=%s）", model_name, device,
                "local" if local_path else "hub/name")
    model = CrossEncoder(local_path or model_name, device=device)
    _CROSS_ENCODER_CACHE[model_name] = model
    return model


class Reranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3",
                 enabled: bool = True):
        self.enabled = enabled
        self.model = None
        if enabled:
            try:
                self.model = _load_cross_encoder(model_name)
            except Exception as e:  # noqa: BLE001
                logger.warning("重排模型加载失败，回退词重叠打分：%s", e)
                self.model = None

    def rerank(self, query: str, candidates: list[Candidate], top_k: int
               ) -> list[Candidate]:
        if not candidates:
            return []
        if self.model is not None:
            pairs = [(query, c.text) for c in candidates]
            scores = self.model.predict(pairs)
            for c, s in zip(candidates, scores):
                c.score = float(s)
        else:
            self._lexical_rerank(query, candidates)
        candidates.sort(key=lambda x: x.score, reverse=True)
        return candidates[:top_k]

    @staticmethod
    def _resolve_local_path(model_name: str) -> str | None:
        """检查本地缓存目录是否已有模型，有则返回本地快照路径。"""
        from pathlib import Path
        cache_root = os.environ.get("HF_HOME") or os.environ.get(
            "SENTENCE_TRANSFORMERS_HOME")
        if not cache_root:
            return None
        model_dir = Path(cache_root) / f"models--{model_name.replace('/', '--')}"
        refs_file = model_dir / "refs" / "main"
        if refs_file.exists():
            snapshot_hash = refs_file.read_text(encoding="utf-8").strip()
            snapshot_dir = model_dir / "snapshots" / snapshot_hash
            if snapshot_dir.exists():
                return str(snapshot_dir)
        return None

    @staticmethod
    def _lexical_rerank(query: str, candidates: list[Candidate]) -> None:
        from game_rag_storage.sqlite_store import tokenize_zh
        q_toks = set(tokenize_zh(query).split())
        type_prior = {"entity_card": 0.15, "table_row": 0.1, "section": 0.0}
        for c in candidates:
            c_toks = set(tokenize_zh(c.text).split())
            overlap = len(q_toks & c_toks) / (len(q_toks) or 1)
            # 融合原 RRF 分（归一到较小量级）+ 词重叠 + 类型先验
            c.score = overlap + type_prior.get(c.ctype, 0.0) + min(c.score, 0.5)
