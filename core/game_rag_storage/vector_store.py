"""向量存储适配层。

store = auto 时优先 Chroma；不可用则回退到 numpy/纯 Python 余弦相似度
本地存储。两种实现接口一致，对上层检索透明。

余弦相似度：

    sim(q, d) = (q · d) / (||q|| * ||d||)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional


class BaseVectorStore:
    def add(self, ids: list[str], vectors: list[list[float]],
            metadatas: list[dict[str, Any]]) -> None:
        raise NotImplementedError

    def query(self, vector: list[float], top_k: int = 30
              ) -> list[dict[str, Any]]:
        raise NotImplementedError

    def count(self) -> int:
        raise NotImplementedError


class ChromaVectorStore(BaseVectorStore):
    def __init__(self, persist_dir: str, collection: str = "chunks"):
        import chromadb
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.col = self.client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"})

    def add(self, ids, vectors, metadatas) -> None:
        # documents 用 metadata 里的 text，便于直接取回
        docs = [m.get("text", "") for m in metadatas]
        self.col.add(ids=ids, embeddings=vectors,
                     metadatas=metadatas, documents=docs)

    def query(self, vector, top_k=30) -> list[dict[str, Any]]:
        res = self.col.query(query_embeddings=[vector], n_results=top_k)
        hits: list[dict[str, Any]] = []
        ids = res.get("ids", [[]])[0]
        dists = res.get("distances", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        for i, cid in enumerate(ids):
            sim = 1.0 - float(dists[i])      # cosine distance -> similarity
            hits.append({"chunk_id": cid, "score": sim, **(metas[i] or {})})
        return hits

    def count(self) -> int:
        return self.col.count()

    def expected_dim(self) -> Optional[int]:
        """返回集合内已存向量的维度（无数据则 None）。

        用于启动期自检：与当前嵌入模型维度比对，提前发现「索引维度与
        运行时嵌入模型不一致」的问题（需求 2）。
        """
        try:
            got = self.col.get(limit=1, include=["embeddings"])
            embs = got.get("embeddings") or []
            if embs and embs[0] is not None:
                return len(embs[0])
        except Exception:  # noqa: BLE001
            return None
        return None


class NumpyVectorStore(BaseVectorStore):
    """纯本地向量库：向量落盘二进制 float32，元数据落盘 JSONL。

    构建时只追加写入，不在内存中累积全量向量，避免 78k 条 1024 维 OOM。
    查询时用 np.memmap 或分块加载做余弦相似度。
    """

    def __init__(self, persist_dir: str):
        self.dir = Path(persist_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.vec_path = self.dir / "vectors.bin"     # N×dim float32 裸二进制
        self.ids_path = self.dir / "ids.jsonl"        # chunk_id 每行一个 JSON
        self.meta_path = self.dir / "meta.jsonl"      # 元数据每行一个 JSON 对象
        self._dim: Optional[int] = None
        self._count: Optional[int] = None
        # 只在查询时按需加载，add 时只追加不缓存
        self._ids_cache: list[str] = []
        self._meta_cache: list[dict] = []
        self._cache_loaded: bool = False

    # ------------------------------------------------------------------ #
    # add / build 路径：纯追加，不缓存
    # ------------------------------------------------------------------ #
    def add(self, ids, vectors, metadatas) -> None:
        import numpy as np
        arr = np.asarray(vectors, dtype=np.float32)
        with self.vec_path.open("ab") as vf, \
             self.ids_path.open("a", encoding="utf-8") as idf, \
             self.meta_path.open("a", encoding="utf-8") as mf:
            vf.write(arr.tobytes())
            for cid, meta in zip(ids, metadatas):
                idf.write(json.dumps(cid, ensure_ascii=False) + "\n")
                mf.write(json.dumps(meta, ensure_ascii=False) + "\n")
        # 更新缓存元信息
        self._dim = len(vectors[0]) if vectors else self._dim
        if self._count is not None:
            self._count += len(ids)
        # 查询缓存标记为过期
        self._cache_loaded = False

    # ------------------------------------------------------------------ #
    # query 路径：延迟加载元数据 + memmap 向量
    # ------------------------------------------------------------------ #
    def _ensure_meta_cache(self) -> None:
        if self._cache_loaded:
            return
        self._ids_cache = []
        self._meta_cache = []
        if self.ids_path.exists():
            with self.ids_path.open(encoding="utf-8") as f:
                self._ids_cache = [line.strip() for line in f if line.strip()]
        if self.meta_path.exists():
            with self.meta_path.open(encoding="utf-8") as f:
                self._meta_cache = [json.loads(line) for line in f if line.strip()]
        self._cache_loaded = True

    def query(self, vector, top_k=30) -> list[dict[str, Any]]:
        import numpy as np
        vec_path = self.vec_path
        if not vec_path.exists() or vec_path.stat().st_size == 0:
            return []
        # 从二进制文件计算维度
        file_size = vec_path.stat().st_size
        if self._dim is None:
            # 无法计算维度时，尝试从第一段推断
            n = self.count()
            if n == 0:
                return []
            self._dim = file_size // (4 * n)
        dim = self._dim
        n_vecs = file_size // (4 * dim)
        if n_vecs == 0:
            return []
        # 用 memmap 只读映射，不占内存
        mat = np.memmap(vec_path, dtype=np.float32, mode="r", shape=(n_vecs, dim))
        q = np.asarray(vector, dtype=np.float32)
        denom = np.linalg.norm(mat, axis=1) * (np.linalg.norm(q) or 1.0)
        np.maximum(denom, 1e-10, out=denom)
        sims = mat @ q / denom
        idx = np.argsort(-np.asarray(sims))[:top_k]
        # 按需加载元数据
        self._ensure_meta_cache()
        ids_list = self._ids_cache if len(self._ids_cache) == n_vecs else []
        meta_list = self._meta_cache if len(self._meta_cache) == n_vecs else []
        out = []
        for i in idx:
            cid = ids_list[i] if ids_list else f"vec_{i}"
            meta = meta_list[i] if meta_list else {}
            out.append({"chunk_id": cid, "score": float(sims[i]), **meta})
        return out

    def count(self) -> int:
        if self._count is not None:
            return self._count
        if self.ids_path.exists():
            n = sum(1 for _ in self.ids_path.open(encoding="utf-8") if _.strip())
            self._count = n
            return n
        n = 0
        if self.vec_path.exists():
            # fallback: 从二进制文件大小推断
            sz = self.vec_path.stat().st_size
            if self._dim:
                n = sz // (4 * self._dim)
        return n

    def expected_dim(self) -> Optional[int]:
        if self._dim:
            return self._dim
        if self.vec_path.exists() and self.vec_path.stat().st_size > 0:
            n = self.count()
            if n > 0:
                self._dim = self.vec_path.stat().st_size // (4 * n)
                return self._dim
        return None


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def build_vector_store(store: str, persist_dir: str) -> BaseVectorStore:
    if store in ("auto", "chroma"):
        try:
            return ChromaVectorStore(persist_dir)
        except Exception:  # noqa: BLE001
            if store == "chroma":
                raise
    return NumpyVectorStore(persist_dir)
