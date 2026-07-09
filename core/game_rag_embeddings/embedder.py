"""可插拔嵌入后端。

backend = auto 时按以下优先级选择：
  sentence_transformers (BAAI/bge-m3) > openai 兼容 API > hash 回退。
hash 回退是确定性的，保证在无 GPU / 无网络 / 未下载模型的环境下，
整个检索管线仍能跑通（仅语义质量下降），便于开发与 CI。
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import sys
from pathlib import Path
from typing import Optional

logger = logging.getLogger("game_rag.embedder")

# 从 .env 补入 GAME_RAG_MODELS_DIR（如果 os.environ 没有的话）
for _p in [Path.cwd() / ".env", Path(__file__).resolve().parent.parent.parent / ".env"]:
    if _p.exists():
        for _line in _p.read_text(encoding="utf-8").splitlines():
            _line = _line.strip()
            if _line.startswith("GAME_RAG_MODELS_DIR=") and not os.environ.get("GAME_RAG_MODELS_DIR"):
                _val = _line.split("=", 1)[1].strip().strip("\"'")
                if _val:
                    os.environ["GAME_RAG_MODELS_DIR"] = _val
                    break

# 模型缓存目录：默认尊重环境已有设置；仅当用户通过 GAME_RAG_MODELS_DIR
# 指定本地缓存时才覆盖（跨平台，不再硬编码 Windows 的 D:\models）。
_MODELS_DIR = os.environ.get("GAME_RAG_MODELS_DIR")
if _MODELS_DIR:
    os.environ.setdefault("HF_HOME", _MODELS_DIR)
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", _MODELS_DIR)
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", _MODELS_DIR)
    # 有本地缓存时强制离线，避免无网络环境下的联网重试拖慢加载
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")


class BaseEmbedder:
    dim: int = 256

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]


# 真实默认模型：当上游传入 "auto"/"" /None 时使用，避免把占位符
# 当成模型名传给 SentenceTransformer（会初始化一个全新未训练模型，既慢又无效）。
DEFAULT_ST_MODEL = "BAAI/bge-m3"


def _normalize_model_name(model_name: Optional[str]) -> str:
    """把占位符规整为真实模型名。"""
    if not model_name or model_name.strip().lower() in {"auto", "default", "none"}:
        return DEFAULT_ST_MODEL
    return model_name


class SentenceTransformerEmbedder(BaseEmbedder):
    def __init__(self, model_name: str = DEFAULT_ST_MODEL, batch_size: int = 64,
                 device: str | None = None,
                 max_seq_length: int | None = None):
        from sentence_transformers import SentenceTransformer  # 延迟导入
        model_name = _normalize_model_name(model_name)
        # 支持外部指定 device（如 CPU 分片方案传入 "cpu"），否则自动探测
        if device is None:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        # 如果本地缓存目录已有模型，直接用本地路径加载，避免联网重试
        local_path = self._resolve_local_path(model_name)
        logger.info("加载嵌入模型 %s（device=%s, source=%s）", model_name,
                    device, "local" if local_path else "hub/name")
        self.model = SentenceTransformer(local_path or model_name, device=device)
        # 限制序列长度降低 CPU/内存压力（chunk 平均 130 字，512 token 足够）
        if max_seq_length is not None:
            self.model.max_seq_length = max_seq_length
        self.max_seq_length = getattr(self.model, "max_seq_length", None)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.batch_size = batch_size
        logger.info("嵌入模型就绪：dim=%d device=%s max_seq_length=%s",
                     self.dim, device, self.max_seq_length)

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

    def embed(self, texts: list[str]) -> list[list[float]]:
        import numpy as np
        vecs = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True,
            show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32).tolist()


class OpenAIEmbedder(BaseEmbedder):
    def __init__(self, model_name: str = "text-embedding-3-small",
                 api_key: Optional[str] = None, base_url: Optional[str] = None):
        from openai import OpenAI
        self.client = OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            base_url=base_url or os.getenv("OPENAI_BASE_URL"))
        self.model_name = model_name
        self.dim = 1536

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self.client.embeddings.create(model=self.model_name, input=texts)
        return [d.embedding for d in resp.data]


class HashEmbedder(BaseEmbedder):
    """确定性 hashing-trick 嵌入：把 token 哈希到固定维度并 L2 归一化。

    不是语义模型，但能让向量检索管线在离线环境完整运行与测试。
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        from game_rag_storage.sqlite_store import tokenize_zh
        out: list[list[float]] = []
        for t in texts:
            vec = [0.0] * self.dim
            for tok in tokenize_zh(t).split():
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
                vec[h % self.dim] += 1.0
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            out.append([x / norm for x in vec])
        return out


_EMBEDDER_CACHE: dict[tuple, "BaseEmbedder"] = {}


def build_embedder(backend: str = "auto", model_name: str = DEFAULT_ST_MODEL,
                   batch_size: int = 64, api_key: Optional[str] = None,
                   base_url: Optional[str] = None,
                   device: Optional[str] = None,
                   max_seq_length: Optional[int] = None) -> BaseEmbedder:
    """构建嵌入器；同一 (backend, model) 在进程内只加载一次（单例缓存），
    避免预加载线程与首个请求并发时重复加载模型。"""
    model_name = _normalize_model_name(model_name)
    cache_key = (backend, model_name)
    cached = _EMBEDDER_CACHE.get(cache_key)
    if cached is not None:
        logger.info("复用已加载嵌入器（%s, %s）", backend, model_name)
        return cached

    order = [backend] if backend != "auto" else \
        ["sentence_transformers", "openai", "hash"]
    emb: Optional[BaseEmbedder] = None
    for b in order:
        try:
            if b == "sentence_transformers":
                emb = SentenceTransformerEmbedder(
                    model_name, batch_size, device=device,
                    max_seq_length=max_seq_length)
            elif b == "openai":
                if not (api_key or os.getenv("OPENAI_API_KEY")):
                    continue
                emb = OpenAIEmbedder(api_key=api_key, base_url=base_url)
            elif b == "hash":
                emb = HashEmbedder()
            if emb is not None:
                break
        except Exception as e:  # noqa: BLE001
            logger.warning("嵌入后端 %s 加载失败，尝试下一个：%s", b, e)
            continue
    if emb is None:
        emb = HashEmbedder()
    _EMBEDDER_CACHE[cache_key] = emb
    return emb
