"""就地重建向量索引（修复「索引维度与嵌入模型不一致」的根因）。

支持分片重建：用 --start / --limit 指定范围，--append 追加模式，
用于 CPU 分片调度器（rebuild_vector_index_cpu_sharded.py）的子进程调用。

用法（单次全量重建）：
  python scripts/rebuild_vector_index.py data/kb/stardew_zh

用法（分片）：
  python scripts/rebuild_vector_index.py data/kb/stardew_zh \\
      --start 0 --limit 2000 --append --device cpu --max-seq-length 512
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

from game_rag_embeddings.embedder import build_embedder          # noqa: E402
from game_rag_storage.vector_store import build_vector_store     # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="就地重建向量索引")
    ap.add_argument("kb_dir")
    ap.add_argument("--backend", default=None,
                    help="嵌入后端：auto / sentence_transformers / openai / hash")
    ap.add_argument("--model", default=None, help="嵌入模型名（覆盖 manifest）")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--store", default="auto", help="auto / chroma / numpy")
    # 分片参数
    ap.add_argument("--start", type=int, default=0,
                    help="起始行号（从 0 开始）")
    ap.add_argument("--limit", type=int, default=None,
                    help="最多处理 chunk 数（默认全部）")
    ap.add_argument("--append", action="store_true",
                    help="追加模式，不清理已有向量目录")
    # 模型参数
    ap.add_argument("--device", default=None,
                    help="cpu / cuda；CPU 分片建议传 cpu")
    ap.add_argument("--max-seq-length", type=int, default=None,
                    help="限制模型输入序列长度（如 512）")
    args = ap.parse_args()

    kb = Path(args.kb_dir)
    chunks = kb / "chunks.jsonl"
    if not chunks.exists():
        print(f"❌ 未找到 {chunks}，无法重建（需要已构建过知识库）。")
        return 1

    man_path = kb / "manifest.json"
    manifest = {}
    if man_path.exists():
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
    model = args.model or manifest.get("embedding_model", "BAAI/bge-m3")
    backend = args.backend or "auto"

    print(f"▶ 重建向量索引：{kb}")
    print(f"  嵌入后端={backend}  模型={model}")
    embedder = build_embedder(
        backend, model, args.batch_size,
        device=args.device, max_seq_length=args.max_seq_length)
    dim = getattr(embedder, "dim", "?")
    backend_used = type(embedder).__name__
    print(f"  实际后端={backend_used}  维度={dim}")
    if hasattr(embedder, "device"):
        print(f"  设备={embedder.device}")
    if hasattr(embedder, "max_seq_length") and embedder.max_seq_length:
        print(f"  max_seq_length={embedder.max_seq_length}")

    # 向量目录：append 模式不清除，否则先删再建
    vec_dir = kb / "indexes" / "vector"
    if args.append:
        vec_dir.mkdir(parents=True, exist_ok=True)
        print(f"  追加模式，已有文件将保留")
    else:
        if vec_dir.exists():
            shutil.rmtree(vec_dir)
            print(f"  已清空旧索引目录：{vec_dir}")
        vec_dir.mkdir(parents=True, exist_ok=True)

    vstore = build_vector_store(args.store, str(vec_dir))

    # 分片范围
    end = None if args.limit is None else args.start + args.limit
    print(f"  处理范围：start={args.start} limit={args.limit or 'all'}")

    import time as _time
    _t0 = _time.time()
    bi, bt, bm, n = [], [], [], 0

    for idx, line in enumerate(open(chunks, encoding="utf-8")):
        if not line.strip():
            continue
        if idx < args.start:
            continue
        if end is not None and idx >= end:
            break

        ch = json.loads(line)
        bi.append(ch["chunk_id"]); bt.append(ch["text"])
        bm.append({"text": ch["text"], "type": ch["type"],
                   "title": ch["title"], "section": ch.get("section", ""),
                   "source_url": ch.get("source_url", ""),
                   "name": ch.get("name", "")})
        if len(bi) >= args.batch_size:
            vstore.add(bi, embedder.embed(bt), bm)
            n += len(bi); bi, bt, bm = [], [], []
            print(f"\r  start={args.start} done={n}", end="", flush=True)

    if bi:
        vstore.add(bi, embedder.embed(bt), bm)
        n += len(bi)

    elapsed = _time.time() - _t0
    print(f"\n  分片完成：start={args.start}, count={n}, 用时={elapsed:.1f}s")

    # 回写 manifest（仅在非追加、非分片模式下）
    if manifest and not args.append and args.start == 0:
        manifest["embedding_dim"] = dim if isinstance(dim, int) else 0
        manifest["embedding_backend_used"] = backend_used
        manifest["embedding_model"] = model
        if hasattr(embedder, "device"):
            manifest["embedding_device"] = embedder.device
        if hasattr(embedder, "max_seq_length") and embedder.max_seq_length:
            manifest["embedding_max_seq_length"] = embedder.max_seq_length
        if manifest.get("embedding_model") in ("auto", None, ""):
            raise RuntimeError("manifest 不能写 embedding_model=auto")
        man_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
