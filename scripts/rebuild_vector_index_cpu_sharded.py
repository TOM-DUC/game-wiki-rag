"""CPU 分片重建 bge-m3 向量索引。

把 77k+ chunk 分成 2000 条一片，每片一个独立子进程。
每个子进程启动前禁用 CUDA，跑完资源完全释放，失败可从断点续跑。

用法 — 首次重建：
  python scripts/rebuild_vector_index_cpu_sharded.py data/kb/stardew_zh

用法 — 失败后续跑：
  python scripts/rebuild_vector_index_cpu_sharded.py data/kb/stardew_zh --resume
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def count_chunks(chunks_path: Path) -> int:
    with chunks_path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main() -> int:
    ap = argparse.ArgumentParser(description="CPU 分片重建 bge-m3 向量索引")
    ap.add_argument("kb_dir")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--store", default="numpy")
    ap.add_argument("--backend", default="sentence_transformers")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--shard-size", type=int, default=2000)
    ap.add_argument("--max-seq-length", type=int, default=512)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()

    kb = Path(args.kb_dir)
    chunks = kb / "chunks.jsonl"
    if not chunks.exists():
        print(f"❌ 未找到 {chunks}")
        return 1

    total = count_chunks(chunks)
    print(f"▶ CPU 分片重建 bge-m3 向量索引")
    print(f"  KB: {kb}")
    print(f"  chunks: {total}")
    print(f"  model: {args.model}")
    print(f"  batch_size: {args.batch_size}")
    print(f"  shard_size: {args.shard_size}")
    print(f"  max_seq_length: {args.max_seq_length}")
    print(f"  threads: {args.threads}")

    vec_dir = kb / "indexes" / "vector"
    progress_path = kb / "indexes" / "vector_rebuild_cpu_progress.json"

    if not args.resume:
        if vec_dir.exists():
            shutil.rmtree(vec_dir)
        vec_dir.mkdir(parents=True, exist_ok=True)
        if progress_path.exists():
            progress_path.unlink()
        next_start = 0
    else:
        if progress_path.exists():
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            next_start = int(progress.get("next_start", 0))
            print(f"  续跑模式：从 start={next_start} 继续")
        else:
            next_start = 0
        vec_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    # 关键：子进程 CUDA 不可见
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    # 限制 tokenizer / BLAS / OpenMP 线程数
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["OMP_NUM_THREADS"] = str(args.threads)
    env["MKL_NUM_THREADS"] = str(args.threads)
    env["OPENBLAS_NUM_THREADS"] = str(args.threads)
    env["NUMEXPR_NUM_THREADS"] = str(args.threads)
    # embedder 通过环境变量读参数
    env["EMBED_DEVICE"] = "cpu"
    env["EMBED_MAX_SEQ_LENGTH"] = str(args.max_seq_length)

    start = next_start
    while start < total:
        limit = min(args.shard_size, total - start)
        append = start > 0 or args.resume

        cmd = [
            args.python,
            str(Path(__file__).resolve().parent / "rebuild_vector_index.py"),
            str(kb),
            "--store", args.store,
            "--backend", args.backend,
            "--model", args.model,
            "--batch-size", str(args.batch_size),
            "--device", "cpu",
            "--max-seq-length", str(args.max_seq_length),
            "--start", str(start),
            "--limit", str(limit),
        ]
        if append:
            cmd.append("--append")

        print(f"\n▶ shard: start={start}, limit={limit}")
        print("  " + " ".join(cmd))
        sys.stdout.flush()

        ret = subprocess.run(env=env, args=cmd)

        if ret.returncode != 0:
            progress_path.write_text(
                json.dumps({
                    "status": "failed",
                    "failed_start": start,
                    "next_start": start,
                    "total": total,
                    "model": args.model,
                    "batch_size": args.batch_size,
                    "shard_size": args.shard_size,
                    "max_seq_length": args.max_seq_length,
                }, ensure_ascii=False, indent=2),
                encoding="utf-8")
            print(f"❌ shard 失败：start={start}。修复后用 --resume 继续。")
            return ret.returncode

        start += limit
        pct = start * 100 // total
        print(f"  进度：{pct}%（{start}/{total}）")
        progress_path.write_text(
            json.dumps({
                "status": "running",
                "next_start": start,
                "total": total,
                "model": args.model,
                "batch_size": args.batch_size,
                "shard_size": args.shard_size,
                "max_seq_length": args.max_seq_length,
            }, ensure_ascii=False, indent=2),
            encoding="utf-8")

    progress_path.write_text(
        json.dumps({
            "status": "done",
            "next_start": total,
            "total": total,
            "model": args.model,
            "batch_size": args.batch_size,
            "shard_size": args.shard_size,
            "max_seq_length": args.max_seq_length,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8")

    print(f"\n✅ 全部分片完成")
    print(f"  total={total}")
    print(f"  vector_dir={vec_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
