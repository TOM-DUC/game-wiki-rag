"""命令行入口：game-rag build / inspect / search / demo。

  game-rag build   --config configs/stardew_zh.yaml     全量构建知识库
  game-rag inspect --kb data/kb/stardew_zh              查看统计 / manifest
  game-rag search  --kb data/kb/stardew_zh "问题"        测试检索
  game-rag demo    --kb data/kb/stardew_zh              启动 Gradio 两个 Tab
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path




def cmd_build(args) -> int:
    from game_rag_builder.config import AppConfig
    from game_rag_builder.pipeline import BuildPipeline

    cfg = AppConfig.from_yaml(args.config)
    pipe = BuildPipeline(cfg)
    report = pipe.run(reparse_only=args.reparse_only)
    print("构建完成。manifest 摘要：")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_inspect(args) -> int:
    kb = Path(args.kb)
    man = kb / "manifest.json"
    if man.exists():
        print("=== manifest.json ===")
        print(man.read_text(encoding="utf-8"))
    else:
        print(f"未找到 {man}")
    try:
        from game_rag_storage.sqlite_store import SQLiteStore
        store = SQLiteStore(kb / "indexes" / "sqlite" / "kb.sqlite")
        print("\n=== storage counts ===")
        print(json.dumps(store.counts(), ensure_ascii=False, indent=2))
    except Exception as e:  # noqa: BLE001
        print(f"读取存储统计失败：{e}")
    return 0


def cmd_search(args) -> int:
    from game_rag_retrieval.retriever import Retriever
    r = Retriever(args.kb)
    res = r.retrieve(args.query)
    print(f"intent={res.analysis.intent}  entities={res.analysis.entities}")
    print(f"resolved={res.resolved_query}\n")
    print("=== 引用来源 ===")
    for c in res.citations:
        print(f"[{c['index']}] {c['title']} / {c['section']} / {c['url']}")
    print("\n=== context 预览 ===")
    print(res.context.text[:1500])
    return 0


def cmd_demo(args) -> int:
    # 模型缓存目录：优先尊重已有环境变量 / GAME_RAG_MODELS_DIR；
    # 仅当这些都没设置、且本机存在 D:\models 时，才沿用历史默认值（向后兼容）。
    import os
    from pathlib import Path
    models_dir = os.environ.get("GAME_RAG_MODELS_DIR")
    if not models_dir and not os.environ.get("HF_HOME"):
        win_default = "D:\\models"
        if Path(win_default).exists():
            models_dir = win_default
    if models_dir:
        os.environ.setdefault("HF_HOME", models_dir)
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", models_dir)
        os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", models_dir)
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    # 联网请求超时设短，减少重试等待
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "5")

    from apps.gradio_demo.app import build_demo
    demo = build_demo(default_kb=args.kb)
    assets = str(Path(__file__).resolve().parents[2] /
                 "apps" / "gradio_demo" / "assets")
    # Gradio 6.0：theme / css 不在 Blocks 构造函数里，统一在 launch() 传入。
    demo.launch(server_port=args.port, share=args.share,
                allowed_paths=[assets],
                theme=getattr(demo, "_theme", None),
                css=getattr(demo, "_css", None))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="game-rag",
                                 description="Game Wiki RAG Agent CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("build", help="全量构建知识库")
    p.add_argument("--config", required=True)
    p.add_argument("--reparse-only", action="store_true",
                   help="仅从已有 snapshot 重新解析/索引，不重新抓取")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("inspect", help="查看知识库统计")
    p.add_argument("--kb", required=True)
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("search", help="测试检索")
    p.add_argument("--kb", required=True)
    p.add_argument("query")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("demo", help="启动 Gradio 两个 Tab")
    p.add_argument("--kb", required=True)
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    p.set_defaults(func=cmd_demo)
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
