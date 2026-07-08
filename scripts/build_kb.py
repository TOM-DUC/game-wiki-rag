"""便捷构建脚本：等价于 game-rag build --config <cfg>。

用法： python scripts/build_kb.py configs/stardew_zh.yaml
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

from game_rag_builder.config import AppConfig       # noqa: E402
from game_rag_builder.pipeline import BuildPipeline  # noqa: E402


def main() -> None:
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "configs/stardew_zh.yaml"
    cfg = AppConfig.from_yaml(cfg_path)
    report = BuildPipeline(cfg).run()
    import json
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
