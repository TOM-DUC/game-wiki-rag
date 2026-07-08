"""启动 Gradio Demo： python scripts/run_demo.py data/kb/stardew_zh"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

from apps.gradio_demo.app import build_demo  # noqa: E402


def main() -> None:
    kb = sys.argv[1] if len(sys.argv) > 1 else "data/kb/stardew_zh"
    build_demo(default_kb=kb).launch()


if __name__ == "__main__":
    main()
