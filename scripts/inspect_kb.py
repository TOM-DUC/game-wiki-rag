"""查看知识库统计： python scripts/inspect_kb.py data/kb/stardew_zh"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

from game_rag_storage.sqlite_store import SQLiteStore  # noqa: E402


def main() -> None:
    kb = Path(sys.argv[1] if len(sys.argv) > 1 else "data/kb/stardew_zh")
    man = kb / "manifest.json"
    if man.exists():
        print(man.read_text(encoding="utf-8"))
    store = SQLiteStore(kb / "indexes" / "sqlite" / "kb.sqlite")
    print(json.dumps(store.counts(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
