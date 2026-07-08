"""别名扩展。

加载构建期生成的 aliases.json（实体名 -> 别名列表），把 query 中识别
到的实体扩展出别名，提升召回（如「紫水晶」「amethyst」互通）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional


class AliasExpander:
    def __init__(self, aliases_path: Optional[str | Path] = None):
        self.forward: dict[str, list[str]] = {}
        self.reverse: dict[str, str] = {}
        if aliases_path and Path(aliases_path).exists():
            self.forward = json.loads(
                Path(aliases_path).read_text(encoding="utf-8"))
            for canon, al in self.forward.items():
                for a in al:
                    self.reverse[a] = canon

    def canonical(self, name: str) -> str:
        return self.reverse.get(name, name)

    def expand(self, entities: list[str]) -> list[str]:
        out: list[str] = []
        for e in entities:
            canon = self.canonical(e)
            out.append(canon)
            out.extend(self.forward.get(canon, []))
        return list(dict.fromkeys(out))
