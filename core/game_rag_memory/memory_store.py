"""记忆存储：按对话隔离的本地 JSON / JSONL。

路径：data/memory/{kb_id}/{conversation_id}/{memory.json, turns.jsonl}
每个对话完全独立，互不影响检索。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from .schema import ConversationMemory, Turn


class MemoryStore:
    def __init__(self, root: str | Path = "data/memory"):
        self.root = Path(root)

    def _conv_dir(self, kb_id: str, conv_id: str) -> Path:
        d = self.root / kb_id / conv_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    # --------------------------- memory.json --------------------------- #
    def load_memory(self, kb_id: str, conv_id: str) -> Optional[ConversationMemory]:
        path = self._conv_dir(kb_id, conv_id) / "memory.json"
        if not path.exists():
            return None
        return ConversationMemory.from_dict(
            json.loads(path.read_text(encoding="utf-8")))

    def save_memory(self, mem: ConversationMemory) -> None:
        path = self._conv_dir(mem.kb_id, mem.conversation_id) / "memory.json"
        path.write_text(json.dumps(mem.to_dict(), ensure_ascii=False, indent=2),
                        encoding="utf-8")

    # --------------------------- turns.jsonl --------------------------- #
    def append_turn(self, kb_id: str, conv_id: str, turn: Turn) -> None:
        path = self._conv_dir(kb_id, conv_id) / "turns.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(turn.to_dict(), ensure_ascii=False) + "\n")

    def load_turns(self, kb_id: str, conv_id: str) -> list[Turn]:
        path = self._conv_dir(kb_id, conv_id) / "turns.jsonl"
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(Turn(**json.loads(line)))
        return out

    # --------------------------- messages.jsonl --------------------------- #
    # 「展示用」的完整对话消息日志：忠实记录每一轮用户问题与**完整**的最终
    # 答案正文（与界面实际展示一致）。它与 turns.jsonl 的职责不同：
    #   - turns.jsonl：逐子问题的记忆轨迹（含 80 字摘要，喂给 LLM 当上下文）；
    #   - messages.jsonl：界面历史回显的唯一可靠来源，绝不截断。
    # 这样切换/重开对话时历史回答不再被截断、也不会与展示不一致。
    def append_message(self, kb_id: str, conv_id: str,
                       role: str, content: str) -> None:
        path = self._conv_dir(kb_id, conv_id) / "messages.jsonl"
        rec = {"role": role, "content": content or ""}
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def load_messages(self, kb_id: str, conv_id: str) -> list[dict]:
        """返回 [{"role","content"}, ...]，可直接喂给 Gradio Chatbot
        (type="messages")。完整、不截断。"""
        path = self._conv_dir(kb_id, conv_id) / "messages.jsonl"
        if not path.exists():
            return []
        out: list[dict] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("role") and "content" in rec:
                    out.append({"role": rec["role"],
                                "content": rec.get("content", "")})
        return out

    def list_conversations(self, kb_id: str) -> list[dict]:
        base = self.root / kb_id
        if not base.exists():
            return []
        convs = []
        for d in sorted(base.iterdir(), reverse=True):
            mem_path = d / "memory.json"
            if mem_path.exists():
                m = json.loads(mem_path.read_text(encoding="utf-8"))
                convs.append({"conversation_id": d.name,
                              "title": m.get("title", d.name),
                              "updated_at": m.get("updated_at", "")})
        convs.sort(key=lambda x: x["updated_at"], reverse=True)
        return convs

    def delete_conversation(self, kb_id: str, conv_id: str) -> None:
        import shutil
        d = self.root / kb_id / conv_id
        if d.exists():
            shutil.rmtree(d)
