"""结构化计时：记录每个步骤耗时，同时写日志与持久化到 data/logs。

设计目标（对应需求 2）：
- 各步骤耗时既打印到日志，也以 JSONL 落盘，便于事后分析。
- 用法：
    timer = StepTimer("answer", sink=timing_sink)
    with timer.step("retrieve"):
        ...
    timer.finish()            # 输出总耗时与各步明细
"""
from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

logger = logging.getLogger("game_rag.timing")


class TimingSink:
    """把计时记录追加到 data/logs/timing.jsonl。"""

    def __init__(self, path: str | Path = "data/logs/timing.jsonl"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict[str, Any]) -> None:
        try:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001  计时不应影响主流程
            logger.debug("timing sink 写入失败", exc_info=True)


class StepTimer:
    """一次操作内的分步计时器。"""

    def __init__(self, name: str, sink: Optional[TimingSink] = None,
                 meta: Optional[dict[str, Any]] = None):
        self.name = name
        self.sink = sink
        self.meta = meta or {}
        self.t0 = time.perf_counter()
        self.steps: list[dict[str, Any]] = []

    @contextmanager
    def step(self, label: str, **extra: Any) -> Iterator[None]:
        s = time.perf_counter()
        logger.info("▶ %s/%s 开始", self.name, label)
        try:
            yield
        finally:
            dt = (time.perf_counter() - s) * 1000
            rec = {"label": label, "ms": round(dt, 1), **extra}
            self.steps.append(rec)
            logger.info("✔ %s/%s 完成 %.1f ms", self.name, label, dt)

    def mark(self, label: str, **extra: Any) -> None:
        """记录一个瞬时事件（无耗时区间）。"""
        dt = (time.perf_counter() - self.t0) * 1000
        self.steps.append({"label": label, "at_ms": round(dt, 1), **extra})

    def finish(self) -> dict[str, Any]:
        total = (time.perf_counter() - self.t0) * 1000
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "op": self.name, "total_ms": round(total, 1),
            "steps": self.steps, **self.meta,
        }
        logger.info("⏱ %s 总耗时 %.1f ms（%d 步）",
                    self.name, total, len(self.steps))
        if self.sink:
            self.sink.write(record)
        return record
