"""统一日志配置：控制台 + data/logs/app.log。"""
from __future__ import annotations

import logging
from pathlib import Path

_CONFIGURED = False


def setup_logging(level: int = logging.INFO,
                  log_dir: str | Path = "data/logs") -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s | %(levelname)-5s | %(name)s | %(message)s"
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        handlers.append(logging.FileHandler(
            Path(log_dir) / "app.log", encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass
    logging.basicConfig(level=level, format=fmt, handlers=handlers)
    _CONFIGURED = True
