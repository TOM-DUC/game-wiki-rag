"""表格解析。

把 HTML <table> 展开成规整的 headers + rows，正确处理 rowspan/colspan。
表格是游戏 Wiki 中事实型知识（礼物喜好、鱼类季节、作物成熟天数等）
的主要载体，解析质量直接影响事实型问答的准确率。
"""
from __future__ import annotations

import re
from typing import Any, Optional


def _clean(text: str) -> str:
    text = re.sub(r"\[\d+\]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_html_table(table) -> Optional[dict[str, Any]]:
    caption_tag = table.find("caption")
    caption = _clean(caption_tag.get_text()) if caption_tag else ""

    rows = table.find_all("tr")
    if not rows:
        return None

    grid: list[list[str]] = []
    # 记录跨行单元格：col_index -> (剩余行数, 文本)
    pending: dict[int, tuple[int, str]] = {}

    for tr in rows:
        cells = tr.find_all(["th", "td"])
        if not cells:
            continue
        row: list[str] = []
        col = 0
        while True:
            if col in pending:
                remaining, txt = pending[col]
                row.append(txt)
                if remaining - 1 <= 0:
                    del pending[col]
                else:
                    pending[col] = (remaining - 1, txt)
                col += 1
                continue
            if not cells:
                break
            cell = cells.pop(0)
            text = _clean(cell.get_text())
            colspan = int(cell.get("colspan", 1) or 1)
            rowspan = int(cell.get("rowspan", 1) or 1)
            for _ in range(colspan):
                row.append(text)
                if rowspan > 1:
                    pending[col] = (rowspan - 1, text)
                col += 1
        grid.append(row)

    if not grid:
        return None

    # 第一行若由 th 组成则作为表头
    first_tr = rows[0]
    is_header = bool(first_tr.find("th")) and not first_tr.find("td")
    if is_header and len(grid) > 1:
        headers = grid[0]
        body = grid[1:]
    else:
        ncol = max(len(r) for r in grid)
        headers = [f"列{i+1}" for i in range(ncol)]
        body = grid

    width = len(headers)
    body = [r + [""] * (width - len(r)) if len(r) < width else r[:width] for r in body]
    return {"caption": caption, "headers": headers, "rows": body}
