"""页面解析器。

优先解析 HTML（结构更稳定），从中抽取：标题、章节树、正文段落、
表格、infobox、内部链接、分类。无 HTML 时回退到 wikitext 粗解析。
"""
from __future__ import annotations

import re
from typing import Any

try:
    from bs4 import BeautifulSoup
except ImportError:  # pragma: no cover
    BeautifulSoup = None

from ..schema import FetchedPage, PageParsed, Section, TableData, stable_id
from .table_parser import parse_html_table


_HEADING_TAGS = ["h2", "h3", "h4", "h5", "h6"]
_SKIP_SECTIONS = {"参考", "参考资料", "外部链接", "导航", "参见", "注释",
                  "脚注", "鸣谢", "相关链接", "扩展阅读"}
# 「历史/修改记录」类小节：只存版本变更与编辑记录，与游戏攻略问答完全无关，
# 是日志中「总是率先搜到历史板块」的根源。用子串匹配，凡含这些词的标题一律跳过。
_HISTORY_MARKERS = ("历史", "更新记录", "修改记录", "编辑记录", "修订",
                    "版本记录", "更新日志", "变更", "更新历史", "版本历史",
                    "changelog", "history", "revision", "更新内容", "版本更新")


def _is_history_heading(heading: str) -> bool:
    h = heading.strip().lower()
    return any(m in h for m in _HISTORY_MARKERS)


class PageParser:
    def __init__(self, keep_tables: bool = True, keep_infobox: bool = True):
        self.keep_tables = keep_tables
        self.keep_infobox = keep_infobox

    def parse(self, page: FetchedPage
              ) -> tuple[PageParsed, list[Section], list[TableData]]:
        if BeautifulSoup is not None and page.html:
            return self._parse_html(page)
        return self._parse_wikitext(page)

    # ------------------------------------------------------------------ #
    # HTML 解析
    # ------------------------------------------------------------------ #
    def _parse_html(self, page: FetchedPage):
        soup = BeautifulSoup(page.html, "html.parser")
        root = soup.find("div", class_="mw-parser-output") or soup

        # 清理脚注 / 编辑链接等噪声
        for sel in [".mw-editsection", "sup.reference", ".navbox",
                    ".printfooter", "style", "script", ".toc"]:
            for tag in root.select(sel):
                tag.decompose()

        infobox = self._extract_infobox(root) if self.keep_infobox else {}
        sections = self._extract_sections(page, root)
        tables = self._extract_tables(page, root) if self.keep_tables else []
        links = self._extract_links(root)

        section_tree = [{"heading": s.heading, "level": s.level,
                         "path": s.path} for s in sections]
        parsed = PageParsed(
            page_id=page.page_id, title=page.title, url=page.url,
            namespace=page.namespace, section_tree=section_tree,
            infobox=infobox, categories=page.categories,
            internal_links=links or page.internal_links,
            aliases=self._guess_aliases(page.title, infobox))
        return parsed, sections, tables

    def _extract_sections(self, page: FetchedPage, root) -> list[Section]:
        sections: list[Section] = []
        # 引言（第一个标题之前的段落）
        lead = self._collect_until_heading(root)
        if lead.strip():
            sections.append(self._mk_section(page, "引言", 1, ["引言"], lead))

        path_stack: list[tuple[int, str]] = []
        for h in root.find_all(_HEADING_TAGS):
            level = int(h.name[1])
            heading = self._clean_text(h.get_text())
            if not heading or heading in _SKIP_SECTIONS \
                    or _is_history_heading(heading):
                continue
            while path_stack and path_stack[-1][0] >= level:
                path_stack.pop()
            path_stack.append((level, heading))
            body = self._collect_section_body(h)
            if body.strip():
                path = [p[1] for p in path_stack]
                sections.append(self._mk_section(page, heading, level, path, body))
        return sections

    def _mk_section(self, page, heading, level, path, text) -> Section:
        sid = stable_id(f"page:{page.title}", f"section:{'/'.join(path)}")
        return Section(
            page_id=page.page_id, page_title=page.title, section_id=sid,
            heading=heading, level=level, path=path,
            text=text.strip(), url=f"{page.url}#{heading}")

    def _collect_until_heading(self, root) -> str:
        parts: list[str] = []
        for child in root.children:
            if getattr(child, "name", None) in _HEADING_TAGS:
                break
            if getattr(child, "name", None) in ("p", "ul", "ol", "dl"):
                parts.append(self._clean_text(child.get_text()))
        return "\n".join(p for p in parts if p)

    def _collect_section_body(self, heading) -> str:
        parts: list[str] = []
        for sib in heading.next_siblings:
            name = getattr(sib, "name", None)
            if name in _HEADING_TAGS:
                break
            if name in ("p", "ul", "ol", "dl"):
                parts.append(self._clean_text(sib.get_text()))
        return "\n".join(p for p in parts if p)

    def _extract_tables(self, page: FetchedPage, root) -> list[TableData]:
        tables: list[TableData] = []
        for i, tbl in enumerate(root.find_all("table")):
            cls = " ".join(tbl.get("class", []))
            if "infobox" in cls:        # infobox 单独处理
                continue
            parsed = parse_html_table(tbl)
            if not parsed or not parsed["rows"]:
                continue
            section = self._nearest_heading(tbl)
            tid = stable_id(f"page:{page.title}", f"table:{i}")
            tables.append(TableData(
                page_id=page.page_id, page_title=page.title, table_id=tid,
                section=section, caption=parsed.get("caption", ""),
                headers=parsed["headers"], rows=parsed["rows"], url=page.url))
        return tables

    def _extract_infobox(self, root) -> dict[str, str]:
        box = root.find("table", class_=re.compile("infobox"))
        if not box:
            return {}
        info: dict[str, str] = {}
        for tr in box.find_all("tr"):
            th, td = tr.find("th"), tr.find("td")
            if th and td:
                key = self._clean_text(th.get_text())
                val = self._clean_text(td.get_text())
                if key and val:
                    info[key] = val
        return info

    def _extract_links(self, root) -> list[str]:
        links: list[str] = []
        for a in root.find_all("a", href=True):
            href = a["href"]
            if href.startswith("/") and ":" not in href.split("/")[-1]:
                title = a.get("title") or a.get_text()
                title = self._clean_text(title)
                if title:
                    links.append(title)
        return list(dict.fromkeys(links))

    def _nearest_heading(self, tag) -> str:
        for prev in tag.find_all_previous(_HEADING_TAGS):
            return self._clean_text(prev.get_text())
        return ""

    # ------------------------------------------------------------------ #
    # wikitext 回退解析
    # ------------------------------------------------------------------ #
    def _parse_wikitext(self, page: FetchedPage):
        text = page.wikitext or ""
        sections: list[Section] = []
        cur_head, cur_path, buf = "引言", ["引言"], []

        def flush():
            body = "\n".join(buf).strip()
            if body and cur_head not in _SKIP_SECTIONS \
                    and not _is_history_heading(cur_head):
                sections.append(self._mk_section(page, cur_head, 1, cur_path, body))

        for line in text.splitlines():
            m = re.match(r"^(={2,6})\s*(.+?)\s*\1\s*$", line)
            if m:
                flush()
                cur_head = self._clean_text(m.group(2))
                cur_path = [cur_head]
                buf = []
            else:
                clean = re.sub(r"\[\[([^|\]]+\|)?([^\]]+)\]\]", r"\2", line)
                clean = re.sub(r"'''?|\{\{[^}]*\}\}", "", clean)
                buf.append(clean)
        flush()

        infobox = self._infobox_from_wikitext(text) if self.keep_infobox else {}
        links = re.findall(r"\[\[([^|\]#]+)", text)
        parsed = PageParsed(
            page_id=page.page_id, title=page.title, url=page.url,
            namespace=page.namespace,
            section_tree=[{"heading": s.heading, "level": s.level,
                           "path": s.path} for s in sections],
            infobox=infobox, categories=page.categories,
            internal_links=list(dict.fromkeys(links)) or page.internal_links,
            aliases=self._guess_aliases(page.title, infobox))
        return parsed, sections, []

    def _infobox_from_wikitext(self, text: str) -> dict[str, str]:
        info: dict[str, str] = {}
        for m in re.finditer(r"\|\s*([^=\n|]+?)\s*=\s*([^\n|]+)", text):
            k = m.group(1).strip()
            v = re.sub(r"\[\[([^|\]]+\|)?([^\]]+)\]\]", r"\2", m.group(2)).strip()
            if k and v and len(k) < 20:
                info.setdefault(k, v)
        return info

    # ------------------------------------------------------------------ #
    @staticmethod
    def _clean_text(text: str) -> str:
        text = re.sub(r"\[\d+\]", "", text)          # 去脚注 [1]
        text = re.sub(r"\s+\n", "\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip()

    @staticmethod
    def _guess_aliases(title: str, infobox: dict[str, str]) -> list[str]:
        aliases: list[str] = []
        for key in ("别名", "又名", "英文名", "原名"):
            if key in infobox:
                aliases += re.split(r"[、,/，]", infobox[key])
        return [a.strip() for a in aliases if a.strip() and a.strip() != title]
