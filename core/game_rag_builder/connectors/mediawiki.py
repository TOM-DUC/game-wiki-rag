"""MediaWiki 连接器。

三路页面发现：
  A. allpages         —— 枚举主命名空间全部页面
  B. categorymembers  —— 枚举核心分类下页面
  C. internal links   —— 从入口页递归跟随内部链接

抓取阶段遵守站点礼仪：自定义 User-Agent、maxlag、请求间隔、重试。
"""
from __future__ import annotations

import re
import time
from typing import Any, Iterator, Optional
from urllib.parse import quote, urljoin

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None

from ..config import AppConfig
from ..schema import FetchedPage, PageRecord
from .base import BaseConnector


class MediaWikiConnector(BaseConnector):
    def __init__(self, cfg: AppConfig):
        if requests is None:
            raise RuntimeError("需要安装 requests：pip install requests")
        self.cfg = cfg
        self.base_url = cfg.source.base_url.rstrip("/")
        self.api_url = self.base_url + cfg.source.api_endpoint
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": cfg.fetch.user_agent})
        self._exclude_res = [re.compile(p) for p in cfg.discovery.exclude_title_patterns]

    # ------------------------------------------------------------------ #
    # 底层 API 调用
    # ------------------------------------------------------------------ #
    def _api(self, params: dict[str, Any]) -> dict[str, Any]:
        params = {**params, "format": "json", "maxlag": self.cfg.fetch.maxlag}
        last_err: Optional[Exception] = None
        for attempt in range(self.cfg.fetch.max_retries):
            try:
                resp = self.session.get(
                    self.api_url, params=params, timeout=self.cfg.fetch.timeout)
                if resp.status_code == 503:           # maxlag 触发，退避
                    time.sleep(2 ** attempt + 1)
                    continue
                resp.raise_for_status()
                data = resp.json()
                if "error" in data and data["error"].get("code") == "maxlag":
                    time.sleep(2 ** attempt + 1)
                    continue
                return data
            except Exception as e:                    # noqa: BLE001
                last_err = e
                time.sleep(2 ** attempt + 1)
        raise RuntimeError(f"MediaWiki API 调用失败: {last_err}")

    def _paginate(self, params: dict[str, Any], cont_key: str = "continue"
                  ) -> Iterator[dict[str, Any]]:
        params = dict(params)
        while True:
            data = self._api(params)
            yield data
            if cont_key in data:
                params.update(data[cont_key])
                time.sleep(self.cfg.fetch.delay_seconds)
            else:
                break

    # ------------------------------------------------------------------ #
    # 页面发现
    # ------------------------------------------------------------------ #
    def discover_pages(self) -> Iterator[PageRecord]:
        seen: dict[str, PageRecord] = {}

        def add(title: str, pid: int, ns: int, via: str):
            rec = seen.get(title)
            if rec is None:
                included, reason = self._should_include(title, ns)
                rec = PageRecord(
                    page_id=pid, title=title,
                    url=self._page_url(title), namespace=ns,
                    discovered_by=[via], included=included, exclude_reason=reason)
                seen[title] = rec
            elif via not in rec.discovered_by:
                rec.discovered_by.append(via)

        if self.cfg.discovery.use_allpages:
            for title, pid, ns in self._iter_allpages():
                add(title, pid, ns, "allpages")
        if self.cfg.discovery.use_categorymembers:
            for cat in self.cfg.discovery.seed_categories:
                for title, pid, ns in self._iter_category(cat):
                    add(title, pid, ns, "category")
        if self.cfg.discovery.use_internal_links:
            for title, pid, ns in self._iter_link_crawl(seen):
                add(title, pid, ns, "internal_link")

        limit = self.cfg.discovery.max_pages
        count = 0
        for rec in seen.values():
            yield rec
            if rec.included:
                count += 1
                if limit and count >= limit:
                    break

    def _iter_allpages(self) -> Iterator[tuple[str, int, int]]:
        for ns in self.cfg.discovery.namespaces_include:
            params = {"action": "query", "list": "allpages",
                      "apnamespace": ns, "aplimit": "max"}
            for data in self._paginate(params):
                for p in data.get("query", {}).get("allpages", []):
                    yield p["title"], p["pageid"], p["ns"]

    def _iter_category(self, category: str) -> Iterator[tuple[str, int, int]]:
        title = category if category.startswith(("Category:", "分类:")) else f"Category:{category}"
        params = {"action": "query", "list": "categorymembers",
                  "cmtitle": title, "cmlimit": "max"}
        for data in self._paginate(params):
            for p in data.get("query", {}).get("categorymembers", []):
                yield p["title"], p["pageid"], p["ns"]

    def _iter_link_crawl(self, seen: dict[str, PageRecord]
                         ) -> Iterator[tuple[str, int, int]]:
        """从入口页 BFS 跟随内部链接，深度受限。"""
        frontier = [self.cfg.source.entry_page]
        visited: set[str] = set()
        depth = 0
        while frontier and depth < self.cfg.discovery.max_link_crawl_depth:
            nxt: list[str] = []
            for title in frontier:
                if title in visited:
                    continue
                visited.add(title)
                for link in self._page_links(title):
                    if link not in seen and link not in visited:
                        nxt.append(link)
                        yield link, -1, 0
                time.sleep(self.cfg.fetch.delay_seconds)
            frontier = nxt
            depth += 1

    def _page_links(self, title: str) -> list[str]:
        params = {"action": "query", "prop": "links", "titles": title,
                  "plnamespace": 0, "pllimit": "max"}
        links: list[str] = []
        for data in self._paginate(params):
            for page in data.get("query", {}).get("pages", {}).values():
                for l in page.get("links", []):
                    links.append(l["title"])
        return links

    # ------------------------------------------------------------------ #
    # 页面抓取
    # ------------------------------------------------------------------ #
    def fetch_page(self, record: PageRecord) -> FetchedPage:
        props = "revisions|categories|links"
        params = {
            "action": "query", "prop": props, "titles": record.title,
            "rvprop": "ids|content|timestamp", "rvslots": "main",
            "cllimit": "max", "pllimit": "max", "plnamespace": 0,
        }
        data = self._api(params)
        pages = data.get("query", {}).get("pages", {})
        page = next(iter(pages.values()), {})

        wikitext, rev_id = "", None
        revs = page.get("revisions", [])
        if revs:
            slot = revs[0].get("slots", {}).get("main", {})
            wikitext = slot.get("*", revs[0].get("*", ""))
            rev_id = revs[0].get("revid")

        html = self._fetch_html(record.title) if self.cfg.fetch.save_html else ""
        cats = [c["title"].split(":", 1)[-1] for c in page.get("categories", [])]
        links = [l["title"] for l in page.get("links", [])]

        fp = FetchedPage(
            page_id=page.get("pageid", record.page_id),
            title=record.title, url=record.url,
            namespace=record.namespace, html=html, wikitext=wikitext,
            categories=cats, internal_links=links, revision_id=rev_id)
        fp.compute_hash()
        time.sleep(self.cfg.fetch.delay_seconds)
        return fp

    def _fetch_html(self, title: str) -> str:
        data = self._api({"action": "parse", "page": title,
                          "prop": "text", "disablelimitreport": 1})
        return data.get("parse", {}).get("text", {}).get("*", "")

    # ------------------------------------------------------------------ #
    # 工具
    # ------------------------------------------------------------------ #
    def _page_url(self, title: str) -> str:
        return urljoin(self.base_url + "/", quote(title.replace(" ", "_")))

    def _should_include(self, title: str, ns: int) -> tuple[bool, Optional[str]]:
        if ns not in self.cfg.discovery.namespaces_include:
            return False, f"namespace {ns} 不在白名单"
        for rx in self._exclude_res:
            if rx.search(title):
                return False, f"标题匹配排除规则 {rx.pattern}"
        return True, None
