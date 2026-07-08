"""数据源连接器抽象基类。

通过统一接口隔离具体 Wiki 平台。只要实现这个接口，就能把构建框架
迁移到任意 MediaWiki 站点（甚至非 MediaWiki 的数据源）。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator

from ..schema import FetchedPage, PageRecord


class BaseConnector(ABC):
    """所有数据源连接器的接口。"""

    @abstractmethod
    def discover_pages(self) -> Iterator[PageRecord]:
        """枚举候选页面（尚未过滤）。"""

    @abstractmethod
    def fetch_page(self, record: PageRecord) -> FetchedPage:
        """抓取单页完整内容。"""

    def fetch_pages(self, records: list[PageRecord]) -> Iterator[FetchedPage]:
        for r in records:
            yield self.fetch_page(r)
