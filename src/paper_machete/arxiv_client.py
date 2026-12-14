"""Rate-limited arXiv API client with typed metadata records.

All arXiv API access flows through `ArxivClient`, which enforces the
1-request/3-seconds courtesy limit (arXiv ToU; violators get HTTP 403) and
parses Atom metadata into typed `PaperRecord` objects.
"""

from __future__ import annotations

import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any

import httpx

from paper_machete.limits import DEFAULT_WATCH_RESULTS

API_BASE: str = "https://export.arxiv.org/api/query"
MIN_REQUEST_INTERVAL_SECONDS: float = 3.0
USER_AGENT: str = "paper-machete/0.1 (MCP server; polite cached client)"

_ATOM: str = "{http://www.w3.org/2005/Atom}"
_ARXIV: str = "{http://arxiv.org/schemas/atom}"


@dataclass(frozen=True)
class PaperRecord:
    """Typed arXiv metadata record parsed from the Atom API."""

    id: str
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    comment: str | None = None
    journal_ref: str | None = None
    doi: str | None = None
    published: str | None = None
    updated: str | None = None
    primary_category: str | None = None
    links: dict[str, str] = field(default_factory=dict)

    @property
    def year(self) -> str | None:
        if self.published and len(self.published) >= 4:
            return self.published[:4]
        return None

    def to_meta(self) -> dict[str, Any]:
        """Shape used for `meta.json` sidecars and front matter."""
        return {
            "id": self.id,
            "title": self.title,
            "authors": self.authors,
            "abstract": self.abstract,
            "categories": self.categories,
            "primary_category": self.primary_category,
            "comment": self.comment,
            "journal_ref": self.journal_ref,
            "doi": self.doi,
            "published": self.published,
            "updated": self.updated,
            "links": self.links,
        }


@dataclass(frozen=True)
class SearchPage:
    """One page of search results plus the API-reported total match count."""

    records: list[PaperRecord]
    total_results: int | None = None


class RateLimiter:
    """Enforces a minimum interval between requests (thread-safe)."""

    def __init__(self, min_interval: float = MIN_REQUEST_INTERVAL_SECONDS) -> None:
        self.min_interval = min_interval
        self._last: float | None = None
        # Guards the check-and-stamp so concurrent callers cannot both pass
        # the interval check and fire requests back to back.
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if self._last is not None:
                elapsed = now - self._last
                if elapsed < self.min_interval:
                    time.sleep(self.min_interval - elapsed)
            self._last = time.monotonic()


class ArxivClient:
    """Polite arXiv API client: rate-limited, Atom-parsing, typed records."""

    def __init__(
        self,
        http_client: httpx.Client | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self._http = http_client or httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=30.0,
            follow_redirects=True,
        )
        self._limiter = rate_limiter or RateLimiter()

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "ArxivClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _get(self, params: dict[str, str]) -> httpx.Response:
        self._limiter.wait()
        response = self._http.get(API_BASE, params=params)
        response.raise_for_status()
        return response

    def get_raw(self, url: str) -> httpx.Response:
        """Rate-limited raw GET for non-API endpoints (e.g. `/src/{id}`)."""
        self._limiter.wait()
        response = self._http.get(url)
        response.raise_for_status()
        return response

    def get_by_ids(self, ids: list[str], max_results: int | None = None) -> list[PaperRecord]:
        """Fetch metadata by ID list (`id_list`, not `search_query=id:`).

        `id_list` entries are version-correct lookups; bare IDs resolve to the
        latest version.
        """
        params = {"id_list": ",".join(ids)}
        if max_results is not None:
            params["max_results"] = str(max_results)
        return self._parse(self._get(params).text)

    def search(
        self,
        query: str,
        start: int = 0,
        max_results: int = DEFAULT_WATCH_RESULTS,
        sort_by: str = "relevance",
        order: str = "descending",
    ) -> list[PaperRecord]:
        """Keyword/author/category/date search with pagination."""
        return self.search_page(
            query, start=start, max_results=max_results, sort_by=sort_by, order=order
        ).records

    def search_page(
        self,
        query: str,
        start: int = 0,
        max_results: int = DEFAULT_WATCH_RESULTS,
        sort_by: str = "relevance",
        order: str = "descending",
    ) -> "SearchPage":
        """Search with total-result metadata for pagination footers."""
        params = {
            "search_query": query,
            "start": str(start),
            "max_results": str(max_results),
            "sortBy": sort_by,
            "sortOrder": order,
        }
        return self._parse_page(self._get(params).text)

    @staticmethod
    def _parse(xml_text: str) -> list[PaperRecord]:
        root = ET.fromstring(xml_text)
        records: list[PaperRecord] = []
        for entry in root.findall(f"{_ATOM}entry"):
            record = _parse_entry(entry)
            if record is not None:
                records.append(record)
        return records

    @staticmethod
    def _parse_page(xml_text: str) -> "SearchPage":
        root = ET.fromstring(xml_text)
        records = [r for r in (_parse_entry(e) for e in root.findall(f"{_ATOM}entry")) if r]
        total: int | None = None
        total_node = root.find("{http://a9.com/-/spec/opensearch/1.1/}totalResults")
        if total_node is not None and total_node.text:
            try:
                total = int(total_node.text)
            except ValueError:
                total = None
        return SearchPage(records=records, total_results=total)


def _text(entry: ET.Element, path: str) -> str | None:
    node = entry.find(path)
    if node is None or node.text is None:
        return None
    return " ".join(node.text.split())


def _parse_entry(entry: ET.Element) -> PaperRecord | None:
    raw_id = _text(entry, f"{_ATOM}id")
    if raw_id is None:
        return None
    # Atom IDs look like http://arxiv.org/abs/2611.33214v1 - strip the base.
    bare_id = raw_id.rsplit("/abs/", 1)[-1] if "/abs/" in raw_id else raw_id

    authors = [
        name.text.strip() for name in entry.findall(f"{_ATOM}author/{_ATOM}name") if name.text
    ]
    categories = [
        cat.get("term", "") for cat in entry.findall(f"{_ATOM}category") if cat.get("term")
    ]
    primary = entry.find(f"{_ARXIV}primary_category")
    links: dict[str, str] = {}
    for link in entry.findall(f"{_ATOM}link"):
        rel = link.get("rel", "")
        href = link.get("href", "")
        if rel and href:
            links[rel] = href

    return PaperRecord(
        id=bare_id,
        title=_text(entry, f"{_ATOM}title") or "",
        authors=authors,
        abstract=_text(entry, f"{_ATOM}summary") or "",
        categories=categories,
        comment=_text(entry, f"{_ARXIV}comment"),
        journal_ref=_text(entry, f"{_ARXIV}journal_ref"),
        doi=_text(entry, f"{_ARXIV}doi"),
        published=_text(entry, f"{_ATOM}published"),
        updated=_text(entry, f"{_ATOM}updated"),
        primary_category=primary.get("term") if primary is not None else None,
        links=links,
    )
