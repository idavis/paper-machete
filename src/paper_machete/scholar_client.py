"""Semantic Scholar Graph API client (free, no key required).

Provides paper search, citation/reference lookup, TLDR summaries, and the
DOI -> arXiv ID mapping used by DOI resolution. An optional
`SEMANTIC_SCHOLAR_API_KEY` raises the rate limit from the shared pool
(~1 req/s) to a dedicated quota; without a key, 429 responses are surfaced
as `ScholarRateLimitError` so callers can degrade gracefully.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from paper_machete.limits import DEFAULT_CITATION_LIMIT, DEFAULT_SEARCH_RESULTS

API_BASE: str = "https://api.semanticscholar.org/graph/v1"
API_KEY_ENV: str = "SEMANTIC_SCHOLAR_API_KEY"
USER_AGENT: str = "paper-machete/0.1 (MCP server; polite cached client)"
MIN_REQUEST_INTERVAL_SECONDS: float = 1.0

# The unauthenticated pool answers 429s aggressively; one short in-client
# retry recovers most bursts without surfacing an error to the caller.
# Sized small so a tool call stays responsive (worst case adds ~2s).
RATE_LIMIT_RETRIES: int = 1
RATE_LIMIT_RETRY_DELAY_SECONDS: float = 2.0

# Fields requested for paper lookups; kept narrow to stay within limits.
_PAPER_FIELDS: str = (
    "title,abstract,authors,year,venue,externalIds,url,tldr,citationCount,openAccessPdf"
)
_CITATION_FIELDS: str = "title,abstract,authors,year,venue,externalIds,url"


class ScholarError(Exception):
    """Base error for Semantic Scholar API failures."""


class ScholarRateLimitError(ScholarError):
    """429 from the shared unauthenticated pool; retry later or set an API key.

    `retry_after` carries the server's `Retry-After` hint (seconds) when the
    response provided one, so callers can surface a concrete wait time.
    """

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class ScholarNotFoundError(ScholarError):
    """The paper does not exist in the Semantic Scholar index."""


@dataclass(frozen=True)
class ScholarPaper:
    """Typed Semantic Scholar paper record."""

    paper_id: str
    title: str
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    url: str | None = None
    arxiv_id: str | None = None
    doi: str | None = None
    abstract: str | None = None
    tldr: str | None = None
    citation_count: int | None = None
    open_access_pdf: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "paperId": self.paper_id,
            "title": self.title,
            "authors": self.authors,
            "year": self.year,
            "venue": self.venue,
            "url": self.url,
            "arxivId": self.arxiv_id,
            "doi": self.doi,
            "abstract": self.abstract,
            "tldr": self.tldr,
            "citationCount": self.citation_count,
            "openAccessPdf": self.open_access_pdf,
        }


class ScholarClient:
    """Semantic Scholar Graph API client with optional API key and rate limiting."""

    def __init__(
        self,
        http_client: httpx.Client | None = None,
        api_key: str | None = None,
        min_interval: float = MIN_REQUEST_INTERVAL_SECONDS,
        rate_limit_retries: int = RATE_LIMIT_RETRIES,
        rate_limit_retry_delay: float = RATE_LIMIT_RETRY_DELAY_SECONDS,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get(API_KEY_ENV)
        self._api_key = key
        headers = {"User-Agent": USER_AGENT}
        if key:
            headers["x-api-key"] = key
        self._http = http_client or httpx.Client(headers=headers, timeout=30.0)
        self._min_interval = min_interval
        self._rate_limit_retries = rate_limit_retries
        self._rate_limit_retry_delay = rate_limit_retry_delay
        self._last: float | None = None
        # Guards the check-and-stamp of `_last` so concurrent callers cannot
        # both pass the interval check and fire requests back to back.
        self._rate_lock = threading.Lock()

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "ScholarClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _get(self, path: str, params: dict[str, str] | None = None) -> dict[str, Any]:
        response = self._get_with_retry(path, params)
        if response.status_code == 404:
            raise ScholarNotFoundError(f"paper not found: {path}")
        response.raise_for_status()
        return response.json()

    def _get_with_retry(self, path: str, params: dict[str, str] | None = None) -> httpx.Response:
        """GET with rate-limit spacing and one bounded 429 retry."""
        attempts = self._rate_limit_retries + 1
        for attempt in range(attempts):
            # Serialize the wait so concurrent callers space requests correctly.
            with self._rate_lock:
                now = time.monotonic()
                if self._last is not None:
                    elapsed = now - self._last
                    if elapsed < self._min_interval:
                        time.sleep(self._min_interval - elapsed)
                # Set per-request so an injected http client still gets the key.
                headers = {"x-api-key": self._api_key} if self._api_key else None
                response = self._http.get(f"{API_BASE}{path}", params=params, headers=headers)
                self._last = time.monotonic()
            if response.status_code == 429 and attempt < self._rate_limit_retries:
                time.sleep(self._rate_limit_retry_delay)
                continue
            if response.status_code == 429:
                retry_after: float | None = None
                header = response.headers.get("Retry-After")
                if header:
                    try:
                        retry_after = float(header)
                    except ValueError:
                        retry_after = None
                raise ScholarRateLimitError(
                    "Semantic Scholar rate limit hit. Set the "
                    f"{API_KEY_ENV} environment variable for a dedicated quota, "
                    "or retry in a few seconds.",
                    retry_after=retry_after,
                )
            return response
        # Unreachable: the loop either returns or raises on its last attempt.
        raise AssertionError("unreachable")

    def search(self, query: str, limit: int = DEFAULT_SEARCH_RESULTS) -> list[ScholarPaper]:
        """Keyword search across titles and abstracts."""
        data = self._get(
            "/paper/search",
            params={"query": query, "limit": str(limit), "fields": _PAPER_FIELDS},
        )
        return [_parse_paper(item) for item in data.get("data", [])]

    def get_paper(self, paper_ref: str) -> ScholarPaper:
        """Fetch one paper by Semantic Scholar ID, DOI:, ArXiv:, or ARXIV: ref."""
        return _parse_paper(self._get(f"/paper/{paper_ref}", params={"fields": _PAPER_FIELDS}))

    def find_by_doi(self, doi: str) -> ScholarPaper | None:
        """Look up a paper by DOI; returns None when not indexed."""
        clean = doi.strip()
        for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
            if clean.lower().startswith(prefix):
                clean = clean[len(prefix) :]
        try:
            return self.get_paper(f"DOI:{clean}")
        except ScholarNotFoundError:
            return None

    def get_citations(
        self,
        paper_ref: str,
        limit: int = DEFAULT_CITATION_LIMIT,
        offset: int = 0,
    ) -> tuple[list[ScholarPaper], int | None]:
        """Papers that cite the given paper.

        Returns the page of papers plus the API-reported total citation count
        (None when the API omits it), for pagination.
        """
        data = self._get(
            f"/paper/{paper_ref}/citations",
            params={"limit": str(limit), "offset": str(offset), "fields": _CITATION_FIELDS},
        )
        papers = [_parse_paper(item.get("citingPaper", {})) for item in data.get("data", [])]
        return papers, data.get("total")

    def get_references(
        self,
        paper_ref: str,
        limit: int = DEFAULT_CITATION_LIMIT,
        offset: int = 0,
    ) -> tuple[list[ScholarPaper], int | None]:
        """Papers the given paper references.

        Returns the page of papers plus the API-reported total reference count
        (None when the API omits it), for pagination.
        """
        data = self._get(
            f"/paper/{paper_ref}/references",
            params={"limit": str(limit), "offset": str(offset), "fields": _CITATION_FIELDS},
        )
        papers = [_parse_paper(item.get("citedPaper", {})) for item in data.get("data", [])]
        return papers, data.get("total")

    def get_tldr(self, paper_ref: str) -> str | None:
        """One-sentence AI-generated summary, or None when unavailable."""
        data = self._get(f"/paper/{paper_ref}", params={"fields": "tldr"})
        tldr = data.get("tldr")
        if not tldr:
            return None
        text = tldr.get("text")
        return str(text) if text else None

    def get_citation_contexts(
        self, paper_ref: str, limit: int = DEFAULT_CITATION_LIMIT, offset: int = 0
    ) -> tuple[list[dict[str, Any]], int | None]:
        """Sentences in citing papers that mention the given paper.

        Semantic Scholar has no dedicated contexts endpoint: contexts, intents,
        and the influential flag are fields on the `/citations` endpoint, so
        this requests those fields there. Each entry carries the citing paper,
        the mentioning sentences (`contexts`), the `intents` classification,
        and the `influential` flag. Returns the page plus the API-reported
        total (None when the API omits it), for pagination.
        """
        params = {
            "limit": str(limit),
            "fields": "contexts,intents,isInfluential,title,year,externalIds",
        }
        if offset:
            params["offset"] = str(offset)
        data = self._get(f"/paper/{paper_ref}/citations", params=params)
        results: list[dict[str, Any]] = []
        for item in data.get("data", []):
            citing = item.get("citingPaper") or {}
            results.append(
                {
                    "citing": {
                        "paperId": citing.get("paperId"),
                        "title": citing.get("title"),
                        "year": citing.get("year"),
                        "influential": item.get("isInfluential"),
                    },
                    "contexts": item.get("contexts") or [],
                    "intents": item.get("intents") or [],
                }
            )
        return results, data.get("total")


def _parse_paper(item: dict[str, Any]) -> ScholarPaper:
    external = item.get("externalIds") or {}
    authors = [a.get("name", "") for a in (item.get("authors") or []) if a.get("name")]
    oa = item.get("openAccessPdf") or {}
    return ScholarPaper(
        paper_id=item.get("paperId", ""),
        title=item.get("title", ""),
        authors=authors,
        year=_as_int(item.get("year")),
        venue=item.get("venue"),
        url=item.get("url"),
        arxiv_id=external.get("ArXiv"),
        doi=external.get("DOI"),
        abstract=item.get("abstract"),
        tldr=(item.get("tldr") or {}).get("text"),
        citation_count=_as_int(item.get("citationCount")),
        open_access_pdf=oa.get("url"),
    )


def _as_int(value: Any) -> int | None:
    """Coerce a loosely typed API field to int, tolerating strings/nulls."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
