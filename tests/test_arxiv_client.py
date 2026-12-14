"""Tests for the rate-limited arXiv API client. Fixture-based, no network."""

from __future__ import annotations

import time

import httpx
import pytest

from paper_machete.arxiv_client import (
    MIN_REQUEST_INTERVAL_SECONDS,
    ArxivClient,
    PaperRecord,
    RateLimiter,
)

ATOM_RESPONSE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom" xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
  <title>ArXiv Query: search_query=all:electron</title>
  <opensearch:totalResults>42</opensearch:totalResults>
  <entry>
    <id>http://arxiv.org/abs/2611.33214v1</id>
    <updated>2026-11-20T10:00:00Z</updated>
    <published>2026-11-18T00:00:00Z</published>
    <title>  A Paper   With
  Newlines </title>
    <summary>Abstract text here.</summary>
    <author><name>Alice Author</name></author>
    <author><name>Bob Builder</name></author>
    <arxiv:comment>10 pages, 3 figures</arxiv:comment>
    <arxiv:journal_ref>Nature 123, 456 (2026)</arxiv:journal_ref>
    <arxiv:doi>10.1000/xyz</arxiv:doi>
    <link rel="alternate" type="text/html" href="http://arxiv.org/abs/2611.33214v1"/>
    <link rel="related" type="text/html" href="http://arxiv.org/pdf/2611.33214v1"/>
    <arxiv:primary_category term="hep-th" scheme="http://arxiv.org/schemas/atom"/>
    <category term="hep-th" scheme="http://arxiv.org/schemas/atom"/>
    <category term="gr-qc" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/math.GT/0309136v2</id>
    <updated>2003-09-20T10:00:00Z</updated>
    <published>2003-09-15T00:00:00Z</published>
    <title>Old Style Paper</title>
    <summary>Old abstract.</summary>
    <author><name>Carol Old</name></author>
    <category term="math.GT" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
</feed>
"""


def _mock_client(handler) -> ArxivClient:
    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    return ArxivClient(http_client=http, rate_limiter=RateLimiter(min_interval=0))


class TestParsing:
    def test_parses_full_metadata(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            assert "id_list" in request.url.params
            return httpx.Response(200, text=ATOM_RESPONSE)

        client = _mock_client(handler)
        records = client.get_by_ids(["2611.33214", "math.GT/0309136"])
        assert len(records) == 2

        first = records[0]
        assert first.id == "2611.33214v1"
        assert first.title == "A Paper With Newlines"  # whitespace normalized
        assert first.authors == ["Alice Author", "Bob Builder"]
        assert first.abstract == "Abstract text here."
        assert first.categories == ["hep-th", "gr-qc"]
        assert first.primary_category == "hep-th"
        assert first.comment == "10 pages, 3 figures"
        assert first.journal_ref == "Nature 123, 456 (2026)"
        assert first.doi == "10.1000/xyz"
        assert first.published == "2026-11-18T00:00:00Z"
        assert first.updated == "2026-11-20T10:00:00Z"
        assert first.year == "2026"
        assert first.links["alternate"].endswith("2611.33214v1")

        second = records[1]
        assert second.id == "math.GT/0309136v2"
        assert second.doi is None
        assert second.comment is None

    def test_to_meta_shape(self) -> None:
        record = PaperRecord(
            id="2611.33214v1",
            title="T",
            authors=["A"],
            abstract="X",
            categories=["hep-th"],
        )
        meta = record.to_meta()
        assert meta["id"] == "2611.33214v1"
        assert meta["authors"] == ["A"]
        assert meta["doi"] is None

    def test_search_passes_params(self) -> None:
        seen: dict[str, str] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen.update(dict(request.url.params))
            return httpx.Response(200, text=ATOM_RESPONSE)

        client = _mock_client(handler)
        records = client.search("all:electron", start=20, max_results=50)
        assert seen["search_query"] == "all:electron"
        assert seen["start"] == "20"
        assert seen["max_results"] == "50"
        assert len(records) == 2

    def test_search_page_reports_total_results(self) -> None:
        client = _mock_client(lambda request: httpx.Response(200, text=ATOM_RESPONSE))
        page = client.search_page("all:electron", start=0, max_results=2)
        assert page.total_results == 42
        assert len(page.records) == 2

    def test_search_page_without_total_results(self) -> None:
        xml = ATOM_RESPONSE.replace(
            "<opensearch:totalResults>42</opensearch:totalResults>", ""
        ).replace(' xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"', "")
        client = _mock_client(lambda request: httpx.Response(200, text=xml))
        page = client.search_page("all:electron")
        assert page.total_results is None
        assert len(page.records) == 2


class TestRateLimiter:
    def test_enforces_minimum_interval(self) -> None:
        limiter = RateLimiter(min_interval=0.2)
        limiter.wait()
        start = time.monotonic()
        limiter.wait()
        elapsed = time.monotonic() - start
        assert elapsed >= 0.19  # allow scheduling slack

    def test_default_interval_is_three_seconds(self) -> None:
        assert MIN_REQUEST_INTERVAL_SECONDS == 3.0
        assert RateLimiter().min_interval == 3.0


@pytest.mark.live
def test_live_api_smoke() -> None:
    """Live API check; deselected by default (pass `--live` to run)."""
    with ArxivClient() as client:
        records = client.get_by_ids(["2611.33214"])
        assert records
