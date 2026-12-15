"""Tests for citation export and related-paper discovery."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from paper_machete.arxiv_client import ArxivClient, PaperRecord, RateLimiter
from paper_machete.citations import (
    export_citations,
    extract_bib_from_cache,
    find_related_papers,
    record_to_bibtex,
    record_to_citation,
)
from paper_machete.ids import normalize_id, paper_dir
from tests.test_arxiv_client import ATOM_RESPONSE


def make_client(handler, calls: list | None = None) -> ArxivClient:
    def wrapped(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(str(request.url))
        return handler(request)

    transport = httpx.MockTransport(wrapped)
    http = httpx.Client(transport=transport)
    return ArxivClient(http_client=http, rate_limiter=RateLimiter(min_interval=0))


def make_record(**overrides: Any) -> PaperRecord:
    base: dict[str, Any] = dict(
        id="2611.33214v1",
        title="Low-Rank Adaptation of & Language Models",
        authors=["Edward J. Hu", "Alice_Author"],
        abstract="We introduce LoRA.",
        categories=["cs.CL", "cs.LG"],
        primary_category="cs.CL",
        published="2021-06-18T00:00:00Z",
        updated="2021-06-18T00:00:00Z",
        doi=None,
        journal_ref=None,
        comment=None,
        links={},
    )
    base.update(overrides)
    return PaperRecord(**base)


class TestBibtex:
    def test_basic_entry(self) -> None:
        bibtex = record_to_bibtex(make_record())
        assert bibtex.startswith("@misc{")
        assert "title = {Low-Rank Adaptation of \\& Language Models}" in bibtex
        assert "author = {Edward J. Hu and Alice\\_Author}" in bibtex
        assert "year = {2021}" in bibtex
        assert "eprint = {2611.33214v1}" in bibtex
        assert "primaryClass = {cs.CL}" in bibtex
        assert "doi" not in bibtex

    def test_doi_and_journal_included(self) -> None:
        bibtex = record_to_bibtex(make_record(doi="10.1000/xyz", journal_ref="Nature 123"))
        assert "doi = {10.1000/xyz}" in bibtex
        assert "journal = {Nature 123}" in bibtex

    def test_export_citations_multiple(self) -> None:
        client = make_client(lambda request: httpx.Response(200, text=ATOM_RESPONSE))
        bibtex = export_citations(client, ["2611.33214"])
        assert "@misc{" in bibtex

    def test_plain_citation(self) -> None:
        text = record_to_citation(make_record())
        assert "Edward J. Hu" in text
        assert "(2021)" in text
        assert "arXiv:2611.33214v1" in text


class TestBibExtraction:
    def test_extracts_cached_bib(self, tmp_path) -> None:
        dest = paper_dir(tmp_path, normalize_id("2611.33214"))
        src = dest / "src"
        src.mkdir(parents=True)
        (src / "refs.bib").write_text("@article{key, title={T}}")
        bib = extract_bib_from_cache(tmp_path, "2611.33214")
        assert bib is not None and "@article{key" in bib

    def test_no_bib_returns_none(self, tmp_path) -> None:
        assert extract_bib_from_cache(tmp_path, "2611.33214") is None


class TestRelatedPapers:
    def _handler(self, calls: list):
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            params = httpx.URL(url).params
            if "id_list" in params:
                return httpx.Response(200, text=ATOM_RESPONSE)
            # Search responses: return the second fixture entry only.
            return httpx.Response(200, text=SEARCH_RESPONSE)

        return handler

    def test_related_discovery_and_cache(self, tmp_path) -> None:
        calls: list = []
        client = make_client(self._handler(calls), calls)
        related = find_related_papers(client, tmp_path, "2611.33214")
        assert related
        assert all(r.record.id != "2611.33214v1" for r in related)
        # Every result says why it surfaced.
        assert all(r.signals for r in related)
        api_calls = len(calls)
        assert api_calls >= 2  # seed + at least one search

        # Second call served from cache: zero network, signals preserved.
        related2 = find_related_papers(client, tmp_path, "2611.33214")
        assert len(calls) == api_calls
        assert [r.record.id for r in related2] == [r.record.id for r in related]
        assert [r.signals for r in related2] == [r.signals for r in related]

    def test_stale_cache_refetches(self, tmp_path) -> None:
        calls: list = []
        client = make_client(self._handler(calls), calls)
        find_related_papers(client, tmp_path, "2611.33214")
        # Age the cache file beyond TTL.
        cache_file = next((tmp_path / "papers" / "_related").glob("*.json"))
        data = json.loads(cache_file.read_text())
        data["fetched_at"] = time.time() - 999999
        cache_file.write_text(json.dumps(data))
        find_related_papers(client, tmp_path, "2611.33214")
        assert len(calls) > 2


SEARCH_RESPONSE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/9901001v1</id>
    <updated>1999-01-05T00:00:00Z</updated>
    <published>1999-01-01T00:00:00Z</published>
    <title>Related Paper One</title>
    <summary>Related abstract.</summary>
    <author><name>Dana Dev</name></author>
    <arxiv:primary_category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
</feed>
"""
