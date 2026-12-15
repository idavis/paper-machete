"""Tests for outline parsing and section reads."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from paper_machete.arxiv_client import ArxivClient, RateLimiter
from paper_machete.fetch import EXTRACTOR_VERSION, SourceFormat
from paper_machete.ids import normalize_id, paper_dir
from paper_machete.sections import (
    parse_outline,
    read_chunk,
    read_section,
    search_text,
)

SAMPLE = """---
title: "T"
---

# Intro

Intro text here.

## Sub A

Alpha content.

## Sub B

Beta content with a fence:

```python
# Not a heading
x = 1
```

# Methods

Method text.
"""


def populate(cache_root: Path, markdown: str = SAMPLE) -> Path:
    dest = paper_dir(cache_root, normalize_id("2611.33214"))
    dest.mkdir(parents=True)
    (dest / "paper.md").write_text(markdown)
    (dest / "meta.json").write_text(
        json.dumps(
            {
                "id": "2611.33214",
                "arxiv_version": 1,
                "extractor_version": EXTRACTOR_VERSION,
                "source_format": SourceFormat.LATEX,
            }
        )
    )
    return dest


def make_client() -> ArxivClient:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no network expected on cache hit")

    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    return ArxivClient(http_client=http, rate_limiter=RateLimiter(min_interval=0))


class TestParseOutline:
    def test_headings_with_offsets(self) -> None:
        entries = parse_outline(SAMPLE)
        titles = [e.title for e in entries]
        assert titles == ["Intro", "Sub A", "Sub B", "Methods"]
        levels = [e.level for e in entries]
        assert levels == [1, 2, 2, 1]
        for e in entries:
            assert SAMPLE[e.start : e.start + 20].lstrip().startswith("#")

    def test_fenced_headings_skipped(self) -> None:
        entries = parse_outline(SAMPLE)
        assert "# Not a heading" not in [e.title for e in entries]
        assert "Not a heading" not in [e.title for e in entries]

    def test_no_headings(self) -> None:
        assert parse_outline("Just text, no headings.") == []

    def test_section_end_boundaries(self) -> None:
        entries = parse_outline(SAMPLE)
        intro = entries[0]
        # Intro spans until the next heading (Sub A).
        assert "Intro text here." in SAMPLE[intro.start : intro.end]
        assert "Alpha content" not in SAMPLE[intro.start : intro.end]


class TestReadSection:
    def test_read_by_title(self, tmp_path) -> None:
        populate(tmp_path)
        client = make_client()
        text, info = read_section(client, tmp_path, "2611.33214", section="Sub A")
        assert "Alpha content." in text
        assert "Beta content" not in text
        assert info["is_truncated"] is False

    def test_read_by_substring(self, tmp_path) -> None:
        populate(tmp_path)
        client = make_client()
        text, info = read_section(client, tmp_path, "2611.33214", section="method")
        assert "Method text." in text
        assert info["is_truncated"] is False

    def test_unknown_section_raises(self, tmp_path) -> None:
        populate(tmp_path)
        client = make_client()
        with pytest.raises(LookupError, match="No section matching"):
            read_section(client, tmp_path, "2611.33214", section="Nope")

    def test_read_by_offset_range(self, tmp_path) -> None:
        populate(tmp_path)
        client = make_client()
        text, info = read_section(client, tmp_path, "2611.33214", start=0, end=30)
        assert len(text) <= 30
        assert info["is_truncated"] is False

    def test_no_heading_fallback_bounded(self, tmp_path) -> None:
        populate(tmp_path, markdown="x" * 5000)
        client = make_client()
        text, info = read_section(client, tmp_path, "2611.33214", max_chars=100)
        assert len(text) <= 100 + 60  # bound + truncation notice
        assert "truncated" in text
        assert info["is_truncated"] is True
        # content_length is the full slice length, returned_chars the window.
        assert info["content_length"] == 5000
        assert info["returned_chars"] == 100

    def test_max_chars_bound(self, tmp_path) -> None:
        populate(tmp_path)
        client = make_client()
        text, info = read_section(client, tmp_path, "2611.33214", section="Intro", max_chars=5)
        assert "truncated" in text
        assert info["is_truncated"] is True
        assert info["returned_chars"] == 5
        assert info["content_length"] > 5


class TestReadChunk:
    def test_bounded_window_with_metadata(self, tmp_path) -> None:
        populate(tmp_path, markdown="x" * 500)
        client = make_client()
        text, info = read_chunk(client, tmp_path, "2611.33214", start=10, max_chars=50)
        assert text == "x" * 50
        assert info == {
            "content_length": 500,
            "returned_chars": 50,
            "next_start": 60,
            "is_truncated": True,
        }

    def test_last_window_reports_no_more(self, tmp_path) -> None:
        populate(tmp_path, markdown="x" * 100)
        client = make_client()
        text, info = read_chunk(client, tmp_path, "2611.33214", start=80, max_chars=50)
        assert text == "x" * 20
        assert info["next_start"] is None
        assert info["is_truncated"] is False

    def test_full_returns_remainder(self, tmp_path) -> None:
        populate(tmp_path, markdown="x" * 500)
        client = make_client()
        text, info = read_chunk(client, tmp_path, "2611.33214", start=400, full=True)
        assert text == "x" * 100
        assert info["next_start"] is None
        assert info["is_truncated"] is False


class TestSearchText:
    def test_finds_matches_with_headings_and_offsets(self, tmp_path) -> None:
        populate(tmp_path)
        client = make_client()
        matches, total = search_text(client, tmp_path, "2611.33214", "content")
        assert total == 2
        assert [m["heading"] for m in matches] == ["Sub A", "Sub B"]
        assert all(m["offset"] >= 0 for m in matches)

    def test_case_insensitive_and_capped(self, tmp_path) -> None:
        populate(tmp_path, markdown="ab ab ab ab")
        client = make_client()
        matches, total = search_text(client, tmp_path, "2611.33214", "AB", max_matches=2)
        assert total == 4
        assert len(matches) == 2

    def test_no_matches(self, tmp_path) -> None:
        populate(tmp_path)
        client = make_client()
        matches, total = search_text(client, tmp_path, "2611.33214", "zzz")
        assert matches == []
        assert total == 0
