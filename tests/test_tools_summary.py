"""Tests for the orientation and batch tools: get_paper_summary, read_papers."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from mcp.server import MCPServer

from paper_machete.arxiv_client import ArxivClient, RateLimiter
from paper_machete.scholar_client import ScholarClient
from paper_machete.tools_summary import register_summary_tools
from tests.test_cache_read import populate_cache


def make_client(handler) -> ArxivClient:
    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    return ArxivClient(http_client=http, rate_limiter=RateLimiter(min_interval=0.0))


def make_server(tmp_path: Path, handler, scholar_handler=None) -> MCPServer[object]:
    server: MCPServer[object] = MCPServer(name="t", version="0.0.0")
    scholar = None
    if scholar_handler is not None:
        scholar = ScholarClient(
            http_client=httpx.Client(transport=httpx.MockTransport(scholar_handler)),
            api_key="test-key",
            min_interval=0.0,
        )
    register_summary_tools(server, make_client(handler), tmp_path, scholar)
    return server


def no_network(request: httpx.Request) -> httpx.Response:
    raise AssertionError("no network expected")


class TestGetPaperSummary:
    @pytest.mark.anyio
    async def test_cached_paper_summarizes_without_network(self, tmp_path: Path) -> None:
        dest = populate_cache(tmp_path)
        # Richer meta so the summary has real fields to report.
        meta = json.loads((dest / "meta.json").read_text())
        meta.update(
            {
                "title": "A Cached Paper",
                "authors": ["Alice Author", "Bob Builder"],
                "categories": ["hep-th"],
                "published": "2026-11-18T00:00:00Z",
                "doi": "10.1000/xyz",
                "abstract": "An abstract about cached papers.",
                "conversion_tier": "latex",
                "conversion_warnings": ["a warning"],
            }
        )
        (dest / "meta.json").write_text(json.dumps(meta))

        server = make_server(tmp_path, no_network)
        tool = next(t for t in server._tool_manager.list_tools() if t.name == "get_paper_summary")
        result = await tool.fn_metadata.call_fn(tool.fn, tool.is_async, {"id": "2611.33214"})

        text = result.content[0].text
        assert "A Cached Paper" in text
        assert "Alice Author" in text
        assert "cache: hit" in text
        assert "tier: latex" in text
        assert "a warning" in text
        assert "Outline:" in text

        # Union return types validate against a {"result": ...} envelope.
        sc = result.structured_content["result"]
        assert sc["cached"] is True
        assert sc["title"] == "A Cached Paper"
        assert sc["authors"] == ["Alice Author", "Bob Builder"]
        assert sc["conversion_tier"] == "latex"
        assert sc["conversion_warnings"] == ["a warning"]
        assert sc["sections"][0]["title"] == "Cached Paper"
        # The token-budget hint estimates the whole document.
        assert sc["approx_tokens"] == (len("# Cached Paper\n\nCached body text.") + 3) // 4
        # The follow-up points at the first outlined section.
        assert sc["next_actions"][0]["tool"] == "read_paper_section"
        assert sc["next_actions"][0]["args"]["section"] == "Cached Paper"

    @pytest.mark.anyio
    async def test_publishes_output_schema(self, tmp_path: Path) -> None:
        server = make_server(tmp_path, no_network)
        tool = next(t for t in server._tool_manager.list_tools() if t.name == "get_paper_summary")
        assert tool.output_schema is not None
        # The success/error union publishes a `result` envelope whose anyOf
        # refs cover both shapes.
        result_schema = tool.output_schema["properties"]["result"]
        ref_names = {ref["$ref"].rsplit("/", 1)[-1] for ref in result_schema["anyOf"]}
        assert ref_names == {"PaperSummaryResult", "ErrorResult"}
        defs = tool.output_schema["$defs"]
        assert "next_actions" in defs["PaperSummaryResult"]["properties"]
        assert "sections" in defs["PaperSummaryResult"]["properties"]
        assert "error_kind" in defs["ErrorResult"]["properties"]

    @pytest.mark.anyio
    async def test_flat_text_without_headings_suggests_read_paper(self, tmp_path: Path) -> None:
        dest = populate_cache(tmp_path)
        (dest / "paper.md").write_text("Just flat text with no headings at all.")
        server = make_server(tmp_path, no_network)
        tool = next(t for t in server._tool_manager.list_tools() if t.name == "get_paper_summary")
        result = await tool.fn_metadata.call_fn(tool.fn, tool.is_async, {"id": "2611.33214"})
        assert "no headings" in result.content[0].text
        sc = result.structured_content["result"]
        assert sc["sections"] == []
        assert sc["next_actions"][0]["tool"] == "read_paper"

    @pytest.mark.anyio
    async def test_includes_tldr_when_available(self, tmp_path: Path) -> None:
        populate_cache(tmp_path)

        def scholar_handler(request: httpx.Request) -> httpx.Response:
            assert "/paper/ArXiv:2611.33214" in request.url.path
            return httpx.Response(200, json={"tldr": {"text": "A one-line summary."}})

        server = make_server(tmp_path, no_network, scholar_handler=scholar_handler)
        tool = next(t for t in server._tool_manager.list_tools() if t.name == "get_paper_summary")
        result = await tool.fn_metadata.call_fn(tool.fn, tool.is_async, {"id": "2611.33214"})
        assert "TLDR: A one-line summary." in result.content[0].text
        assert result.structured_content["result"]["tldr"] == "A one-line summary."

    @pytest.mark.anyio
    async def test_tldr_failure_is_silent(self, tmp_path: Path) -> None:
        populate_cache(tmp_path)

        def scholar_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(429, text="slow down")

        server = make_server(tmp_path, no_network, scholar_handler=scholar_handler)
        tool = next(t for t in server._tool_manager.list_tools() if t.name == "get_paper_summary")
        result = await tool.fn_metadata.call_fn(tool.fn, tool.is_async, {"id": "2611.33214"})
        # The summary still succeeds; the TLDR is simply absent.
        assert "cache: hit" in result.content[0].text
        assert "TLDR" not in result.content[0].text
        assert result.structured_content["result"]["tldr"] is None


class TestReadPapers:
    @pytest.mark.anyio
    async def test_batch_reads_cached_papers(self, tmp_path: Path) -> None:
        populate_cache(tmp_path)
        server = make_server(tmp_path, no_network)
        tool = next(t for t in server._tool_manager.list_tools() if t.name == "read_papers")
        result = await tool.fn_metadata.call_fn(
            tool.fn, tool.is_async, {"ids": ["2611.33214"], "max_chars": 100}
        )
        text = result.content[0].text
        assert "===== 2611.33214 =====" in text
        assert "Cached body text." in text
        assert "complete]" in text

        sc = result.structured_content["result"]
        assert len(sc["papers"]) == 1
        paper = sc["papers"][0]
        assert paper["status"] == "ok"
        assert paper["is_truncated"] is False
        # Per-paper token-budget hint for the returned window (the chunk is
        # the whole document here: heading + body).
        assert paper["approx_tokens"] == (len("# Cached Paper\n\nCached body text.") + 3) // 4
        assert "Cached body text." in paper["text"]
        assert sc["next_actions"] == []

    @pytest.mark.anyio
    async def test_truncated_paper_suggests_continuation(self, tmp_path: Path) -> None:
        populate_cache(tmp_path)
        server = make_server(tmp_path, no_network)
        tool = next(t for t in server._tool_manager.list_tools() if t.name == "read_papers")
        result = await tool.fn_metadata.call_fn(
            tool.fn, tool.is_async, {"ids": ["2611.33214"], "max_chars": 10}
        )
        assert "next_start=10" in result.content[0].text
        sc = result.structured_content["result"]
        assert sc["papers"][0]["is_truncated"] is True
        assert sc["papers"][0]["next_start"] == 10
        assert sc["next_actions"][0]["tool"] == "read_papers"
        assert sc["next_actions"][0]["args"]["start"] == 10
        # The suggested continuation carries the caller's window size, so
        # following it pages instead of returning the default window.
        assert sc["next_actions"][0]["args"]["max_chars"] == 10

    @pytest.mark.anyio
    async def test_one_failure_does_not_fail_the_batch(self, tmp_path: Path) -> None:
        populate_cache(tmp_path)

        def handler(request: httpx.Request) -> httpx.Response:
            # The uncached ID's version resolution 404s; the cached one needs
            # no network.
            return httpx.Response(404, text="not found")

        server = make_server(tmp_path, handler)
        tool = next(t for t in server._tool_manager.list_tools() if t.name == "read_papers")
        result = await tool.fn_metadata.call_fn(
            tool.fn, tool.is_async, {"ids": ["2611.33214", "9999.99999"]}
        )
        text = result.content[0].text
        assert "Cached body text." in text  # the good paper still read
        assert "[error: not_found" in text  # the bad one reported inline, classified

        sc = result.structured_content["result"]
        statuses = {p["id"]: p["status"] for p in sc["papers"]}
        assert statuses == {"2611.33214": "ok", "9999.99999": "error"}
        # The failed entry carries the same classification vocabulary as
        # single-paper errors.
        failed = next(p for p in sc["papers"] if p["id"] == "9999.99999")
        assert failed["error_kind"] == "not_found"
        assert failed["retryable"] is False
        # The failed paper gets a metadata-check follow-up.
        assert any(
            a["tool"] == "get_metadata" and a["args"]["ids"] == ["9999.99999"]
            for a in sc["next_actions"]
        )

    @pytest.mark.anyio
    async def test_rejects_empty_and_oversized_batches(self, tmp_path: Path) -> None:
        # Input-validation mistakes are classified bad_request errors (not
        # protocol exceptions), so a model can read error_kind/retryable.
        server = make_server(tmp_path, no_network)
        tool = next(t for t in server._tool_manager.list_tools() if t.name == "read_papers")
        result = await tool.fn_metadata.call_fn(tool.fn, tool.is_async, {"ids": []})
        sc = result.structured_content["result"]
        assert sc["error_kind"] == "bad_request"
        assert sc["retryable"] is False
        assert "ids must not be empty" in result.content[0].text

        result = await tool.fn_metadata.call_fn(
            tool.fn, tool.is_async, {"ids": [f"2611.{i:05d}" for i in range(11)]}
        )
        sc = result.structured_content["result"]
        assert sc["error_kind"] == "bad_request"
        assert "at most 10 IDs" in result.content[0].text

    @pytest.mark.anyio
    async def test_publishes_output_schema(self, tmp_path: Path) -> None:
        server = make_server(tmp_path, no_network)
        tool = next(t for t in server._tool_manager.list_tools() if t.name == "read_papers")
        assert tool.output_schema is not None
        # Union return: the schema is a {"result": ReadPapersResult|ErrorResult}
        # envelope; the payload fields live under the ReadPapersResult def.
        defs = tool.output_schema.get("$defs", {})
        assert "ReadPapersResult" in defs
        assert "papers" in defs["ReadPapersResult"]["properties"]
        assert "next_actions" in defs["ReadPapersResult"]["properties"]
