"""Invocation tests for the Semantic Scholar tool surface and ref normalization."""

from __future__ import annotations

import httpx
import pytest
from mcp.server import MCPServer

from paper_machete.scholar_client import ScholarClient
from paper_machete.tools_scholar import _normalize_ref, register_scholar_tools
from tests.test_scholar import (
    CITATIONS_RESPONSE,
    CONTEXTS_RESPONSE,
    REFERENCES_RESPONSE,
    SEARCH_RESPONSE,
)


class TestNormalizeRef:
    def test_new_style_arxiv_id(self) -> None:
        assert _normalize_ref("2401.12345") == "ArXiv:2401.12345"

    def test_old_style_arxiv_id_with_slash_is_not_a_doi(self) -> None:
        # Regression: the slash heuristic misclassified old-style arXiv IDs.
        assert _normalize_ref("cond-mat/0701234") == "ArXiv:cond-mat/0701234"

    def test_bare_doi(self) -> None:
        assert _normalize_ref("10.1000/journal.2024") == "DOI:10.1000/journal.2024"

    def test_doi_url_prefix_is_stripped_not_double_prefixed(self) -> None:
        # Regression: https://doi.org/... was double-prefixed as DOI:https://...
        assert _normalize_ref("https://doi.org/10.1000/journal.2024") == "DOI:10.1000/journal.2024"
        assert _normalize_ref("http://doi.org/10.1000/journal.2024") == "DOI:10.1000/journal.2024"

    def test_existing_prefixes_pass_through(self) -> None:
        assert _normalize_ref("ArXiv:2401.12345") == "ArXiv:2401.12345"
        assert _normalize_ref("doi:10.1000/x") == "DOI:10.1000/x"
        assert _normalize_ref("corpusid:123") == "corpusid:123"


def make_scholar(handler) -> ScholarClient:
    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    return ScholarClient(http_client=http, api_key="test-key", min_interval=0.0)


def make_server(handler) -> MCPServer[object]:
    server: MCPServer[object] = MCPServer(name="t", version="0.0.0")
    register_scholar_tools(server, make_scholar(handler))
    return server


async def call(server: MCPServer[object], name: str, args: dict) -> str:
    tool = next(t for t in server._tool_manager.list_tools() if t.name == name)
    result = await tool.fn_metadata.call_fn(tool.fn, tool.is_async, args)
    return result[0]["text"]


@pytest.mark.anyio
async def test_search_scholar_tool(tmp_path) -> None:
    server = make_server(lambda request: httpx.Response(200, json=SEARCH_RESPONSE))
    text = await call(server, "search_scholar", {"query": "transformer"})
    assert "Attention Is All You Need" in text
    assert "1706.03762" in text


@pytest.mark.anyio
async def test_search_scholar_clamps_limit() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.params.get("limit", ""))
        return httpx.Response(200, json=SEARCH_RESPONSE)

    server = make_server(handler)
    await call(server, "search_scholar", {"query": "x", "limit": 9999})
    assert seen[-1] == "50"
    await call(server, "search_scholar", {"query": "x", "limit": 0})
    assert seen[-1] == "1"


@pytest.mark.anyio
async def test_get_citations_tool(tmp_path) -> None:
    server = make_server(lambda request: httpx.Response(200, json=CITATIONS_RESPONSE))
    text = await call(server, "get_citations", {"paper_ref": "2401.12345"})
    assert "Citations" in text
    assert "Citing Paper" in text


@pytest.mark.anyio
async def test_get_citations_references_direction() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/references")
        return httpx.Response(200, json=REFERENCES_RESPONSE)

    server = make_server(handler)
    text = await call(
        server, "get_citations", {"paper_ref": "10.1000/x", "direction": "references"}
    )
    assert "References" in text
    assert "Cited Paper" in text


@pytest.mark.anyio
async def test_get_citation_contexts_tool() -> None:
    server = make_server(lambda request: httpx.Response(200, json=CONTEXTS_RESPONSE))
    text = await call(server, "get_citation_contexts", {"paper_ref": "2401.12345"})
    assert "The transformer is widely used." in text
    assert "background" in text


@pytest.mark.anyio
async def test_get_paper_tldr_tool() -> None:
    server = make_server(
        lambda request: httpx.Response(
            200, json={"tldr": {"text": "The transformer architecture."}}
        )
    )
    text = await call(server, "get_paper_tldr", {"paper_ref": "1706.03762"})
    assert "transformer architecture" in text


@pytest.mark.anyio
async def test_get_paper_tldr_missing() -> None:
    server = make_server(lambda request: httpx.Response(200, json={"paperId": "x"}))
    text = await call(server, "get_paper_tldr", {"paper_ref": "x"})
    assert "No TLDR available" in text


@pytest.mark.anyio
async def test_scholar_error_is_surfaced_not_raised() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="slow down")

    server = make_server(handler)
    text = await call(server, "search_scholar", {"query": "x"})
    assert "Rate limited" in text
