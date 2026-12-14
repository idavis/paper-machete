"""Tests for baseline search/metadata tools."""

from __future__ import annotations

import httpx
import pytest
from mcp.server import MCPServer

from paper_machete.arxiv_client import ArxivClient, RateLimiter
from paper_machete.tools_baseline import register_tools, render_records
from tests.test_arxiv_client import ATOM_RESPONSE


def make_client(handler) -> ArxivClient:
    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    return ArxivClient(http_client=http, rate_limiter=RateLimiter(min_interval=0.0))


def test_render_record_includes_key_fields() -> None:
    client = make_client(lambda request: httpx.Response(200, text=ATOM_RESPONSE))
    records = client.get_by_ids(["2611.33214"])
    text = render_records(records)
    assert "A Paper With Newlines" in text
    assert "2611.33214" in text
    assert "Alice Author" in text
    assert "hep-th" in text
    assert "10.1000/xyz" in text


def test_render_records_empty() -> None:
    assert render_records([]) == "No papers found."


@pytest.mark.anyio
async def test_search_papers_tool_registered_and_callable(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params.get("search_query") == "all:transformer"
        return httpx.Response(200, text=ATOM_RESPONSE)

    client = make_client(handler)
    server = MCPServer(name="t", version="0.0.0")
    register_tools(server, client, tmp_path)

    # Call the registered tool function directly via the server's tool registry.
    # `tool.fn` is the raw handler; invoke it the way the framework does so
    # async handlers are awaited and sync ones run in a worker thread.
    tool = next(t for t in server._tool_manager.list_tools() if t.name == "search_papers")
    result = await tool.fn_metadata.call_fn(
        tool.fn, tool.is_async, {"query": "all:transformer", "max_results": 5}
    )
    assert result[0]["type"] == "text"
    assert "A Paper With Newlines" in result[0]["text"]


@pytest.mark.anyio
async def test_search_papers_snippet_and_pagination_footer(tmp_path) -> None:
    long_abstract = "word " * 200  # 1000 chars
    xml = ATOM_RESPONSE.replace("Abstract text here.", long_abstract.strip())
    client = make_client(lambda request: httpx.Response(200, text=xml))
    server = MCPServer(name="t", version="0.0.0")
    register_tools(server, client, tmp_path)

    tool = next(t for t in server._tool_manager.list_tools() if t.name == "search_papers")
    result = await tool.fn_metadata.call_fn(
        tool.fn, tool.is_async, {"query": "all:transformer", "max_results": 2}
    )
    text = result[0]["text"]
    # Default snippet mode truncates the abstract and reports pagination.
    assert "…" in text
    assert long_abstract.strip() not in text
    assert "42 total matches" in text
    assert "has_more=true" in text
    assert "next_start=2" in text

    result = await tool.fn_metadata.call_fn(
        tool.fn, tool.is_async, {"query": "all:transformer", "abstract_mode": "full"}
    )
    assert long_abstract.strip() in result[0]["text"]

    result = await tool.fn_metadata.call_fn(
        tool.fn, tool.is_async, {"query": "all:transformer", "abstract_mode": "none"}
    )
    assert "Abstract text here" not in result[0]["text"]


@pytest.mark.anyio
async def test_search_papers_rejects_bad_abstract_mode(tmp_path) -> None:
    client = make_client(lambda request: httpx.Response(200, text=ATOM_RESPONSE))
    server = MCPServer(name="t", version="0.0.0")
    register_tools(server, client, tmp_path)

    tool = next(t for t in server._tool_manager.list_tools() if t.name == "search_papers")
    with pytest.raises(ValueError):
        await tool.fn_metadata.call_fn(
            tool.fn, tool.is_async, {"query": "all:x", "abstract_mode": "bogus"}
        )


@pytest.mark.anyio
async def test_get_metadata_tool_registered_and_callable(tmp_path) -> None:
    client = make_client(lambda request: httpx.Response(200, text=ATOM_RESPONSE))
    server = MCPServer(name="t", version="0.0.0")
    register_tools(server, client, tmp_path)

    tool = next(t for t in server._tool_manager.list_tools() if t.name == "get_metadata")
    result = await tool.fn_metadata.call_fn(tool.fn, tool.is_async, {"ids": ["2611.33214"]})
    assert "A Paper With Newlines" in result[0]["text"]


@pytest.mark.anyio
async def test_get_metadata_rejects_empty_ids(tmp_path) -> None:
    client = make_client(lambda request: httpx.Response(200, text=ATOM_RESPONSE))
    server = MCPServer(name="t", version="0.0.0")
    register_tools(server, client, tmp_path)

    tool = next(t for t in server._tool_manager.list_tools() if t.name == "get_metadata")
    with pytest.raises(ValueError):
        await tool.fn_metadata.call_fn(tool.fn, tool.is_async, {"ids": []})


@pytest.mark.anyio
async def test_search_papers_semantic_reranks_with_backend(tmp_path, monkeypatch) -> None:
    from paper_machete import semantic as sem
    from tests.test_semantic import StubBackend

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=ATOM_RESPONSE)

    client = make_client(handler)
    server = MCPServer(name="t", version="0.0.0")
    register_tools(server, client, tmp_path)

    monkeypatch.setattr(sem, "resolve_backend", lambda: StubBackend())
    tool = next(t for t in server._tool_manager.list_tools() if t.name == "search_papers_semantic")
    result = await tool.fn_metadata.call_fn(
        tool.fn, tool.is_async, {"query": "quantum", "max_results": 5}
    )
    text = result[0]["text"]
    assert "Semantic ranking for: quantum" in text
    assert "similarity" in text
    assert "A Paper With Newlines" in text


@pytest.mark.anyio
async def test_search_papers_semantic_falls_back_without_backend(tmp_path, monkeypatch) -> None:
    from paper_machete import semantic as sem

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=ATOM_RESPONSE)

    client = make_client(handler)
    server = MCPServer(name="t", version="0.0.0")
    register_tools(server, client, tmp_path)

    monkeypatch.setattr(sem, "resolve_backend", lambda: None)
    monkeypatch.delenv("PAPER_MACHETE_EMBED_URL", raising=False)
    tool = next(t for t in server._tool_manager.list_tools() if t.name == "search_papers_semantic")
    result = await tool.fn_metadata.call_fn(
        tool.fn, tool.is_async, {"query": "quantum", "max_results": 5}
    )
    text = result[0]["text"]
    assert "No embedding backend available" in text
