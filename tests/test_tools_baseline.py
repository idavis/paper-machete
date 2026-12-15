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
    assert result.content[0].type == "text"
    assert "A Paper With Newlines" in result.content[0].text
    # Structured payload carries the same facts as discrete fields.
    assert result.structured_content["returned"] == 2
    assert result.structured_content["papers"][0]["id"] == "2611.33214v1"
    assert result.structured_content["papers"][0]["title"] == "A Paper With Newlines"
    # next_actions suggest concrete follow-ups derived from the results.
    suggested = {a["tool"] for a in result.structured_content["next_actions"]}
    assert "read_paper" in suggested
    assert "get_paper_outline" in suggested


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
    text = result.content[0].text
    # Default snippet mode truncates the abstract and reports pagination.
    assert "…" in text
    assert long_abstract.strip() not in text
    assert "42 total matches" in text
    assert "has_more=true" in text
    assert "next_start=2" in text
    # The structured payload mirrors pagination and the snippet abstract.
    sc = result.structured_content
    assert sc["has_more"] is True
    assert sc["next_start"] == 2
    assert sc["papers"][0]["abstract"].endswith("…")
    # A paging next_action is suggested when more matches remain.
    assert any(
        a["tool"] == "search_papers" and a["args"].get("start") == 2 for a in sc["next_actions"]
    )

    result = await tool.fn_metadata.call_fn(
        tool.fn, tool.is_async, {"query": "all:transformer", "abstract_mode": "full"}
    )
    assert long_abstract.strip() in result.content[0].text

    result = await tool.fn_metadata.call_fn(
        tool.fn, tool.is_async, {"query": "all:transformer", "abstract_mode": "none"}
    )
    assert "Abstract text here" not in result.content[0].text
    assert result.structured_content["papers"][0]["abstract"] is None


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
async def test_search_papers_sort_by_submitted_date(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params.get("sortBy") == "submittedDate"
        return httpx.Response(200, text=ATOM_RESPONSE)

    client = make_client(handler)
    server = MCPServer(name="t", version="0.0.0")
    register_tools(server, client, tmp_path)

    tool = next(t for t in server._tool_manager.list_tools() if t.name == "search_papers")
    result = await tool.fn_metadata.call_fn(
        tool.fn, tool.is_async, {"query": "all:transformer", "sort_by": "submittedDate"}
    )
    assert result.structured_content["sort_by"] == "submittedDate"
    # The paging suggestion carries the sort so the next page keeps the order.
    paging = next(
        a for a in result.structured_content["next_actions"] if a["tool"] == "search_papers"
    )
    assert paging["args"]["sort_by"] == "submittedDate"

    with pytest.raises(ValueError):
        await tool.fn_metadata.call_fn(
            tool.fn, tool.is_async, {"query": "all:x", "sort_by": "bogus"}
        )


@pytest.mark.anyio
async def test_get_metadata_tool_registered_and_callable(tmp_path) -> None:
    client = make_client(lambda request: httpx.Response(200, text=ATOM_RESPONSE))
    server = MCPServer(name="t", version="0.0.0")
    register_tools(server, client, tmp_path)

    tool = next(t for t in server._tool_manager.list_tools() if t.name == "get_metadata")
    result = await tool.fn_metadata.call_fn(tool.fn, tool.is_async, {"ids": ["2611.33214"]})
    assert "A Paper With Newlines" in result.content[0].text
    # Structured payload carries the record and a read_paper follow-up.
    assert result.structured_content["papers"][0]["id"] == "2611.33214v1"
    assert any(a["tool"] == "read_paper" for a in result.structured_content["next_actions"])
    # Nothing cached yet: the cache probe reports an empty list.
    assert result.structured_content["cached"] == []


@pytest.mark.anyio
async def test_get_metadata_reports_cached_ids(tmp_path) -> None:
    """The cache probe flags IDs already in the local cache (no network)."""
    from tests.test_cache_read import populate_cache

    populate_cache(tmp_path, arxiv_id="2611.33214")
    client = make_client(lambda request: httpx.Response(200, text=ATOM_RESPONSE))
    server = MCPServer(name="t", version="0.0.0")
    register_tools(server, client, tmp_path)

    tool = next(t for t in server._tool_manager.list_tools() if t.name == "get_metadata")
    result = await tool.fn_metadata.call_fn(tool.fn, tool.is_async, {"ids": ["2611.33214"]})
    assert result.structured_content["cached"] == ["2611.33214v1"]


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
    text = result.content[0].text
    assert "Semantic ranking for: quantum" in text
    assert "similarity" in text
    assert "A Paper With Newlines" in text
    # Structured payload carries ranked results with similarity scores.
    assert result.structured_content["results"][0]["similarity"] is not None
    assert result.structured_content["results"][0]["id"] == "2611.33214v1"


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
    text = result.content[0].text
    assert "No embedding backend available" in text
