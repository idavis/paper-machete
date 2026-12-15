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

    def test_version_suffix_is_stripped(self) -> None:
        # Semantic Scholar 404s on versioned arXiv IDs; strip the vN suffix.
        assert _normalize_ref("2201.00978v1") == "ArXiv:2201.00978"
        assert _normalize_ref("ArXiv:2201.00978v1") == "ArXiv:2201.00978"
        assert _normalize_ref("ArXiv:2201.00978v12") == "ArXiv:2201.00978"
        # Old-style IDs with a version suffix too.
        assert _normalize_ref("cond-mat/0701234v2") == "ArXiv:cond-mat/0701234"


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
    # Structured tools return a CallToolResult; text lives in its first content block.
    if hasattr(result, "content"):
        return result.content[0].text
    return result[0]["text"]


async def _call_result(server: MCPServer[object], name: str, args: dict):
    """Call a tool and return the raw result (CallToolResult for structured tools)."""
    tool = next(t for t in server._tool_manager.list_tools() if t.name == name)
    return await tool.fn_metadata.call_fn(tool.fn, tool.is_async, args)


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
async def test_get_citations_pagination() -> None:
    # A full page with no API total is treated as possibly-more, so the tool
    # suggests the next page via next_offset and a next_action.
    full_page = {
        "data": [
            {"citingPaper": {"paperId": f"c{i}", "title": f"Citing {i}", "year": 2020}}
            for i in range(2)
        ]
    }
    seen_offsets: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_offsets.append(request.url.params.get("offset", ""))
        return httpx.Response(200, json=full_page)

    server = make_server(handler)
    result = await _call_result(server, "get_citations", {"paper_ref": "2401.12345", "limit": 2})
    # Union return types validate against a {"result": ...} envelope.
    sc = result.structured_content["result"]
    assert sc["offset"] == 0
    assert sc["total"] is None
    assert sc["has_more"] is True
    assert sc["next_offset"] == 2
    assert sc["next_actions"][0]["tool"] == "get_citations"
    assert sc["next_actions"][0]["args"]["offset"] == 2
    assert seen_offsets == ["0"]

    # An explicit offset is forwarded to the API.
    await _call_result(
        server, "get_citations", {"paper_ref": "2401.12345", "limit": 2, "offset": 2}
    )
    assert seen_offsets == ["0", "2"]


@pytest.mark.anyio
async def test_get_citations_total_ends_pagination() -> None:
    # When the API reports a total and the page reaches it, there is no next page.
    response = {"total": 1, "data": [{"citingPaper": {"paperId": "c1", "title": "Only One"}}]}
    server = make_server(lambda request: httpx.Response(200, json=response))
    result = await _call_result(server, "get_citations", {"paper_ref": "2401.12345", "limit": 5})
    sc = result.structured_content["result"]
    assert sc["total"] == 1
    assert sc["has_more"] is False
    assert sc["next_offset"] is None
    assert not any(a["tool"] == "get_citations" for a in sc["next_actions"])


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
async def test_get_citation_contexts_paginates() -> None:
    """A full page reports next_offset so a model can keep walking citations."""
    page = {
        "total": 3,
        "data": [
            {
                "contexts": [f"mention {i}"],
                "intents": ["background"],
                "isInfluential": False,
                "citingPaper": {"paperId": f"c{i}", "title": f"Citing {i}", "year": 2020},
            }
            for i in range(2)
        ],
    }
    server = make_server(lambda request: httpx.Response(200, json=page))
    result = await _call_result(
        server, "get_citation_contexts", {"paper_ref": "2401.12345", "limit": 2}
    )
    sc = result.structured_content["result"]
    assert sc["total"] == 3
    assert sc["has_more"] is True
    assert sc["next_offset"] == 2
    assert sc["next_actions"][0]["tool"] == "get_citation_contexts"
    assert sc["next_actions"][0]["args"]["offset"] == 2
    assert "of 3, offset 0" in result.content[0].text


@pytest.mark.anyio
async def test_scholar_abstract_mode_bounds_abstracts() -> None:
    """Abstracts default to a bounded snippet; 'full' and 'none' change that."""
    long_abstract = "word " * 300  # 1500 chars
    response = {"data": [{"paperId": "p1", "title": "T", "abstract": long_abstract}]}
    server = make_server(lambda request: httpx.Response(200, json=response))

    result = await _call_result(server, "search_scholar", {"query": "x"})
    text = result.content[0].text
    assert "…" in text
    assert len(text) < len(long_abstract)
    assert result.structured_content["result"]["papers"][0]["abstract"].endswith("…")

    result = await _call_result(server, "search_scholar", {"query": "x", "abstract_mode": "full"})
    assert long_abstract.strip() in result.content[0].text
    assert result.structured_content["result"]["papers"][0]["abstract"] == long_abstract

    result = await _call_result(server, "search_scholar", {"query": "x", "abstract_mode": "none"})
    assert "Abstract:" not in result.content[0].text
    assert result.structured_content["result"]["papers"][0]["abstract"] is None


@pytest.mark.anyio
async def test_empty_results_suggest_recovery_actions() -> None:
    """Empty result sets are not dead ends: they carry next_actions."""
    # search_scholar with no matches suggests the arXiv keyword search.
    server = make_server(lambda request: httpx.Response(200, json={"data": []}))
    result = await _call_result(server, "search_scholar", {"query": "zzz-nothing"})
    assert "No papers found" in result.content[0].text
    actions = result.structured_content["result"]["next_actions"]
    assert actions[0]["tool"] == "search_papers"

    # get_citations with no matches suggests the opposite direction.
    server = make_server(lambda request: httpx.Response(200, json={"data": []}))
    result = await _call_result(
        server, "get_citations", {"paper_ref": "2401.12345", "direction": "citations"}
    )
    actions = result.structured_content["result"]["next_actions"]
    assert actions[0]["tool"] == "get_citations"
    assert actions[0]["args"]["direction"] == "references"

    # get_citation_contexts with no matches suggests the citation graph.
    server = make_server(lambda request: httpx.Response(200, json={"data": []}))
    result = await _call_result(server, "get_citation_contexts", {"paper_ref": "2401.12345"})
    actions = result.structured_content["result"]["next_actions"]
    assert actions[0]["tool"] == "get_citations"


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
