"""Real MCP client handshake against the stdio server.

Uses the official SDK client over a subprocess stdio transport - the same
path a generic MCP client (Copilot, Claude) takes.

The child server runs with a controlled environment: a temporary cache
root, no Semantic Scholar key, and no embedding backend (the keyword
fallback answers semantic calls). Only the deliberate scholar error-path
calls below touch the network, and they tolerate rate limiting.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_PARAMS = StdioServerParameters(
    command=sys.executable,
    args=["-m", "paper_machete.server"],
)

# The full tool surface, in registration order. The handshake test pins the
# exact set (a new tool must be added here deliberately); the structured
# contract test derives its expectations from this list, so the two can
# never drift apart.
EXPECTED_TOOLS = [
    "search_papers",
    "get_metadata",
    "get_paper_summary",
    "read_paper",
    "read_papers",
    "get_paper_outline",
    "read_paper_section",
    "search_paper_text",
    "search_cache_text",
    "list_cached_papers",
    "get_paper_formats",
    "get_latex_source",
    "list_latex_sections",
    "get_latex_section",
    "prune_cache_sources",
    "export_citations",
    "find_related_papers",
    "semantic_search",
    "add_watch",
    "list_watches",
    "remove_watch",
    "check_watches",
    "read_local_pdf",
    "search_scholar",
    "get_citations",
    "get_citation_contexts",
    "get_paper_tldr",
    "resolve_doi",
    "fetch_oa_pdf",
    "search_papers_semantic",
]

# Tools that must publish an outputSchema and return structured content on
# the wire. `search_papers` is exercised end-to-end below; the rest are
# checked for schema publication here (calling them would hit live APIs).
STRUCTURED_TOOLS = set(EXPECTED_TOOLS)

# The vocabulary of classified error kinds (see structured.py).
ERROR_KINDS = {
    "rate_limited",
    "not_found",
    "bad_request",
    "server_error",
    "network",
    "unknown",
}


def child_env(cache_root: Path) -> dict[str, str]:
    """A deterministic environment for the child server.

    Strips optional-feature variables a developer's shell might set (an
    embedding URL or Semantic Scholar key would change what the test
    exercises) and points the cache at a seeded temporary root.
    """
    env = dict(os.environ)
    for key in (
        "PAPER_MACHETE_EMBED_URL",
        "PAPER_MACHETE_EMBED_API_KEY",
        "PAPER_MACHETE_EMBED_MODEL",
        "SEMANTIC_SCHOLAR_API_KEY",
        "UNPAYWALL_EMAIL",
    ):
        env.pop(key, None)
    env["PAPER_MACHETE_CACHE_DIR"] = str(cache_root)
    return env


@pytest.mark.anyio
async def test_stdio_handshake() -> None:
    async with stdio_client(SERVER_PARAMS) as (read, write):
        async with ClientSession(read, write) as session:
            result = await session.initialize()
            assert result.server_info.name == "paper-machete"
            tools = await session.list_tools()
            names = {tool.name for tool in tools.tools}
            # The exact tool surface: a new tool must be added to
            # EXPECTED_TOOLS deliberately, and the structured-contract test
            # covers it automatically from the same list.
            assert names == set(EXPECTED_TOOLS)
            resources = await session.list_resource_templates()
            uris = {tpl.uri_template for tpl in resources.resource_templates}
            assert "arxiv://paper/{id}" in uris
            prompts = await session.list_prompts()
            assert {p.name for p in prompts.prompts} == {
                "summarize_paper",
                "literature_review",
                "compare_papers",
                "synthesize_papers",
                "research_question",
            }


@pytest.mark.anyio
async def test_structured_tools_publish_schema_and_return_structured_content() -> None:
    """The structured-output contract survives the real MCP wire.

    Drives the stdio server with the official client against a seeded cache:
    every structured tool must publish an outputSchema, and real calls must
    return structured_content. The SDK client validates the returned payload
    against the published schema automatically, so a schema mismatch fails
    this test.

    The seeded paper is served from the cache (no arXiv network). The
    Semantic Scholar tools are called with a deliberately invalid ref: the
    API answers 404, which exercises the union error path end-to-end (the
    `{"result": ...}` envelope that union tools must return). A 429 or
    network failure there is tolerated (the shared unauthenticated pool is
    flaky), but a missing or unenveloped payload is a contract failure.
    """
    from tests.test_cache_read import populate_cache

    with tempfile.TemporaryDirectory() as tmp:
        cache_root = Path(tmp)
        populate_cache(cache_root)
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "paper_machete.server"],
            env=child_env(cache_root),
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                by_name = {tool.name: tool for tool in tools.tools}

                # Every structured tool publishes an outputSchema on the wire.
                for name in STRUCTURED_TOOLS:
                    assert by_name[name].output_schema is not None, name

                # A single-type tool: bare structured payload, no envelope.
                result = await session.call_tool("search_cache_text", {"query": "Cached"})
                assert not result.is_error
                assert result.structured_content is not None
                assert result.structured_content["query"] == "Cached"
                assert result.structured_content["papers_with_matches"] >= 1
                assert result.content[0].type == "text"
                # The server's distinctive LLM-usability feature: concrete,
                # state-derived follow-up calls ride along on the wire.
                assert result.structured_content["next_actions"], "missing next_actions"

                # Every union tool's success path must also survive the wire:
                # a bare (unenveloped) payload fails the SDK's output-schema
                # validation and arrives as structured_content=None. The
                # seeded cache serves these calls without network.
                for name, args in (
                    ("read_paper", {"id": "2611.33214", "max_chars": 50}),
                    ("get_paper_outline", {"id": "2611.33214"}),
                    ("read_paper_section", {"id": "2611.33214", "section": "Cached Paper"}),
                    ("search_paper_text", {"id": "2611.33214", "query": "Cached"}),
                    ("get_paper_formats", {"id": "2611.33214"}),
                    ("semantic_search", {"query": "Cached", "max_results": 1}),
                    ("read_papers", {"ids": ["2611.33214"], "max_chars": 50}),
                ):
                    result = await session.call_tool(name, args)
                    assert not result.is_error, (name, result.content)
                    sc = result.structured_content
                    assert sc is not None, f"{name} returned no structured content on the wire"
                    assert "result" in sc, f"{name} success payload is not enveloped"
                    assert "next_actions" in sc["result"], f"{name} lacks next_actions"

                # A union tool on its success path: the payload arrives inside
                # the {"result": ...} envelope (served from the seeded cache;
                # the best-effort TLDR fetch degrades silently offline).
                result = await session.call_tool("get_paper_summary", {"id": "2611.33214"})
                assert not result.is_error
                sc = result.structured_content
                assert sc is not None and "result" in sc
                assert sc["result"]["id"] == "2611.33214"
                assert sc["result"]["cached"] is True

                # Union tools on their error path: a deliberately invalid ref
                # makes Semantic Scholar answer 404, and the classified error
                # must arrive inside the envelope. A 429 or network failure
                # is tolerated (the shared pool is flaky), but the envelope
                # itself is the contract under test: a missing or unenveloped
                # payload means the SDK's schema validation rejected it.
                for name, args in (
                    ("get_paper_tldr", {"paper_ref": "9999.99999"}),
                    ("get_citations", {"paper_ref": "9999.99999"}),
                    ("get_citation_contexts", {"paper_ref": "9999.99999"}),
                    ("search_scholar", {"query": "zzz-no-such-paper-9137"}),
                ):
                    result = await session.call_tool(name, args)
                    sc = result.structured_content
                    assert sc is not None and "result" in sc, (
                        f"{name}: error payload did not survive the wire "
                        f"(is_error={result.is_error}, sc={sc!r})"
                    )
                    err = sc["result"]
                    if "error_kind" in err:
                        assert err["error_kind"] in ERROR_KINDS, (name, err)
                        assert isinstance(err["retryable"], bool), name
                    else:
                        # search_scholar may legitimately answer with an empty
                        # success instead of a 404; that is also a valid wire
                        # shape, but it must still be enveloped (checked above).
                        assert name == "search_scholar", (name, err)
                        assert err.get("papers") == [], (name, err)

                # A local-only tool on its error path: a missing file must
                # arrive as a classified not_found error, not a protocol error.
                result = await session.call_tool(
                    "read_local_pdf", {"path": "/nonexistent/nope.pdf"}
                )
                sc = result.structured_content
                assert sc is not None and "result" in sc
                assert sc["result"]["error_kind"] == "not_found"
                assert sc["result"]["retryable"] is False

                # Classified failures set the standard MCP failure signal:
                # clients that only inspect isError must still see the failure.
                result = await session.call_tool("read_paper", {"id": "9999.99999"})
                assert result.is_error is True
                sc = result.structured_content
                assert sc is not None and "result" in sc
                assert sc["result"]["error_kind"] == "not_found"

                # Input-validation mistakes are classified bad_request errors
                # (not protocol ToolErrors), so a model can read
                # error_kind/retryable and fix its arguments.
                result = await session.call_tool("read_papers", {"ids": []})
                assert result.is_error is True
                sc = result.structured_content
                assert sc is not None and "result" in sc
                assert sc["result"]["error_kind"] == "bad_request"
                assert sc["result"]["retryable"] is False
                assert "ids must not be empty" in getattr(result.content[0], "text", "")

                # Resources are readable over the wire: the cache listing is
                # served from the seeded cache with no network.
                res = await session.read_resource("arxiv://cache")
                text = getattr(res.contents[0], "text", "")
                assert "2611.33214" in text

                # Prompts render with string arguments (the MCP prompt schema
                # types every argument as a string on the wire).
                pres = await session.get_prompt("summarize_paper", {"id": "2611.33214"})
                content = pres.messages[0].content
                assert "2611.33214" in getattr(content, "text", "")
