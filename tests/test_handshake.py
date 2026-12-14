"""Real MCP client handshake against the stdio server.

Uses the official SDK client over a subprocess stdio transport - the same
path a generic MCP client (Copilot, Claude) takes.
"""

from __future__ import annotations

import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_PARAMS = StdioServerParameters(
    command=sys.executable,
    args=["-m", "paper_machete.server"],
)


@pytest.mark.anyio
async def test_stdio_handshake() -> None:
    async with stdio_client(SERVER_PARAMS) as (read, write):
        async with ClientSession(read, write) as session:
            result = await session.initialize()
            assert result.server_info.name == "paper-machete"
            tools = await session.list_tools()
            names = {tool.name for tool in tools.tools}
            # Baseline tools plus paper tools, local PDF, Semantic Scholar,
            # and DOI resolution.
            assert names == {
                "search_papers",
                "get_metadata",
                "read_paper",
                "get_paper_outline",
                "read_paper_section",
                "search_paper_text",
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
            }
            resources = await session.list_resource_templates()
            uris = {tpl.uri_template for tpl in resources.resource_templates}
            assert "arxiv://paper/{id}" in uris
