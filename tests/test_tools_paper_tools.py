"""Invocation tests for the paper tool surface (cache, LaTeX, related, semantic, watches)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from paper_machete.arxiv_client import ArxivClient, PaperRecord, RateLimiter
from paper_machete.ids import normalize_id, paper_dir
from paper_machete.tools_paper import register_paper_tools
from tests.test_arxiv_client import ATOM_RESPONSE
from tests.test_cache_ops import make_entry


def make_client(handler) -> ArxivClient:
    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    return ArxivClient(http_client=http, rate_limiter=RateLimiter(min_interval=0.0))


def make_server(tmp_path: Path, handler=None) -> MCPServer[object]:
    server: MCPServer[object] = MCPServer(name="t", version="0.0.0")
    client = make_client(handler or (lambda request: httpx.Response(200, text=ATOM_RESPONSE)))
    register_paper_tools(server, client, tmp_path)
    return server


async def call(server: MCPServer[object], name: str, args: dict) -> str:
    tool = next(t for t in server._tool_manager.list_tools() if t.name == name)
    result = await tool.fn_metadata.call_fn(tool.fn, tool.is_async, args)
    return result[0]["text"]


class TestCacheTools:
    @pytest.mark.anyio
    async def test_list_cached_papers_empty(self, tmp_path: Path) -> None:
        text = await call(make_server(tmp_path), "list_cached_papers", {})
        assert "Cache is empty" in text

    @pytest.mark.anyio
    async def test_list_cached_papers_lists_entries(self, tmp_path: Path) -> None:
        make_entry(tmp_path)
        text = await call(make_server(tmp_path), "list_cached_papers", {})
        assert "2611.33214" in text
        assert "Test Paper" in text

    @pytest.mark.anyio
    async def test_get_paper_formats(self, tmp_path: Path) -> None:
        make_entry(tmp_path, with_pdf=True)
        text = await call(make_server(tmp_path), "get_paper_formats", {"id": "2611.33214"})
        formats = json.loads(text)
        assert formats["markdown"]["size"] > 0
        assert formats["pdf"]["size"] > 0
        assert formats["latex_source"]["tex_files"]

    @pytest.mark.anyio
    async def test_get_latex_source_bounded_and_full(self, tmp_path: Path) -> None:
        make_entry(tmp_path)
        server = make_server(tmp_path)
        text = await call(server, "get_latex_source", {"id": "2611.33214", "max_chars": 40})
        assert "truncated at 40 chars" in text
        full = await call(server, "get_latex_source", {"id": "2611.33214", "full": True})
        assert "\\section{Introduction}" in full
        assert "truncated" not in full

    @pytest.mark.anyio
    async def test_list_latex_sections(self, tmp_path: Path) -> None:
        make_entry(tmp_path)
        text = await call(make_server(tmp_path), "list_latex_sections", {"id": "2611.33214"})
        assert "\\section{Introduction}" in text
        assert "Acknowledgments" in text

    @pytest.mark.anyio
    async def test_get_latex_section(self, tmp_path: Path) -> None:
        make_entry(tmp_path)
        text = await call(
            make_server(tmp_path), "get_latex_section", {"id": "2611.33214", "section": "Methods"}
        )
        assert "Method body." in text

    @pytest.mark.anyio
    async def test_prune_cache_sources(self, tmp_path: Path) -> None:
        make_entry(tmp_path)
        text = await call(make_server(tmp_path), "prune_cache_sources", {})
        assert "Pruned sources for: 2611.33214" in text
        assert not (paper_dir(tmp_path, normalize_id("2611.33214")) / "src").exists()

    @pytest.mark.anyio
    async def test_export_citations_bibtex(self, tmp_path: Path) -> None:
        text = await call(make_server(tmp_path), "export_citations", {"ids": ["2611.33214"]})
        assert "@misc{" in text
        assert "eprint = {2611.33214v1}" in text

    @pytest.mark.anyio
    async def test_export_citations_plain(self, tmp_path: Path) -> None:
        text = await call(
            make_server(tmp_path),
            "export_citations",
            {"ids": ["2611.33214"], "format": "plain"},
        )
        assert "Alice Author" in text
        assert "arXiv:2611.33214v1" in text


class TestRelatedAndSemantic:
    @pytest.mark.anyio
    async def test_find_related_papers_includes_abstract_snippet(self, tmp_path: Path) -> None:
        # Seed the related cache so no network call is needed.
        seed_dir = paper_dir(tmp_path, normalize_id("2611.33214"))
        seed_dir.mkdir(parents=True)
        related_dir = seed_dir.parent / "_related"
        related_dir.mkdir()
        record = PaperRecord(
            id="2612.00001v1",
            title="A Related Paper",
            authors=["Zoe Related"],
            abstract="An abstract about related work on transformers.",
            categories=["hep-th"],
            primary_category="hep-th",
            published="2026-12-01T00:00:00Z",
        )
        import time
        from dataclasses import asdict

        (related_dir / "2611.33214.json").write_text(
            json.dumps({"fetched_at": time.time(), "records": [asdict(record)]})
        )
        text = await call(make_server(tmp_path), "find_related_papers", {"id": "2611.33214"})
        assert "A Related Paper" in text
        assert "related work on transformers" in text

    @pytest.mark.anyio
    async def test_semantic_search_tool_keyword_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Force the no-backend path: the dev venv has the semantic extra
        # installed, so backend resolution would otherwise succeed.
        monkeypatch.setattr("paper_machete.semantic.resolve_backend", lambda: None)
        make_entry(tmp_path)
        server = make_server(tmp_path)
        text = await call(server, "semantic_search", {"query": "paper"})
        # No embedding backend: keyword fallback still answers.
        assert "2611.33214" in text
        assert "No embedding backend" in text

    @pytest.mark.anyio
    async def test_semantic_search_clamps_max_results(self, tmp_path: Path) -> None:
        make_entry(tmp_path)
        server = make_server(tmp_path)
        # A clamped call must not raise even with an absurd limit.
        text = await call(server, "semantic_search", {"query": "paper", "max_results": 9999})
        assert isinstance(text, str)


class TestWatches:
    @pytest.mark.anyio
    async def test_watch_lifecycle(self, tmp_path: Path) -> None:
        server = make_server(tmp_path)
        created = await call(server, "add_watch", {"query": "quantum error correction"})
        assert "Created watch" in created
        watch_id = created.split("watch ")[1].split(" ")[0]

        listed = await call(server, "list_watches", {})
        assert "quantum error correction" in listed

        removed = await call(server, "remove_watch", {"watch_id": watch_id})
        assert "Removed watch" in removed

        missing = await call(server, "remove_watch", {"watch_id": "nope"})
        assert "No watch with ID" in missing

    @pytest.mark.anyio
    async def test_check_watches_empty(self, tmp_path: Path) -> None:
        text = await call(make_server(tmp_path), "check_watches", {})
        assert "No watches configured" in text

    @pytest.mark.anyio
    async def test_check_watches_reports_new_papers(self, tmp_path: Path) -> None:
        server = make_server(tmp_path)
        await call(server, "add_watch", {"query": "all:transformer"})
        text = await call(server, "check_watches", {})
        assert "A Paper With Newlines" in text


class TestOutlineAndSection:
    @pytest.mark.anyio
    async def test_get_paper_outline_uncached_points_at_read_paper(self, tmp_path: Path) -> None:
        # No cached paper and the mock returns Atom (not markdown): the error
        # text must steer the caller to read_paper.
        server = make_server(tmp_path)
        text = await call(server, "get_paper_outline", {"id": "9999.99999"})
        assert "read_paper" in text

    @pytest.mark.anyio
    async def test_read_paper_section_clamps_max_chars(self, tmp_path: Path) -> None:
        from tests.test_cache_read import populate_cache

        populate_cache(tmp_path)
        server = make_server(tmp_path)
        text = await call(server, "read_paper_section", {"id": "2611.33214", "max_chars": 999999})
        assert "Cached body text." in text


class TestToolErrorSurfacing:
    """Anticipated failures must surface as ToolError with a helpful message.

    The MCP SDK hides non-ToolError exceptions behind a generic
    "Error executing tool <name>" string, so domain errors must be wrapped.
    """

    @pytest.mark.anyio
    async def test_read_paper_section_no_match_lists_headings(self, tmp_path: Path) -> None:
        from tests.test_cache_read import populate_cache

        populate_cache(tmp_path)
        server = make_server(tmp_path)
        with pytest.raises(ToolError) as excinfo:
            await call(server, "read_paper_section", {"id": "2611.33214", "section": "Nope"})
        message = str(excinfo.value)
        assert "No section matching" in message
        assert "Cached Paper" in message  # the helpful heading list is included

    @pytest.mark.anyio
    async def test_read_paper_section_uncached_is_tool_error(self, tmp_path: Path) -> None:
        server = make_server(tmp_path)
        with pytest.raises(ToolError):
            await call(server, "read_paper_section", {"id": "9999.99999", "section": "Intro"})

    @pytest.mark.anyio
    async def test_search_paper_text_uncached_is_tool_error(self, tmp_path: Path) -> None:
        server = make_server(tmp_path)
        with pytest.raises(ToolError):
            await call(server, "search_paper_text", {"id": "9999.99999", "query": "body"})

    @pytest.mark.anyio
    async def test_get_paper_formats_uncached_is_tool_error(self, tmp_path: Path) -> None:
        server = make_server(tmp_path)
        with pytest.raises(ToolError):
            await call(server, "get_paper_formats", {"id": "9999.99999"})

    @pytest.mark.anyio
    async def test_get_latex_source_uncached_is_tool_error(self, tmp_path: Path) -> None:
        server = make_server(tmp_path)
        with pytest.raises(ToolError):
            await call(server, "get_latex_source", {"id": "9999.99999"})

    @pytest.mark.anyio
    async def test_export_citations_empty_ids_is_tool_error(self, tmp_path: Path) -> None:
        server = make_server(tmp_path)
        with pytest.raises(ToolError):
            await call(server, "export_citations", {"ids": []})

    @pytest.mark.anyio
    async def test_add_watch_rejects_invalid_category(self, tmp_path: Path) -> None:
        server = make_server(tmp_path)
        with pytest.raises(ToolError) as excinfo:
            await call(server, "add_watch", {"query": "compilers", "category": "persona-test"})
        assert "Invalid category" in str(excinfo.value)
        # A valid category still works.
        text = await call(server, "add_watch", {"query": "compilers", "category": "cs.DC"})
        assert "Created watch" in text

    @pytest.mark.anyio
    async def test_semantic_search_degrades_on_backend_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A backend that raises at embed time (e.g. model load failure) must
        # degrade to keyword matching, not surface an error.
        def boom(_cache_root, _query, **_kwargs):
            raise OSError("model weights unavailable")

        monkeypatch.setattr("paper_machete.semantic.semantic_search", boom)
        make_entry(tmp_path)
        server = make_server(tmp_path)
        text = await call(server, "semantic_search", {"query": "paper"})
        assert "Embedding backend unavailable" in text
        assert "2611.33214" in text
