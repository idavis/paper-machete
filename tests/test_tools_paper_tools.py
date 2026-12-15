"""Invocation tests for the paper tool surface (cache, LaTeX, related, semantic, watches)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from mcp.server import MCPServer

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
    # Structured tools return a CallToolResult; text lives in its first content block.
    if hasattr(result, "content"):
        return result.content[0].text
    return result[0]["text"]


async def call_result(server: MCPServer[object], name: str, args: dict):
    """Call a tool and return the raw CallToolResult (structured tools)."""
    tool = next(t for t in server._tool_manager.list_tools() if t.name == name)
    return await tool.fn_metadata.call_fn(tool.fn, tool.is_async, args)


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
    async def test_list_cached_papers_structured(self, tmp_path: Path) -> None:
        make_entry(tmp_path)
        server = make_server(tmp_path)
        result = await call_result(server, "list_cached_papers", {})
        sc = result.structured_content
        assert sc["count"] == 1
        entry = sc["papers"][0]
        assert entry["id"] == "2611.33214"
        assert entry["title"] == "Test Paper"
        assert entry["is_local"] is False
        assert sc["next_actions"][0]["args"] == {"id": "2611.33214"}

    @pytest.mark.anyio
    async def test_get_paper_formats(self, tmp_path: Path) -> None:
        make_entry(tmp_path, with_pdf=True)
        server = make_server(tmp_path)
        result = await call_result(server, "get_paper_formats", {"id": "2611.33214"})
        # The readable text is still the JSON formats report...
        formats = json.loads(result.content[0].text.split("\n\n[next:")[0])
        assert formats["markdown"]["size"] > 0
        assert formats["pdf"]["size"] > 0
        assert formats["latex_source"]["tex_files"]
        # ...and the structured payload carries it plus a read follow-up.
        sc = result.structured_content["result"]
        assert sc["formats"]["markdown"]["size"] > 0
        assert sc["next_actions"][0]["tool"] == "read_paper"
        # Paths are cache-relative: no machine-specific absolute paths leak
        # into a published tool surface. Compare as path parts: the separator
        # is os.sep (backslash on Windows).
        assert not Path(formats["markdown"]["path"]).is_absolute()
        assert Path(formats["markdown"]["path"]).parts == (
            "papers",
            "2611.33214",
            "paper.md",
        )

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
    async def test_latex_tools_explain_a_pruned_cache(self, tmp_path: Path) -> None:
        # Regression: after pruning, the LaTeX tools dead-ended with a bare
        # "No LaTeX source cached" and no way out. The error must say the
        # markdown is still available and point at read_paper.
        make_entry(tmp_path)
        server = make_server(tmp_path)
        await call(server, "prune_cache_sources", {})
        for tool, args in [
            ("get_latex_source", {"id": "2611.33214"}),
            ("list_latex_sections", {"id": "2611.33214"}),
            ("get_latex_section", {"id": "2611.33214", "section": "Introduction"}),
        ]:
            result = await call_result(server, tool, args)
            assert result.is_error, tool
            message = result.content[0].text
            assert "prune_cache_sources" in message, tool
            assert "read_paper" in message, tool

    @pytest.mark.anyio
    async def test_prune_cache_sources_structured(self, tmp_path: Path) -> None:
        make_entry(tmp_path)
        server = make_server(tmp_path)
        result = await call_result(server, "prune_cache_sources", {"dry_run": True})
        sc = result.structured_content
        assert sc["dry_run"] is True
        assert sc["pruned"] == ["2611.33214"]
        # The dry run suggests the destructive follow-up.
        assert sc["next_actions"][0]["args"] == {"dry_run": False}

    @pytest.mark.anyio
    async def test_prune_cache_sources_dry_run(self, tmp_path: Path) -> None:
        make_entry(tmp_path)
        text = await call(make_server(tmp_path), "prune_cache_sources", {"dry_run": True})
        assert "Would prune sources for: 2611.33214" in text
        # Nothing was deleted.
        assert (paper_dir(tmp_path, normalize_id("2611.33214")) / "src").is_dir()

    @pytest.mark.anyio
    async def test_export_citations_bibtex(self, tmp_path: Path) -> None:
        text = await call(make_server(tmp_path), "export_citations", {"ids": ["2611.33214"]})
        assert "@misc{" in text
        assert "eprint = {2611.33214v1}" in text

    @pytest.mark.anyio
    async def test_export_citations_structured(self, tmp_path: Path) -> None:
        server = make_server(tmp_path)
        result = await call_result(server, "export_citations", {"ids": ["2611.33214"]})
        sc = result.structured_content["result"]
        assert sc["ids"] == ["2611.33214"]
        assert sc["format"] == "bibtex"
        assert "@misc{" in sc["citations"]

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
            json.dumps(
                {
                    "fetched_at": time.time(),
                    "records": [{"record": asdict(record), "signals": ["same category (hep-th)"]}],
                }
            )
        )
        result = await call_result(
            make_server(tmp_path), "find_related_papers", {"id": "2611.33214"}
        )
        text = result.content[0].text
        assert "A Related Paper" in text
        assert "related work on transformers" in text
        # The signal that surfaced the paper is reported, not just the ranking.
        assert "why: same category (hep-th)" in text
        assert result.structured_content["result"]["papers"][0]["signals"] == [
            "same category (hep-th)"
        ]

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
    async def test_watch_tools_structured(self, tmp_path: Path) -> None:
        server = make_server(tmp_path)
        created = await call_result(server, "add_watch", {"query": "quantum"})
        sc = created.structured_content
        assert sc["watch"]["query"] == "quantum"
        watch_id = sc["watch"]["id"]
        assert sc["next_actions"][0]["tool"] == "check_watches"

        listed = await call_result(server, "list_watches", {})
        assert [w["id"] for w in listed.structured_content["watches"]] == [watch_id]

        removed = await call_result(server, "remove_watch", {"watch_id": watch_id})
        assert removed.structured_content["removed"] is True

        missing = await call_result(server, "remove_watch", {"watch_id": "nope"})
        assert missing.structured_content["removed"] is False
        # A missing watch is not a dead end: suggest listing the real IDs.
        assert missing.structured_content["next_actions"][0]["tool"] == "list_watches"

    @pytest.mark.anyio
    async def test_add_watch_accepts_a_name(self, tmp_path: Path) -> None:
        # A caller-chosen label makes watches manageable without copying IDs.
        server = make_server(tmp_path)
        created = await call_result(server, "add_watch", {"query": "quantum", "name": "qec-topic"})
        assert created.structured_content["watch"]["name"] == "qec-topic"

        listed = await call_result(server, "list_watches", {})
        entry = listed.structured_content["watches"][0]
        assert entry["name"] == "qec-topic"
        assert "(qec-topic)" in listed.content[0].text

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

    @pytest.mark.anyio
    async def test_check_watches_structured(self, tmp_path: Path) -> None:
        server = make_server(tmp_path)
        await call(server, "add_watch", {"query": "all:transformer"})
        result = await call_result(server, "check_watches", {})
        sc = result.structured_content["result"]
        assert len(sc["results"]) == 1
        entry = sc["results"][0]
        assert entry["watch"]["query"] == "all:transformer"
        assert entry["new_papers"], "the seeded watch should report new papers"
        # The newest paper gets a read follow-up.
        assert sc["next_actions"][0]["tool"] == "read_paper"
        assert sc["next_actions"][0]["args"]["id"] == entry["new_papers"][0]["id"]


class TestOutlineAndSection:
    @pytest.mark.anyio
    async def test_read_paper_window_footer_shows_position(self, tmp_path: Path) -> None:
        # Regression: a mid-document window used to return raw text with no
        # position context, leaving prose-reading models disoriented.
        from tests.test_cache_read import populate_cache

        populate_cache(tmp_path)
        server = make_server(tmp_path)
        result = await call_result(
            server, "read_paper", {"id": "2611.33214", "start": 5, "max_chars": 6}
        )
        assert "chars 5-11 of 33" in result.content[0].text
        # The suggested continuation carries the caller's window size, so
        # following it pages instead of returning the default window.
        sc = result.structured_content["result"]
        assert sc["next_actions"][0]["tool"] == "read_paper"
        assert sc["next_actions"][0]["args"]["start"] == 11
        assert sc["next_actions"][0]["args"]["max_chars"] == 6

    @pytest.mark.anyio
    async def test_get_paper_outline_uncached_points_at_read_paper(self, tmp_path: Path) -> None:
        # No cached paper and the mock returns Atom (not markdown): the error
        # text must steer the caller to read_paper.
        server = make_server(tmp_path)
        text = await call(server, "get_paper_outline", {"id": "9999.99999"})
        assert "read_paper" in text

    @pytest.mark.anyio
    async def test_get_paper_outline_no_headings_still_publishes_schema(
        self, tmp_path: Path
    ) -> None:
        # A flat-text conversion produces no headings: the result must still
        # validate against the published outputSchema (an empty sections
        # list, not a schema-violating bare text result).
        from tests.test_cache_read import populate_cache

        dest = populate_cache(tmp_path)
        (dest / "paper.md").write_text("Flat text with no headings at all.")
        server = make_server(tmp_path)
        result = await call_result(server, "get_paper_outline", {"id": "2611.33214"})
        assert "No headings found" in result.content[0].text
        # Union return types validate against a {"result": ...} envelope.
        assert result.structured_content == {
            "result": {"id": "2611.33214", "sections": [], "next_actions": []}
        }

    @pytest.mark.anyio
    async def test_read_paper_section_clamps_max_chars(self, tmp_path: Path) -> None:
        from tests.test_cache_read import populate_cache

        populate_cache(tmp_path)
        server = make_server(tmp_path)
        text = await call(server, "read_paper_section", {"id": "2611.33214", "max_chars": 999999})
        assert "Cached body text." in text

    @pytest.mark.anyio
    async def test_read_paper_section_truncation_reports_real_length(self, tmp_path: Path) -> None:
        # Regression: the truncation marker used to be counted as content,
        # inflating returned_chars and misplacing the continuation offset.
        from tests.test_cache_read import populate_cache

        populate_cache(tmp_path)
        server = make_server(tmp_path)
        result = await call_result(
            server, "read_paper_section", {"id": "2611.33214", "max_chars": 5}
        )
        sc = result.structured_content["result"]
        assert sc["is_truncated"] is True
        assert sc["returned_chars"] == 5
        # content_length is the full slice length, not the bounded window.
        assert sc["content_length"] > 5
        assert "truncated at 5 chars" not in result.content[0].text
        # The continuation is a full-document window read from the section's
        # end offset, carrying the caller's window size.
        assert sc["next_actions"][0]["tool"] == "read_paper"
        assert sc["next_actions"][0]["args"]["start"] == 5
        assert sc["next_actions"][0]["args"]["max_chars"] == 5


class TestToolErrorSurfacing:
    """Anticipated failures must surface with a helpful, classified message.

    Domain and input-validation failures return a classified error payload
    (`error_kind`, `retryable`) instead of a protocol-level ToolError, so a
    model can tell a transient failure worth retrying from a permanent one.
    """

    @pytest.mark.anyio
    async def test_read_paper_section_no_match_lists_headings(self, tmp_path: Path) -> None:
        from tests.test_cache_read import populate_cache

        populate_cache(tmp_path)
        server = make_server(tmp_path)
        result = await call_result(
            server, "read_paper_section", {"id": "2611.33214", "section": "Nope"}
        )
        assert result.structured_content["result"]["error_kind"] == "not_found"
        message = result.content[0].text
        assert "No section matching" in message
        assert "Cached Paper" in message  # the helpful heading list is included

    @pytest.mark.anyio
    async def test_read_paper_section_uncached_is_classified(self, tmp_path: Path) -> None:
        # Uncached: the fetch pipeline runs and fails on the mock's Atom
        # payload; the failure must be classified, not a protocol error.
        server = make_server(tmp_path)
        result = await call_result(
            server, "read_paper_section", {"id": "9999.99999", "section": "Intro"}
        )
        assert result.structured_content["result"]["error_kind"] == "bad_request"
        assert result.structured_content["result"]["retryable"] is False

    @pytest.mark.anyio
    async def test_get_paper_outline_failure_is_classified(self, tmp_path: Path) -> None:
        # A failed outline (e.g. unknown ID) must return the classified error
        # payload, not a bare text result: the tool publishes a union output
        # schema, and a schema-less result crashes result conversion.
        server = make_server(tmp_path)
        result = await call_result(server, "get_paper_outline", {"id": "9999.99999"})
        payload = result.structured_content["result"]
        assert payload["error_kind"] == "bad_request"
        assert payload["retryable"] is False
        assert "Could not outline" in result.content[0].text

    @pytest.mark.anyio
    async def test_search_paper_text_uncached_is_classified(self, tmp_path: Path) -> None:
        server = make_server(tmp_path)
        result = await call_result(
            server, "search_paper_text", {"id": "9999.99999", "query": "body"}
        )
        assert result.structured_content["result"]["error_kind"] == "bad_request"

    @pytest.mark.anyio
    async def test_get_paper_formats_uncached_is_classified(self, tmp_path: Path) -> None:
        server = make_server(tmp_path)
        result = await call_result(server, "get_paper_formats", {"id": "9999.99999"})
        assert result.structured_content["result"]["error_kind"] == "not_found"

    @pytest.mark.anyio
    async def test_get_latex_source_uncached_is_classified(self, tmp_path: Path) -> None:
        server = make_server(tmp_path)
        result = await call_result(server, "get_latex_source", {"id": "9999.99999"})
        assert result.structured_content["result"]["error_kind"] == "not_found"

    @pytest.mark.anyio
    async def test_read_paper_fetch_failure_is_classified(self, tmp_path: Path) -> None:
        # The mock serves Atom (not a source payload), so the fetch fails;
        # the failure must arrive as a classified error, not a protocol error.
        server = make_server(tmp_path)
        result = await call_result(server, "read_paper", {"id": "9999.99999"})
        assert result.structured_content["result"]["error_kind"] == "bad_request"
        assert result.structured_content["result"]["retryable"] is False

    @pytest.mark.anyio
    async def test_export_citations_empty_ids_is_classified(self, tmp_path: Path) -> None:
        # Input-validation mistakes are classified bad_request errors (not
        # protocol ToolErrors), so a model can read error_kind/retryable.
        server = make_server(tmp_path)
        result = await call_result(server, "export_citations", {"ids": []})
        assert result.is_error is True
        sc = result.structured_content["result"]
        assert sc["error_kind"] == "bad_request"
        assert sc["retryable"] is False
        assert "ids must not be empty" in result.content[0].text

    @pytest.mark.anyio
    async def test_add_watch_rejects_invalid_category(self, tmp_path: Path) -> None:
        server = make_server(tmp_path)
        result = await call_result(
            server, "add_watch", {"query": "compilers", "category": "persona-test"}
        )
        assert result.is_error is True
        sc = result.structured_content["result"]
        assert sc["error_kind"] == "bad_request"
        assert "Invalid category" in result.content[0].text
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
