"""Tests for read_paper cache-check and the arxiv:// resource."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from mcp.server import MCPServer

from paper_machete.arxiv_client import ArxivClient, RateLimiter
from paper_machete.cache_read import cache_is_valid, get_paper_markdown
from paper_machete.fetch import EXTRACTOR_VERSION, SourceFormat
from paper_machete.ids import ArxivId, normalize_id
from paper_machete.tools_paper import register_paper_tools
from tests.test_arxiv_client import ATOM_RESPONSE
from tests.test_fetch import make_tar_gz

# The pandoc tier is an optional extra; tests that exercise the LaTeX
# conversion path need it installed (same convention as test_convert.py).
pytest.importorskip("pypandoc", reason="pandoc extra not installed")


def make_client(handler, calls: list | None = None) -> ArxivClient:
    def wrapped(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(str(request.url))
        return handler(request)

    transport = httpx.MockTransport(wrapped)
    http = httpx.Client(transport=transport)
    return ArxivClient(http_client=http, rate_limiter=RateLimiter(min_interval=0))


def populate_cache(
    cache_root: Path,
    arxiv_id: str = "2611.33214",
    version: int = 1,
    extractor: str = EXTRACTOR_VERSION,
) -> Path:
    """Pre-populate a warm cache entry with paper.md and meta.json."""
    from paper_machete.ids import normalize_id, paper_dir

    dest = paper_dir(cache_root, normalize_id(arxiv_id))
    dest.mkdir(parents=True)
    (dest / "paper.md").write_text("# Cached Paper\n\nCached body text.")
    (dest / "meta.json").write_text(
        json.dumps(
            {
                "id": arxiv_id,
                "arxiv_version": version,
                "extractor_version": extractor,
                "source_format": SourceFormat.LATEX,
            }
        )
    )
    return dest


class TestCacheValidity:
    def test_warm_cache_valid(self, tmp_path) -> None:
        dest = populate_cache(tmp_path)
        assert cache_is_valid(dest, normalize_id("2611.33214"))

    def test_bare_id_passes_version_gate(self, tmp_path) -> None:
        dest = populate_cache(tmp_path, version=1)
        assert cache_is_valid(dest, ArxivId(bare="2611.33214", version=None))

    def test_version_mismatch_invalid(self, tmp_path) -> None:
        dest = populate_cache(tmp_path, version=1)
        assert not cache_is_valid(dest, normalize_id("2611.33214v2"))

    def test_old_extractor_invalid(self, tmp_path) -> None:
        dest = populate_cache(tmp_path, extractor="0")
        assert not cache_is_valid(dest, normalize_id("2611.33214"))

    def test_missing_paper_md_invalid(self, tmp_path) -> None:
        dest = populate_cache(tmp_path)
        (dest / "paper.md").unlink()
        assert not cache_is_valid(dest, normalize_id("2611.33214"))


class TestGetPaperMarkdown:
    def test_hit_makes_zero_network_calls(self, tmp_path) -> None:
        populate_cache(tmp_path)
        calls: list = []
        client = make_client(lambda request: pytest.fail("no network expected"), calls)
        markdown, dest = get_paper_markdown(client, tmp_path, "2611.33214")
        assert "Cached body text." in markdown
        assert calls == []

    def test_miss_triggers_fetch_and_convert(self, tmp_path) -> None:
        tex = b"\\documentclass{article}\\begin{document}Hi $x^2$\\end{document}"
        payload = make_tar_gz({"main.tex": tex})

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "api/query" in url:
                return httpx.Response(200, text=ATOM_RESPONSE)
            if "/src/" in url:
                return httpx.Response(200, content=payload)
            return httpx.Response(404)

        calls: list = []
        client = make_client(handler, calls)
        markdown, dest = get_paper_markdown(client, tmp_path, "2611.33214v1")
        assert markdown.startswith("---")  # front matter
        assert "Hi $x^2$" in markdown
        assert (dest / "paper.md").exists()
        # Second call is now a pure cache hit.
        calls.clear()
        markdown2, _ = get_paper_markdown(client, tmp_path, "2611.33214v1")
        assert calls == []
        assert markdown2 == markdown

    def test_refresh_rechecks_version_pointer(self, tmp_path) -> None:
        populate_cache(tmp_path, version=1)
        calls: list = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "api/query" in url:
                return httpx.Response(200, text=ATOM_RESPONSE)
            return httpx.Response(404)

        client = make_client(handler, calls)
        # refresh=True on a bare ID triggers the API pointer re-check.
        with pytest.raises(Exception):
            # /src will 404 in this fixture; we only care the API call happened.
            get_paper_markdown(client, tmp_path, "2611.33214", refresh=True)
        assert any("api/query" in u for u in calls)

    def test_on_stage_reports_cascade_labels(self, tmp_path) -> None:
        tex = b"\\documentclass{article}\\begin{document}Hi\\end{document}"
        payload = make_tar_gz({"main.tex": tex})

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "api/query" in url:
                return httpx.Response(200, text=ATOM_RESPONSE)
            if "/src/" in url:
                return httpx.Response(200, content=payload)
            return httpx.Response(404)

        client = make_client(handler)
        labels: list[str] = []
        get_paper_markdown(client, tmp_path, "2611.33214v1", on_stage=labels.append)
        # Explicit version: no pointer resolution, straight to fetch + convert.
        assert "fetching source" in labels
        assert any("LaTeX" in label for label in labels)

    def test_on_stage_reports_version_resolution(self, tmp_path) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if "api/query" in str(request.url):
                return httpx.Response(200, text=ATOM_RESPONSE)
            return httpx.Response(404)

        client = make_client(handler)
        labels: list[str] = []
        with pytest.raises(Exception):
            # /src 404s in this fixture; the pointer-resolution label is what matters.
            get_paper_markdown(client, tmp_path, "2611.33214", on_stage=labels.append)
        assert "resolving latest version" in labels

    def test_on_stage_silent_on_cache_hit(self, tmp_path) -> None:
        populate_cache(tmp_path)
        client = make_client(lambda request: pytest.fail("no network expected"))
        labels: list[str] = []
        get_paper_markdown(client, tmp_path, "2611.33214", on_stage=labels.append)
        assert labels == []


@pytest.mark.anyio
async def test_read_paper_tool_reports_progress(tmp_path) -> None:
    """The read_paper tool wires on_stage into MCP progress notifications."""
    tex = b"\\documentclass{article}\\begin{document}Hi\\end{document}"
    payload = make_tar_gz({"main.tex": tex})

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api/query" in url:
            return httpx.Response(200, text=ATOM_RESPONSE)
        if "/src/" in url:
            return httpx.Response(200, content=payload)
        return httpx.Response(404)

    client = make_client(handler)
    server = MCPServer(name="t", version="0.0.0")
    register_paper_tools(server, client, tmp_path)

    tool = next(t for t in server._tool_manager.list_tools() if t.name == "read_paper")
    assert tool.context_kwarg == "ctx"
    assert "ctx" not in tool.parameters["properties"]

    reports: list[tuple[float, float | None, str | None]] = []

    class FakeContext:
        async def report_progress(self, progress, total=None, message=None):
            reports.append((progress, total, message))

    result = await tool.run({"id": "2611.33214v1"}, FakeContext())  # type: ignore[arg-type]
    assert result.content[0].text.startswith("---")
    assert "complete]" in result.content[0].text
    messages = [m for _, _, m in reports]
    assert "fetching source" in messages
    assert any("LaTeX" in (m or "") for m in messages)
    assert messages[-1] == "done"
    # Progress is monotonic and ends at the total.
    progresses = [p for p, _, _ in reports]
    assert progresses == sorted(progresses)
    assert progresses[-1] == 4


@pytest.mark.anyio
async def test_read_paper_tool_bounds_and_pages(tmp_path) -> None:
    """read_paper returns a bounded window with pagination metadata."""
    body = "alpha beta gamma delta " * 2000  # ~52k chars
    dest = populate_cache(tmp_path)
    (dest / "paper.md").write_text("# Cached Paper\n\n" + body)

    client = make_client(lambda request: pytest.fail("no network expected"))
    server = MCPServer(name="t", version="0.0.0")
    register_paper_tools(server, client, tmp_path)

    tool = next(t for t in server._tool_manager.list_tools() if t.name == "read_paper")
    result = await tool.fn_metadata.call_fn(
        tool.fn, tool.is_async, {"id": "2611.33214", "max_chars": 100}
    )
    text = result.content[0].text
    assert "next_start=100" in text
    assert "chars 0-100 of" in text
    # The structured payload carries the same pagination facts.
    sc = result.structured_content["result"]
    assert sc["is_truncated"] is True
    assert sc["next_start"] == 100
    assert sc["complete"] is False
    # The token-budget hint estimates the returned window (~4 chars/token).
    assert sc["approx_tokens"] == 25
    assert sc["next_actions"][0]["tool"] == "read_paper"
    assert sc["next_actions"][0]["args"]["start"] == 100

    result = await tool.fn_metadata.call_fn(
        tool.fn, tool.is_async, {"id": "2611.33214", "full": True}
    )
    assert "complete]" in result.content[0].text
    assert "next_start" not in result.content[0].text
    sc = result.structured_content["result"]
    assert sc["is_truncated"] is False
    assert sc["complete"] is True
    assert sc["next_start"] is None


@pytest.mark.anyio
async def test_search_paper_text_tool(tmp_path) -> None:
    """search_paper_text finds passages with offsets and headings."""
    dest = populate_cache(tmp_path)
    (dest / "paper.md").write_text(
        "# Intro\n\nThe IR lowering pass is described here.\n\n"
        "# Methods\n\nAnother mention of the IR lowering strategy.\n"
    )

    client = make_client(lambda request: pytest.fail("no network expected"))
    server = MCPServer(name="t", version="0.0.0")
    register_paper_tools(server, client, tmp_path)

    tool = next(t for t in server._tool_manager.list_tools() if t.name == "search_paper_text")
    result = await tool.fn_metadata.call_fn(
        tool.fn, tool.is_async, {"id": "2611.33214", "query": "ir lowering"}
    )
    text = result.content[0].text
    assert "2 match(es)" in text
    assert "[Intro]" in text
    # Structured payload carries the matches with offsets and a section
    # follow-up (union return: inside the {"result": ...} envelope).
    sc = result.structured_content["result"]
    assert sc["total"] == 2
    assert sc["matches"][0]["heading"] == "Intro"
    assert any(a["tool"] == "read_paper_section" for a in sc["next_actions"])
    assert "[Methods]" in text

    result = await tool.fn_metadata.call_fn(
        tool.fn, tool.is_async, {"id": "2611.33214", "query": "nonexistent"}
    )
    assert "No matches" in result.content[0].text
    # The empty path is not a dead end: it suggests a cache-wide search.
    actions = result.structured_content["result"]["next_actions"]
    assert actions[0]["tool"] == "search_cache_text"


@pytest.mark.anyio
async def test_search_paper_text_multi_term(tmp_path) -> None:
    """search_paper_text accepts several terms and dedupes overlaps."""
    dest = populate_cache(tmp_path)
    (dest / "paper.md").write_text(
        "# Intro\n\nWe use LLMs and large language models here.\n\n"
        "# Methods\n\nThe LLM baseline is strong.\n"
    )

    client = make_client(lambda request: pytest.fail("no network expected"))
    server = MCPServer(name="t", version="0.0.0")
    register_paper_tools(server, client, tmp_path)

    tool = next(t for t in server._tool_manager.list_tools() if t.name == "search_paper_text")
    # "LLM" overlaps "LLMs"; the overlap must count once.
    result = await tool.fn_metadata.call_fn(
        tool.fn,
        tool.is_async,
        {"id": "2611.33214", "query": ["LLM", "large language model"]},
    )
    text = result.content[0].text
    sc = result.structured_content["result"]
    assert sc["query"] == ["LLM", "large language model"]
    # LLMs (Intro), large language models (Intro), LLM (Methods) = 3 matches.
    assert sc["total"] == 3
    matched_terms = {m["matched"] for m in sc["matches"]}
    assert matched_terms == {"LLM", "large language model"}
    assert "matched 'LLM'" in text or "matched 'large language model'" in text

    # A single string query still works and reports one term.
    result = await tool.fn_metadata.call_fn(
        tool.fn, tool.is_async, {"id": "2611.33214", "query": "baseline"}
    )
    assert result.structured_content["result"]["query"] == ["baseline"]
    assert result.structured_content["result"]["total"] == 1


@pytest.mark.anyio
async def test_search_cache_text_tool(tmp_path) -> None:
    """search_cache_text finds matches across every cached paper, locally."""
    dest = populate_cache(tmp_path)
    (dest / "paper.md").write_text(
        "# Intro\n\nThe IR lowering pass is described here.\n\n"
        "# Methods\n\nAnother mention of the IR lowering strategy.\n"
    )
    # A second cached paper that also mentions the term.
    from paper_machete.ids import normalize_id, paper_dir

    other = paper_dir(tmp_path, normalize_id("2612.00002"))
    other.mkdir(parents=True)
    (other / "paper.md").write_text("# Results\n\nThe IR lowering pass wins here too.\n")
    (other / "meta.json").write_text(
        json.dumps({"id": "2612.00002", "title": "Second Paper", "arxiv_version": 1})
    )

    client = make_client(lambda request: pytest.fail("no network expected"))
    server = MCPServer(name="t", version="0.0.0")
    register_paper_tools(server, client, tmp_path)

    tool = next(t for t in server._tool_manager.list_tools() if t.name == "search_cache_text")
    result = await tool.fn_metadata.call_fn(tool.fn, tool.is_async, {"query": "ir lowering"})
    text = result.content[0].text
    assert "2 paper(s) match" in text
    assert "2611.33214" in text
    assert "2612.00002" in text
    assert "[Intro]" in text

    sc = result.structured_content
    assert sc["papers_searched"] == 2
    assert sc["papers_with_matches"] == 2
    ids = {hit["id"] for hit in sc["results"]}
    assert ids == {"2611.33214", "2612.00002"}
    first = next(hit for hit in sc["results"] if hit["id"] == "2611.33214")
    assert first["total"] == 2
    assert first["matches"][0]["heading"] == "Intro"
    # The follow-up points at the top hit's first matched section.
    assert sc["next_actions"][0]["tool"] == "read_paper_section"

    # No matches anywhere: helpful text, empty structured results.
    result = await tool.fn_metadata.call_fn(tool.fn, tool.is_async, {"query": "zzz-nope"})
    assert "No matches" in result.content[0].text
    assert result.structured_content["results"] == []


@pytest.mark.anyio
async def test_latex_section_tools(tmp_path) -> None:
    """list_latex_sections and get_latex_section serve cached LaTeX blocks."""
    from tests.test_cache_ops import make_entry

    make_entry(tmp_path)
    client = make_client(lambda request: pytest.fail("no network expected"))
    server = MCPServer(name="t", version="0.0.0")
    register_paper_tools(server, client, tmp_path)

    listing = next(t for t in server._tool_manager.list_tools() if t.name == "list_latex_sections")
    result = await listing.fn_metadata.call_fn(listing.fn, listing.is_async, {"id": "2611.33214"})
    assert "\\section{Introduction}" in result.content[0].text
    assert "\\subsection{Scope}" in result.content[0].text
    # The structured payload lists the same sections with offsets.
    sections = result.structured_content["result"]["sections"]
    assert any(s["title"] == "Introduction" for s in sections)
    assert result.structured_content["result"]["next_actions"][0]["tool"] == "get_latex_section"

    reader = next(t for t in server._tool_manager.list_tools() if t.name == "get_latex_section")
    result = await reader.fn_metadata.call_fn(
        reader.fn, reader.is_async, {"id": "2611.33214", "section": "Methods"}
    )
    assert "Method body." in result.content[0].text
    assert "Intro body." not in result.content[0].text
    assert result.structured_content["result"]["is_truncated"] is False


@pytest.mark.live
def test_live_rvsdg_papers_convert_end_to_end(tmp_path) -> None:
    """Live regression: the RVSDG papers that exposed the truncation and
    pandoc-failure bugs must all convert to substantial markdown through the
    full fetch→convert→cache path (deselected by default; `--live` to run)."""
    with ArxivClient() as client:
        for arxiv_id in ("1912.05036", "2408.08712", "2512.07299", "2504.21458"):
            markdown, dest = get_paper_markdown(client, tmp_path, arxiv_id)
            assert len(markdown) > 20_000, (
                f"{arxiv_id} produced only {len(markdown)} chars; "
                "conversion likely truncated or fell back incorrectly"
            )
            assert (dest / "paper.md").exists()
