"""Tests for the optional streamable-HTTP metadata-only mode."""

from __future__ import annotations

import json

import pytest
from mcp_types import InputRequiredResult
from starlette.testclient import TestClient

from paper_machete import __version__
from paper_machete.server import build_arg_parser, create_server

CONTENT_TOOLS = {
    "read_paper",
    "get_paper_outline",
    "read_paper_section",
    "search_paper_text",
    "get_paper_formats",
    "get_latex_source",
    "list_latex_sections",
    "get_latex_section",
    "read_local_pdf",
}

# Tools that serve or fetch e-print content; omitted in HTTP metadata-only mode.
EPRINT_TOOLS = {
    "read_paper",
    "get_paper_outline",
    "read_paper_section",
    "search_paper_text",
    "get_paper_formats",
    "get_latex_source",
    "list_latex_sections",
    "get_latex_section",
    "read_local_pdf",
    "fetch_oa_pdf",
}

METADATA_TOOLS = {
    "search_papers",
    "get_metadata",
    "export_citations",
    "find_related_papers",
    "semantic_search",
    "list_cached_papers",
    "prune_cache_sources",
    "add_watch",
    "list_watches",
    "remove_watch",
    "check_watches",
    "search_scholar",
    "get_citations",
    "get_citation_contexts",
    "get_paper_tldr",
    "resolve_doi",
    "search_papers_semantic",
}


def test_stdio_mode_registers_content_tools_and_resource(tmp_path) -> None:
    server = create_server(storage_path=tmp_path)
    names = {t.name for t in server._tool_manager.list_tools()}
    assert CONTENT_TOOLS <= names
    templates = [t.uri_template for t in server._resource_manager.list_templates()]
    assert "arxiv://paper/{id}" in templates


def test_http_mode_omits_content_tools(tmp_path) -> None:
    server = create_server(storage_path=tmp_path, metadata_only=True)
    names = {t.name for t in server._tool_manager.list_tools()}
    assert not (names & EPRINT_TOOLS)
    assert METADATA_TOOLS <= names


def test_http_mode_omits_paper_resource(tmp_path) -> None:
    server = create_server(storage_path=tmp_path, metadata_only=True)
    templates = [t.uri_template for t in server._resource_manager.list_templates()]
    # The paper resource is omitted; cache/watch resources are metadata-only.
    assert "arxiv://paper/{id}" not in templates
    assert "arxiv://watch/{id}" in templates


def test_cli_flags() -> None:
    args = build_arg_parser().parse_args(["--http", "--host", "0.0.0.0", "--port", "9000"])
    assert args.http is True
    assert args.host == "0.0.0.0"
    assert args.port == 9000


def test_cli_defaults_to_stdio_localhost() -> None:
    args = build_arg_parser().parse_args([])
    assert args.http is False
    assert args.host == "127.0.0.1"
    assert args.port == 8000


def test_http_app_builds(tmp_path) -> None:
    server = create_server(storage_path=tmp_path, metadata_only=True)
    app = server.streamable_http_app()
    assert app is not None


def test_server_metadata_and_instructions(tmp_path) -> None:
    server = create_server(storage_path=tmp_path)
    assert server.title == "Paper Machete"
    assert server.instructions is not None
    assert "search_papers" in server.instructions
    assert "read_paper" in server.instructions
    assert server.icons and server.icons[0].src


def test_health_route_returns_ok(tmp_path) -> None:
    server = create_server(storage_path=tmp_path, metadata_only=True)
    client = TestClient(server.streamable_http_app())
    response = client.get("/health")
    assert response.status_code == 200
    body = json.loads(response.text)
    assert body["status"] == "ok"
    assert body["version"] == __version__


def test_all_tools_have_annotations_and_titles(tmp_path) -> None:
    server = create_server(storage_path=tmp_path)
    tools = server._tool_manager.list_tools()
    assert tools
    for tool in tools:
        assert tool.annotations is not None, f"{tool.name} missing annotations"
        assert tool.annotations.read_only_hint is not None, f"{tool.name} missing read hint"
        assert tool.title, f"{tool.name} missing title"


def test_tool_annotation_hints(tmp_path) -> None:
    server = create_server(storage_path=tmp_path)
    by_name = {t.name: t for t in server._tool_manager.list_tools()}

    def ann(name: str):
        annotations = by_name[name].annotations
        assert annotations is not None
        return annotations

    # Live-API read-only tools are open-world.
    for name in ("search_papers", "get_metadata", "search_scholar", "get_citations"):
        assert ann(name).read_only_hint is True and ann(name).open_world_hint is True, name

    # Cache-only read-only tools are closed-world.
    for name in ("get_paper_outline", "list_cached_papers", "semantic_search", "list_watches"):
        assert ann(name).read_only_hint is True and ann(name).open_world_hint is False, name

    # Mutating watch tools are neither read-only nor destructive.
    for name in ("add_watch", "remove_watch", "check_watches"):
        assert ann(name).read_only_hint is False and ann(name).destructive_hint is not True, name

    # Cache pruning is destructive.
    assert ann("prune_cache_sources").read_only_hint is False
    assert ann("prune_cache_sources").destructive_hint is True


def test_http_mode_runs_via_anyio(tmp_path, monkeypatch) -> None:
    """The --http entrypoint must invoke anyio.run with a zero-arg callable."""
    import asyncio

    from paper_machete import server as server_module

    called: dict[str, object] = {}

    def fake_run(func, *args, **kwargs):
        called["func"] = func
        return asyncio.run(func())

    async def fake_http(host, port):
        called.update(host=host, port=port)

    monkeypatch.setattr(server_module.anyio, "run", fake_run)
    fake_server = type("FakeServer", (), {"run_streamable_http_async": staticmethod(fake_http)})()
    monkeypatch.setattr(server_module, "create_server", lambda **kwargs: fake_server)
    monkeypatch.setattr(
        "sys.argv", ["paper-machete", "--http", "--host", "127.0.0.5", "--port", "9123"]
    )
    server_module.main(["--http", "--host", "127.0.0.5", "--port", "9123"])
    assert called["host"] == "127.0.0.5" and called["port"] == 9123


def test_prompts_registered_with_arguments(tmp_path) -> None:
    server = create_server(storage_path=tmp_path)
    prompts = {p.name: p for p in server._prompt_manager.list_prompts()}
    assert {
        "summarize_paper",
        "literature_review",
        "compare_papers",
        "synthesize_papers",
        "research_question",
    } <= set(prompts)
    summarize = prompts["summarize_paper"]
    assert {a.name for a in (summarize.arguments or [])} == {"id"}
    review = prompts["literature_review"]
    assert {a.name for a in (review.arguments or [])} == {"topic", "max_papers"}
    synth = prompts["synthesize_papers"]
    assert {a.name for a in (synth.arguments or [])} == {"ids", "focus"}
    question = prompts["research_question"]
    assert {a.name for a in (question.arguments or [])} == {"topic", "ids", "max_questions"}


@pytest.mark.anyio
async def test_summarize_prompt_renders(tmp_path) -> None:
    server = create_server(storage_path=tmp_path)
    result = await server.get_prompt("summarize_paper", {"id": "2611.33214"})
    assert not isinstance(result, InputRequiredResult)
    message = result.messages[0]
    assert message.role == "user"
    assert "2611.33214" in str(message.content)


@pytest.mark.anyio
async def test_cache_resource_lists_entries(tmp_path) -> None:
    from tests.test_cache_read import populate_cache

    populate_cache(tmp_path)
    server = create_server(storage_path=tmp_path)
    contents = await server.read_resource("arxiv://cache")
    assert not isinstance(contents, InputRequiredResult)
    items = list(contents)
    text = "".join(str(item.content) for item in items)
    assert "2611.33214" in text
    assert "Cached Paper" in text or "untitled" in text


@pytest.mark.anyio
async def test_watch_resource_unknown_id_raises(tmp_path) -> None:
    server = create_server(storage_path=tmp_path)
    with pytest.raises(Exception):
        await server.read_resource("arxiv://watch/nope")


@pytest.mark.anyio
async def test_synthesize_prompt_renders(tmp_path) -> None:
    server = create_server(storage_path=tmp_path)
    result = await server.get_prompt("synthesize_papers", {"ids": "2611.00001, 2611.00002"})
    assert not isinstance(result, InputRequiredResult)
    message = result.messages[0]
    assert message.role == "user"
    text = str(message.content)
    assert "2611.00001, 2611.00002" in text
    assert "comparison matrix" in text


@pytest.mark.anyio
async def test_research_question_prompt_renders(tmp_path) -> None:
    server = create_server(storage_path=tmp_path)
    result = await server.get_prompt(
        "research_question", {"topic": "IR design", "ids": "2611.00001"}
    )
    assert not isinstance(result, InputRequiredResult)
    text = str(result.messages[0].content)
    assert "IR design" in text
    assert "2611.00001" in text
    assert "falsifiable" in text


@pytest.mark.anyio
async def test_citation_contexts_tool_registered(tmp_path) -> None:
    server = create_server(storage_path=tmp_path)
    names = {t.name for t in server._tool_manager.list_tools()}
    assert "get_citation_contexts" in names
    assert "search_papers_semantic" in names
