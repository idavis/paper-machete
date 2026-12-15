"""Browseable resources: the cache listing, per-watch results, and templates.

Resources are read-only and application-driven; these let clients browse local
state without invoking tools. The concrete resources are registered in
metadata-only (HTTP) mode because they serve metadata, not e-print content.
The `arxiv://paper/{id}` template serves cached e-print content, so it is
registered only outside HTTP mode (same gate as the content tools).
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import httpx
from anyio import to_thread
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from paper_machete.arxiv_client import ArxivClient
from paper_machete.limits import ABSTRACT_SNIPPET_CHARS, DEFAULT_WATCH_RESULTS
from paper_machete.structured import classify_error


def register_resource_tools(server: MCPServer[Any], client: ArxivClient, cache_root: Path) -> None:
    """Register `arxiv://cache` and `arxiv://watch/{id}` resources."""

    @server.resource(
        "arxiv://cache",
        name="arxiv-cache",
        title="Cached papers",
        description="Markdown listing of every paper in the local cache.",
        mime_type="text/markdown",
    )
    async def arxiv_cache() -> str:
        from paper_machete.cache_ops import list_cache

        entries = await to_thread.run_sync(functools.partial(list_cache, cache_root))
        if not entries:
            return "# Paper cache\n\nNo papers cached yet.\n"
        lines = [
            "# Paper cache",
            "",
            f"{len(entries)} paper(s) cached.",
            "",
            "| arXiv ID | Title | Format | Extractor current | Disk size |",
            "|---|---|---|---|---|",
        ]
        for entry in entries:
            title = (entry.title or "(untitled)").replace("|", "\\|")
            lines.append(
                f"| {entry.id} | {title} | {entry.source_format or '?'} "
                f"| {'yes' if entry.extractor_current else 'no'} "
                f"| {entry.disk_size() / 1024:.0f} KB |"
            )
        return "\n".join(lines) + "\n"

    @server.resource(
        "arxiv://watch/{id}",
        name="arxiv-watch",
        title="Watch results",
        description=(
            "Latest arXiv search results for a topic watch. Reading the "
            "resource runs the watch's search (rate-limited, one request) "
            "without updating watch state; use check_watches to advance "
            "seen-ID tracking."
        ),
        mime_type="text/markdown",
    )
    async def arxiv_watch(id: str) -> str:
        from paper_machete.watches import load_watches

        watches = await to_thread.run_sync(functools.partial(load_watches, cache_root))
        watch = next((w for w in watches if w.id == id), None)
        if watch is None:
            known = ", ".join(w.id for w in watches) or "(none)"
            raise ToolError(f"Unknown watch id {id!r}. Known watches: {known}")

        query = f"cat:{watch.category} AND {watch.query}" if watch.category else watch.query
        try:
            records = await to_thread.run_sync(
                functools.partial(client.search, query, max_results=DEFAULT_WATCH_RESULTS)
            )
        except httpx.HTTPError as exc:
            # Classify the failure into the same error_kind vocabulary the
            # tools use, so a client can tell a transient arXiv failure worth
            # retrying from a permanent one.
            kind, _ = classify_error(exc)
            raise ToolError(f"[{kind}] arXiv request failed for watch {id}: {exc}") from exc
        if not records:
            return f"# Watch: {watch.query}\n\nNo results.\n"
        lines = [
            f"# Watch: {watch.query}",
            "",
            f"Query: `{query}` - {len(records)} result(s).",
            "",
        ]
        for record in records:
            authors = ", ".join(record.authors[:3])
            if len(record.authors) > 3:
                authors += ", al."
            lines.append(f"- **{record.title}** ({record.id}) - {authors}")
            if record.abstract:
                snippet = " ".join(record.abstract.split())[:ABSTRACT_SNIPPET_CHARS]
                lines.append(f"  {snippet}{'…' if len(record.abstract) > 200 else ''}")
        return "\n".join(lines) + "\n"


def register_paper_template(server: MCPServer[Any], client: ArxivClient, cache_root: Path) -> None:
    """Register the `arxiv://paper/{id}` resource template.

    A template (rather than a concrete resource) so clients can discover the
    URI shape and its parameters. Reading it serves the cached markdown,
    fetching and converting on a miss - the same pipeline as `read_paper`.
    Serves e-print content, so it is registered only outside HTTP mode.
    """

    async def arxiv_paper(id: str) -> str:
        """Cached markdown for an arXiv paper, fetched lazily on read."""
        from paper_machete.cache_read import get_paper_markdown
        from paper_machete.convert import ConversionError

        try:
            markdown, _ = await to_thread.run_sync(
                functools.partial(get_paper_markdown, client, cache_root, id)
            )
        except (LookupError, ValueError, ConversionError) as exc:
            raise ToolError(str(exc)) from exc
        except httpx.HTTPError as exc:
            raise ToolError(f"arXiv request failed for {id}: {exc}") from exc
        return markdown

    server._resource_manager.add_template(
        arxiv_paper,
        uri_template="arxiv://paper/{id}",
        name="arxiv-paper",
        title="arXiv paper (cached markdown)",
        description=(
            "Cached markdown for an arXiv paper, fetched lazily on read. "
            "`id` accepts old (archive/YYMMNNN) and new (YYMM.NNNNN) arXiv ID "
            "forms, with optional vN version."
        ),
        mime_type="text/markdown",
    )
