"""Paper reading tools and the arxiv:// resource.

When `metadata_only` is set, tools and resources that serve cached e-print
content are not registered.
"""

from __future__ import annotations

import functools
import re
import time
from pathlib import Path
from typing import Any

import anyio
import httpx
from anyio import to_thread
from mcp.server import MCPServer
from mcp.server.mcpserver.context import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations

from paper_machete.arxiv_client import ArxivClient
from paper_machete.cache_read import get_paper_markdown
from paper_machete.convert import ConversionError
from paper_machete.limits import (
    ABSTRACT_SNIPPET_CHARS,
    DEFAULT_CONTEXT_CHARS,
    DEFAULT_MAX_CHARS,
    DEFAULT_MAX_MATCHES,
    DEFAULT_SEARCH_RESULTS,
    HARD_MAX_CHARS,
    MAX_CONTEXT_CHARS,
    MAX_MAX_MATCHES,
    MAX_SEARCH_RESULTS,
)
from paper_machete.sections import read_chunk, search_text

# Shared annotation presets: read-only tools that query the live arXiv/Semantic
# Scholar APIs (open-world) versus tools that only touch the local cache
# (closed-world). Mutating and destructive tools set their own hints.
_OPEN_WORLD = ToolAnnotations(read_only_hint=True, open_world_hint=True)
_LOCAL_READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)
_MUTATING = ToolAnnotations(read_only_hint=False, idempotent_hint=False)

# arXiv categories look like "cs.DC", "quant-ph", "math.CO": letters,
# digits, dots, and dashes. Anything else would corrupt the search query.
_ARXIV_CATEGORY_RE = re.compile(r"[A-Za-z][A-Za-z0-9.\-]*\.[A-Za-z][A-Za-z0-9\-]*")
_DESTRUCTIVE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False)


def register_paper_tools(
    server: MCPServer[Any], client: ArxivClient, cache_root: Path, metadata_only: bool = False
) -> None:
    """Register `read_paper` and the `arxiv://paper/{id}` resource.

    In `metadata_only` mode, only metadata-level tools (citations, related
    papers, watches, semantic search over cached metadata) are registered;
    e-print content tools and the paper resource are omitted.
    """

    if not metadata_only:
        # Content tools: read_paper + resource, outline, section read,
        # formats, and LaTeX source.

        @server.tool(
            name="read_paper",
            title="Read paper",
            description=(
                "Read a paper as markdown, bounded to a character window so "
                "long papers do not flood the response. Cached papers are "
                "served locally with no network call; uncached papers are "
                "fetched, converted, and cached on first read. Accepts old "
                "(archive/YYMMNNN) and new (YYMM.NNNNN) arXiv ID forms, with "
                "optional vN version. The response reports content_length, "
                "returned_chars, next_start, and is_truncated; when "
                "is_truncated is true, call again with start=next_start to "
                "continue, or set full=true for the entire document. Set "
                "hifidelity=true for PDF-only papers to use the high-fidelity "
                "docling tier (requires the 'hifidelity' extra; slower and "
                "downloads models on first use)."
            ),
            annotations=_OPEN_WORLD,
        )
        async def read_paper(
            id: str,
            start: int = 0,
            max_chars: int = DEFAULT_MAX_CHARS,
            full: bool = False,
            refresh: bool = False,
            hifidelity: bool | None = None,
            ctx: Context | None = None,
        ) -> list[dict[str, str]]:
            """Read a bounded window of a paper's markdown. `start`/`max_chars`
            page through the document; `full` returns everything from `start`
            on. `refresh` re-checks the latest version; `hifidelity` opts into
            the docling tier for PDF-format papers."""
            progress = {"n": 0}

            def on_stage(label: str) -> None:
                # Runs on the worker thread; hop back to the event loop to
                # report progress. No-op when the client did not request it.
                progress["n"] += 1
                if ctx is not None:
                    anyio.from_thread.run(ctx.report_progress, progress["n"], 4, label)

            try:
                chunk, info = await to_thread.run_sync(
                    functools.partial(
                        read_chunk,
                        client,
                        cache_root,
                        id,
                        start=start,
                        max_chars=max_chars,
                        full=full,
                        refresh=refresh,
                        hifidelity=hifidelity,
                        on_stage=on_stage,
                    )
                )
            except (LookupError, ValueError, ConversionError) as exc:
                raise ToolError(str(exc)) from exc
            except httpx.HTTPError as exc:
                raise ToolError(f"arXiv request failed for {id}: {exc}") from exc
            if ctx is not None:
                await ctx.report_progress(4, 4, "done")
            footer = (
                f"\n\n[paper-machete: chars {info['returned_chars']} of {info['content_length']}"
            )
            if info["is_truncated"]:
                footer += (
                    f"; next_start={info['next_start']} - call read_paper again "
                    f"with start={info['next_start']} to continue]"
                )
            else:
                footer += "; complete]"
            return [{"type": "text", "text": chunk + footer}]

        @server.resource(
            "arxiv://paper/{id}",
            name="arxiv-paper",
            title="arXiv paper (cached markdown)",
            description="Cached markdown for an arXiv paper, fetched lazily on read.",
            mime_type="text/markdown",
        )
        async def arxiv_paper(id: str) -> str:
            try:
                markdown, _ = await to_thread.run_sync(
                    functools.partial(get_paper_markdown, client, cache_root, id)
                )
            except (LookupError, ValueError, ConversionError) as exc:
                raise ToolError(str(exc)) from exc
            except httpx.HTTPError as exc:
                raise ToolError(f"arXiv request failed for {id}: {exc}") from exc
            return markdown

    from paper_machete.cache_ops import (
        get_formats,
        list_cache,
        list_latex_sections,
        prune_sources,
        read_latex_section,
        read_latex_source,
    )
    from paper_machete.citations import (
        export_citations,
        extract_bib_from_cache,
        find_related_papers,
        record_to_citation,
    )
    from paper_machete.sections import get_outline, read_section
    from paper_machete.semantic import _keyword_fallback, semantic_search

    # Content tools (outline + section read) share one metadata_only gate.
    if not metadata_only:

        @server.tool(
            name="get_paper_outline",
            title="Paper outline",
            description=(
                "Get the heading outline (levels, titles, offsets) of a cached "
                "paper so you can target section reads. No network on cache hit."
            ),
            annotations=_LOCAL_READ,
        )
        def get_paper_outline_tool(id: str) -> list[dict[str, str]]:
            """Outline of a paper's markdown headings."""
            try:
                entries = get_outline(client, cache_root, id)
            except Exception as exc:  # noqa: BLE001 - surface fetch/convert failures
                return [
                    {
                        "type": "text",
                        "text": (
                            f"Could not outline {id}: {exc}. "
                            "Use read_paper to fetch and cache the paper first."
                        ),
                    }
                ]
            if not entries:
                from paper_machete.convert import hifidelity_enabled

                hint = (
                    "The conversion produced flat text with no headings. "
                    "Enable the high-fidelity docling tier (set "
                    "PAPER_MACHETE_HIFIDELITY=1 and install the 'hifidelity' "
                    "extra) and re-read the paper for heading-aware output."
                    if not hifidelity_enabled()
                    else "The docling tier still produced no headings for this paper."
                )
                return [
                    {
                        "type": "text",
                        "text": (
                            f"No headings found. {hint} Use read_paper with a character bound."
                        ),
                    }
                ]
            lines = [f"{'  ' * (e.level - 1)}- [{e.start}-{e.end}] {e.title}" for e in entries]
            return [{"type": "text", "text": "\n".join(lines)}]

        @server.tool(
            name="read_paper_section",
            title="Read paper section",
            description=(
                "Read one section of a cached paper by heading title, or a "
                "character range, bounded to keep responses LLM-friendly. "
                "Papers without headings fall back to a bounded full-text read."
            ),
            annotations=_LOCAL_READ,
        )
        def read_paper_section_tool(
            id: str,
            section: str | None = None,
            start: int | None = None,
            end: int | None = None,
            max_chars: int = DEFAULT_MAX_CHARS,
        ) -> list[dict[str, str]]:
            """Read a bounded section or slice of a paper."""
            try:
                text = read_section(
                    client,
                    cache_root,
                    id,
                    section=section,
                    start=start,
                    end=end,
                    max_chars=max(1, min(max_chars, HARD_MAX_CHARS)),
                )
            except (LookupError, ValueError) as exc:
                raise ToolError(str(exc)) from exc
            return [{"type": "text", "text": text}]

        @server.tool(
            name="search_paper_text",
            title="Search within a paper",
            description=(
                "Case-insensitive substring search inside one cached paper's "
                "markdown. Returns matching passages with character offsets "
                "and the enclosing heading, plus the total match count. "
                "Fetches and caches the paper on first use. Use this to find "
                "where a concept, term, or equation is discussed before "
                "reading the surrounding section with read_paper_section."
            ),
            annotations=_OPEN_WORLD,
        )
        def search_paper_text_tool(
            id: str,
            query: str,
            max_matches: int = DEFAULT_MAX_MATCHES,
            context_chars: int = DEFAULT_CONTEXT_CHARS,
        ) -> list[dict[str, str]]:
            """Search a cached paper for a substring."""
            if not query:
                raise ValueError("query must not be empty")
            try:
                matches, total = search_text(
                    client,
                    cache_root,
                    id,
                    query,
                    max_matches=max(1, min(max_matches, MAX_MAX_MATCHES)),
                    context_chars=max(0, min(context_chars, MAX_CONTEXT_CHARS)),
                )
            except (LookupError, ValueError) as exc:
                raise ToolError(str(exc)) from exc
            if not matches:
                return [
                    {
                        "type": "text",
                        "text": f"No matches for {query!r} in {id}.",
                    }
                ]
            lines = [f"{total} match(es) for {query!r}; showing {len(matches)}:"]
            for m in matches:
                heading = f" [{m['heading']}]" if m["heading"] else ""
                lines.append(f"\n--- offset {m['offset']}{heading} ---\n{m['passage']}")
            if total > len(matches):
                lines.append(
                    f"\n[{total - len(matches)} more matches; raise max_matches to see them]"
                )
            return [{"type": "text", "text": "\n".join(lines)}]

    @server.tool(
        name="list_cached_papers",
        title="List cached papers",
        description=(
            "List papers in the local cache with title, version, format, and "
            "whether the converter is current. Pure local scan, no network."
        ),
        annotations=_LOCAL_READ,
    )
    def list_cached_papers_tool() -> list[dict[str, str]]:
        """List cache entries."""
        entries = list_cache(cache_root)
        if not entries:
            return [{"type": "text", "text": "Cache is empty. Use read_paper to fetch a paper."}]
        lines = []
        for e in entries:
            flags = []
            if not e.extractor_current:
                flags.append("stale-converter")
            if not e.artifacts()["paper.md"]:
                flags.append("no-markdown")
            suffix = f" ({', '.join(flags)})" if flags else ""
            if e.meta.get("source_type") == "local":
                name = e.meta.get("local_source_name", "local PDF")
                lines.append(f"- {e.id} [local] {name}{suffix}")
                continue
            title = e.title or "(untitled)"
            lines.append(f"- {e.id} v{e.arxiv_version} [{e.source_format}] {title}{suffix}")
        return [{"type": "text", "text": "\n".join(lines)}]

    # Content tools (formats + LaTeX source) share one metadata_only gate.
    if not metadata_only:

        @server.tool(
            name="get_paper_formats",
            title="Cached formats",
            description=(
                "Report which formats are cached for a paper (markdown, LaTeX "
                "source, PDF) with paths and sizes. No network."
            ),
            annotations=_LOCAL_READ,
        )
        def get_paper_formats_tool(id: str) -> list[dict[str, str]]:
            """Format availability for one cached paper."""
            import json as _json

            try:
                formats = get_formats(cache_root, id)
            except (LookupError, ValueError) as exc:
                raise ToolError(str(exc)) from exc
            return [{"type": "text", "text": _json.dumps(formats, indent=2)}]

        @server.tool(
            name="get_latex_source",
            title="LaTeX source",
            description=(
                "Return the cached LaTeX source of a paper (concatenated .tex "
                "files), bounded to keep responses LLM-friendly. Set full=true "
                "for the entire source. Fails with availability info when no "
                "LaTeX source exists."
            ),
            annotations=_LOCAL_READ,
        )
        def get_latex_source_tool(
            id: str, max_chars: int = DEFAULT_MAX_CHARS, full: bool = False
        ) -> list[dict[str, str]]:
            """LaTeX source for one cached paper, bounded unless full=true."""
            try:
                text = read_latex_source(cache_root, id)
            except (LookupError, ValueError) as exc:
                raise ToolError(str(exc)) from exc
            limit = max(1, min(max_chars, HARD_MAX_CHARS))
            if not full and len(text) > limit:
                text = (
                    text[:limit] + f"\n\n[... truncated at {limit} chars of {len(text)}; "
                    "set full=true for the entire source]"
                )
            return [{"type": "text", "text": text}]

        @server.tool(
            name="list_latex_sections",
            title="LaTeX sections",
            description=(
                "List the \\section-family blocks (part, chapter, section, "
                "subsection, paragraph, starred variants) in a paper's cached "
                "LaTeX source, with file, command, title, and character "
                "offsets. Pure local scan; use the titles with "
                "get_latex_section to read one block verbatim."
            ),
            annotations=_LOCAL_READ,
        )
        def list_latex_sections_tool(id: str) -> list[dict[str, str]]:
            """Outline of LaTeX section blocks for one cached paper."""
            try:
                sections = list_latex_sections(cache_root, id)
            except (LookupError, ValueError) as exc:
                raise ToolError(str(exc)) from exc
            if not sections:
                return [
                    {
                        "type": "text",
                        "text": "No \\section commands found in the cached LaTeX source.",
                    }
                ]
            lines = [
                f"- [{s.file}] \\{s.command}{{{s.title}}} (chars {s.start}-{s.end})"
                for s in sections
            ]
            return [{"type": "text", "text": "\n".join(lines)}]

        @server.tool(
            name="get_latex_section",
            title="Read LaTeX section",
            description=(
                "Read one \\section-family block from a paper's cached LaTeX "
                "source verbatim, matched by exact title or substring. "
                "Bounded to keep responses LLM-friendly; when several files "
                "define the same title, all matching blocks are returned. "
                "Use list_latex_sections to discover titles first."
            ),
            annotations=_LOCAL_READ,
        )
        def get_latex_section_tool(
            id: str, section: str, max_chars: int = DEFAULT_MAX_CHARS
        ) -> list[dict[str, str]]:
            """Read one LaTeX section block by title."""
            try:
                text = read_latex_section(
                    cache_root, id, section, max_chars=max(1, min(max_chars, HARD_MAX_CHARS))
                )
            except (LookupError, ValueError) as exc:
                raise ToolError(str(exc)) from exc
            return [{"type": "text", "text": text}]

    @server.tool(
        name="prune_cache_sources",
        title="Prune cache sources",
        description=(
            "Opt-in retention: drop source.tar.gz and src/ trees while keeping "
            "paper.md and meta.json. Optionally limit to entries older than N "
            "days. Default behavior keeps everything."
        ),
        annotations=_DESTRUCTIVE,
    )
    def prune_cache_sources_tool(older_than_days: int | None = None) -> list[dict[str, str]]:
        """Prune source artifacts under an explicit retention policy."""
        pruned = prune_sources(cache_root, older_than_days=older_than_days)
        if not pruned:
            return [{"type": "text", "text": "Nothing pruned."}]
        return [{"type": "text", "text": "Pruned sources for: " + ", ".join(pruned)}]

    @server.tool(
        name="export_citations",
        title="Export citations",
        description=(
            "Export BibTeX (and plain citation strings) for one or more arXiv "
            "IDs. When the paper is cached from LaTeX source with a .bib file, "
            "its real bibliography is included instead of synthesized entries."
        ),
        annotations=_OPEN_WORLD,
    )
    def export_citations_tool(ids: list[str], format: str = "bibtex") -> list[dict[str, str]]:
        """Citation export. `format` is `bibtex` or `plain`."""
        if not ids:
            raise ToolError("ids must not be empty")
        try:
            if format == "plain":
                records = client.get_by_ids(ids)
                text = "\n".join(record_to_citation(r) for r in records)
            else:
                bibtex = export_citations(client, ids)
                # prefer real .bib data for the first ID when cached.
                bib = extract_bib_from_cache(cache_root, ids[0])
                if bib:
                    bibtex += "\n\n% ---- cited references from cached source ----\n" + bib
                text = bibtex
        except (LookupError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        return [{"type": "text", "text": text}]

    @server.tool(
        name="find_related_papers",
        title="Find related papers",
        description=(
            "Find papers related to a given arXiv ID using arXiv API signals "
            "(category/author overlap and title-word similarity). Results are "
            "cached briefly to respect rate limits."
        ),
        annotations=_OPEN_WORLD,
    )
    def find_related_papers_tool(id: str, max_results: int = 8) -> list[dict[str, str]]:
        """Related-paper discovery for one arXiv ID."""
        try:
            records = find_related_papers(
                client, cache_root, id, max_results=max(1, min(max_results, 25))
            )
        except (LookupError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        except httpx.HTTPError as exc:
            raise ToolError(f"arXiv request failed for {id}: {exc}") from exc
        if not records:
            return [{"type": "text", "text": "No related papers found."}]
        lines = []
        for r in records:
            authors = ", ".join(r.authors[:3]) + (" et al." if len(r.authors) > 3 else "")
            lines.append(f"- {r.id}: {r.title} ({authors}) [{r.primary_category}]")
            if r.abstract:
                snippet = " ".join(r.abstract.split())[:ABSTRACT_SNIPPET_CHARS]
                lines.append(f"    {snippet}")
        return [{"type": "text", "text": "\n".join(lines)}]

    @server.tool(
        name="semantic_search",
        title="Semantic search",
        description=(
            "Rank cached papers by embedding similarity to a query. Uses the "
            "local sentence-transformers backend by default; a remote embedding "
            "API can be opted into via PAPER_MACHETE_EMBED_URL (sends text to a "
            "third party). Falls back to keyword matching over cached metadata "
            "when no backend is available."
        ),
        annotations=_LOCAL_READ,
    )
    def semantic_search_tool(
        query: str, max_results: int = DEFAULT_SEARCH_RESULTS
    ) -> list[dict[str, str]]:
        """Semantic (or keyword-fallback) search over the local cache."""
        limit = max(1, min(max_results, MAX_SEARCH_RESULTS))
        try:
            ranked, note = semantic_search(cache_root, query, max_results=limit)
        except (RuntimeError, OSError) as exc:
            # RuntimeError: remote backend misconfigured. OSError: model-load
            # failures (missing weights, no network to the model hub). Degrade
            # to keyword matching over cached metadata instead of erroring.
            ranked = _keyword_fallback(list_cache(cache_root), query, limit)
            note = (
                f"Embedding backend unavailable ({exc}). "
                "Falling back to keyword matching over cached metadata."
            )
        lines: list[str] = []
        if note:
            lines.append(f"Note: {note}")
        if not ranked:
            lines.append("No cached papers matched.")
        for entry, score in ranked:
            lines.append(f"- {entry.id} (score {score:.3f}): {entry.title}")
        return [{"type": "text", "text": "\n".join(lines)}]

    from paper_machete.watches import add_watch, check_watches, load_watches, remove_watch

    @server.tool(
        name="add_watch",
        title="Add watch",
        description=(
            "Create a topic watch (query + optional category). Watches persist "
            "in the cache directory; check them for new papers with "
            "check_watches."
        ),
        annotations=_MUTATING,
    )
    def add_watch_tool(
        query: str, category: str | None = None, cadence: str = "daily"
    ) -> list[dict[str, str]]:
        """Create a watch."""
        if category and not _ARXIV_CATEGORY_RE.fullmatch(category):
            raise ToolError(
                f"Invalid category {category!r}: expected an arXiv category such as "
                "'cs.DC' or 'quant-ph' (letters, digits, dots, dashes only)."
            )
        watch = add_watch(cache_root, query, category=category, cadence=cadence)
        return [{"type": "text", "text": f"Created watch {watch.id} for: {watch.query}"}]

    @server.tool(
        name="list_watches",
        title="List watches",
        description="List configured topic watches with last-checked times.",
        annotations=_LOCAL_READ,
    )
    def list_watches_tool() -> list[dict[str, str]]:
        """List watches."""
        watches = load_watches(cache_root)
        if not watches:
            return [{"type": "text", "text": "No watches configured."}]
        lines = []
        for w in watches:
            checked = (
                time.strftime("%Y-%m-%d %H:%M", time.localtime(w.last_checked))
                if w.last_checked
                else "never"
            )
            cat = f" [{w.category}]" if w.category else ""
            lines.append(f"- {w.id}: {w.query}{cat} (last checked: {checked})")
        return [{"type": "text", "text": "\n".join(lines)}]

    @server.tool(
        name="remove_watch",
        title="Remove watch",
        description="Remove a topic watch by ID.",
        annotations=_MUTATING,
    )
    def remove_watch_tool(watch_id: str) -> list[dict[str, str]]:
        """Remove a watch."""
        removed = remove_watch(cache_root, watch_id)
        text = f"Removed watch {watch_id}." if removed else f"No watch with ID {watch_id}."
        return [{"type": "text", "text": text}]

    @server.tool(
        name="check_watches",
        title="Check watches",
        description=(
            "Poll all topic watches for new matching papers since the last "
            "check (poll-on-demand; no background scheduler). Respects arXiv "
            "rate limits."
        ),
        annotations=_MUTATING,
    )
    def check_watches_tool(
        max_results: int = DEFAULT_SEARCH_RESULTS,
    ) -> list[dict[str, str]]:
        """Check all watches for new papers."""
        try:
            results = check_watches(
                cache_root, client, max_results=max(1, min(max_results, MAX_SEARCH_RESULTS))
            )
        except httpx.HTTPError as exc:
            raise ToolError(f"arXiv request failed while checking watches: {exc}") from exc
        if not results:
            return [{"type": "text", "text": "No watches configured."}]
        lines = []
        for watch, new_records in results:
            lines.append(f"Watch {watch.id} ({watch.query}):")
            if not new_records:
                lines.append("  No new papers.")
            for r in new_records:
                lines.append(f"  - {r.id}: {r.title}")
        return [{"type": "text", "text": "\n".join(lines)}]
