"""Paper reading tools and the arxiv:// resource.

When `metadata_only` is set, tools and resources that serve cached e-print
content are not registered.
"""

from __future__ import annotations

import functools
import re
import time
from pathlib import Path
from typing import Annotated, Any, Union

import anyio
import httpx
from anyio import to_thread
from mcp.server import MCPServer
from mcp.server.mcpserver.context import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, ToolAnnotations
from typing_extensions import TypedDict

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
from paper_machete.sections import read_chunk, search_cache_text, search_text
from paper_machete.structured import (
    ErrorResult,
    NextAction,
    PaperSummary,
    bad_input,
    error_result,
    estimate_tokens,
    next_actions_footer,
    text_result,
)
from paper_machete.tools_baseline import _record_to_struct


class OutlineSection(TypedDict):
    """One heading in a paper outline, with its character offsets."""

    level: int
    title: str
    start: int
    end: int


class OutlineResult(TypedDict):
    """Structured payload for `get_paper_outline`."""

    id: str
    sections: list[OutlineSection]
    next_actions: list[NextAction]


class TextMatch(TypedDict):
    """One in-paper search match with its offset, heading, and matched term."""

    offset: int
    heading: str | None
    passage: str
    matched: str | None


class SearchPaperTextResult(TypedDict):
    """Structured payload for `search_paper_text`."""

    id: str
    query: list[str]
    total: int
    shown: int
    matches: list[TextMatch]
    next_actions: list[NextAction]


class RelatedPaper(TypedDict):
    """One related paper plus why the server surfaced it.

    `signals` names the arXiv API signal that matched (shared primary
    category, shared author surname, or distinctive title words), so a model
    can judge relevance instead of guessing from the ranking alone.
    """

    id: str
    title: str
    authors: list[str]
    categories: list[str]
    published: str | None
    updated: str | None
    doi: str | None
    abstract: str | None
    signals: list[str]


class RelatedPapersResult(TypedDict):
    """Structured payload for `find_related_papers`."""

    id: str
    papers: list[RelatedPaper]
    next_actions: list[NextAction]


class CacheTextMatch(TypedDict):
    """One match inside one cached paper, with offset and enclosing heading."""

    offset: int
    heading: str | None
    passage: str


class CachePaperHits(TypedDict):
    """One cached paper's hits for a cross-paper search."""

    id: str
    title: str | None
    total: int
    matches: list[CacheTextMatch]


class SearchCacheTextResult(TypedDict):
    """Structured payload for `search_cache_text`."""

    query: str
    papers_searched: int
    papers_with_matches: int
    results: list[CachePaperHits]
    next_actions: list[NextAction]


class SemanticSearchResult(TypedDict):
    """Structured payload for `semantic_search` (ranking over the local cache)."""

    query: str
    results: list[dict[str, Any]]
    note: str | None
    next_actions: list[NextAction]


class ReadPaperResult(TypedDict):
    """Structured payload for `read_paper`: pagination metadata for the window.

    The markdown itself stays in the text content (it can be large); the
    structured payload carries the facts a client needs to page or decide the
    read is complete, without parsing the prose footer.
    """

    id: str
    start: int
    content_length: int
    returned_chars: int
    next_start: int | None
    is_truncated: bool
    complete: bool
    approx_tokens: int | None
    next_actions: list[NextAction]


class ReadPaperSectionResult(TypedDict):
    """Structured payload for `read_paper_section`.

    `content_length` is the full length of the selected section (or slice),
    not the bounded window; `returned_chars` is what the window holds.
    """

    id: str
    section: str | None
    start: int | None
    end: int | None
    content_length: int
    returned_chars: int
    is_truncated: bool
    approx_tokens: int | None
    next_actions: list[NextAction]


class PaperFormatsResult(TypedDict):
    """Structured payload for `get_paper_formats`."""

    id: str
    source_type: str | None
    source_format: str | None
    formats: dict[str, Any]
    next_actions: list[NextAction]


class LatexSourceResult(TypedDict):
    """Structured payload for `get_latex_source`."""

    id: str
    content_length: int
    returned_chars: int
    is_truncated: bool
    approx_tokens: int | None
    next_actions: list[NextAction]


class LatexSectionEntry(TypedDict):
    """One `\\section`-family block in a paper's LaTeX source."""

    file: str
    command: str
    title: str
    start: int
    end: int


class ListLatexSectionsResult(TypedDict):
    """Structured payload for `list_latex_sections`."""

    id: str
    sections: list[LatexSectionEntry]
    next_actions: list[NextAction]


class LatexSectionResult(TypedDict):
    """Structured payload for `get_latex_section`."""

    id: str
    section: str
    content_length: int
    returned_chars: int
    is_truncated: bool
    approx_tokens: int | None
    next_actions: list[NextAction]


class CachedPaperEntry(TypedDict):
    """One entry in the local cache listing."""

    id: str
    title: str | None
    arxiv_version: int | None
    source_format: str | None
    extractor_current: bool
    is_local: bool
    local_source_name: str | None
    flags: list[str]


class ListCachedPapersResult(TypedDict):
    """Structured payload for `list_cached_papers`."""

    count: int
    papers: list[CachedPaperEntry]
    next_actions: list[NextAction]


class ExportCitationsResult(TypedDict):
    """Structured payload for `export_citations`."""

    ids: list[str]
    format: str
    citations: str
    next_actions: list[NextAction]


class PruneResult(TypedDict):
    """Structured payload for `prune_cache_sources`."""

    dry_run: bool
    pruned: list[str]
    next_actions: list[NextAction]


class WatchEntry(TypedDict):
    """One configured topic watch."""

    id: str
    name: str | None
    query: str
    category: str | None
    cadence: str
    last_checked: float | None


class AddWatchResult(TypedDict):
    """Structured payload for `add_watch`."""

    watch: WatchEntry
    next_actions: list[NextAction]


class ListWatchesResult(TypedDict):
    """Structured payload for `list_watches`."""

    watches: list[WatchEntry]
    next_actions: list[NextAction]


class RemoveWatchResult(TypedDict):
    """Structured payload for `remove_watch`."""

    watch_id: str
    removed: bool
    next_actions: list[NextAction]


class WatchCheckEntry(TypedDict):
    """One watch's check outcome: the watch plus its new papers."""

    watch: WatchEntry
    new_papers: list[PaperSummary]


class CheckWatchesResult(TypedDict):
    """Structured payload for `check_watches`."""

    results: list[WatchCheckEntry]
    next_actions: list[NextAction]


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


def _latex_missing_message(raw_id: str, exc: LookupError | ValueError) -> str:
    """Explain a missing LaTeX source, calling out a pruned cache.

    A cache hit never re-downloads, so once `prune_cache_sources` has dropped
    the source tree the LaTeX tools cannot recover it on their own. Saying so
    keeps a model from retrying in a loop; the markdown is still readable.
    """
    message = str(exc)
    if "No LaTeX source cached" in message:
        message += (
            f" The source may have been removed by prune_cache_sources; the "
            f"converted markdown is still available via read_paper(id={raw_id!r})."
        )
    return message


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
            structured_output=True,
        )
        async def read_paper(
            id: str,
            start: int = 0,
            max_chars: int = DEFAULT_MAX_CHARS,
            full: bool = False,
            refresh: bool = False,
            hifidelity: bool | None = None,
            ctx: Context | None = None,
        ) -> Annotated[CallToolResult, Union[ReadPaperResult, ErrorResult]]:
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
                # Classified, not a protocol error: a model can read
                # error_kind/retryable and decide whether retrying helps.
                return error_result(exc, f"Could not read {id}: {exc}")
            if ctx is not None:
                await ctx.report_progress(4, 4, "done")
            footer = (
                f"\n\n[paper-machete: chars {start}-{start + info['returned_chars']} "
                f"of {info['content_length']}"
            )
            if info["is_truncated"]:
                footer += (
                    f"; next_start={info['next_start']} - call read_paper again "
                    f"with start={info['next_start']} to continue]"
                )
            else:
                footer += "; complete]"

            next_actions: list[NextAction] = []
            if info["is_truncated"]:
                # Carry max_chars through: the tool's default window is
                # smaller than the caller's, so omitting it would return the
                # wrong window size.
                next_actions.append(
                    {
                        "tool": "read_paper",
                        "args": {"id": id, "start": info["next_start"], "max_chars": max_chars},
                        "why": "continue reading from where this window ended",
                    }
                )
            else:
                next_actions.append(
                    {
                        "tool": "get_paper_outline",
                        "args": {"id": id},
                        "why": "target specific sections of the paper",
                    }
                )
            text = chunk + footer + next_actions_footer(next_actions)

            structured: ReadPaperResult = {
                "id": id,
                "start": start,
                "content_length": info["content_length"],
                "returned_chars": info["returned_chars"],
                "next_start": info["next_start"],
                "is_truncated": info["is_truncated"],
                "complete": not info["is_truncated"],
                "approx_tokens": estimate_tokens(chunk),
                "next_actions": next_actions,
            }
            # Union return types validate against a {"result": ...} envelope.
            return text_result(text, {"result": structured})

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
                "paper so you can target section reads. No network on cache "
                "hit. The result carries a machine-readable `structured_content` "
                "payload (sections with offsets) plus `next_actions` alongside "
                "the readable text."
            ),
            annotations=_LOCAL_READ,
            structured_output=True,
        )
        def get_paper_outline_tool(
            id: str,
        ) -> Annotated[CallToolResult, Union[OutlineResult, ErrorResult]]:
            """Outline of a paper's markdown headings."""
            try:
                entries = get_outline(client, cache_root, id)
            except Exception as exc:  # noqa: BLE001 - surface fetch/convert failures
                # Classified error payload: a bare text result would violate
                # the published outputSchema (union returns validate against
                # the {"result": ...} envelope).
                return error_result(
                    exc,
                    f"Could not outline {id}: {exc}. "
                    "Use read_paper to fetch and cache the paper first.",
                )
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
                # Still a valid structured result (empty sections), so the
                # published outputSchema holds on every path.
                text = f"No headings found. {hint} Use read_paper with a character bound."
                structured: OutlineResult = {"id": id, "sections": [], "next_actions": []}
                # Union return types validate against a {"result": ...} envelope.
                return text_result(text, {"result": structured})
            lines = [f"{'  ' * (e.level - 1)}- [{e.start}-{e.end}] {e.title}" for e in entries]

            # Suggest reading the first substantive section.
            next_actions: list[NextAction] = []
            body = next((e for e in entries if e.title.strip()), None)
            if body is not None:
                next_actions.append(
                    {
                        "tool": "read_paper_section",
                        "args": {"id": id, "section": body.title},
                        "why": f"read the '{body.title}' section",
                    }
                )
            text = "\n".join(lines) + next_actions_footer(next_actions)

            structured: OutlineResult = {
                "id": id,
                "sections": [
                    {"level": e.level, "title": e.title, "start": e.start, "end": e.end}
                    for e in entries
                ],
                "next_actions": next_actions,
            }
            # Union return types validate against a {"result": ...} envelope.
            return text_result(text, {"result": structured})

        @server.tool(
            name="read_paper_section",
            title="Read paper section",
            description=(
                "Read one section of a cached paper by heading title, or a "
                "character range, bounded to keep responses LLM-friendly. "
                "Papers without headings fall back to a bounded full-text read. "
                "The result carries a machine-readable `structured_content` "
                "payload (length and truncation status) plus `next_actions` "
                "alongside the readable text."
            ),
            annotations=_LOCAL_READ,
            structured_output=True,
        )
        def read_paper_section_tool(
            id: str,
            section: str | None = None,
            start: int | None = None,
            end: int | None = None,
            max_chars: int = DEFAULT_MAX_CHARS,
        ) -> Annotated[CallToolResult, Union[ReadPaperSectionResult, ErrorResult]]:
            """Read a bounded section or slice of a paper."""
            limit = max(1, min(max_chars, HARD_MAX_CHARS))
            try:
                text, info = read_section(
                    client,
                    cache_root,
                    id,
                    section=section,
                    start=start,
                    end=end,
                    max_chars=limit,
                )
            except (LookupError, ValueError) as exc:
                return error_result(exc, f"Could not read section of {id}: {exc}")
            # read_section reports the window facts and appends a truncation
            # marker when it bounds the text; the marker is stripped from the
            # returned text so the structured payload reports the real length.
            is_truncated = info["is_truncated"]
            content_length = info["content_length"]
            returned_chars = info["returned_chars"]
            if is_truncated:
                marker = f"\n\n[... truncated at {limit} chars of "
                cut = text.rfind(marker)
                if cut != -1:
                    text = text[:cut]

            next_actions: list[NextAction] = []
            if is_truncated:
                # Continue from the end of the bounded window. Carry max_chars
                # through: the tool's default window is smaller than the
                # caller's, so omitting it would return the wrong window size.
                # A section read has no absolute offset to resume from (the
                # window is relative to the section), so the suggestion is a
                # full-document window read from the slice's end offset.
                next_actions.append(
                    {
                        "tool": "read_paper",
                        "args": {
                            "id": id,
                            "start": info["base"] + returned_chars,
                            "max_chars": limit,
                        },
                        "why": "continue reading from where this window ended",
                    }
                )
            text = text + next_actions_footer(next_actions)

            structured: ReadPaperSectionResult = {
                "id": id,
                "section": section,
                "start": start,
                "end": end,
                "content_length": content_length,
                "returned_chars": returned_chars,
                "is_truncated": is_truncated,
                "approx_tokens": estimate_tokens(text),
                "next_actions": next_actions,
            }
            # Union return types validate against a {"result": ...} envelope.
            return text_result(text, {"result": structured})

        @server.tool(
            name="search_paper_text",
            title="Search within a paper",
            description=(
                "Case-insensitive substring search inside one cached paper's "
                "markdown. `query` accepts one term or a list of terms; with "
                "several terms, a position matches any of them (overlapping "
                "positions are deduplicated, so 'LLM' and 'LLMs' do not "
                "double-count). Returns matching passages with character "
                "offsets, the enclosing heading, and the matched term, plus "
                "the total match count. Fetches and caches the paper on first "
                "use. Use this to find where a concept, term, or equation is "
                "discussed before reading the surrounding section with "
                "read_paper_section. The result carries a machine-readable "
                "`structured_content` payload (matches with offsets) plus "
                "`next_actions` alongside the readable text."
            ),
            annotations=_OPEN_WORLD,
            structured_output=True,
        )
        def search_paper_text_tool(
            id: str,
            query: str | list[str],
            max_matches: int = DEFAULT_MAX_MATCHES,
            context_chars: int = DEFAULT_CONTEXT_CHARS,
        ) -> Annotated[CallToolResult, Union[SearchPaperTextResult, ErrorResult]]:
            """Search a cached paper for one term or several terms."""
            queries = [query] if isinstance(query, str) else list(query)
            if not queries or not any(queries):
                raise ValueError("query must not be empty")
            try:
                matches, total = search_text(
                    client,
                    cache_root,
                    id,
                    queries,
                    max_matches=max(1, min(max_matches, MAX_MAX_MATCHES)),
                    context_chars=max(0, min(context_chars, MAX_CONTEXT_CHARS)),
                )
            except (LookupError, ValueError) as exc:
                return error_result(exc, f"Could not search {id}: {exc}")
            if not matches:
                # Suggest the recovery path: broaden with a cache-wide search.
                next_actions: list[NextAction] = [
                    {
                        "tool": "search_cache_text",
                        "args": {"query": queries[0]},
                        "why": "search every cached paper for this term instead",
                    }
                ]
                text = f"No matches for {queries!r} in {id}." + next_actions_footer(next_actions)
                structured: SearchPaperTextResult = {
                    "id": id,
                    "query": queries,
                    "total": 0,
                    "shown": 0,
                    "matches": [],
                    "next_actions": next_actions,
                }
                # Union return types validate against a {"result": ...} envelope.
                return text_result(text, {"result": structured})
            label = repr(queries[0]) if len(queries) == 1 else repr(queries)
            lines = [f"{total} match(es) for {label}; showing {len(matches)}:"]
            for m in matches:
                heading = f" [{m['heading']}]" if m["heading"] else ""
                matched = f" matched {m['matched']!r}" if m.get("matched") else ""
                lines.append(f"\n--- offset {m['offset']}{heading}{matched} ---\n{m['passage']}")
            if total > len(matches):
                lines.append(
                    f"\n[{total - len(matches)} more matches; raise max_matches to see them]"
                )

            # Suggest reading the section enclosing the first match.
            next_actions: list[NextAction] = []
            first_heading = matches[0].get("heading")
            if first_heading:
                next_actions.append(
                    {
                        "tool": "read_paper_section",
                        "args": {"id": id, "section": first_heading},
                        "why": f"read the '{first_heading}' section around the first match",
                    }
                )
            text = "\n".join(lines) + next_actions_footer(next_actions)

            structured: SearchPaperTextResult = {
                "id": id,
                "query": queries,
                "total": total,
                "shown": len(matches),
                "matches": [
                    {
                        "offset": m["offset"],
                        "heading": m.get("heading"),
                        "passage": m["passage"],
                        "matched": m.get("matched"),
                    }
                    for m in matches
                ],
                "next_actions": next_actions,
            }
            # Union return types validate against a {"result": ...} envelope.
            return text_result(text, {"result": structured})

    @server.tool(
        name="search_cache_text",
        title="Search across cached papers",
        description=(
            "Case-insensitive substring search across every paper in the local "
            "cache. Pure local scan with no network: only cached papers are "
            "searched. Returns per-paper match counts with passages, character "
            "offsets, and enclosing headings, so you can find which papers "
            "discuss a concept before reading them. Use read_paper_section on "
            "a hit to read the surrounding section. The result carries a "
            "machine-readable `structured_content` payload plus `next_actions` "
            "alongside the readable text."
        ),
        annotations=_LOCAL_READ,
        structured_output=True,
    )
    def search_cache_text_tool(
        query: str,
        max_matches_per_paper: int = 3,
        context_chars: int = DEFAULT_CONTEXT_CHARS,
        max_papers: int = 20,
    ) -> Annotated[CallToolResult, SearchCacheTextResult]:
        """Search a substring across all cached papers' markdown."""
        if not query:
            raise ValueError("query must not be empty")
        try:
            results, papers_with_matches = search_cache_text(
                cache_root,
                query,
                max_matches_per_paper=max(1, min(max_matches_per_paper, MAX_MAX_MATCHES)),
                context_chars=max(0, min(context_chars, MAX_CONTEXT_CHARS)),
                max_papers=max(1, min(max_papers, MAX_SEARCH_RESULTS)),
            )
        except (LookupError, ValueError) as exc:
            return error_result(exc, f"Cache search failed: {exc}")

        papers_searched = len(list_cache(cache_root))
        if not results:
            text = (
                f"No matches for {query!r} in {papers_searched} cached paper(s). "
                "Use read_paper to cache more papers, or list_cached_papers "
                "to see what is cached."
            )
            structured: SearchCacheTextResult = {
                "query": query,
                "papers_searched": papers_searched,
                "papers_with_matches": 0,
                "results": [],
                "next_actions": [],
            }
            return text_result(text, structured)

        lines = [f"{papers_with_matches} paper(s) match {query!r} (of {papers_searched} cached):"]
        for hit in results:
            title = hit["title"] or "(untitled)"
            lines.append(f"\n--- {hit['id']}: {title} ({hit['total']} match(es)) ---")
            for m in hit["matches"]:
                heading = f" [{m['heading']}]" if m["heading"] else ""
                lines.append(f"offset {m['offset']}{heading}\n{m['passage']}")

        next_actions: list[NextAction] = []
        top = results[0]
        top_heading = top["matches"][0]["heading"] if top["matches"] else None
        if top_heading:
            next_actions.append(
                {
                    "tool": "read_paper_section",
                    "args": {"id": top["id"], "section": top_heading},
                    "why": f"read the '{top_heading}' section of the top hit ({top['id']})",
                }
            )
        else:
            next_actions.append(
                {
                    "tool": "read_paper",
                    "args": {"id": top["id"]},
                    "why": f"read the top hit ({top['id']})",
                }
            )
        text = "\n".join(lines) + next_actions_footer(next_actions)

        structured: SearchCacheTextResult = {
            "query": query,
            "papers_searched": papers_searched,
            "papers_with_matches": papers_with_matches,
            "results": [
                {
                    "id": hit["id"],
                    "title": hit["title"],
                    "total": hit["total"],
                    "matches": hit["matches"],
                }
                for hit in results
            ],
            "next_actions": next_actions,
        }
        return text_result(text, structured)

    @server.tool(
        name="list_cached_papers",
        title="List cached papers",
        description=(
            "List papers in the local cache with title, version, format, and "
            "whether the converter is current. Pure local scan, no network. "
            "The result carries a machine-readable `structured_content` payload "
            "(one entry per cached paper) plus `next_actions` alongside the "
            "readable text."
        ),
        annotations=_LOCAL_READ,
        structured_output=True,
    )
    def list_cached_papers_tool() -> Annotated[CallToolResult, ListCachedPapersResult]:
        """List cache entries."""
        entries = list_cache(cache_root)
        if not entries:
            next_actions: list[NextAction] = [
                {
                    "tool": "search_papers",
                    "args": {"query": "all:transformer"},
                    "why": "find papers on arXiv to cache (replace the query)",
                }
            ]
            text = "Cache is empty. Use read_paper to fetch a paper."
            text += next_actions_footer(next_actions)
            structured: ListCachedPapersResult = {
                "count": 0,
                "papers": [],
                "next_actions": next_actions,
            }
            return text_result(text, structured)
        lines = []
        papers: list[CachedPaperEntry] = []
        for e in entries:
            flags = []
            if not e.extractor_current:
                flags.append("stale-converter")
            if not e.artifacts()["paper.md"]:
                flags.append("no-markdown")
            suffix = f" ({', '.join(flags)})" if flags else ""
            is_local = e.meta.get("source_type") == "local"
            if is_local:
                name = e.meta.get("local_source_name", "local PDF")
                lines.append(f"- {e.id} [local] {name}{suffix}")
            else:
                title = e.title or "(untitled)"
                lines.append(f"- {e.id} v{e.arxiv_version} [{e.source_format}] {title}{suffix}")
            papers.append(
                {
                    "id": e.id,
                    "title": e.title,
                    "arxiv_version": e.arxiv_version,
                    "source_format": e.source_format,
                    "extractor_current": e.extractor_current,
                    "is_local": is_local,
                    "local_source_name": e.meta.get("local_source_name"),
                    "flags": flags,
                }
            )
        # Suggest reading the first cached paper as the natural follow-up.
        next_actions = [
            {
                "tool": "read_paper",
                "args": {"id": papers[0]["id"]},
                "why": "read the first cached paper",
            }
        ]
        text = "\n".join(lines) + next_actions_footer(next_actions)
        structured: ListCachedPapersResult = {
            "count": len(papers),
            "papers": papers,
            "next_actions": next_actions,
        }
        return text_result(text, structured)

    # Content tools (formats + LaTeX source) share one metadata_only gate.
    if not metadata_only:

        @server.tool(
            name="get_paper_formats",
            title="Cached formats",
            description=(
                "Report which formats are cached for a paper (markdown, LaTeX "
                "source, PDF) with paths and sizes. No network. The result "
                "carries a machine-readable `structured_content` payload "
                "alongside the readable text."
            ),
            annotations=_LOCAL_READ,
            structured_output=True,
        )
        def get_paper_formats_tool(
            id: str,
        ) -> Annotated[CallToolResult, Union[PaperFormatsResult, ErrorResult]]:
            """Format availability for one cached paper."""
            import json as _json

            try:
                formats = get_formats(cache_root, id)
            except (LookupError, ValueError) as exc:
                return error_result(exc, f"Could not report formats for {id}: {exc}")

            next_actions: list[NextAction] = []
            if formats.get("markdown"):
                next_actions.append(
                    {
                        "tool": "read_paper",
                        "args": {"id": id},
                        "why": "read the cached markdown",
                    }
                )
            text = _json.dumps(formats, indent=2) + next_actions_footer(next_actions)

            structured: PaperFormatsResult = {
                "id": formats.get("id", id),
                "source_type": formats.get("source_type"),
                "source_format": formats.get("source_format"),
                "formats": formats,
                "next_actions": next_actions,
            }
            # Union return types validate against a {"result": ...} envelope.
            return text_result(text, {"result": structured})

        @server.tool(
            name="get_latex_source",
            title="LaTeX source",
            description=(
                "Return the cached LaTeX source of a paper (concatenated .tex "
                "files), bounded to keep responses LLM-friendly. Set full=true "
                "for the entire source. Fails with availability info when no "
                "LaTeX source exists. The result carries a machine-readable "
                "`structured_content` payload (length and truncation status) "
                "alongside the readable text."
            ),
            annotations=_LOCAL_READ,
            structured_output=True,
        )
        def get_latex_source_tool(
            id: str, max_chars: int = DEFAULT_MAX_CHARS, full: bool = False
        ) -> Annotated[CallToolResult, Union[LatexSourceResult, ErrorResult]]:
            """LaTeX source for one cached paper, bounded unless full=true."""
            try:
                text = read_latex_source(cache_root, id)
            except (LookupError, ValueError) as exc:
                message = _latex_missing_message(id, exc)
                return error_result(exc, f"Could not read LaTeX source for {id}: {message}")
            limit = max(1, min(max_chars, HARD_MAX_CHARS))
            content_length = len(text)
            is_truncated = not full and content_length > limit
            if is_truncated:
                text = (
                    text[:limit] + f"\n\n[... truncated at {limit} chars of {content_length}; "
                    "set full=true for the entire source]"
                )

            next_actions: list[NextAction] = []
            if is_truncated:
                next_actions.append(
                    {
                        "tool": "get_latex_source",
                        "args": {"id": id, "full": True},
                        "why": "read the entire LaTeX source",
                    }
                )
            else:
                next_actions.append(
                    {
                        "tool": "list_latex_sections",
                        "args": {"id": id},
                        "why": "list the LaTeX sections to read one verbatim",
                    }
                )
            text = text + next_actions_footer(next_actions)

            structured: LatexSourceResult = {
                "id": id,
                "content_length": content_length,
                "returned_chars": limit if is_truncated else content_length,
                "is_truncated": is_truncated,
                "approx_tokens": estimate_tokens(text),
                "next_actions": next_actions,
            }
            # Union return types validate against a {"result": ...} envelope.
            return text_result(text, {"result": structured})

        @server.tool(
            name="list_latex_sections",
            title="LaTeX sections",
            description=(
                "List the \\section-family blocks (part, chapter, section, "
                "subsection, paragraph, starred variants) in a paper's cached "
                "LaTeX source, with file, command, title, and character "
                "offsets. Pure local scan; use the titles with "
                "get_latex_section to read one block verbatim. The result "
                "carries a machine-readable `structured_content` payload "
                "alongside the readable text."
            ),
            annotations=_LOCAL_READ,
            structured_output=True,
        )
        def list_latex_sections_tool(
            id: str,
        ) -> Annotated[CallToolResult, Union[ListLatexSectionsResult, ErrorResult]]:
            """Outline of LaTeX section blocks for one cached paper."""
            try:
                sections = list_latex_sections(cache_root, id)
            except (LookupError, ValueError) as exc:
                message = _latex_missing_message(id, exc)
                return error_result(exc, f"Could not list LaTeX sections for {id}: {message}")
            if not sections:
                text = "No \\section commands found in the cached LaTeX source."
                structured: ListLatexSectionsResult = {"id": id, "sections": [], "next_actions": []}
                return text_result(text, structured)
            lines = [
                f"- [{s.file}] \\{s.command}{{{s.title}}} (chars {s.start}-{s.end})"
                for s in sections
            ]

            next_actions: list[NextAction] = []
            next_actions.append(
                {
                    "tool": "get_latex_section",
                    "args": {"id": id, "section": sections[0].title},
                    "why": f"read the '{sections[0].title}' section verbatim",
                }
            )
            text = "\n".join(lines) + next_actions_footer(next_actions)

            structured: ListLatexSectionsResult = {
                "id": id,
                "sections": [
                    {
                        "file": s.file,
                        "command": s.command,
                        "title": s.title,
                        "start": s.start,
                        "end": s.end,
                    }
                    for s in sections
                ],
                "next_actions": next_actions,
            }
            # Union return types validate against a {"result": ...} envelope.
            return text_result(text, {"result": structured})

        @server.tool(
            name="get_latex_section",
            title="Read LaTeX section",
            description=(
                "Read one \\section-family block from a paper's cached LaTeX "
                "source verbatim, matched by exact title or substring. "
                "Bounded to keep responses LLM-friendly; when several files "
                "define the same title, all matching blocks are returned. "
                "Use list_latex_sections to discover titles first. The result "
                "carries a machine-readable `structured_content` payload "
                "(length and truncation status) alongside the readable text."
            ),
            annotations=_LOCAL_READ,
            structured_output=True,
        )
        def get_latex_section_tool(
            id: str, section: str, max_chars: int = DEFAULT_MAX_CHARS
        ) -> Annotated[CallToolResult, Union[LatexSectionResult, ErrorResult]]:
            """Read one LaTeX section block by title."""
            limit = max(1, min(max_chars, HARD_MAX_CHARS))
            try:
                text = read_latex_section(cache_root, id, section, max_chars=limit)
            except (LookupError, ValueError) as exc:
                message = _latex_missing_message(id, exc)
                return error_result(exc, f"Could not read LaTeX section of {id}: {message}")
            # read_latex_section appends a truncation marker when it bounds the text.
            marker = f"[... truncated at {limit} chars of "
            is_truncated = marker in text
            content_length = len(text)
            if is_truncated:
                cut = text.rfind("\n\n% " + marker)
                if cut != -1:
                    content_length = cut
                    text = text[:cut]

            next_actions: list[NextAction] = []
            if is_truncated:
                next_actions.append(
                    {
                        "tool": "get_latex_section",
                        "args": {"id": id, "section": section, "max_chars": limit * 2},
                        "why": "raise the bound to read more of this section",
                    }
                )
            text = text + next_actions_footer(next_actions)

            structured: LatexSectionResult = {
                "id": id,
                "section": section,
                "content_length": content_length,
                "returned_chars": content_length,
                "is_truncated": is_truncated,
                "approx_tokens": estimate_tokens(text),
                "next_actions": next_actions,
            }
            # Union return types validate against a {"result": ...} envelope.
            return text_result(text, {"result": structured})

    @server.tool(
        name="prune_cache_sources",
        title="Prune cache sources",
        description=(
            "Opt-in retention: drop source.tar.gz and src/ trees while keeping "
            "paper.md and meta.json. Optionally limit to entries older than N "
            "days. Default behavior keeps everything. This deletes files; set "
            "dry_run=true first to preview what would be pruned without "
            "deleting anything. The result carries a machine-readable "
            "`structured_content` payload (the pruned IDs and dry-run status) "
            "alongside the readable text."
        ),
        annotations=_DESTRUCTIVE,
        structured_output=True,
    )
    def prune_cache_sources_tool(
        older_than_days: int | None = None, dry_run: bool = False
    ) -> Annotated[CallToolResult, PruneResult]:
        """Prune source artifacts under an explicit retention policy.

        `dry_run=true` reports what would be pruned without deleting.
        """
        pruned = prune_sources(cache_root, older_than_days=older_than_days, dry_run=dry_run)
        next_actions: list[NextAction] = []
        if not pruned:
            text = "Nothing pruned."
        elif dry_run:
            text = (
                "Would prune sources for: "
                + ", ".join(pruned)
                + " (dry run; call again with dry_run=false to delete)"
            )
            next_actions.append(
                {
                    "tool": "prune_cache_sources",
                    "args": {"dry_run": False},
                    "why": "delete the previewed sources (destructive)",
                }
            )
        else:
            text = (
                "Pruned sources for: "
                + ", ".join(pruned)
                + " (the converted markdown is still cached; the LaTeX source "
                "tools will report the source as missing for these IDs)"
            )
        structured: PruneResult = {
            "dry_run": dry_run,
            "pruned": pruned,
            "next_actions": next_actions,
        }
        return text_result(text, structured)

    @server.tool(
        name="export_citations",
        title="Export citations",
        description=(
            "Export BibTeX (and plain citation strings) for one or more arXiv "
            "IDs. When the paper is cached from LaTeX source with a .bib file, "
            "its real bibliography is included instead of synthesized entries. "
            "The result carries a machine-readable `structured_content` payload "
            "(the citation text) alongside the readable text."
        ),
        annotations=_OPEN_WORLD,
        structured_output=True,
    )
    def export_citations_tool(
        ids: list[str], format: str = "bibtex"
    ) -> Annotated[CallToolResult, Union[ExportCitationsResult, ErrorResult]]:
        """Citation export. `format` is `bibtex` or `plain`."""
        if not ids:
            # Classified bad_request, not a protocol ToolError: a model can
            # read error_kind/retryable and fix its arguments.
            return bad_input("ids must not be empty")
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
            return error_result(exc, f"Citation export failed: {exc}")
        structured: ExportCitationsResult = {
            "ids": ids,
            "format": format,
            "citations": text,
            "next_actions": [],
        }
        # Union return types validate against a {"result": ...} envelope.
        return text_result(text, {"result": structured})

    @server.tool(
        name="find_related_papers",
        title="Find related papers",
        description=(
            "Find papers related to a given arXiv ID using arXiv API signals "
            "(category/author overlap and title-word similarity). Results are "
            "cached briefly to respect rate limits. The result carries a "
            "machine-readable `structured_content` payload plus `next_actions` "
            "alongside the readable text."
        ),
        annotations=_OPEN_WORLD,
        structured_output=True,
    )
    def find_related_papers_tool(
        id: str, max_results: int = 8
    ) -> Annotated[CallToolResult, Union[RelatedPapersResult, ErrorResult]]:
        """Related-paper discovery for one arXiv ID."""
        try:
            records = find_related_papers(
                client, cache_root, id, max_results=max(1, min(max_results, 25))
            )
        except (LookupError, ValueError) as exc:
            return error_result(exc, f"Could not find related papers for {id}: {exc}")
        except httpx.HTTPError as exc:
            return error_result(exc, f"arXiv request failed for {id}: {exc}")
        if not records:
            # Suggest the citation-graph expansion as the recovery path.
            next_actions: list[NextAction] = [
                {
                    "tool": "get_citations",
                    "args": {"paper_ref": f"ArXiv:{id}", "direction": "citations"},
                    "why": "expand this paper's citation graph instead",
                }
            ]
            text = "No related papers found." + next_actions_footer(next_actions)
            structured: RelatedPapersResult = {
                "id": id,
                "papers": [],
                "next_actions": next_actions,
            }
            # Union return types validate against a {"result": ...} envelope.
            return text_result(text, {"result": structured})
        lines = []
        for related in records:
            r = related.record
            authors = ", ".join(r.authors[:3]) + (" et al." if len(r.authors) > 3 else "")
            lines.append(f"- {r.id}: {r.title} ({authors}) [{r.primary_category}]")
            if related.signals:
                lines.append(f"    why: {'; '.join(related.signals)}")
            if r.abstract:
                snippet = " ".join(r.abstract.split())[:ABSTRACT_SNIPPET_CHARS]
                lines.append(f"    {snippet}")

        next_actions: list[NextAction] = []
        top = records[0].record
        next_actions.append(
            {
                "tool": "read_paper",
                "args": {"id": top.id},
                "why": f"read the most related paper: {top.title}",
            }
        )
        text = "\n".join(lines) + next_actions_footer(next_actions)

        def _summary(related: Any) -> RelatedPaper:
            r = related.record
            return {
                "id": r.id,
                "title": r.title,
                "authors": list(r.authors),
                "categories": list(r.categories)
                or ([r.primary_category] if r.primary_category else []),
                "published": r.published,
                "updated": r.updated,
                "doi": r.doi,
                "abstract": " ".join(r.abstract.split())[:ABSTRACT_SNIPPET_CHARS]
                if r.abstract
                else None,
                "signals": list(related.signals),
            }

        structured: RelatedPapersResult = {
            "id": id,
            "papers": [_summary(r) for r in records],
            "next_actions": next_actions,
        }
        # Union return types validate against a {"result": ...} envelope.
        return text_result(text, {"result": structured})

    @server.tool(
        name="semantic_search",
        title="Semantic search",
        description=(
            "Rank cached papers by embedding similarity to a query. Uses the "
            "local sentence-transformers backend by default; a remote embedding "
            "API can be opted into via PAPER_MACHETE_EMBED_URL (sends text to a "
            "third party). Falls back to keyword matching over cached metadata "
            "when no backend is available. The result carries a machine-readable "
            "`structured_content` payload (ranked cache entries with scores) "
            "plus `next_actions` alongside the readable text."
        ),
        annotations=_LOCAL_READ,
        structured_output=True,
    )
    def semantic_search_tool(
        query: str, max_results: int = DEFAULT_SEARCH_RESULTS
    ) -> Annotated[CallToolResult, Union[SemanticSearchResult, ErrorResult]]:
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
        results: list[dict[str, Any]] = []
        for entry, score in ranked:
            lines.append(f"- {entry.id} (score {score:.3f}): {entry.title}")
            results.append(
                {
                    "id": entry.id,
                    "title": entry.title,
                    "score": round(score, 4),
                    "source_format": entry.source_format,
                }
            )

        next_actions: list[NextAction] = []
        if ranked:
            top_id = ranked[0][0].id
            next_actions.append(
                {
                    "tool": "read_paper",
                    "args": {"id": top_id},
                    "why": f"read the most similar cached paper ({top_id})",
                }
            )
        elif not list_cache(cache_root):
            # Empty cache: point at the way to populate it.
            next_actions.append(
                {
                    "tool": "search_papers",
                    "args": {"query": query},
                    "why": "find papers on arXiv to cache first",
                }
            )
        text = "\n".join(lines) + next_actions_footer(next_actions)

        structured: SemanticSearchResult = {
            "query": query,
            "results": results,
            "note": note,
            "next_actions": next_actions,
        }
        # Union return types validate against a {"result": ...} envelope.
        return text_result(text, {"result": structured})

    from paper_machete.watches import add_watch, check_watches, load_watches, remove_watch

    @server.tool(
        name="add_watch",
        title="Add watch",
        description=(
            "Create a topic watch (query + optional category). Pass `name` to "
            "label the watch with something you will remember; watches persist "
            "in the cache directory and check_watches polls them for new "
            "papers. The result carries a machine-readable "
            "`structured_content` payload (the created watch) alongside the "
            "readable text."
        ),
        annotations=_MUTATING,
        structured_output=True,
    )
    def add_watch_tool(
        query: str,
        category: str | None = None,
        cadence: str = "daily",
        name: str | None = None,
    ) -> Annotated[CallToolResult, AddWatchResult]:
        """Create a watch."""
        if category and not _ARXIV_CATEGORY_RE.fullmatch(category):
            # Classified bad_request, not a protocol ToolError: a model can
            # read error_kind/retryable and fix its arguments.
            return bad_input(
                f"Invalid category {category!r}: expected an arXiv category such as "
                "'cs.DC' or 'quant-ph' (letters, digits, dots, dashes only)."
            )
        watch = add_watch(cache_root, query, category=category, cadence=cadence, name=name)
        entry: WatchEntry = {
            "id": watch.id,
            "name": watch.name,
            "query": watch.query,
            "category": watch.category,
            "cadence": watch.cadence,
            "last_checked": watch.last_checked,
        }
        next_actions: list[NextAction] = [
            {
                "tool": "check_watches",
                "args": {},
                "why": "poll the watch for matching papers now",
            }
        ]
        text = f"Created watch {watch.id} for: {watch.query}"
        text += next_actions_footer(next_actions)
        structured: AddWatchResult = {"watch": entry, "next_actions": next_actions}
        return text_result(text, structured)

    @server.tool(
        name="list_watches",
        title="List watches",
        description=(
            "List configured topic watches with last-checked times. The result "
            "carries a machine-readable `structured_content` payload (one entry "
            "per watch) alongside the readable text."
        ),
        annotations=_LOCAL_READ,
        structured_output=True,
    )
    def list_watches_tool() -> Annotated[CallToolResult, ListWatchesResult]:
        """List watches."""
        watches = load_watches(cache_root)
        if not watches:
            next_actions: list[NextAction] = [
                {
                    "tool": "add_watch",
                    "args": {"query": "all:transformer"},
                    "why": "create a watch to track a topic (replace the query)",
                }
            ]
            text = "No watches configured." + next_actions_footer(next_actions)
            structured: ListWatchesResult = {"watches": [], "next_actions": next_actions}
            return text_result(text, structured)
        lines = []
        entries: list[WatchEntry] = []
        for w in watches:
            checked = (
                time.strftime("%Y-%m-%d %H:%M", time.localtime(w.last_checked))
                if w.last_checked
                else "never"
            )
            cat = f" [{w.category}]" if w.category else ""
            label = f" ({w.name})" if w.name else ""
            lines.append(f"- {w.id}{label}: {w.query}{cat} (last checked: {checked})")
            entries.append(
                {
                    "id": w.id,
                    "name": w.name,
                    "query": w.query,
                    "category": w.category,
                    "cadence": w.cadence,
                    "last_checked": w.last_checked,
                }
            )
        next_actions = [
            {"tool": "check_watches", "args": {}, "why": "poll the watches for new papers"}
        ]
        text = "\n".join(lines) + next_actions_footer(next_actions)
        structured: ListWatchesResult = {"watches": entries, "next_actions": next_actions}
        return text_result(text, structured)

    @server.tool(
        name="remove_watch",
        title="Remove watch",
        description=(
            "Remove a topic watch by ID. The result carries a machine-readable "
            "`structured_content` payload (whether the watch existed) alongside "
            "the readable text."
        ),
        annotations=_MUTATING,
        structured_output=True,
    )
    def remove_watch_tool(watch_id: str) -> Annotated[CallToolResult, RemoveWatchResult]:
        """Remove a watch."""
        removed = remove_watch(cache_root, watch_id)
        text = f"Removed watch {watch_id}." if removed else f"No watch with ID {watch_id}."
        next_actions: list[NextAction] = []
        if not removed:
            next_actions.append(
                {"tool": "list_watches", "args": {}, "why": "list the configured watch IDs"}
            )
            text += next_actions_footer(next_actions)
        structured: RemoveWatchResult = {
            "watch_id": watch_id,
            "removed": removed,
            "next_actions": next_actions,
        }
        return text_result(text, structured)

    @server.tool(
        name="check_watches",
        title="Check watches",
        description=(
            "Poll all topic watches for new matching papers since the last "
            "check (poll-on-demand; no background scheduler). Respects arXiv "
            "rate limits. The result carries a machine-readable "
            "`structured_content` payload (per-watch new papers) alongside the "
            "readable text."
        ),
        annotations=_MUTATING,
        structured_output=True,
    )
    def check_watches_tool(
        max_results: int = DEFAULT_SEARCH_RESULTS,
    ) -> Annotated[CallToolResult, Union[CheckWatchesResult, ErrorResult]]:
        """Check all watches for new papers."""
        try:
            results = check_watches(
                cache_root, client, max_results=max(1, min(max_results, MAX_SEARCH_RESULTS))
            )
        except httpx.HTTPError as exc:
            return error_result(exc, f"arXiv request failed while checking watches: {exc}")
        if not results:
            next_actions: list[NextAction] = [
                {
                    "tool": "add_watch",
                    "args": {"query": "all:transformer"},
                    "why": "create a watch to track a topic (replace the query)",
                }
            ]
            text = "No watches configured." + next_actions_footer(next_actions)
            structured: CheckWatchesResult = {"results": [], "next_actions": next_actions}
            # Union return types validate against a {"result": ...} envelope.
            return text_result(text, {"result": structured})
        lines = []
        entries: list[WatchCheckEntry] = []
        for watch, new_records in results:
            label = f" ({watch.name})" if watch.name else ""
            lines.append(f"Watch {watch.id}{label} ({watch.query}):")
            if not new_records:
                lines.append("  No new papers.")
            for r in new_records:
                lines.append(f"  - {r.id}: {r.title}")
            entries.append(
                {
                    "watch": {
                        "id": watch.id,
                        "name": watch.name,
                        "query": watch.query,
                        "category": watch.category,
                        "cadence": watch.cadence,
                        "last_checked": watch.last_checked,
                    },
                    "new_papers": [_record_to_struct(r, "none") for r in new_records],
                }
            )
        next_actions = []
        for entry in entries:
            if entry["new_papers"]:
                top = entry["new_papers"][0]
                next_actions.append(
                    {
                        "tool": "read_paper",
                        "args": {"id": top["id"]},
                        "why": f"read the newest paper on '{entry['watch']['query']}'",
                    }
                )
                break
        text = "\n".join(lines) + next_actions_footer(next_actions)
        structured: CheckWatchesResult = {"results": entries, "next_actions": next_actions}
        return text_result(text, {"result": structured})
