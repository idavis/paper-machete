"""Baseline MCP tools: search_papers and get_metadata.

Results are shaped for LLM consumption: a readable text rendering plus, for
the structured tools, a machine-readable `structured_content` payload with a
published output schema and state-derived `next_actions` suggestions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from mcp.server import MCPServer
from mcp_types import CallToolResult, ToolAnnotations
from typing_extensions import TypedDict

from paper_machete.arxiv_client import ArxivClient, PaperRecord
from paper_machete.ids import normalize_id, paper_dir
from paper_machete.limits import DEFAULT_SEARCH_RESULTS, MAX_SEARCH_RESULTS
from paper_machete.semantic import rank_by_similarity
from paper_machete.structured import (
    NextAction,
    PaperSummary,
    next_actions_footer,
    text_result,
)

# Read-only tools that query the live arXiv API.
_OPEN_WORLD = ToolAnnotations(read_only_hint=True, open_world_hint=True)

# Default abstract snippet length for search results (context-window safety).
SNIPPET_CHARS: int = 280


class SearchPaperResult(TypedDict):
    """Structured payload for `search_papers` (facts only; prose stays in text)."""

    query: str
    total_results: int | None
    returned: int
    start: int
    has_more: bool
    next_start: int | None
    sort_by: str
    papers: list[PaperSummary]
    next_actions: list[NextAction]


class MetadataResult(TypedDict):
    """Structured payload for `get_metadata`."""

    papers: list[PaperSummary]
    cached: list[str]
    next_actions: list[NextAction]


class SemanticSearchResult(TypedDict):
    """Structured payload for `search_papers_semantic`."""

    query: str
    results: list[dict[str, Any]]
    note: str | None
    next_actions: list[NextAction]


def _record_to_struct(record: PaperRecord, abstract_mode: str) -> PaperSummary:
    """Machine-readable view of one record. The abstract follows `abstract_mode`
    so the structured payload never carries more text than the text rendering."""
    abstract: str | None = record.abstract or None
    if abstract_mode == "none":
        abstract = None
    elif abstract_mode == "snippet" and abstract and len(abstract) > SNIPPET_CHARS:
        abstract = abstract[:SNIPPET_CHARS].rstrip() + "…"
    return {
        "id": record.id,
        "title": record.title,
        "authors": list(record.authors),
        "categories": list(record.categories)
        or ([record.primary_category] if record.primary_category else []),
        "published": record.published,
        "updated": record.updated,
        "doi": record.doi,
        "abstract": abstract,
    }


def render_record(record: PaperRecord, abstract_mode: str = "full") -> str:
    """Readable text rendering of one paper record.

    `abstract_mode` is `full`, `snippet` (first ~280 characters), or `none`.
    """
    lines = [f"# {record.title}", f"arXiv ID: {record.id}"]
    if record.authors:
        lines.append(f"Authors: {', '.join(record.authors)}")
    if record.primary_category or record.categories:
        cats = ", ".join(record.categories) or record.primary_category or ""
        lines.append(f"Categories: {cats}")
    if record.published:
        lines.append(f"Published: {record.published}")
    if record.updated and record.updated != record.published:
        lines.append(f"Updated: {record.updated}")
    if record.doi:
        lines.append(f"DOI: {record.doi}")
    if record.journal_ref:
        lines.append(f"Journal ref: {record.journal_ref}")
    if record.comment:
        lines.append(f"Comment: {record.comment}")
    if record.abstract and abstract_mode != "none":
        abstract = record.abstract
        if abstract_mode == "snippet" and len(abstract) > SNIPPET_CHARS:
            abstract = abstract[:SNIPPET_CHARS].rstrip() + "…"
        lines.append("")
        lines.append(abstract)
    return "\n".join(lines)


def render_records(records: list[PaperRecord], abstract_mode: str = "full") -> str:
    if not records:
        return "No papers found."
    return "\n\n---\n\n".join(render_record(r, abstract_mode) for r in records)


def register_tools(server: MCPServer[Any], client: ArxivClient, cache_root: Path) -> None:
    """Register the baseline search/metadata tools on the server."""

    @server.tool(
        name="search_papers",
        title="Search arXiv",
        description=(
            "Search arXiv for papers by keyword, author, category, or date. "
            "Returns titles, authors, and arXiv IDs; abstracts default to a "
            "short snippet (abstract_mode='snippet') to keep responses "
            "compact - use 'full' for complete abstracts or 'none' to omit "
            "them. Results report total matches and pagination; pass "
            "start=next_start to page. sort_by='submittedDate' returns the "
            "newest papers first (for 'recent work on X' queries); the "
            "default 'relevance' ranks by match quality. Use get_metadata "
            "for the full metadata set of specific papers. The result "
            "carries a machine-readable `structured_content` payload (papers, "
            "pagination, and a `next_actions` list of concrete follow-up "
            "calls) alongside the readable text.\n\n"
            "Query syntax: combine terms with AND, OR, and ANDNOT; field "
            "prefixes like ti:, au:, abs:, and cat: narrow the search "
            "(wildcards supported); date ranges use submittedDate. See the "
            "server instructions for the full syntax and examples."
        ),
        annotations=_OPEN_WORLD,
        structured_output=True,
    )
    def search_papers(
        query: str,
        start: int = 0,
        max_results: int = DEFAULT_SEARCH_RESULTS,
        abstract_mode: str = "snippet",
        sort_by: str = "relevance",
    ) -> Annotated[CallToolResult, SearchPaperResult]:
        """Search arXiv. `query` uses arXiv query syntax, e.g. `all:transformer`
        or `au:vaswani AND cat:cs.CL`. `abstract_mode` is `snippet`, `full`, or
        `none`. `sort_by` is `relevance` or `submittedDate` (newest first)."""
        if abstract_mode not in ("snippet", "full", "none"):
            raise ValueError("abstract_mode must be 'snippet', 'full', or 'none'")
        if sort_by not in ("relevance", "submittedDate"):
            raise ValueError("sort_by must be 'relevance' or 'submittedDate'")
        max_results = max(1, min(max_results, MAX_SEARCH_RESULTS))
        page = client.search_page(
            query=query, start=start, max_results=max_results, sort_by=sort_by
        )
        text = render_records(page.records, abstract_mode)

        shown_end = start + len(page.records)
        has_more = page.total_results is not None and shown_end < page.total_results
        next_start = shown_end if has_more else None

        # Pagination footer (unchanged text contract).
        if page.total_results is not None:
            text += (
                f"\n\n[paper-machete: {page.total_results} total matches; "
                f"showing {len(page.records)} from offset {start}"
            )
            if has_more:
                text += f"; has_more=true; next_start={next_start}]"
            else:
                text += "; has_more=false]"

        # State-derived next actions: page, or drill into a returned paper.
        next_actions: list[NextAction] = []
        if has_more and next_start is not None and page.total_results is not None:
            next_actions.append(
                {
                    "tool": "search_papers",
                    "args": {
                        "query": query,
                        "start": next_start,
                        "max_results": max_results,
                        "sort_by": sort_by,
                    },
                    "why": f"{page.total_results - shown_end} more matches beyond this page",
                }
            )
        if page.records:
            top = page.records[0]
            next_actions.append(
                {
                    "tool": "read_paper",
                    "args": {"id": top.id},
                    "why": f"read the top hit: {top.title}",
                }
            )
            next_actions.append(
                {
                    "tool": "get_paper_outline",
                    "args": {"id": top.id},
                    "why": "target specific sections of the top hit before a full read",
                }
            )
        if next_actions:
            text += next_actions_footer(next_actions)

        structured: SearchPaperResult = {
            "query": query,
            "total_results": page.total_results,
            "returned": len(page.records),
            "start": start,
            "has_more": has_more,
            "next_start": next_start,
            "sort_by": sort_by,
            "papers": [_record_to_struct(r, abstract_mode) for r in page.records],
            "next_actions": next_actions,
        }
        return text_result(text, structured)

    @server.tool(
        name="get_metadata",
        title="Paper metadata",
        description=(
            "Fetch full metadata (title, authors, abstract, categories, dates, "
            "comment, journal-ref, DOI) for one or more arXiv IDs. Accepts old "
            "(archive/YYMMNNN) and new (YYMM.NNNNN) ID forms, with optional vN. "
            "The result carries a machine-readable `structured_content` payload "
            "(papers as objects, plus the IDs already in the local cache) plus "
            "a `next_actions` list of concrete follow-up calls alongside the "
            "readable text."
        ),
        annotations=_OPEN_WORLD,
        structured_output=True,
    )
    def get_metadata(ids: list[str]) -> Annotated[CallToolResult, MetadataResult]:
        """Fetch metadata for the given arXiv IDs."""
        if not ids:
            raise ValueError("ids must not be empty")
        records = client.get_by_ids(ids)
        text = render_records(records)

        # Cheap cache probe: which of the requested IDs are already cached
        # (pure local check, no network). A cached ID can be read without a
        # fetch; an uncached one will fetch on first read.
        cached: list[str] = []
        for record in records:
            try:
                arxiv_id = normalize_id(record.id)
            except ValueError:
                continue
            if (paper_dir(cache_root, arxiv_id) / "paper.md").exists():
                cached.append(record.id)

        next_actions: list[NextAction] = []
        if records:
            top = records[0]
            next_actions.append(
                {
                    "tool": "read_paper",
                    "args": {"id": top.id},
                    "why": f"read the full text of {top.title}",
                }
            )
        text += next_actions_footer(next_actions)

        structured: MetadataResult = {
            "papers": [_record_to_struct(r, "full") for r in records],
            "cached": cached,
            "next_actions": next_actions,
        }
        return text_result(text, structured)

    @server.tool(
        name="search_papers_semantic",
        title="Semantic arXiv search",
        description=(
            "Search arXiv and rerank results by embedding similarity to a "
            "natural-language query, so concept-level queries like 'papers "
            "about error mitigation for near-term quantum circuits' surface "
            "relevant papers even without shared keywords. Runs a keyword "
            "arXiv search first, then ranks candidates by cosine similarity. "
            "Requires an embedding backend (the 'semantic' extra or "
            "PAPER_MACHETE_EMBED_URL); without one it falls back to keyword "
            "matching and says so. The result carries a machine-readable "
            "`structured_content` payload (ranked papers with similarity "
            "scores) plus `next_actions` alongside the readable text."
        ),
        annotations=_OPEN_WORLD,
        structured_output=True,
    )
    def search_papers_semantic(
        query: str,
        arxiv_query: str = "",
        max_results: int = DEFAULT_SEARCH_RESULTS,
    ) -> Annotated[CallToolResult, SemanticSearchResult]:
        """Semantic reranking over arXiv search results. `arxiv_query` uses
        arXiv query syntax to narrow candidates; when empty, `query` is used
        as the arXiv query too."""
        max_results = max(1, min(max_results, MAX_SEARCH_RESULTS))
        candidate_query = arxiv_query or query
        records = client.search(query=candidate_query, start=0, max_results=max_results * 3)
        if not records:
            # Empty results are where a model most flails: suggest the
            # recovery path instead of a dead end.
            next_actions: list[NextAction] = [
                {
                    "tool": "search_papers",
                    "args": {"query": candidate_query},
                    "why": "retry with the keyword arXiv search (no reranking)",
                }
            ]
            text = "No papers found." + next_actions_footer(next_actions)
            structured: SemanticSearchResult = {
                "query": query,
                "results": [],
                "note": None,
                "next_actions": next_actions,
            }
            return text_result(text, structured)
        candidates = [(record.id, f"{record.title}\n{record.abstract or ''}") for record in records]
        ranked, note = rank_by_similarity(query, candidates, max_results=max_results)
        by_id = {record.id: record for record in records}
        lines: list[str] = []
        if note:
            lines.append(f"Note: {note}")
            lines.append("")
        lines.append(f"Semantic ranking for: {query}")
        results: list[dict[str, Any]] = []
        for label, score in ranked:
            record = by_id[label]
            lines.append("")
            lines.append(f"--- similarity {score:.3f} ---")
            lines.append(render_record(record))
            results.append({"similarity": round(score, 4), **_record_to_struct(record, "snippet")})

        next_actions: list[NextAction] = []
        if ranked:
            top_id = ranked[0][0]
            next_actions.append(
                {
                    "tool": "read_paper",
                    "args": {"id": top_id},
                    "why": f"read the most semantically similar paper ({top_id})",
                }
            )
        text = "\n".join(lines) + next_actions_footer(next_actions)

        structured: SemanticSearchResult = {
            "query": query,
            "results": results,
            "note": note,
            "next_actions": next_actions,
        }
        return text_result(text, structured)
