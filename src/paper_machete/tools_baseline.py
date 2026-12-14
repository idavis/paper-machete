"""Baseline MCP tools: search_papers and get_metadata.

Results are shaped for LLM consumption: structured content plus a readable
text rendering.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server import MCPServer
from mcp_types import ToolAnnotations

from paper_machete.arxiv_client import ArxivClient, PaperRecord
from paper_machete.limits import DEFAULT_SEARCH_RESULTS, MAX_SEARCH_RESULTS
from paper_machete.semantic import rank_by_similarity

# Read-only tools that query the live arXiv API.
_OPEN_WORLD = ToolAnnotations(read_only_hint=True, open_world_hint=True)

# Default abstract snippet length for search results (context-window safety).
SNIPPET_CHARS: int = 280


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
            "start=next_start to page. Use get_metadata for the full "
            "metadata set of specific papers.\n\n"
            "Query syntax: combine terms with AND, OR, and ANDNOT; group "
            "with parentheses. Field prefixes: all:, ti: (title), au: "
            "(author), abs: (abstract), cat: (category), jr: (journal ref); "
            "ti:, au:, and abs: support wildcard *. Examples: `au:vaswani "
            "AND cat:cs.CL`, `ti:attention ANDNOT ti:survey`, "
            '`cat:quant-ph AND abs:"error correction"`, `au:zhao* AND '
            "ti:compiler`. Date ranges use submittedDate, e.g. "
            "`submittedDate:[202401010000 TO 202412312359]`."
        ),
        annotations=_OPEN_WORLD,
    )
    def search_papers(
        query: str,
        start: int = 0,
        max_results: int = DEFAULT_SEARCH_RESULTS,
        abstract_mode: str = "snippet",
    ) -> list[dict[str, str]]:
        """Search arXiv. `query` uses arXiv query syntax, e.g. `all:transformer`
        or `au:vaswani AND cat:cs.CL`. `abstract_mode` is `snippet`, `full`, or
        `none`."""
        if abstract_mode not in ("snippet", "full", "none"):
            raise ValueError("abstract_mode must be 'snippet', 'full', or 'none'")
        max_results = max(1, min(max_results, MAX_SEARCH_RESULTS))
        page = client.search_page(query=query, start=start, max_results=max_results)
        text = render_records(page.records, abstract_mode)
        if page.total_results is not None:
            shown_end = start + len(page.records)
            has_more = shown_end < page.total_results
            next_start = shown_end if has_more else None
            text += (
                f"\n\n[paper-machete: {page.total_results} total matches; "
                f"showing {len(page.records)} from offset {start}"
            )
            if has_more:
                text += f"; has_more=true; next_start={next_start}]"
            else:
                text += "; has_more=false]"
        return [
            {
                "type": "text",
                "text": text,
            }
        ]

    @server.tool(
        name="get_metadata",
        title="Paper metadata",
        description=(
            "Fetch full metadata (title, authors, abstract, categories, dates, "
            "comment, journal-ref, DOI) for one or more arXiv IDs. Accepts old "
            "(archive/YYMMNNN) and new (YYMM.NNNNN) ID forms, with optional vN."
        ),
        annotations=_OPEN_WORLD,
    )
    def get_metadata(ids: list[str]) -> list[dict[str, str]]:
        """Fetch metadata for the given arXiv IDs."""
        if not ids:
            raise ValueError("ids must not be empty")
        records = client.get_by_ids(ids)
        return [
            {
                "type": "text",
                "text": render_records(records),
            }
        ]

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
            "matching and says so."
        ),
        annotations=_OPEN_WORLD,
    )
    def search_papers_semantic(
        query: str,
        arxiv_query: str = "",
        max_results: int = DEFAULT_SEARCH_RESULTS,
    ) -> list[dict[str, str]]:
        """Semantic reranking over arXiv search results. `arxiv_query` uses
        arXiv query syntax to narrow candidates; when empty, `query` is used
        as the arXiv query too."""
        max_results = max(1, min(max_results, MAX_SEARCH_RESULTS))
        candidate_query = arxiv_query or query
        records = client.search(query=candidate_query, start=0, max_results=max_results * 3)
        if not records:
            return [{"type": "text", "text": "No papers found."}]
        candidates = [(record.id, f"{record.title}\n{record.abstract or ''}") for record in records]
        ranked, note = rank_by_similarity(query, candidates, max_results=max_results)
        by_id = {record.id: record for record in records}
        lines: list[str] = []
        if note:
            lines.append(f"Note: {note}")
            lines.append("")
        lines.append(f"Semantic ranking for: {query}")
        for label, score in ranked:
            record = by_id[label]
            lines.append("")
            lines.append(f"--- similarity {score:.3f} ---")
            lines.append(render_record(record))
        return [{"type": "text", "text": "\n".join(lines)}]
