"""Semantic Scholar tools: search, citations, references, and TLDR summaries."""

from __future__ import annotations

from typing import Any

from mcp.server import MCPServer
from mcp_types import ToolAnnotations

from paper_machete.limits import (
    DEFAULT_CITATION_LIMIT,
    DEFAULT_SEARCH_RESULTS,
    MAX_CITATION_LIMIT,
    MAX_SEARCH_RESULTS,
)
from paper_machete.oa_pdf import _looks_like_doi
from paper_machete.scholar_client import (
    ScholarClient,
    ScholarError,
    ScholarPaper,
    ScholarRateLimitError,
)

# Read-only tools that query the live Semantic Scholar API.
_OPEN_WORLD = ToolAnnotations(read_only_hint=True, open_world_hint=True)


def _render_paper(paper: ScholarPaper) -> str:
    lines = [f"# {paper.title}"]
    if paper.paper_id:
        lines.append(f"Semantic Scholar ID: {paper.paper_id}")
    if paper.arxiv_id:
        lines.append(f"arXiv ID: {paper.arxiv_id}")
    if paper.doi:
        lines.append(f"DOI: {paper.doi}")
    if paper.authors:
        lines.append(f"Authors: {', '.join(paper.authors)}")
    if paper.year:
        lines.append(f"Year: {paper.year}")
    if paper.venue:
        lines.append(f"Venue: {paper.venue}")
    if paper.citation_count is not None:
        lines.append(f"Citations: {paper.citation_count}")
    if paper.url:
        lines.append(f"URL: {paper.url}")
    if paper.open_access_pdf:
        lines.append(f"Open-access PDF: {paper.open_access_pdf}")
    if paper.abstract:
        lines.append("")
        lines.append(f"Abstract: {paper.abstract}")
    if paper.tldr:
        lines.append("")
        lines.append(f"TLDR: {paper.tldr}")
    return "\n".join(lines)


def register_scholar_tools(server: MCPServer[Any], scholar: ScholarClient) -> None:
    """Register `search_scholar`, `get_citations`, `get_citation_contexts`,
    and `get_paper_tldr`."""

    @server.tool(
        name="search_scholar",
        title="Search Semantic Scholar",
        description=(
            "Search academic papers via the Semantic Scholar Graph API "
            "(free, covers all fields, not just arXiv). Returns titles, "
            "authors, years, venues, arXiv IDs, DOIs, abstracts, and TLDR "
            "summaries. Use the returned arXiv ID with read_paper for full "
            "text."
        ),
        annotations=_OPEN_WORLD,
    )
    def search_scholar(query: str, limit: int = DEFAULT_SEARCH_RESULTS) -> list[dict[str, str]]:
        """Keyword search across Semantic Scholar's paper index."""
        limit = max(1, min(limit, MAX_SEARCH_RESULTS))
        try:
            papers = scholar.search(query, limit=limit)
        except ScholarRateLimitError as exc:
            return [{"type": "text", "text": f"Rate limited: {exc}"}]
        except ScholarError as exc:
            return [{"type": "text", "text": f"Semantic Scholar error: {exc}"}]
        if not papers:
            return [{"type": "text", "text": f"No papers found for: {query}"}]
        rendered = "\n\n---\n\n".join(_render_paper(p) for p in papers)
        return [{"type": "text", "text": rendered}]

    @server.tool(
        name="get_citations",
        title="Citation graph",
        description=(
            "Get papers that cite (or are referenced by) a paper, via "
            "Semantic Scholar. Accepts a Semantic Scholar paper ID, an "
            "arXiv ID (ArXiv: prefix), or a DOI (DOI: prefix). direction="
            "'citations' lists citing papers; 'references' lists cited papers."
        ),
        annotations=_OPEN_WORLD,
    )
    def get_citations(
        paper_ref: str, direction: str = "citations", limit: int = DEFAULT_CITATION_LIMIT
    ) -> list[dict[str, str]]:
        """Citation/reference graph lookup for one paper."""
        ref = _normalize_ref(paper_ref)
        limit = max(1, min(limit, MAX_CITATION_LIMIT))
        try:
            if direction == "references":
                papers = scholar.get_references(ref, limit=limit)
            else:
                papers = scholar.get_citations(ref, limit=limit)
        except ScholarRateLimitError as exc:
            return [{"type": "text", "text": f"Rate limited: {exc}"}]
        except ScholarError as exc:
            return [{"type": "text", "text": f"Semantic Scholar error: {exc}"}]
        if not papers:
            return [{"type": "text", "text": f"No {direction} found for: {paper_ref}"}]
        label = "References" if direction == "references" else "Citations"
        rendered = "\n\n---\n\n".join(_render_paper(p) for p in papers)
        return [{"type": "text", "text": f"{label} ({len(papers)}):\n\n{rendered}"}]

    @server.tool(
        name="get_paper_tldr",
        title="Paper TLDR",
        description=(
            "Get the one-sentence AI-generated TLDR summary of a paper via "
            "Semantic Scholar. Accepts a Semantic Scholar paper ID, an "
            "arXiv ID (ArXiv: prefix), or a DOI (DOI: prefix)."
        ),
        annotations=_OPEN_WORLD,
    )
    def get_paper_tldr(paper_ref: str) -> list[dict[str, str]]:
        """TLDR summary for one paper."""
        ref = _normalize_ref(paper_ref)
        try:
            tldr = scholar.get_tldr(ref)
        except ScholarRateLimitError as exc:
            return [{"type": "text", "text": f"Rate limited: {exc}"}]
        except ScholarError as exc:
            return [{"type": "text", "text": f"Semantic Scholar error: {exc}"}]
        if tldr is None:
            return [{"type": "text", "text": f"No TLDR available for: {paper_ref}"}]
        return [{"type": "text", "text": tldr}]

    @server.tool(
        name="get_citation_contexts",
        title="Citation contexts",
        description=(
            "Get the sentences in citing papers that mention a given paper, "
            "with Semantic Scholar's classification of each mention's "
            "intent (background, methodology, results, etc.) and whether the "
            "citing paper is flagged influential. Answers 'why and how is "
            "this paper cited?'. Accepts a Semantic Scholar paper ID, an "
            "arXiv ID (ArXiv: prefix), or a DOI (DOI: prefix)."
        ),
        annotations=_OPEN_WORLD,
    )
    def get_citation_contexts(
        paper_ref: str, limit: int = DEFAULT_CITATION_LIMIT
    ) -> list[dict[str, str]]:
        """Citation contexts and intents for one paper."""
        ref = _normalize_ref(paper_ref)
        limit = max(1, min(limit, MAX_CITATION_LIMIT))
        try:
            contexts = scholar.get_citation_contexts(ref, limit=limit)
        except ScholarRateLimitError as exc:
            return [{"type": "text", "text": f"Rate limited: {exc}"}]
        except ScholarError as exc:
            return [{"type": "text", "text": f"Semantic Scholar error: {exc}"}]
        if not contexts:
            return [{"type": "text", "text": f"No citation contexts found for: {paper_ref}"}]
        return [{"type": "text", "text": _render_contexts(contexts)}]


def _render_contexts(contexts: list[dict[str, Any]]) -> str:
    lines: list[str] = [f"Citation contexts ({len(contexts)}):"]
    for ctx in contexts:
        citing = ctx.get("citing") or {}
        title = citing.get("title") or "Untitled"
        year = citing.get("year")
        header = f"- {title}"
        if year:
            header += f" ({year})"
        if citing.get("influential"):
            header += " [influential]"
        lines.append(header)
        for item in ctx.get("contexts") or []:
            lines.append(f'    "{item}"')
        intents = ctx.get("intents") or []
        if intents:
            lines.append(f"    intents: {', '.join(intents)}")
    return "\n".join(lines)


def _normalize_ref(paper_ref: str) -> str:
    """Accept bare arXiv IDs and DOIs by adding the Semantic Scholar prefix."""
    text = paper_ref.strip()
    if text.lower().startswith(("arxiv:", "corpusid:")):
        return text
    if _looks_like_doi(text):
        # Strip any URL prefix so the result is a bare `DOI:10.NNNN/suffix`.
        for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
            if text.lower().startswith(prefix):
                text = text[len(prefix) :]
                break
        return f"DOI:{text}"
    return f"ArXiv:{text}"
