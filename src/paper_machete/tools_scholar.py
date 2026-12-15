"""Semantic Scholar tools: search, citations, references, and TLDR summaries."""

from __future__ import annotations

import re
from typing import Annotated, Any, Union

from mcp.server import MCPServer
from mcp_types import CallToolResult, ToolAnnotations
from typing_extensions import TypedDict

from paper_machete.limits import (
    DEFAULT_CITATION_LIMIT,
    DEFAULT_SEARCH_RESULTS,
    MAX_CITATION_LIMIT,
    MAX_SEARCH_RESULTS,
    SCHOLAR_SNIPPET_CHARS,
)
from paper_machete.oa_pdf import _looks_like_doi
from paper_machete.scholar_client import (
    ScholarClient,
    ScholarError,
    ScholarPaper,
    ScholarRateLimitError,
)
from paper_machete.structured import (
    ErrorResult,
    NextAction,
    error_result,
    next_actions_footer,
    text_result,
)

# Read-only tools that query the live Semantic Scholar API.
_OPEN_WORLD = ToolAnnotations(read_only_hint=True, open_world_hint=True)

# Trailing arXiv version suffix (`vN`), which Semantic Scholar does not accept.
_VERSION_SUFFIX_RE = re.compile(r"v\d+$")


class ScholarPaperSummary(TypedDict):
    """Machine-readable view of one Semantic Scholar paper (facts only)."""

    paper_id: str
    title: str
    authors: list[str]
    year: int | None
    venue: str | None
    arxiv_id: str | None
    doi: str | None
    citation_count: int | None
    abstract: str | None
    tldr: str | None
    open_access_pdf: str | None


class ScholarSearchResult(TypedDict):
    """Structured payload for `search_scholar`."""

    query: str
    papers: list[ScholarPaperSummary]
    next_actions: list[NextAction]


class CitationsResult(TypedDict):
    """Structured payload for `get_citations`."""

    paper_ref: str
    direction: str
    offset: int
    total: int | None
    has_more: bool
    next_offset: int | None
    papers: list[ScholarPaperSummary]
    next_actions: list[NextAction]


class CitationContextsResult(TypedDict):
    """Structured payload for `get_citation_contexts`."""

    paper_ref: str
    offset: int
    total: int | None
    has_more: bool
    next_offset: int | None
    contexts: list[dict[str, Any]]
    next_actions: list[NextAction]


class TldrResult(TypedDict):
    """Structured payload for `get_paper_tldr`."""

    paper_ref: str
    tldr: str | None
    next_actions: list[NextAction]


def _snippet(text: str | None, limit: int = SCHOLAR_SNIPPET_CHARS) -> str | None:
    """One-line abstract snippet, bounded so a page of results stays readable."""
    if not text:
        return None
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[:limit].rstrip() + "…"


def _paper_to_struct(paper: ScholarPaper, abstract_mode: str = "snippet") -> ScholarPaperSummary:
    """Machine-readable view of one Semantic Scholar record.

    `abstract_mode` is `snippet` (bounded, the default), `full`, or `none`;
    the readable text and the structured payload always agree.
    """
    abstract = paper.abstract
    if abstract_mode == "none":
        abstract = None
    elif abstract_mode == "snippet":
        abstract = _snippet(abstract)
    return {
        "paper_id": paper.paper_id,
        "title": paper.title,
        "authors": list(paper.authors),
        "year": paper.year,
        "venue": paper.venue,
        "arxiv_id": paper.arxiv_id,
        "doi": paper.doi,
        "citation_count": paper.citation_count,
        "abstract": abstract,
        "tldr": paper.tldr,
        "open_access_pdf": paper.open_access_pdf,
    }


def _read_action(paper: ScholarPaper) -> NextAction | None:
    """Suggest reading the paper's full text when it has an arXiv ID."""
    if paper.arxiv_id:
        return {
            "tool": "read_paper",
            "args": {"id": paper.arxiv_id},
            "why": f"read the full text of {paper.title}",
        }
    return None


def _render_paper(paper: ScholarPaper, abstract_mode: str = "snippet") -> str:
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
    abstract = paper.abstract
    if abstract_mode == "none":
        abstract = None
    elif abstract_mode == "snippet":
        abstract = _snippet(abstract)
    if abstract:
        lines.append("")
        lines.append(f"Abstract: {abstract}")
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
            "summaries. Abstracts default to a short snippet "
            "(abstract_mode='snippet') to keep responses compact - use 'full' "
            "for complete abstracts or 'none' to omit them. Use the returned "
            "arXiv ID with read_paper for full text. The result carries a "
            "machine-readable `structured_content` payload plus "
            "`next_actions` alongside the readable text."
        ),
        annotations=_OPEN_WORLD,
        structured_output=True,
    )
    def search_scholar(
        query: str,
        limit: int = DEFAULT_SEARCH_RESULTS,
        abstract_mode: str = "snippet",
    ) -> Annotated[CallToolResult, Union[ScholarSearchResult, ErrorResult]]:
        """Keyword search across Semantic Scholar's paper index."""
        if abstract_mode not in ("snippet", "full", "none"):
            raise ValueError("abstract_mode must be 'snippet', 'full', or 'none'")
        limit = max(1, min(limit, MAX_SEARCH_RESULTS))
        try:
            papers = scholar.search(query, limit=limit)
        except ScholarRateLimitError as exc:
            return error_result(exc, f"Rate limited: {exc}")
        except ScholarError as exc:
            return error_result(exc, f"Semantic Scholar error: {exc}")
        if not papers:
            # Suggest the arXiv keyword search as the recovery path.
            next_actions: list[NextAction] = [
                {
                    "tool": "search_papers",
                    "args": {"query": query},
                    "why": "try the arXiv keyword search instead",
                }
            ]
            text = f"No papers found for: {query}" + next_actions_footer(next_actions)
            structured: ScholarSearchResult = {
                "query": query,
                "papers": [],
                "next_actions": next_actions,
            }
            # Union return types validate against a {"result": ...} envelope.
            return text_result(text, {"result": structured})
        rendered = "\n\n---\n\n".join(_render_paper(p, abstract_mode) for p in papers)

        next_actions: list[NextAction] = []
        for paper in papers:
            action = _read_action(paper)
            if action is not None:
                next_actions.append(action)
                break
        text = rendered + next_actions_footer(next_actions)

        structured: ScholarSearchResult = {
            "query": query,
            "papers": [_paper_to_struct(p, abstract_mode) for p in papers],
            "next_actions": next_actions,
        }
        # Union return types validate against a {"result": ...} envelope.
        return text_result(text, {"result": structured})

    @server.tool(
        name="get_citations",
        title="Citation graph",
        description=(
            "Get papers that cite (or are referenced by) a paper, via "
            "Semantic Scholar. Accepts a Semantic Scholar paper ID, an "
            "arXiv ID (ArXiv: prefix), or a DOI (DOI: prefix). direction="
            "'citations' lists citing papers; 'references' lists cited papers. "
            "Paginate with offset (pass next_offset from a previous result to "
            "continue). Abstracts default to a short snippet "
            "(abstract_mode='snippet'); use 'full' or 'none' to change that. "
            "The result carries a machine-readable "
            "`structured_content` payload (papers, pagination, and "
            "`next_actions`) alongside the readable text."
        ),
        annotations=_OPEN_WORLD,
        structured_output=True,
    )
    def get_citations(
        paper_ref: str,
        direction: str = "citations",
        limit: int = DEFAULT_CITATION_LIMIT,
        offset: int = 0,
        abstract_mode: str = "snippet",
    ) -> Annotated[CallToolResult, Union[CitationsResult, ErrorResult]]:
        """Citation/reference graph lookup for one paper, with pagination."""
        if abstract_mode not in ("snippet", "full", "none"):
            raise ValueError("abstract_mode must be 'snippet', 'full', or 'none'")
        ref = _normalize_ref(paper_ref)
        limit = max(1, min(limit, MAX_CITATION_LIMIT))
        offset = max(0, offset)
        try:
            if direction == "references":
                papers, total = scholar.get_references(ref, limit=limit, offset=offset)
            else:
                papers, total = scholar.get_citations(ref, limit=limit, offset=offset)
        except ScholarRateLimitError as exc:
            return error_result(exc, f"Rate limited: {exc}")
        except ScholarError as exc:
            return error_result(exc, f"Semantic Scholar error: {exc}")
        if not papers:
            # Suggest the opposite direction as the recovery path.
            other = "references" if direction == "citations" else "citations"
            next_actions: list[NextAction] = [
                {
                    "tool": "get_citations",
                    "args": {"paper_ref": paper_ref, "direction": other},
                    "why": f"try the {other} direction instead",
                }
            ]
            text = f"No {direction} found for: {paper_ref}" + next_actions_footer(next_actions)
            structured: CitationsResult = {
                "paper_ref": paper_ref,
                "direction": direction,
                "offset": offset,
                "total": total,
                "has_more": False,
                "next_offset": None,
                "papers": [],
                "next_actions": next_actions,
            }
            # Union return types validate against a {"result": ...} envelope.
            return text_result(text, {"result": structured})
        label = "References" if direction == "references" else "Citations"
        rendered = "\n\n---\n\n".join(_render_paper(p, abstract_mode) for p in papers)

        # Pagination: the API reports a total when it knows one; a full page
        # with no total is treated as possibly-more so the caller can probe.
        shown_end = offset + len(papers)
        has_more = (total is not None and shown_end < total) or (
            total is None and len(papers) == limit
        )
        next_offset = shown_end if has_more else None

        next_actions: list[NextAction] = []
        if has_more and next_offset is not None:
            if total is not None:
                why = f"{total - shown_end} more {direction} beyond this page"
            else:
                why = f"more {direction} may remain beyond this page"
            next_actions.append(
                {
                    "tool": "get_citations",
                    "args": {
                        "paper_ref": paper_ref,
                        "direction": direction,
                        "limit": limit,
                        "offset": next_offset,
                    },
                    "why": why,
                }
            )
        for paper in papers:
            action = _read_action(paper)
            if action is not None:
                next_actions.append(action)
                break

        header = f"{label} ({len(papers)}"
        if total is not None:
            header += f" of {total}"
        header += f", offset {offset}):"
        text = f"{header}\n\n{rendered}" + next_actions_footer(next_actions)

        structured: CitationsResult = {
            "paper_ref": paper_ref,
            "direction": direction,
            "offset": offset,
            "total": total,
            "has_more": has_more,
            "next_offset": next_offset,
            "papers": [_paper_to_struct(p, abstract_mode) for p in papers],
            "next_actions": next_actions,
        }
        # Union return types validate against a {"result": ...} envelope.
        return text_result(text, {"result": structured})

    @server.tool(
        name="get_paper_tldr",
        title="Paper TLDR",
        description=(
            "Get the one-sentence AI-generated TLDR summary of a paper via "
            "Semantic Scholar. Accepts a Semantic Scholar paper ID, an "
            "arXiv ID (ArXiv: prefix), or a DOI (DOI: prefix)."
        ),
        annotations=_OPEN_WORLD,
        structured_output=True,
    )
    def get_paper_tldr(paper_ref: str) -> Annotated[CallToolResult, Union[TldrResult, ErrorResult]]:
        """TLDR summary for one paper."""
        ref = _normalize_ref(paper_ref)
        try:
            tldr = scholar.get_tldr(ref)
        except ScholarRateLimitError as exc:
            return error_result(exc, f"Rate limited: {exc}")
        except ScholarError as exc:
            return error_result(exc, f"Semantic Scholar error: {exc}")
        if tldr is None:
            return text_result(f"No TLDR available for: {paper_ref}")

        next_actions: list[NextAction] = []
        # A TLDR is a summary; suggest reading the full text next. The ref is
        # already normalized to an ArXiv:/DOI:/CorpusID: form.
        if ref.startswith("ArXiv:"):
            next_actions.append(
                {
                    "tool": "read_paper",
                    "args": {"id": ref.removeprefix("ArXiv:")},
                    "why": "read the full text behind this TLDR",
                }
            )
        text = tldr + next_actions_footer(next_actions)

        structured: TldrResult = {
            "paper_ref": paper_ref,
            "tldr": tldr,
            "next_actions": next_actions,
        }
        # Union return types validate against a {"result": ...} envelope.
        return text_result(text, {"result": structured})

    @server.tool(
        name="get_citation_contexts",
        title="Citation contexts",
        description=(
            "Get the sentences in citing papers that mention a given paper, "
            "with Semantic Scholar's classification of each mention's "
            "intent (background, methodology, results, etc.) and whether the "
            "citing paper is flagged influential. Answers 'why and how is "
            "this paper cited?'. Accepts a Semantic Scholar paper ID, an "
            "arXiv ID (ArXiv: prefix), or a DOI (DOI: prefix). Paginate with "
            "offset (pass next_offset from a previous result to continue). "
            "The result carries a machine-readable `structured_content` "
            "payload plus `next_actions` alongside the readable text."
        ),
        annotations=_OPEN_WORLD,
        structured_output=True,
    )
    def get_citation_contexts(
        paper_ref: str, limit: int = DEFAULT_CITATION_LIMIT, offset: int = 0
    ) -> Annotated[CallToolResult, Union[CitationContextsResult, ErrorResult]]:
        """Citation contexts and intents for one paper, with pagination."""
        ref = _normalize_ref(paper_ref)
        limit = max(1, min(limit, MAX_CITATION_LIMIT))
        offset = max(0, offset)
        try:
            contexts, total = scholar.get_citation_contexts(ref, limit=limit, offset=offset)
        except ScholarRateLimitError as exc:
            return error_result(exc, f"Rate limited: {exc}")
        except ScholarError as exc:
            return error_result(exc, f"Semantic Scholar error: {exc}")
        if not contexts:
            # Suggest the citation graph as the recovery path.
            next_actions: list[NextAction] = [
                {
                    "tool": "get_citations",
                    "args": {"paper_ref": paper_ref, "direction": "citations"},
                    "why": "expand the citing papers into full records instead",
                }
            ]
            text = f"No citation contexts found for: {paper_ref}" + next_actions_footer(
                next_actions
            )
            structured: CitationContextsResult = {
                "paper_ref": paper_ref,
                "offset": offset,
                "total": total,
                "has_more": False,
                "next_offset": None,
                "contexts": [],
                "next_actions": next_actions,
            }
            # Union return types validate against a {"result": ...} envelope.
            return text_result(text, {"result": structured})

        # Pagination mirrors get_citations: a full page with no reported total
        # is treated as possibly-more so the caller can probe.
        shown_end = offset + len(contexts)
        has_more = (total is not None and shown_end < total) or (
            total is None and len(contexts) == limit
        )
        next_offset = shown_end if has_more else None

        next_actions: list[NextAction] = []
        if has_more and next_offset is not None:
            if total is not None:
                why = f"{total - shown_end} more citing papers beyond this page"
            else:
                why = "more citing papers may remain beyond this page"
            next_actions.append(
                {
                    "tool": "get_citation_contexts",
                    "args": {"paper_ref": paper_ref, "limit": limit, "offset": next_offset},
                    "why": why,
                }
            )
        # The citing-paper records here carry only a Semantic Scholar paperId,
        # so the natural follow-up is the citation graph for this paper.
        next_actions.append(
            {
                "tool": "get_citations",
                "args": {"paper_ref": paper_ref, "direction": "citations"},
                "why": "expand the citing papers into full records to read them",
            }
        )
        header = f"Citation contexts ({len(contexts)}"
        if total is not None:
            header += f" of {total}"
        header += f", offset {offset}):"
        text = _render_contexts(contexts, header=header) + next_actions_footer(next_actions)

        structured: CitationContextsResult = {
            "paper_ref": paper_ref,
            "offset": offset,
            "total": total,
            "has_more": has_more,
            "next_offset": next_offset,
            "contexts": contexts,
            "next_actions": next_actions,
        }
        # Union return types validate against a {"result": ...} envelope.
        return text_result(text, {"result": structured})


def _render_contexts(contexts: list[dict[str, Any]], header: str | None = None) -> str:
    lines: list[str] = [header or f"Citation contexts ({len(contexts)}):"]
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
    """Accept bare arXiv IDs and DOIs by adding the Semantic Scholar prefix.

    Semantic Scholar indexes arXiv papers by bare ID and does not resolve a
    version suffix, so `ArXiv:2201.00978v1` 404s while `ArXiv:2201.00978`
    works; the `vN` suffix is stripped here so versioned IDs (the form
    read_paper and the cache use) resolve.
    """
    text = paper_ref.strip()
    if text.lower().startswith(("arxiv:", "corpusid:")):
        prefix, _, rest = text.partition(":")
        if prefix.lower() == "arxiv":
            rest = _VERSION_SUFFIX_RE.sub("", rest)
            return f"ArXiv:{rest}"
        return text
    if _looks_like_doi(text):
        # Strip any URL prefix so the result is a bare `DOI:10.NNNN/suffix`.
        for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
            if text.lower().startswith(prefix):
                text = text[len(prefix) :]
                break
        return f"DOI:{text}"
    text = _VERSION_SUFFIX_RE.sub("", text)
    return f"ArXiv:{text}"
