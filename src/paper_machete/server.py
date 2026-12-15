"""MCP server for paper-machete: stdio transport, cache-root configuration.

The tool surface is registered by later phases; this module wires the server
process, startup configuration (`--storage-path`), and the stdio run loop.
"""

from __future__ import annotations

import argparse
import functools
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
from mcp.server import MCPServer
from mcp_types import Icon
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from paper_machete import __version__
from paper_machete.ids import resolve_cache_root

SERVER_INSTRUCTIONS = """\
paper-machete fetches arXiv papers, converts them to markdown, and caches the
results locally.

Typical workflow:
1. Discover papers with search_papers (arXiv; sort_by='submittedDate' for
   the newest papers first) or search_scholar (broader, with citation
   counts and TLDR summaries). Search results carry abstract snippets and
   pagination metadata by default.
2. Read a paper with read_paper; the first read fetches and converts, later
   reads are served from the local cache with no network call. Reads are
   bounded to a character window with next_start/is_truncated metadata; page
   with start=next_start or pass full=true for the whole document.
3. For long papers, call get_paper_outline first, then read_paper_section to
   pull only the sections you need. search_paper_text finds where a term or
   concept appears inside a paper before you read the surrounding section.
   get_paper_summary is the cheapest orientation: metadata, outline, and
   cache/conversion status in one call.

Useful companions:
- list_cached_papers shows what is already cached; read_paper on a cached ID
  is a pure local hit.
- read_papers reads the bounded window of several papers in one call for
  compare/synthesize workflows; a failure for one paper does not fail the
  others.
- read_local_pdf converts a PDF you already have on disk (absolute or
  ~-relative path) and caches it by content hash.
- The arxiv://cache resource lists the whole cache, and arxiv://watch/{id}
  shows a watch's latest results, for clients that browse resources.
- get_citations, get_citation_contexts, and find_related_papers expand a
  paper into its neighborhood; get_citation_contexts shows the sentences in
  which other papers cite it (paginate with offset), and each related paper
  reports the signals that surfaced it.
- resolve_doi maps a DOI to the arXiv version and can read it directly;
  fetch_oa_pdf downloads and reads open-access PDFs when no LaTeX source
  exists (resolve_doi suggests it when a DOI has no arXiv version).
- list_latex_sections and get_latex_section read a paper's raw LaTeX source
  verbatim (useful for exact equations, algorithms, and appendix material);
  get_latex_source returns the whole concatenated source. After
  prune_cache_sources the source is gone and these tools report it as
  missing; the markdown stays readable via read_paper.
- search_papers_semantic reranks arXiv results by meaning for concept-level
  queries.
- add_watch/check_watches track new papers on a topic over time; pass a
  `name` to add_watch to label a watch so it is easy to manage later.
- The summarize_paper, literature_review, compare_papers, synthesize_papers,
  and research_question prompts package common multi-paper workflows.

Structured results and next actions:
- The discovery and lookup tools (search_papers, get_metadata,
  search_papers_semantic, semantic_search, search_scholar, get_citations,
  get_citation_contexts, get_paper_tldr, get_paper_outline, read_paper,
  read_paper_section, search_paper_text, search_cache_text,
  find_related_papers, get_paper_summary, read_papers, resolve_doi,
  fetch_oa_pdf, read_local_pdf, get_paper_formats, get_latex_source,
  list_latex_sections, get_latex_section, list_cached_papers,
  export_citations, prune_cache_sources, add_watch, list_watches,
  remove_watch, check_watches) return a machine-readable
  structured_content payload alongside the readable text, with a published
  output schema. Use the structured fields (ids, scores, offsets, pagination)
  directly instead of parsing the prose. Tools whose return type unions a
  success payload with the error payload wrap it in a {"result": ...}
  envelope; the rest return their payload directly. Content-returning tools
  also report approx_tokens, a rough context-budget hint (~4 characters per
  token, within roughly +/-10% on paper text), not an exact tokenizer count.
- Each structured payload carries a next_actions list: concrete,
  state-derived follow-up calls (page a search, read the top hit, open the
  section around the first match). Treat them as suggestions grounded in the
  current result, not a fixed script. Empty results also carry next_actions
  pointing at a recovery path (broaden the search, try the other direction).

arXiv query syntax (search_papers, and the arxiv_query of
search_papers_semantic):
- Combine terms with AND, OR, and ANDNOT; group with parentheses.
- Field prefixes: all:, ti: (title), au: (author), abs: (abstract), cat:
  (category), jr: (journal ref); ti:, au:, and abs: support wildcard *.
- Examples: `au:vaswani AND cat:cs.CL`, `ti:attention ANDNOT ti:survey`,
  `cat:quant-ph AND abs:"error correction"`, `au:zhao* AND ti:compiler`.
- Date ranges use submittedDate, e.g.
  `submittedDate:[202401010000 TO 202412312359]`.

Rate limits and error recovery:
- The arXiv API allows roughly one request every 3 seconds; the server
  rate-limits automatically, but avoid firing many searches in parallel.
- Semantic Scholar allows roughly one request per second without an API key;
  rate-limited calls return a classified, retryable error instead of failing
  the session. Set SEMANTIC_SCHOLAR_API_KEY for a dedicated quota.
- When a call fails, the error text says what to try next (for example,
  use read_paper to cache a paper before outlining it, or fetch_oa_pdf when
  a paper has no LaTeX source). Structured tools also classify the failure
  (error_kind, retryable, retry_after) and set isError=true: retry only what
  is marked retryable. Cached papers never re-fetch, so retrying a failed
  read is safe.

All tools are read-only except add_watch, remove_watch, check_watches (which
update watch state), and prune_cache_sources (which deletes cached source
archives).
"""


def build_arg_parser() -> argparse.ArgumentParser:
    """CLI arguments parsed at startup."""
    parser = argparse.ArgumentParser(
        prog="paper-machete",
        description=(
            "MCP server for searching, reading, and analyzing arXiv papers "
            "as LLM-readable markdown, with caching and citation tools."
        ),
    )
    parser.add_argument(
        "--storage-path",
        type=Path,
        default=None,
        help=(
            "Override the cache root (default: $PAPER_MACHETE_CACHE_DIR or the "
            "OS user-cache directory)."
        ),
    )
    parser.add_argument(
        "--http",
        action="store_true",
        help=(
            "Run over streamable-HTTP instead of stdio. HTTP mode is "
            "metadata-only: e-print-content tools and the "
            "paper resource are disabled to stay within arXiv's ToU."
        ),
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address for --http mode (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port for --http mode (default: 8000).",
    )
    return parser


@asynccontextmanager
async def _client_lifespan(server: MCPServer[Any]) -> AsyncIterator[None]:
    """Close the shared HTTP clients when the server shuts down."""
    yield
    for client in getattr(server, "_http_clients", ()):
        client.close()
    # Release the cached semantic-search backend (closes its HTTP client).
    from paper_machete.semantic import close_backend

    close_backend()


def create_server(storage_path: Path | None = None, metadata_only: bool = False) -> MCPServer[Any]:
    """Create the MCP server with cache-root resolution wired into config.

    `metadata_only` restricts the tool surface to CC0 metadata operations;
    e-print-content tools and the paper resource are not registered.
    """
    cache_root = resolve_cache_root(storage_path)
    server: MCPServer[Any] = MCPServer(
        name="paper-machete",
        title="Paper Machete",
        version=__version__,
        description="Pull, convert, and cache arXiv papers into LLM-readable markdown.",
        instructions=SERVER_INSTRUCTIONS,
        icons=[Icon(src="https://arxiv.org/favicon.ico", mime_type="image/x-icon")],
        lifespan=_client_lifespan,
    )

    @server.custom_route("/health", methods=["GET"])
    async def health_check(request: Request) -> Response:
        """Liveness probe for HTTP deployments; unused over stdio."""
        return JSONResponse({"status": "ok", "version": __version__})

    # Cache root and client are captured by tool closures; no server state needed.
    from paper_machete.arxiv_client import ArxivClient
    from paper_machete.scholar_client import ScholarClient
    from paper_machete.tools_baseline import register_tools
    from paper_machete.tools_doi import register_doi_tools
    from paper_machete.tools_local import register_local_tools
    from paper_machete.tools_paper import register_paper_tools
    from paper_machete.tools_prompts import register_prompts
    from paper_machete.tools_resources import register_paper_template, register_resource_tools
    from paper_machete.tools_scholar import register_scholar_tools
    from paper_machete.tools_summary import register_summary_tools

    client = ArxivClient()
    scholar = ScholarClient()
    # The lifespan closes these when the server shuts down.
    server._http_clients = (client, scholar)  # type: ignore[attr-defined]
    register_tools(server, client, cache_root)
    register_paper_tools(server, client, cache_root, metadata_only=metadata_only)
    register_resource_tools(server, client, cache_root)
    if not metadata_only:
        # The paper template serves e-print content (HTTP mode is metadata-only).
        register_paper_template(server, client, cache_root)
    register_prompts(server)
    if not metadata_only:
        register_local_tools(server, cache_root)
        register_summary_tools(server, client, cache_root, scholar)
    register_scholar_tools(server, scholar)
    register_doi_tools(server, scholar, client, cache_root, metadata_only=metadata_only)
    return server


def main(argv: list[str] | None = None) -> None:
    """Console-script entrypoint: parse args, build server, run over stdio or HTTP."""
    args = build_arg_parser().parse_args(argv)
    server = create_server(storage_path=args.storage_path, metadata_only=args.http)
    try:
        if args.http:
            anyio.run(
                functools.partial(server.run_streamable_http_async, host=args.host, port=args.port)
            )
        else:
            anyio.run(server.run_stdio_async)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
