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
1. Discover papers with search_papers (arXiv) or search_scholar (broader,
   with citation counts and TLDR summaries). Search results carry abstract
   snippets and pagination metadata by default.
2. Read a paper with read_paper; the first read fetches and converts, later
   reads are served from the local cache with no network call. Reads are
   bounded to a character window with next_start/is_truncated metadata; page
   with start=next_start or pass full=true for the whole document.
3. For long papers, call get_paper_outline first, then read_paper_section to
   pull only the sections you need. search_paper_text finds where a term or
   concept appears inside a paper before you read the surrounding section.

Useful companions:
- list_cached_papers shows what is already cached; read_paper on a cached ID
  is a pure local hit.
- read_local_pdf converts a PDF you already have on disk (absolute or
  ~-relative path) and caches it by content hash.
- The arxiv://cache resource lists the whole cache, and arxiv://watch/{id}
  shows a watch's latest results, for clients that browse resources.
- get_citations, get_citation_contexts, and find_related_papers expand a
  paper into its neighborhood; get_citation_contexts shows the sentences in
  which other papers cite it.
- resolve_doi maps a DOI to the arXiv version and can read it directly;
  fetch_oa_pdf downloads and reads open-access PDFs when no LaTeX source
  exists.
- list_latex_sections and get_latex_section read a paper's raw LaTeX source
  verbatim (useful for exact equations, algorithms, and appendix material);
  get_latex_source returns the whole concatenated source.
- search_papers_semantic reranks arXiv results by meaning for concept-level
  queries.
- add_watch/check_watches track new papers on a topic over time.
- The summarize_paper, literature_review, compare_papers, synthesize_papers,
  and research_question prompts package common multi-paper workflows.

Rate limits and error recovery:
- The arXiv API allows roughly one request every 3 seconds; the server
  rate-limits automatically, but avoid firing many searches in parallel.
- Semantic Scholar allows roughly one request per second without an API key;
  rate-limited calls return a message instead of failing the session.
- When a fetch fails, the error text says what to try next (for example,
  use read_paper to cache a paper before outlining it, or fetch_oa_pdf when
  a paper has no LaTeX source). Cached papers never re-fetch, so retrying a
  failed read is safe.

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
    from paper_machete.tools_resources import register_resource_tools
    from paper_machete.tools_scholar import register_scholar_tools

    client = ArxivClient()
    scholar = ScholarClient()
    # The lifespan closes these when the server shuts down.
    server._http_clients = (client, scholar)  # type: ignore[attr-defined]
    register_tools(server, client, cache_root)
    register_paper_tools(server, client, cache_root, metadata_only=metadata_only)
    register_resource_tools(server, client, cache_root)
    register_prompts(server)
    if not metadata_only:
        register_local_tools(server, cache_root)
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
