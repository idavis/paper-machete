"""DOI resolution tool: map a DOI to an arXiv paper or open-access PDF."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server import MCPServer
from mcp_types import ToolAnnotations

from paper_machete.arxiv_client import ArxivClient
from paper_machete.cache_read import get_paper_markdown
from paper_machete.doi_resolve import (
    UNPAYWALL_EMAIL_ENV,
    DoiResolutionError,
    resolve_doi,
    unpaywall_configured,
)
from paper_machete.limits import DEFAULT_MAX_CHARS, HARD_MAX_CHARS
from paper_machete.oa_pdf import OaPdfError, fetch_oa_pdf
from paper_machete.scholar_client import ScholarClient, ScholarError


def _bound_markdown(markdown: str, max_chars: int, full: bool) -> str:
    """Bound a full-document markdown return, with a truncation footer."""
    limit = max(1, min(max_chars, HARD_MAX_CHARS))
    if full or len(markdown) <= limit:
        return markdown
    return (
        markdown[:limit] + f"\n\n[... truncated at {limit} chars of {len(markdown)}; "
        "set full=true for the entire document]"
    )


def register_doi_tools(
    server: MCPServer[Any],
    scholar: ScholarClient,
    arxiv: ArxivClient,
    cache_root: Path,
    metadata_only: bool = False,
) -> None:
    """Register the `resolve_doi` tool."""

    @server.tool(
        name="resolve_doi",
        title="Resolve DOI",
        description=(
            "Resolve a DOI (e.g. '10.48550/arXiv.2401.12345' or a journal "
            "DOI) to its arXiv version and/or an open-access PDF link. When "
            "the paper has an arXiv version and read=true, the full markdown "
            "is fetched and cached through the normal arXiv pipeline. "
            "Open-access PDF links come from Semantic Scholar and Unpaywall "
            "(Unpaywall requires the UNPAYWALL_EMAIL environment variable)."
        ),
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True),
    )
    def resolve_doi_tool(
        doi: str,
        read: bool = False,
        hifidelity: bool | None = None,
        max_chars: int = DEFAULT_MAX_CHARS,
        full: bool = False,
    ) -> list[dict[str, str]]:
        """Resolve one DOI; optionally read the arXiv version as markdown.

        The `read` path serves cached e-print content, so it is disabled in
        metadata-only (HTTP) mode; resolution metadata is still returned.
        """
        try:
            resolution = resolve_doi(doi, scholar)
        except DoiResolutionError as exc:
            return [{"type": "text", "text": f"DOI resolution failed: {exc}"}]
        except ScholarError as exc:
            return [{"type": "text", "text": f"Semantic Scholar error: {exc}"}]

        lines = [f"DOI: {resolution.doi}"]
        if resolution.title:
            lines.append(f"Title: {resolution.title}")
        if resolution.arxiv_id:
            lines.append(f"arXiv ID: {resolution.arxiv_id}")
        if resolution.oa_pdf_url:
            lines.append(f"Open-access PDF: {resolution.oa_pdf_url}")
        if not unpaywall_configured():
            lines.append(
                "Note: Unpaywall open-access lookup was skipped "
                f"({UNPAYWALL_EMAIL_ENV} is not set); the result above may be "
                "incomplete."
            )

        if read and metadata_only:
            lines.append("")
            lines.append("Full-text reading is disabled in HTTP metadata-only mode.")
            return [{"type": "text", "text": "\n".join(lines)}]

        if read and resolution.arxiv_id:
            try:
                markdown, _ = get_paper_markdown(
                    arxiv, cache_root, resolution.arxiv_id, hifidelity=hifidelity
                )
            except Exception as exc:  # noqa: BLE001 - surface any fetch failure
                lines.append("")
                lines.append(f"arXiv read failed: {exc}")
                return [{"type": "text", "text": "\n".join(lines)}]
            lines.append("")
            lines.append(_bound_markdown(markdown, max_chars, full))
        elif read:
            lines.append("")
            lines.append("No arXiv version found; cannot read full text.")

        return [{"type": "text", "text": "\n".join(lines)}]

    def fetch_oa_pdf_tool(
        ref: str,
        refresh: bool = False,
        hifidelity: bool | None = None,
        max_chars: int = DEFAULT_MAX_CHARS,
        full: bool = False,
    ) -> list[dict[str, str]]:
        """Download and convert an open-access PDF for an arXiv ID or DOI."""
        try:
            result = fetch_oa_pdf(
                ref,
                arxiv,
                scholar,
                cache_root,
                refresh=refresh,
                hifidelity=hifidelity,
            )
        except (OaPdfError, ValueError) as exc:
            return [{"type": "text", "text": f"Open-access PDF fetch failed: {exc}"}]
        except ScholarError as exc:
            return [{"type": "text", "text": f"Semantic Scholar error: {exc}"}]
        status = "cache hit" if result.cached else "downloaded and converted"
        header = f"<!-- OA PDF via {result.source} ({status}): {result.cache_path.name} -->\n\n"
        return [
            {
                "type": "text",
                "text": header + _bound_markdown(result.markdown, max_chars, full),
            }
        ]

    if not metadata_only:
        server.add_tool(
            fetch_oa_pdf_tool,
            name="fetch_oa_pdf",
            title="Fetch open-access PDF",
            description=(
                "Fetch and read a paper's open-access PDF as markdown. Accepts an "
                "arXiv ID (uses the official arXiv PDF build) or a DOI (uses the "
                "best open-access PDF URL from Semantic Scholar or Unpaywall; "
                "Unpaywall requires the UNPAYWALL_EMAIL environment variable). "
                "Converted markdown is cached, so repeat reads make no network "
                "call. Use this when read_paper fails or the paper has no LaTeX "
                "source."
            ),
            annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True),
        )
