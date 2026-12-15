"""DOI resolution tool: map a DOI to an arXiv paper or open-access PDF."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Union

from mcp.server import MCPServer
from mcp_types import CallToolResult, ToolAnnotations
from typing_extensions import TypedDict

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
from paper_machete.structured import (
    ErrorResult,
    NextAction,
    error_result,
    estimate_tokens,
    next_actions_footer,
    text_result,
)


def _bound_markdown(markdown: str, max_chars: int, full: bool) -> str:
    """Bound a full-document markdown return, with a truncation footer."""
    limit = max(1, min(max_chars, HARD_MAX_CHARS))
    if full or len(markdown) <= limit:
        return markdown
    return (
        markdown[:limit] + f"\n\n[... truncated at {limit} chars of {len(markdown)}; "
        "set full=true for the entire document]"
    )


class DoiResolveResult(TypedDict):
    """Structured payload for `resolve_doi`."""

    doi: str
    title: str | None
    arxiv_id: str | None
    oa_pdf_url: str | None
    unpaywall_skipped: bool
    read: bool
    content_length: int | None
    returned_chars: int | None
    is_truncated: bool | None
    approx_tokens: int | None
    next_actions: list[NextAction]


class OaPdfReadResult(TypedDict):
    """Structured payload for `fetch_oa_pdf`."""

    ref: str
    source: str
    cached: bool
    content_length: int
    returned_chars: int
    is_truncated: bool
    approx_tokens: int | None
    next_actions: list[NextAction]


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
        structured_output=True,
    )
    def resolve_doi_tool(
        doi: str,
        read: bool = False,
        hifidelity: bool | None = None,
        max_chars: int = DEFAULT_MAX_CHARS,
        full: bool = False,
    ) -> Annotated[CallToolResult, Union[DoiResolveResult, ErrorResult]]:
        """Resolve one DOI; optionally read the arXiv version as markdown.

        The `read` path serves cached e-print content, so it is disabled in
        metadata-only (HTTP) mode; resolution metadata is still returned.
        """
        try:
            resolution = resolve_doi(doi, scholar)
        except DoiResolutionError as exc:
            return error_result(exc, f"DOI resolution failed: {exc}")
        except ScholarError as exc:
            return error_result(exc, f"Semantic Scholar error: {exc}")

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

        next_actions: list[NextAction] = []
        content_length: int | None = None
        returned_chars: int | None = None
        is_truncated: bool | None = None

        if read and metadata_only:
            lines.append("")
            lines.append("Full-text reading is disabled in HTTP metadata-only mode.")
        elif read and resolution.arxiv_id:
            try:
                markdown, _ = get_paper_markdown(
                    arxiv, cache_root, resolution.arxiv_id, hifidelity=hifidelity
                )
            except Exception as exc:  # noqa: BLE001 - surface any fetch failure
                return error_result(exc, f"arXiv read failed for {resolution.arxiv_id}: {exc}")
            limit = max(1, min(max_chars, HARD_MAX_CHARS))
            content_length = len(markdown)
            is_truncated = not full and content_length > limit
            returned_chars = limit if is_truncated else content_length
            bounded = _bound_markdown(markdown, max_chars, full)
            lines.append("")
            lines.append(bounded)
            if is_truncated:
                # Carry max_chars through: the tool's default window is
                # smaller than the caller's, so omitting it would return the
                # wrong window size.
                next_actions.append(
                    {
                        "tool": "read_paper",
                        "args": {
                            "id": resolution.arxiv_id,
                            "start": returned_chars,
                            "max_chars": limit,
                        },
                        "why": "continue reading from where this window ended",
                    }
                )
            else:
                next_actions.append(
                    {
                        "tool": "get_paper_outline",
                        "args": {"id": resolution.arxiv_id},
                        "why": "target specific sections of the paper",
                    }
                )
        elif read:
            lines.append("")
            lines.append(
                "No arXiv version found; cannot read full text. fetch_oa_pdf "
                "can read the open-access PDF instead when one exists."
            )
            if resolution.oa_pdf_url:
                next_actions.append(
                    {
                        "tool": "fetch_oa_pdf",
                        "args": {"ref": resolution.doi},
                        "why": f"read the open-access PDF of {resolution.doi}",
                    }
                )

        if resolution.arxiv_id and not read:
            next_actions.append(
                {
                    "tool": "read_paper",
                    "args": {"id": resolution.arxiv_id},
                    "why": f"read the arXiv version of {resolution.doi}",
                }
            )
        elif not resolution.arxiv_id and resolution.oa_pdf_url and not read:
            # No arXiv version: the open-access PDF is the way to read it.
            next_actions.append(
                {
                    "tool": "fetch_oa_pdf",
                    "args": {"ref": resolution.doi},
                    "why": f"read the open-access PDF of {resolution.doi}",
                }
            )

        text = "\n".join(lines) + next_actions_footer(next_actions)
        structured: DoiResolveResult = {
            "doi": resolution.doi,
            "title": resolution.title,
            "arxiv_id": resolution.arxiv_id,
            "oa_pdf_url": resolution.oa_pdf_url,
            "unpaywall_skipped": not unpaywall_configured(),
            "read": read and not metadata_only and bool(resolution.arxiv_id),
            "content_length": content_length,
            "returned_chars": returned_chars,
            "is_truncated": is_truncated,
            "approx_tokens": estimate_tokens(bounded) if read else None,
            "next_actions": next_actions,
        }
        # Union return types validate against a {"result": ...} envelope.
        return text_result(text, {"result": structured})

    def fetch_oa_pdf_tool(
        ref: str,
        refresh: bool = False,
        hifidelity: bool | None = None,
        max_chars: int = DEFAULT_MAX_CHARS,
        full: bool = False,
    ) -> Annotated[CallToolResult, Union[OaPdfReadResult, ErrorResult]]:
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
            return error_result(exc, f"Open-access PDF fetch failed: {exc}")
        except ScholarError as exc:
            return error_result(exc, f"Semantic Scholar error: {exc}")
        status = "cache hit" if result.cached else "downloaded and converted"
        header = f"<!-- OA PDF via {result.source} ({status}): {result.cache_path.name} -->\n\n"
        limit = max(1, min(max_chars, HARD_MAX_CHARS))
        is_truncated = not full and len(result.markdown) > limit
        returned_chars = limit if is_truncated else len(result.markdown)
        body = header + _bound_markdown(result.markdown, max_chars, full)

        # The converted markdown is cached under the paper's arXiv ID, so the
        # outline/section tools can target it on a follow-up call.
        next_actions: list[NextAction] = []
        if is_truncated:
            # Carry max_chars through: the tool's default window is smaller
            # than the caller's, so omitting it would return the whole
            # document instead of the next window of the same size.
            next_actions.append(
                {
                    "tool": "fetch_oa_pdf",
                    "args": {"ref": ref, "start": returned_chars, "max_chars": limit},
                    "why": "continue reading from where this window ended",
                }
            )
        else:
            next_actions.append(
                {
                    "tool": "get_paper_outline",
                    "args": {"id": ref},
                    "why": "target specific sections of the converted paper",
                }
            )
        text = body + next_actions_footer(next_actions)

        structured: OaPdfReadResult = {
            "ref": ref,
            "source": result.source,
            "cached": result.cached,
            "content_length": len(result.markdown),
            "returned_chars": returned_chars,
            "is_truncated": is_truncated,
            "approx_tokens": estimate_tokens(body),
            "next_actions": next_actions,
        }
        # Union return types validate against a {"result": ...} envelope.
        return text_result(text, {"result": structured})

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
            structured_output=True,
        )
