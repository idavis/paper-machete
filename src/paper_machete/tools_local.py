"""Local PDF reading tool: convert and cache PDFs the user already has."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Union

from mcp.server import MCPServer
from mcp_types import CallToolResult, ToolAnnotations
from typing_extensions import TypedDict

from paper_machete.convert import ConversionError
from paper_machete.limits import DEFAULT_MAX_CHARS, HARD_MAX_CHARS
from paper_machete.local_pdf import read_local_pdf
from paper_machete.structured import (
    ErrorResult,
    NextAction,
    error_result,
    estimate_tokens,
    next_actions_footer,
    text_result,
)


class LocalPdfReadResult(TypedDict):
    """Structured payload for `read_local_pdf`.

    Carries the content-hash cache key, not the input path: the payload can
    be echoed into logs, transcripts, or shared sessions, and the absolute
    path would leak the caller's directory layout. The caller already knows
    the path it passed.
    """

    cache_key: str
    cached: bool
    content_length: int
    returned_chars: int
    next_start: int | None
    is_truncated: bool
    approx_tokens: int | None
    next_actions: list[NextAction]


def register_local_tools(server: MCPServer[Any], cache_root: Path) -> None:
    """Register the `read_local_pdf` tool."""

    @server.tool(
        name="read_local_pdf",
        title="Read local PDF",
        description=(
            "Read a local PDF file as markdown and cache it by content hash. "
            "Re-reading an unchanged file is a pure local hit with no "
            "conversion work. Accepts an absolute or ~-relative path to a "
            ".pdf file. Set hifidelity=true to use the high-fidelity docling "
            "tier (requires the 'hifidelity' extra; slower)."
        ),
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False),
        structured_output=True,
    )
    def read_local_pdf_tool(
        path: str,
        refresh: bool = False,
        hifidelity: bool | None = None,
        max_chars: int = DEFAULT_MAX_CHARS,
        full: bool = False,
        start: int = 0,
    ) -> Annotated[CallToolResult, Union[LocalPdfReadResult, ErrorResult]]:
        """Convert one local PDF to markdown, caching by content hash."""
        try:
            result = read_local_pdf(cache_root, path, refresh=refresh, hifidelity=hifidelity)
        except (FileNotFoundError, ValueError, ConversionError) as exc:
            # classify_error maps a missing file to not_found (FileNotFoundError
            # is an OSError, handled explicitly there), not the unknown
            # catch-all, so a model knows retrying is futile.
            return error_result(exc, f"Local PDF read failed: {exc}")
        status = "cache hit" if result.cached else "converted and cached"
        header = f"<!-- local PDF: {result.cache_key[:12]} ({status}) -->\n\n"
        markdown = result.markdown
        limit = max(1, min(max_chars, HARD_MAX_CHARS))
        start = max(0, start)
        window = markdown[start:]
        is_truncated = not full and len(window) > limit
        returned_chars = limit if is_truncated else len(window)
        next_start = start + returned_chars if is_truncated else None
        if is_truncated:
            window = (
                window[:limit] + f"\n\n[... truncated at {limit} chars of {len(markdown)}; "
                "set full=true for the entire document]"
            )
        # A truncated local PDF pages with start=next_start, like read_paper.
        next_actions: list[NextAction] = []
        if is_truncated and next_start is not None:
            # Carry max_chars through: the tool's default window is smaller
            # than the caller's, so omitting it would return the wrong window
            # size.
            next_actions.append(
                {
                    "tool": "read_local_pdf",
                    "args": {"path": path, "start": next_start, "max_chars": limit},
                    "why": "continue reading from where this window ended",
                }
            )
        text = header + window + next_actions_footer(next_actions)
        structured: LocalPdfReadResult = {
            "cache_key": result.cache_key,
            "cached": result.cached,
            "content_length": len(markdown),
            "returned_chars": returned_chars,
            "next_start": next_start,
            "is_truncated": is_truncated,
            "approx_tokens": estimate_tokens(window),
            "next_actions": next_actions,
        }
        # Union return types validate against a {"result": ...} envelope.
        return text_result(text, {"result": structured})
