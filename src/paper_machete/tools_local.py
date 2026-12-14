"""Local PDF reading tool: convert and cache PDFs the user already has."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp.server import MCPServer
from mcp_types import ToolAnnotations

from paper_machete.convert import ConversionError
from paper_machete.limits import DEFAULT_MAX_CHARS, HARD_MAX_CHARS
from paper_machete.local_pdf import read_local_pdf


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
    )
    def read_local_pdf_tool(
        path: str,
        refresh: bool = False,
        hifidelity: bool | None = None,
        max_chars: int = DEFAULT_MAX_CHARS,
        full: bool = False,
    ) -> list[dict[str, str]]:
        """Convert one local PDF to markdown, caching by content hash."""
        try:
            result = read_local_pdf(cache_root, path, refresh=refresh, hifidelity=hifidelity)
        except (FileNotFoundError, ValueError, ConversionError) as exc:
            return [{"type": "text", "text": f"Local PDF read failed: {exc}"}]
        status = "cache hit" if result.cached else "converted and cached"
        header = f"<!-- local PDF: {result.cache_key[:12]} ({status}) -->\n\n"
        markdown = result.markdown
        limit = max(1, min(max_chars, HARD_MAX_CHARS))
        if not full and len(markdown) > limit:
            markdown = (
                markdown[:limit]
                + f"\n\n[... truncated at {limit} chars of {len(result.markdown)}; "
                "set full=true for the entire document]"
            )
        return [{"type": "text", "text": header + markdown}]
