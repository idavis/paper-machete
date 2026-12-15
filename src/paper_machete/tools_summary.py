"""Orientation and batch tools: `get_paper_summary` and `read_papers`.

`get_paper_summary` is the cheap "orient me" entry point: metadata, outline,
and cache/conversion status in one call, so a client can decide which sections
matter before spending a full read. `read_papers` batches bounded reads across
multiple IDs so multi-paper workflows do not need one round-trip per paper.

Both publish structured output with `next_actions` (see `structured.py`).
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Annotated, Any, Union

import anyio
import httpx
from anyio import to_thread
from mcp.server import MCPServer
from mcp.server.mcpserver.context import Context
from mcp_types import CallToolResult, ToolAnnotations
from typing_extensions import TypedDict

from paper_machete.arxiv_client import ArxivClient
from paper_machete.cache_ops import CacheEntry
from paper_machete.cache_read import get_paper_markdown, read_meta
from paper_machete.convert import ConversionError
from paper_machete.ids import normalize_id, paper_dir
from paper_machete.limits import (
    ABSTRACT_SNIPPET_CHARS,
    DEFAULT_MAX_CHARS,
    HARD_MAX_CHARS,
)
from paper_machete.scholar_client import ScholarClient, ScholarError
from paper_machete.sections import get_outline, read_chunk
from paper_machete.structured import (
    ErrorResult,
    NextAction,
    bad_input,
    error_payload,
    error_result,
    estimate_tokens,
    next_actions_footer,
    text_result,
)

# Read-only tools that query the live arXiv API (cache misses fetch).
_OPEN_WORLD = ToolAnnotations(read_only_hint=True, open_world_hint=True)

# Cap on IDs per batched read, so one call cannot fan out unboundedly.
MAX_BATCH_IDS: int = 10


class SummarySection(TypedDict):
    """One heading in the summary outline, with character offsets."""

    level: int
    title: str
    start: int
    end: int


class PaperSummaryResult(TypedDict):
    """Structured payload for `get_paper_summary`."""

    id: str
    title: str | None
    authors: list[str]
    categories: list[str]
    published: str | None
    doi: str | None
    abstract: str | None
    tldr: str | None
    cached: bool
    source_format: str | None
    conversion_tier: str | None
    conversion_warnings: list[str]
    content_length: int | None
    approx_tokens: int | None
    sections: list[SummarySection]
    next_actions: list[NextAction]


class BatchPaperRead(TypedDict):
    """One paper's bounded read inside a batched result."""

    id: str
    status: str  # "ok" | "error"
    error: str | None
    error_kind: str | None
    retryable: bool | None
    text: str | None
    content_length: int | None
    returned_chars: int | None
    next_start: int | None
    is_truncated: bool | None
    approx_tokens: int | None


class ReadPapersResult(TypedDict):
    """Structured payload for `read_papers`."""

    papers: list[BatchPaperRead]
    next_actions: list[NextAction]


def _front_matter_fields(markdown: str) -> dict[str, str]:
    """Parse the simple YAML front matter written by the converter.

    Only the flat `key: "value"` lines are extracted (title, authors,
    categories, arxiv_id, published); anything else is ignored.
    """
    if not markdown.startswith("---\n"):
        return {}
    end = markdown.find("\n---", 4)
    if end == -1:
        return {}
    fields: dict[str, str] = {}
    for line in markdown[4:end].splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        value = value.strip()
        if value.startswith('"') and value.endswith('"') and len(value) >= 2:
            value = value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        fields[key.strip()] = value
    return fields


def _split_list_field(value: str | None) -> list[str]:
    """Split a front-matter list field like `[a, b]` into items."""
    if not value:
        return []
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    return [item.strip() for item in value.split(",") if item.strip()]


def _cache_entry(cache_root: Path, raw_id: str) -> CacheEntry | None:
    """Local cache entry for an ID, or None when not cached. Pure local scan."""
    try:
        arxiv_id = normalize_id(raw_id)
    except ValueError:
        return None
    dest = paper_dir(cache_root, arxiv_id)
    if not (dest / "paper.md").exists():
        return None
    return CacheEntry(id=arxiv_id.fetch_key, path=dest, meta=read_meta(dest))


def register_summary_tools(
    server: MCPServer[Any],
    client: ArxivClient,
    cache_root: Path,
    scholar: ScholarClient | None = None,
) -> None:
    """Register `get_paper_summary` and `read_papers`.

    When `scholar` is provided, `get_paper_summary` also fetches the Semantic
    Scholar TLDR (best-effort; failures are silent).
    """

    @server.tool(
        name="get_paper_summary",
        title="Paper summary",
        description=(
            "Orient yourself in a paper with one call: title, authors, "
            "categories, abstract, the heading outline with character offsets, "
            "and cache/conversion status (source format, conversion tier, "
            "warnings, content length). When available, includes the Semantic "
            "Scholar TLDR one-line summary. Fetches and caches the paper on "
            "first use; later calls are served locally. Use this before "
            "read_paper or read_paper_section to decide which sections matter. "
            "The result carries a machine-readable `structured_content` payload "
            "plus `next_actions` alongside the readable text."
        ),
        annotations=_OPEN_WORLD,
        structured_output=True,
    )
    async def get_paper_summary(
        id: str, ctx: Context | None = None
    ) -> Annotated[CallToolResult, Union[PaperSummaryResult, ErrorResult]]:
        """One-call orientation: metadata + outline + cache status."""
        progress = {"n": 0}

        def on_stage(label: str) -> None:
            # Runs on the worker thread; hop back to the event loop to report
            # progress. No-op when the client did not request it.
            progress["n"] += 1
            if ctx is not None:
                anyio.from_thread.run(ctx.report_progress, progress["n"], 4, label)

        try:
            markdown, _ = await to_thread.run_sync(
                functools.partial(get_paper_markdown, client, cache_root, id, on_stage=on_stage)
            )
        except (LookupError, ValueError, ConversionError) as exc:
            # Classified, not a protocol error: a model can read
            # error_kind/retryable and decide whether retrying helps.
            return error_result(exc, f"Could not summarize {id}: {exc}")
        except httpx.HTTPError as exc:
            return error_result(exc, f"arXiv request failed for {id}: {exc}")
        if ctx is not None:
            await ctx.report_progress(4, 4, "done")

        entry = _cache_entry(cache_root, id)
        meta = entry.meta if entry is not None else {}
        fm = _front_matter_fields(markdown)

        title = meta.get("title") or fm.get("title")
        authors = list(meta.get("authors") or _split_list_field(fm.get("authors")))
        categories = list(meta.get("categories") or _split_list_field(fm.get("categories")))
        published = meta.get("published") or fm.get("published")
        doi = meta.get("doi")
        abstract = meta.get("abstract")
        if abstract and len(abstract) > ABSTRACT_SNIPPET_CHARS:
            abstract = abstract[:ABSTRACT_SNIPPET_CHARS].rstrip() + "…"

        try:
            entries = get_outline(client, cache_root, id)
        except Exception:  # noqa: BLE001 - outline is best-effort here
            entries = []
        sections: list[SummarySection] = [
            {"level": e.level, "title": e.title, "start": e.start, "end": e.end} for e in entries
        ]

        # Best-effort TLDR from Semantic Scholar; any failure is silent
        # (including network errors, so an offline summary still works).
        tldr: str | None = None
        if scholar is not None:
            try:
                arxiv_id = normalize_id(id)
                tldr = await to_thread.run_sync(scholar.get_tldr, f"ArXiv:{arxiv_id.fetch_key}")
            except (ScholarError, ValueError, httpx.HTTPError):
                tldr = None

        lines: list[str] = [f"# {title or id}"]
        if authors:
            lines.append(f"Authors: {', '.join(authors)}")
        if categories:
            lines.append(f"Categories: {', '.join(categories)}")
        if published:
            lines.append(f"Published: {published}")
        if doi:
            lines.append(f"DOI: {doi}")
        if tldr:
            lines.append("")
            lines.append(f"TLDR: {tldr}")
        if abstract:
            lines.append("")
            lines.append(abstract)

        status_bits = [
            f"source: {meta.get('source_format') or '?'}",
            f"tier: {meta.get('conversion_tier') or '?'}",
            f"{len(markdown)} chars",
        ]
        if not entries:
            status_bits.append("no headings (flat text)")
        lines.append("")
        lines.append(f"[cache: {'hit' if entry is not None else 'miss'}; {', '.join(status_bits)}]")
        warnings = list(meta.get("conversion_warnings") or [])
        if warnings:
            lines.append("Conversion warnings:")
            lines.extend(f"- {w}" for w in warnings)
        if sections:
            lines.append("")
            lines.append("Outline:")
            lines.extend(
                f"{'  ' * (s['level'] - 1)}- [{s['start']}-{s['end']}] {s['title']}"
                for s in sections
            )

        next_actions: list[NextAction] = []
        if sections:
            next_actions.append(
                {
                    "tool": "read_paper_section",
                    "args": {"id": id, "section": sections[0]["title"]},
                    "why": f"read the '{sections[0]['title']}' section",
                }
            )
        else:
            next_actions.append(
                {
                    "tool": "read_paper",
                    "args": {"id": id},
                    "why": "read the paper (no headings; use a character window)",
                }
            )
        text = "\n".join(lines) + next_actions_footer(next_actions)

        structured: PaperSummaryResult = {
            "id": id,
            "title": title,
            "authors": authors,
            "categories": categories,
            "published": published,
            "doi": doi,
            "abstract": abstract,
            "tldr": tldr,
            "cached": entry is not None,
            "source_format": meta.get("source_format"),
            "conversion_tier": meta.get("conversion_tier"),
            "conversion_warnings": warnings,
            "content_length": len(markdown),
            "approx_tokens": estimate_tokens(markdown),
            "sections": sections,
            "next_actions": next_actions,
        }
        # Union return types validate against a {"result": ...} envelope.
        return text_result(text, {"result": structured})

    @server.tool(
        name="read_papers",
        title="Read multiple papers",
        description=(
            "Read the bounded markdown window of several papers in one call, "
            "for compare/synthesize workflows. Each paper gets its own window "
            "(start/max_chars apply to every paper) and its own status: a "
            "fetch or conversion failure for one paper is reported in that "
            "paper's entry and does not fail the others. Accepts old "
            "(archive/YYMMNNN) and new (YYMM.NNNNN) arXiv ID forms, with "
            "optional vN version. The result carries a machine-readable "
            "`structured_content` payload (per-paper text, pagination, and "
            "status) plus `next_actions` alongside the readable text."
        ),
        annotations=_OPEN_WORLD,
        structured_output=True,
    )
    async def read_papers(
        ids: list[str],
        start: int = 0,
        max_chars: int = DEFAULT_MAX_CHARS,
        refresh: bool = False,
        hifidelity: bool | None = None,
        ctx: Context | None = None,
    ) -> Annotated[CallToolResult, Union[ReadPapersResult, ErrorResult]]:
        """Batched bounded reads across multiple arXiv IDs."""
        if not ids:
            # Classified bad_request, not a protocol ToolError: a model can
            # read error_kind/retryable and fix its arguments.
            return bad_input("ids must not be empty")
        if len(ids) > MAX_BATCH_IDS:
            return bad_input(f"at most {MAX_BATCH_IDS} IDs per call; got {len(ids)}")
        max_chars = max(1, min(max_chars, HARD_MAX_CHARS))

        # Sequential on purpose: the arXiv client rate-limits (~1 req / 3 s),
        # so parallel fetches would only queue against the same limiter.
        papers: list[BatchPaperRead] = []
        for raw_id in ids:
            try:
                chunk, info = await to_thread.run_sync(
                    functools.partial(
                        read_chunk,
                        client,
                        cache_root,
                        raw_id,
                        start=start,
                        max_chars=max_chars,
                        refresh=refresh,
                        hifidelity=hifidelity,
                    )
                )
            except (LookupError, ValueError, ConversionError, httpx.HTTPError) as exc:
                # Same classification vocabulary as single-paper errors, so a
                # model can tell a transient failure from a permanent one.
                failure = error_payload(exc, str(exc))
                papers.append(
                    BatchPaperRead(
                        id=raw_id,
                        status="error",
                        error=failure["message"],
                        error_kind=failure["error_kind"],
                        retryable=failure["retryable"],
                        text=None,
                        content_length=None,
                        returned_chars=None,
                        next_start=None,
                        is_truncated=None,
                        approx_tokens=None,
                    )
                )
                continue
            papers.append(
                BatchPaperRead(
                    id=raw_id,
                    status="ok",
                    error=None,
                    error_kind=None,
                    retryable=None,
                    text=chunk,
                    content_length=info["content_length"],
                    returned_chars=info["returned_chars"],
                    next_start=info["next_start"],
                    is_truncated=info["is_truncated"],
                    approx_tokens=estimate_tokens(chunk),
                )
            )

        lines: list[str] = []
        for paper in papers:
            lines.append(f"===== {paper['id']} =====")
            if paper["status"] == "error":
                kind = paper.get("error_kind") or "unknown"
                retryable = str(paper.get("retryable")).lower()
                lines.append(f"[error: {kind}; retryable={retryable}] {paper['error']}")
                continue
            lines.append(paper["text"] or "")
            footer = f"[paper-machete: chars {paper['returned_chars']} of {paper['content_length']}"
            if paper["is_truncated"]:
                footer += (
                    f"; next_start={paper['next_start']} - call read_papers "
                    f"again with start={paper['next_start']} to continue]"
                )
            else:
                footer += "; complete]"
            lines.append(footer)

        next_actions: list[NextAction] = []
        truncated = [p for p in papers if p["status"] == "ok" and p["is_truncated"]]
        if truncated:
            # Carry max_chars through: the tool's default window is smaller
            # than the caller's, so omitting it would return the wrong window
            # size.
            next_actions.append(
                {
                    "tool": "read_papers",
                    "args": {"ids": ids, "start": start + max_chars, "max_chars": max_chars},
                    "why": f"continue the {len(truncated)} truncated paper(s)",
                }
            )
        errored = [p for p in papers if p["status"] == "error"]
        if errored:
            next_actions.append(
                {
                    "tool": "get_metadata",
                    "args": {"ids": [p["id"] for p in errored]},
                    "why": "check metadata for the paper(s) that failed to read",
                }
            )
        text = "\n\n".join(lines) + next_actions_footer(next_actions)

        structured: ReadPapersResult = {
            "papers": papers,
            "next_actions": next_actions,
        }
        # Union return types validate against a {"result": ...} envelope.
        return text_result(text, {"result": structured})
