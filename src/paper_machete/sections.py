"""Section-level bounded reads and paper outline.

Parses cached `paper.md` headings into an outline with character offsets and
serves one section or a bounded slice, all from cache (no network).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paper_machete.arxiv_client import ArxivClient
from paper_machete.cache_read import get_paper_markdown
from paper_machete.limits import DEFAULT_MAX_CHARS, HARD_MAX_CHARS, MAX_ERROR_SUGGESTIONS

_HEADING_RE: re.Pattern[str] = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.M)
# Skip headings inside fenced code blocks.
_FENCE_RE: re.Pattern[str] = re.compile(r"^(```|~~~)", re.M)


@dataclass
class OutlineEntry:
    level: int
    title: str
    start: int  # character offset of the heading line
    end: int  # character offset where this section's content ends


def parse_outline(markdown: str) -> list[OutlineEntry]:
    """Parse markdown headings with character offsets."""
    # Compute fenced-code regions to skip.
    fenced: list[tuple[int, int]] = []
    in_fence = False
    fence_start = 0
    for match in re.finditer(r"^(```|~~~)", markdown, re.M):
        if not in_fence:
            in_fence = True
            fence_start = match.start()
        else:
            fenced.append((fence_start, match.end()))
            in_fence = False

    def in_fence_at(pos: int) -> bool:
        return any(start <= pos < end for start, end in fenced)

    headings = [
        (len(m.group(1)), m.group(2), m.start())
        for m in _HEADING_RE.finditer(markdown)
        if not in_fence_at(m.start())
    ]
    if not headings:
        return []

    entries: list[OutlineEntry] = []
    for i, (level, title, start) in enumerate(headings):
        # Section spans until the next heading of any level (or EOF); the
        # outline still exposes nesting via `level`.
        end = len(markdown)
        if i + 1 < len(headings):
            end = headings[i + 1][2]
        entries.append(OutlineEntry(level=level, title=title, start=start, end=end))
    return entries


def get_outline(client: ArxivClient, cache_root: Path, raw_id: str) -> list[OutlineEntry]:
    """Outline for a paper, served from cache."""
    markdown, _ = get_paper_markdown(client, cache_root, raw_id)
    return parse_outline(markdown)


def read_section(
    client: ArxivClient,
    cache_root: Path,
    raw_id: str,
    section: str | None = None,
    start: int | None = None,
    end: int | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> str:
    """Read one section by heading title, or an offset range.

    Papers with no headings fall back to a bounded full-text read.
    """
    markdown, _ = get_paper_markdown(client, cache_root, raw_id)
    outline = parse_outline(markdown)

    if not outline:
        if len(markdown) <= max_chars:
            return markdown
        return markdown[:max_chars] + f"\n\n[... truncated at {max_chars} chars of {len(markdown)}]"

    if section is not None:
        matches = [e for e in outline if e.title.lower() == section.lower()]
        if not matches:
            matches = [e for e in outline if section.lower() in e.title.lower()]
        if not matches:
            available = ", ".join(e.title for e in outline[:MAX_ERROR_SUGGESTIONS])
            raise LookupError(f"No section matching {section!r}. Headings: {available}")
        entry = matches[0]
        return _bound(markdown[entry.start : entry.end], markdown, max_chars)

    if start is not None:
        stop = end if end is not None else start + max_chars
        return _bound(markdown[start:stop], markdown, max_chars)

    # Default: first section, bounded.
    entry = outline[0]
    return _bound(markdown[entry.start : entry.end], markdown, max_chars)


def _bound(text: str, full: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n\n[... truncated at {max_chars} chars of {len(text)}]"


def read_chunk(
    client: ArxivClient,
    cache_root: Path,
    raw_id: str,
    start: int = 0,
    max_chars: int = DEFAULT_MAX_CHARS,
    full: bool = False,
    refresh: bool = False,
    hifidelity: bool | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Read a bounded character window of a paper's markdown.

    Returns the text plus pagination metadata (`content_length`,
    `returned_chars`, `next_start`, `is_truncated`) so callers can page
    through long papers without flooding the response.
    """
    markdown, _ = get_paper_markdown(
        client,
        cache_root,
        raw_id,
        refresh=refresh,
        hifidelity=hifidelity,
        on_stage=on_stage,
    )
    total = len(markdown)
    start = max(0, start)
    max_chars = max(1, min(max_chars, HARD_MAX_CHARS))
    if full:
        chunk = markdown[start:]
        next_start = None
    else:
        chunk = markdown[start : start + max_chars]
        next_start = start + len(chunk) if start + len(chunk) < total else None
    info = {
        "content_length": total,
        "returned_chars": len(chunk),
        "next_start": next_start,
        "is_truncated": next_start is not None,
    }
    return chunk, info


def search_text(
    client: ArxivClient,
    cache_root: Path,
    raw_id: str,
    query: str,
    max_matches: int = 10,
    context_chars: int = 200,
) -> tuple[list[dict[str, Any]], int]:
    """Case-insensitive substring search over a cached paper's markdown.

    Returns matching passages (with character offsets and the enclosing
    heading when the paper has one) plus the total match count.
    """
    if not query:
        raise ValueError("query must not be empty")
    markdown, _ = get_paper_markdown(client, cache_root, raw_id)
    needle = query.lower()
    outline = parse_outline(markdown)

    def heading_at(pos: int) -> str | None:
        title: str | None = None
        for entry in outline:
            if entry.start <= pos:
                title = entry.title
            else:
                break
        return title

    matches: list[dict[str, Any]] = []
    total = 0
    idx = markdown.lower().find(needle)
    while idx != -1:
        total += 1
        if len(matches) < max_matches:
            lo = max(0, idx - context_chars)
            hi = min(len(markdown), idx + len(query) + context_chars)
            passage = markdown[lo:hi]
            if lo > 0:
                passage = "…" + passage
            if hi < len(markdown):
                passage = passage + "…"
            matches.append(
                {
                    "offset": idx,
                    "heading": heading_at(idx),
                    "passage": passage,
                }
            )
        idx = markdown.lower().find(needle, idx + len(query))
    return matches, total
