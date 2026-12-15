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
) -> tuple[str, dict[str, Any]]:
    """Read one section by heading title, or an offset range.

    Papers with no headings fall back to a bounded full-text read. Returns
    the text plus window metadata (`content_length`, `is_truncated`) so
    callers can report truncation without re-detecting the marker.
    """
    markdown, _ = get_paper_markdown(client, cache_root, raw_id)
    outline = parse_outline(markdown)

    if not outline:
        if len(markdown) <= max_chars:
            return markdown, _window_info(markdown, max_chars, 0)
        return (
            markdown[:max_chars] + f"\n\n[... truncated at {max_chars} chars of {len(markdown)}]",
            _window_info(markdown, max_chars, 0),
        )

    if section is not None:
        matches = [e for e in outline if e.title.lower() == section.lower()]
        if not matches:
            matches = [e for e in outline if section.lower() in e.title.lower()]
        if not matches:
            available = ", ".join(e.title for e in outline[:MAX_ERROR_SUGGESTIONS])
            raise LookupError(f"No section matching {section!r}. Headings: {available}")
        entry = matches[0]
        return _bound(markdown[entry.start : entry.end], markdown, max_chars), _window_info(
            markdown[entry.start : entry.end], max_chars, entry.start
        )

    if start is not None:
        stop = end if end is not None else start + max_chars
        window = markdown[start:stop]
        return _bound(window, markdown, max_chars), _window_info(window, max_chars, start)

    # Default: first section, bounded.
    entry = outline[0]
    window = markdown[entry.start : entry.end]
    return _bound(window, markdown, max_chars), _window_info(window, max_chars, entry.start)


def _window_info(window: str, max_chars: int, base: int) -> dict[str, Any]:
    """Window metadata for a section slice.

    `content_length` is the full length of the selected slice (not the
    bounded window), so callers can report the real document size;
    `returned_chars` is what the bounded window holds; `base` is the
    slice's absolute offset in the document, so callers can place a
    continuation offset (`base + returned_chars`).
    """
    return {
        "content_length": len(window),
        "returned_chars": min(len(window), max_chars),
        "is_truncated": len(window) > max_chars,
        "base": base,
    }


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
    query: str | list[str],
    max_matches: int = 10,
    context_chars: int = 200,
) -> tuple[list[dict[str, Any]], int]:
    """Case-insensitive substring search over a cached paper's markdown.

    `query` is one term or a list of terms; with several terms, a position
    matches any of them (overlapping positions are deduplicated, so "LLM" and
    "LLMs" do not double-count). Returns matching passages (with character
    offsets, the enclosing heading, and the matched term) plus the total match
    count.
    """
    if isinstance(query, str):
        queries = [query]
    else:
        queries = list(query)
    if not queries or not any(queries):
        raise ValueError("query must not be empty")
    needles = [q.lower() for q in queries]
    markdown, _ = get_paper_markdown(client, cache_root, raw_id)
    lower = markdown.lower()
    outline = parse_outline(markdown)

    def heading_at(pos: int) -> str | None:
        title: str | None = None
        for entry in outline:
            if entry.start <= pos:
                title = entry.title
            else:
                break
        return title

    # Collect every (offset, term) hit, then dedupe overlapping positions so
    # one term subsumed by another (e.g. "llm" inside "llms") counts once.
    hits: list[tuple[int, str]] = []
    for needle in needles:
        idx = lower.find(needle)
        while idx != -1:
            hits.append((idx, needle))
            idx = lower.find(needle, idx + len(needle))
    hits.sort()
    deduped: list[tuple[int, str]] = []
    last_end = -1
    for offset, needle in hits:
        if offset >= last_end:
            deduped.append((offset, needle))
            last_end = offset + len(needle)

    matches: list[dict[str, Any]] = []
    for offset, needle in deduped[:max_matches]:
        lo = max(0, offset - context_chars)
        hi = min(len(markdown), offset + len(needle) + context_chars)
        passage = markdown[lo:hi]
        if lo > 0:
            passage = "…" + passage
        if hi < len(markdown):
            passage = passage + "…"
        matches.append(
            {
                "offset": offset,
                "heading": heading_at(offset),
                "passage": passage,
                "matched": queries[needles.index(needle)],
            }
        )
    return matches, len(deduped)


def search_cache_text(
    cache_root: Path,
    query: str,
    max_matches_per_paper: int = 3,
    context_chars: int = 200,
    max_papers: int = 20,
) -> tuple[list[dict[str, Any]], int]:
    """Case-insensitive substring search across every cached paper's markdown.

    Pure local scan: only papers already in the cache are searched, and no
    network call is made. Returns per-paper results (id, title, match count,
    and up to `max_matches_per_paper` passages with offsets and enclosing
    headings) plus the total number of papers with at least one match.
    """
    if not query:
        raise ValueError("query must not be empty")
    from paper_machete.cache_ops import list_cache

    needle = query.lower()
    results: list[dict[str, Any]] = []
    for entry in list_cache(cache_root):
        md_path = entry.path / "paper.md"
        if not md_path.exists():
            continue
        markdown = md_path.read_text(encoding="utf-8")
        lower = markdown.lower()
        outline = parse_outline(markdown)

        def heading_at(pos: int) -> str | None:
            title: str | None = None
            for e in outline:
                if e.start <= pos:
                    title = e.title
                else:
                    break
            return title

        matches: list[dict[str, Any]] = []
        total = 0
        idx = lower.find(needle)
        while idx != -1:
            total += 1
            if len(matches) < max_matches_per_paper:
                lo = max(0, idx - context_chars)
                hi = min(len(markdown), idx + len(query) + context_chars)
                passage = markdown[lo:hi]
                if lo > 0:
                    passage = "…" + passage
                if hi < len(markdown):
                    passage = passage + "…"
                matches.append({"offset": idx, "heading": heading_at(idx), "passage": passage})
            idx = lower.find(needle, idx + len(query))
        if total:
            results.append(
                {
                    "id": entry.id,
                    "title": entry.title,
                    "total": total,
                    "matches": matches,
                }
            )
            if len(results) >= max_papers:
                break
    return results, len(results)
