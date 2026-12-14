"""Source fetching and format detection for arXiv papers.

Fetches `/src/{id}vN` once per paper-version, classifies the payload by
magic bytes, and persists the source tree plus `meta.json` into the paper's
cache directory.
"""

from __future__ import annotations

import gzip
import io
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path

import httpx

from paper_machete.arxiv_client import ArxivClient, PaperRecord
from paper_machete.ids import ArxivId, paper_dir

# Bumped when the converter stack changes; drives two-gate invalidation.
EXTRACTOR_VERSION: str = "1"

ARXIV_SRC_URL: str = "https://export.arxiv.org/src/{id}"
ARXIV_PDF_URL: str = "https://export.arxiv.org/pdf/{id}"

# Magic-byte classifications (research F9/D7).
_PDF_MAGIC: bytes = b"%PDF-"
_GZIP_MAGIC: bytes = b"\x1f\x8b"


class SourceFormat:
    LATEX: str = "latex"
    PDF: str = "pdf"
    SINGLE_TEX: str = "single_tex"
    UNKNOWN: str = "unknown"


@dataclass
class FetchResult:
    """Outcome of one `/src` fetch for a paper-version."""

    record: PaperRecord | None
    source_format: str
    cache_path: Path
    already_cached: bool


def classify_payload(data: bytes) -> str:
    """Classify a `/src` response by its first bytes.

    `%PDF-` means the response IS the PDF. Gzip means tar archive, single
    `.tex`, or gzipped PDF.
    """
    if data.startswith(_PDF_MAGIC):
        return SourceFormat.PDF
    if data.startswith(_GZIP_MAGIC):
        inner = gzip.decompress(data)
        if inner.startswith(_PDF_MAGIC):
            return SourceFormat.PDF
        # Tar archives start with a filename field; a single .tex file is
        # plain LaTeX text after gunzip.
        if _looks_like_tar(inner):
            return SourceFormat.LATEX
        return SourceFormat.SINGLE_TEX
    # Uncompressed single .tex file.
    if b"\\documentclass" in data[:4096] or b"\\begin{document}" in data[:4096]:
        return SourceFormat.SINGLE_TEX
    return SourceFormat.UNKNOWN


def _looks_like_tar(data: bytes) -> bool:
    """Check for a tar magic at offset 257 (ustar)."""
    if len(data) < 512:
        return False
    return data[257:262] == b"ustar"


def resolve_latest_version(client: ArxivClient, arxiv_id: ArxivId) -> ArxivId:
    """Resolve a bare ID to its latest version via one API call (research F4)."""
    if arxiv_id.version is not None:
        return arxiv_id
    records = client.get_by_ids([arxiv_id.bare])
    if not records:
        raise LookupError(f"arXiv ID not found: {arxiv_id.bare}")
    record = records[0]
    # Record id carries the version, e.g. "2611.33214v2".
    bare, _, version = record.id.partition("v")
    if version:
        return ArxivId(bare=bare, version=int(version))
    return ArxivId(bare=arxiv_id.bare, version=None)


def fetch_source(
    client: ArxivClient,
    arxiv_id: ArxivId,
    cache_root: Path,
    record: PaperRecord | None = None,
) -> FetchResult:
    """Fetch `/src/{id}vN` once, classify, and persist into the cache.

    Returns the fetch result. `/pdf` is never fetched separately.
    """
    resolved = resolve_latest_version(client, arxiv_id)
    if record is None:
        records = client.get_by_ids([resolved.bare])
        record = records[0] if records else None

    dest = paper_dir(cache_root, resolved)
    meta_path = dest / "meta.json"

    # Warm cache: source already present and meta readable.
    if (dest / "source.tar.gz").exists() or (dest / "paper.pdf").exists():
        if meta_path.exists():
            return FetchResult(
                record=record,
                source_format=json.loads(meta_path.read_text(encoding="utf-8")).get(
                    "source_format", SourceFormat.UNKNOWN
                ),
                cache_path=dest,
                already_cached=True,
            )

    dest.mkdir(parents=True, exist_ok=True)
    url = ARXIV_SRC_URL.format(id=resolved.fetch_key)
    try:
        response = client.get_raw(url)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code != 404:
            # Only a genuine 404 means "PDF-only paper"; rate limits, bans,
            # and server errors must surface instead of triggering a second
            # request that would compound the problem.
            raise
        # Some papers are PDF-only: /src 404s but /pdf serves the PDF.
        response = client.get_raw(ARXIV_PDF_URL.format(id=resolved.fetch_key))
    data = response.content

    source_format = classify_payload(data)

    if source_format == SourceFormat.PDF:
        (dest / "paper.pdf").write_bytes(data)
    elif source_format == SourceFormat.LATEX:
        (dest / "source.tar.gz").write_bytes(data)
        src_dir = dest / "src"
        src_dir.mkdir(exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(gzip.decompress(data))) as tar:
            _safe_extract_tar(tar, src_dir)
    elif source_format == SourceFormat.SINGLE_TEX:
        (dest / "source.tar.gz").write_bytes(data)
        src_dir = dest / "src"
        src_dir.mkdir(exist_ok=True)
        (src_dir / "paper.tex").write_bytes(gzip.decompress(data))
    else:
        raise ValueError(
            f"Unrecognized /src payload for {resolved.fetch_key}; magic-byte classification failed."
        )

    meta = {
        "id": resolved.bare,
        "arxiv_version": resolved.version,
        "updated": record.updated if record else None,
        "extractor_version": EXTRACTOR_VERSION,
        "source_format": source_format,
        "title": record.title if record else None,
        "authors": record.authors if record else [],
        "abstract": record.abstract if record else None,
        "categories": record.categories if record else [],
        "published": record.published if record else None,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return FetchResult(
        record=record,
        source_format=source_format,
        cache_path=dest,
        already_cached=False,
    )


def _safe_extract_tar(tar: tarfile.TarFile, dest: Path) -> None:
    """Extract a tar archive safely.

    Rejects absolute paths, parent traversal, and symlink/hardlink members
    (a link's target is not covered by a member-name check). Extraction uses
    the `data` filter where available (Python >= 3.12; 3.11.4+ backport) so
    modes and ownership are normalized and the 3.14 default-filter change is
    a no-op; older interpreters fall back to the explicit member checks above.
    """
    dest = dest.resolve()
    for member in tar.getmembers():
        if member.issym() or member.islnk():
            raise ValueError(f"Unsafe tar member (link): {member.name}")
        target = (dest / member.name).resolve()
        if not target.is_relative_to(dest):
            raise ValueError(f"Unsafe tar member: {member.name}")
    try:
        tar.extractall(dest, filter="data")
    except TypeError:
        # Python < 3.11.4 without the tarfile filter backport.
        for member in tar.getmembers():
            tar.extract(member, dest)
