"""Local PDF ingestion: convert and cache a PDF the user already has.

Cache entries live under `local/<sha256-prefix>/` keyed by the file's content
hash, so re-reading an unchanged file is a pure local hit. The `meta.json`
sidecar carries `source_type: "local"` to distinguish these entries from
arXiv papers in cache listings.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from paper_machete.convert import (
    ConversionError,
    ConversionResult,
    convert_docling,
    convert_pdf,
    write_paper_md,
)
from paper_machete.fetch import EXTRACTOR_VERSION

LOCAL_DIR_NAME: str = "local"
HASH_PREFIX_LEN: int = 2


@dataclass(frozen=True)
class LocalPdfResult:
    """Outcome of a local PDF read: markdown plus its cache directory."""

    markdown: str
    cache_path: Path
    cache_key: str
    cached: bool


def file_hash(pdf_path: Path) -> str:
    """SHA-256 of the file contents (streamed; PDFs can be large)."""
    digest = hashlib.sha256()
    with pdf_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_dir(cache_root: Path, content_hash: str) -> Path:
    """Cache directory for a content hash: `local/<first-2>/<full-hash>`."""
    return cache_root / LOCAL_DIR_NAME / content_hash[:HASH_PREFIX_LEN] / content_hash


def read_local_pdf(
    cache_root: Path,
    pdf_path: str | Path,
    refresh: bool = False,
    hifidelity: bool | None = None,
) -> LocalPdfResult:
    """Convert a local PDF to markdown and cache it by content hash.

    On a cache hit (same content hash, current extractor version) this makes
    no conversion work. `hifidelity` opts into the docling tier; when None the
    pymupdf4llm tier is used (the docling tier requires the `hifidelity`
    extra and is slow).
    """
    source = Path(pdf_path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"PDF not found: {source}")
    if source.suffix.lower() != ".pdf":
        raise ValueError(f"not a PDF file: {source}")

    content_hash = file_hash(source)
    dest = local_dir(cache_root, content_hash)
    paper_md = dest / "paper.md"

    if not refresh and paper_md.exists() and _local_cache_current(dest):
        return LocalPdfResult(
            markdown=paper_md.read_text(encoding="utf-8"),
            cache_path=dest,
            cache_key=content_hash,
            cached=True,
        )

    # Copy the PDF into the cache so later reads and format tools work on the
    # cached copy even if the original moves.
    dest.mkdir(parents=True, exist_ok=True)
    cached_pdf = dest / "paper.pdf"
    if not cached_pdf.exists() or refresh:
        shutil.copy2(source, cached_pdf)

    result = _convert_local(cached_pdf, hifidelity)
    _write_local_meta(dest, content_hash, source)
    write_paper_md(dest, result)
    return LocalPdfResult(
        markdown=result.markdown, cache_path=dest, cache_key=content_hash, cached=False
    )


def _convert_local(pdf_path: Path, hifidelity: bool | None) -> ConversionResult:
    """Convert a local PDF: docling tier when opted in, else pymupdf4llm."""
    warnings: list[str] = []
    if hifidelity:
        try:
            return convert_docling(pdf_path)
        except ConversionError as exc:
            warnings.append(f"docling tier failed: {exc}")
    try:
        result = convert_pdf(pdf_path)
    except ConversionError:
        raise
    result.warnings = warnings
    return result


def _local_cache_current(cache_path: Path) -> bool:
    meta_path = cache_path / "meta.json"
    if not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    stored = meta.get("extractor_version")
    return stored is not None and str(stored) == str(EXTRACTOR_VERSION)


def _write_local_meta(cache_path: Path, content_hash: str, source: Path) -> None:
    meta_path = cache_path / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta["source_type"] = "local"
    meta["id"] = f"local:{content_hash[:12]}"
    meta["local_hash"] = content_hash
    meta["local_source_name"] = source.name
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
