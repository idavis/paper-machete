"""Open-access PDF ingestion: download a legitimate OA PDF and convert it.

Resolution order for a paper reference:
1. arXiv ID - download the official arXiv PDF build into the paper's cache
   directory and convert it with the PDF tier.
2. DOI - resolve through Semantic Scholar / Unpaywall (see `doi_resolve`)
   and download the best open-access PDF URL into the local-PDF cache,
   keyed by content hash like `read_local_pdf` entries.

Only legitimate open-access sources are used: arXiv's own PDF endpoint and
open-access PDF URLs reported by Semantic Scholar or Unpaywall.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from paper_machete.arxiv_client import ArxivClient
from paper_machete.cache_read import read_meta
from paper_machete.convert import (
    ConversionError,
    ConversionResult,
    convert_docling,
    convert_pdf,
    write_paper_md,
)
from paper_machete.doi_resolve import DoiResolutionError, resolve_doi
from paper_machete.fetch import ARXIV_PDF_URL, EXTRACTOR_VERSION
from paper_machete.ids import normalize_id, paper_dir
from paper_machete.local_pdf import local_dir
from paper_machete.scholar_client import ScholarClient

if TYPE_CHECKING:
    from paper_machete.doi_resolve import DoiResolution

MAX_PDF_BYTES: int = 100 * 1024 * 1024  # 100 MiB guard against runaway downloads
_PDF_MAGIC: bytes = b"%PDF-"


class OaPdfError(Exception):
    """The open-access PDF could not be located or downloaded."""


@dataclass(frozen=True)
class OaPdfResult:
    """Outcome of an open-access PDF read: markdown plus cache location."""

    markdown: str
    cache_path: Path
    source: str  # "arxiv" | "unpaywall" | "semanticscholar"
    cached: bool


def fetch_oa_pdf(
    ref: str,
    arxiv: ArxivClient,
    scholar: ScholarClient,
    cache_root: Path,
    refresh: bool = False,
    hifidelity: bool | None = None,
    http_client: httpx.Client | None = None,
) -> OaPdfResult:
    """Fetch and convert an open-access PDF for an arXiv ID or DOI.

    arXiv IDs use the official arXiv PDF build; DOIs use the best
    open-access PDF URL from Semantic Scholar or Unpaywall. Converted
    markdown is cached, so repeat reads make no network call.
    """
    text = ref.strip()
    if not text:
        raise OaPdfError("empty paper reference")

    if _looks_like_doi(text):
        return _fetch_doi_pdf(text, scholar, cache_root, refresh, hifidelity, http_client)
    return _fetch_arxiv_pdf(text, arxiv, cache_root, refresh, hifidelity)


def _looks_like_doi(text: str) -> bool:
    lowered = text.lower()
    if lowered.startswith(("doi:", "https://doi.org/", "http://doi.org/")):
        return True
    # Bare DOIs start with the numeric registrant prefix (10.NNNN/suffix);
    # arXiv old-style IDs (cond-mat/0701234) do not, so the leading "10."
    # disambiguates them.
    if lowered.startswith("10."):
        return True
    return False


def _fetch_arxiv_pdf(
    raw_id: str,
    arxiv: ArxivClient,
    cache_root: Path,
    refresh: bool,
    hifidelity: bool | None,
) -> OaPdfResult:
    arxiv_id = normalize_id(raw_id)
    dest = paper_dir(cache_root, arxiv_id)
    pdf_path = dest / "paper.pdf"

    if not refresh and pdf_path.exists() and _pdf_cache_current(dest):
        return OaPdfResult(
            markdown=(dest / "paper.md").read_text(encoding="utf-8"),
            cache_path=dest,
            source="arxiv",
            cached=True,
        )

    dest.mkdir(parents=True, exist_ok=True)
    if refresh or not pdf_path.exists():
        _download_pdf(ARXIV_PDF_URL.format(id=arxiv_id.fetch_key), pdf_path, arxiv)

    result = _convert(pdf_path, hifidelity)
    meta = read_meta(dest)
    meta.setdefault("id", arxiv_id.bare)
    meta["source_format"] = "pdf"
    meta["oa_source"] = "arxiv"
    (dest / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_paper_md(dest, result)
    return OaPdfResult(markdown=result.markdown, cache_path=dest, source="arxiv", cached=False)


def _fetch_doi_pdf(
    doi: str,
    scholar: ScholarClient,
    cache_root: Path,
    refresh: bool,
    hifidelity: bool | None,
    http_client: httpx.Client | None,
) -> OaPdfResult:
    try:
        resolution = resolve_doi(doi, scholar, http_client=http_client)
    except DoiResolutionError as exc:
        raise OaPdfError(str(exc)) from exc

    if not resolution.oa_pdf_url:
        raise OaPdfError(
            f"No open-access PDF found for DOI {resolution.doi}. The paper may "
            "be paywalled; Unpaywall lookup requires the UNPAYWALL_EMAIL "
            "environment variable."
        )

    # Content-hash cache like read_local_pdf so identical PDFs dedupe.
    probe = _download_to_bytes(resolution.oa_pdf_url, http_client)
    content_hash = hashlib.sha256(probe).hexdigest()
    dest = local_dir(cache_root, content_hash)
    pdf_path = dest / "paper.pdf"

    if not refresh and pdf_path.exists() and _pdf_cache_current(dest):
        return OaPdfResult(
            markdown=(dest / "paper.md").read_text(encoding="utf-8"),
            cache_path=dest,
            source=_oa_source_label(resolution),
            cached=True,
        )

    dest.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(probe)

    result = _convert(pdf_path, hifidelity)
    meta = read_meta(dest)
    meta["source_type"] = "local"
    meta["id"] = f"local:{content_hash[:12]}"
    meta["local_hash"] = content_hash
    meta["oa_source"] = _oa_source_label(resolution)
    meta["oa_doi"] = resolution.doi
    if resolution.title:
        meta["title"] = resolution.title
    (dest / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_paper_md(dest, result)
    return OaPdfResult(
        markdown=result.markdown,
        cache_path=dest,
        source=_oa_source_label(resolution),
        cached=False,
    )


def _oa_source_label(resolution: DoiResolution) -> str:
    """Which tier supplied the OA PDF URL (Semantic Scholar or Unpaywall)."""
    paper = resolution.paper
    if paper and paper.open_access_pdf:
        return "semanticscholar"
    return "unpaywall"


def _download_pdf(url: str, dest: Path, arxiv: ArxivClient) -> None:
    """Download a PDF through the rate-limited arXiv client."""
    try:
        response = arxiv.get_raw(url)
    except (httpx.HTTPError, OSError) as exc:
        raise OaPdfError(f"could not download PDF from {url}: {exc}") from exc
    data = response.content
    if not data.startswith(_PDF_MAGIC):
        raise OaPdfError(f"response from {url} is not a PDF (no %PDF magic bytes)")
    if len(data) > MAX_PDF_BYTES:
        raise OaPdfError(f"PDF from {url} exceeds the {MAX_PDF_BYTES // (1024 * 1024)} MiB limit")
    dest.write_bytes(data)


def _download_to_bytes(url: str, http_client: httpx.Client | None) -> bytes:
    client = http_client
    owns_client = client is None
    if client is None:
        client = httpx.Client(timeout=60.0, follow_redirects=True)
    try:
        response = client.get(url)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise OaPdfError(f"could not download PDF from {url}: {exc}") from exc
    finally:
        if owns_client:
            client.close()
    data = response.content
    if not data.startswith(_PDF_MAGIC):
        raise OaPdfError(f"response from {url} is not a PDF (no %PDF magic bytes)")
    if len(data) > MAX_PDF_BYTES:
        raise OaPdfError(f"PDF from {url} exceeds the {MAX_PDF_BYTES // (1024 * 1024)} MiB limit")
    return data


def _convert(pdf_path: Path, hifidelity: bool | None) -> ConversionResult:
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


def _pdf_cache_current(cache_path: Path) -> bool:
    meta_path = cache_path / "meta.json"
    if not meta_path.exists():
        return False
    # A cache hit reads paper.md next; treat a half-written or pruned entry
    # (meta without markdown) as a miss so the read path never crashes.
    if not (cache_path / "paper.md").exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    stored = meta.get("extractor_version")
    return stored is not None and str(stored) == str(EXTRACTOR_VERSION)
