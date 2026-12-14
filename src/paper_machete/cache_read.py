"""Cache-aware paper reading: read_paper tool and arxiv:// resource.

Cache hit = pure local read; two-gate invalidation;
opt-in refresh re-checks the latest-version pointer.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import httpx

from paper_machete.arxiv_client import ArxivClient
from paper_machete.convert import ConversionError, convert_paper, write_paper_md
from paper_machete.fetch import EXTRACTOR_VERSION, fetch_source
from paper_machete.ids import ArxivId, normalize_id, paper_dir


def read_meta(cache_path: Path) -> dict:
    meta_path = cache_path / "meta.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    return {}


def cache_is_valid(
    cache_path: Path,
    requested: ArxivId,
    refresh: bool = False,
) -> bool:
    """Two-gate cache check.

    Gate 1: stored `extractor_version` >= current `EXTRACTOR_VERSION`.
    Gate 2: requested explicit version matches stored `arxiv_version`;
    bare-ID requests always pass the version gate.
    """
    paper_md = cache_path / "paper.md"
    if not paper_md.exists():
        return False
    meta = read_meta(cache_path)
    stored_extractor = meta.get("extractor_version")
    if stored_extractor is None or (
        _version_tuple(stored_extractor) < _version_tuple(EXTRACTOR_VERSION)
    ):
        return False
    if requested.version is not None:
        if meta.get("arxiv_version") != requested.version:
            return False
    return True


def _version_tuple(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in str(value).split("."))
    except ValueError:
        return (0,)


def get_paper_markdown(
    client: ArxivClient,
    cache_root: Path,
    raw_id: str,
    refresh: bool = False,
    hifidelity: bool | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> tuple[str, Path]:
    """Return `(markdown, cache_path)` for a paper, fetching/converting on miss.

    On a cache hit this makes zero network calls.
    `hifidelity` opts into the docling tier for PDF-format papers; when None
    it defaults to the `PAPER_MACHETE_HIFIDELITY` env var.
    `on_stage` is an optional callback invoked with a short label as the
    fetch/convert cascade progresses; callers use it for progress reporting.
    """
    stage = on_stage if on_stage is not None else (lambda _label: None)
    arxiv_id = normalize_id(raw_id)
    dest = paper_dir(cache_root, arxiv_id)

    if not refresh and cache_is_valid(dest, arxiv_id):
        return (dest / "paper.md").read_text(encoding="utf-8"), dest

    # Miss or invalidation: resolve version, fetch source, convert.
    if refresh or arxiv_id.version is None:
        # One API call to resolve/refresh the bare-ID→latest-version pointer.
        from paper_machete.fetch import resolve_latest_version

        stage("resolving latest version")
        arxiv_id = resolve_latest_version(client, arxiv_id)
        dest = paper_dir(cache_root, arxiv_id)
        if not refresh and cache_is_valid(dest, arxiv_id):
            return (dest / "paper.md").read_text(encoding="utf-8"), dest

    stage("fetching source")
    fetch_result = fetch_source(client, arxiv_id, cache_root)
    record = fetch_result.record

    def fetch_html(aid: str) -> str | None:
        url = f"https://export.arxiv.org/html/{aid}"
        try:
            response = client.get_raw(url)
            return response.text
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return None  # no HTML rendering for this paper
            raise

    def fetch_pdf(aid: str, dest_dir: Path) -> Path:
        from paper_machete.fetch import ARXIV_PDF_URL

        pdf_dest = dest_dir / "paper.pdf"
        if not pdf_dest.exists():
            try:
                response = client.get_raw(ARXIV_PDF_URL.format(id=aid))
            except Exception as exc:
                raise ConversionError(f"could not download PDF: {exc}") from exc
            pdf_dest.write_bytes(response.content)
        return pdf_dest

    result = convert_paper(
        fetch_result.cache_path,
        record,
        arxiv_id.bare,
        fetch_html=fetch_html,
        fetch_pdf=fetch_pdf,
        hifidelity=hifidelity,
        on_stage=on_stage,
    )
    write_paper_md(fetch_result.cache_path, result)
    return result.markdown, fetch_result.cache_path
