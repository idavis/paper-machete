"""Tests for the open-access PDF ingestion pipeline (mocked HTTP)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from paper_machete import oa_pdf
from paper_machete.arxiv_client import ArxivClient, RateLimiter
from paper_machete.convert import ConversionResult
from paper_machete.doi_resolve import DoiResolution
from paper_machete.fetch import EXTRACTOR_VERSION
from paper_machete.oa_pdf import OaPdfError, fetch_oa_pdf
from paper_machete.scholar_client import ScholarClient

PDF_BYTES = b"%PDF-1.4 fake open-access content"


@pytest.fixture
def stub_convert(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Replace the PDF conversion tier with a deterministic stub."""
    calls: list[Path] = []

    def fake_convert_pdf(pdf_path: Path) -> ConversionResult:
        calls.append(pdf_path)
        return ConversionResult(markdown="# Stubbed OA PDF\n\nBody text.", tier="pdf")

    monkeypatch.setattr(oa_pdf, "convert_pdf", fake_convert_pdf)
    return calls


def make_arxiv(handler) -> ArxivClient:
    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    return ArxivClient(http_client=http, rate_limiter=RateLimiter(min_interval=0.0))


def make_scholar(handler) -> ScholarClient:
    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    return ScholarClient(http_client=http, api_key="test-key", min_interval=0.0)


def test_looks_like_doi_disambiguates_arxiv_ids() -> None:
    assert oa_pdf._looks_like_doi("10.1000/journal.2024")
    assert oa_pdf._looks_like_doi("doi:10.1000/journal.2024")
    assert oa_pdf._looks_like_doi("https://doi.org/10.1000/journal.2024")
    assert not oa_pdf._looks_like_doi("2401.12345")
    assert not oa_pdf._looks_like_doi("cond-mat/0701234")


def test_fetch_arxiv_pdf_downloads_converts_and_caches(tmp_path: Path, stub_convert) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/pdf/2401.12345"
        return httpx.Response(200, content=PDF_BYTES)

    arxiv = make_arxiv(handler)
    scholar = make_scholar(lambda request: httpx.Response(404))

    result = fetch_oa_pdf("2401.12345", arxiv, scholar, tmp_path)

    assert result.source == "arxiv"
    assert result.cached is False
    assert "Stubbed OA PDF" in result.markdown
    assert (result.cache_path / "paper.pdf").read_bytes() == PDF_BYTES
    meta = json.loads((result.cache_path / "meta.json").read_text())
    assert meta["source_format"] == "pdf"
    assert meta["oa_source"] == "arxiv"
    assert meta["extractor_version"] == str(EXTRACTOR_VERSION)

    # Second read is a pure cache hit: no network handler is reachable.
    def boom(request: httpx.Request) -> httpx.Response:
        raise AssertionError("network call on cache hit")

    cached = fetch_oa_pdf("2401.12345", make_arxiv(boom), scholar, tmp_path)
    assert cached.cached is True
    assert "Stubbed OA PDF" in cached.markdown


def test_fetch_arxiv_pdf_rejects_non_pdf(tmp_path: Path, stub_convert) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>not a pdf</html>")

    arxiv = make_arxiv(handler)
    scholar = make_scholar(lambda request: httpx.Response(404))

    with pytest.raises(OaPdfError, match="magic bytes"):
        fetch_oa_pdf("2401.12345", arxiv, scholar, tmp_path)


def test_fetch_doi_pdf_uses_resolution_and_content_hash_cache(
    tmp_path: Path, stub_convert, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolution = DoiResolution(
        doi="10.1000/journal.2024",
        arxiv_id=None,
        oa_pdf_url="https://example.org/paper.pdf",
        title="A Journal Paper",
        paper=None,
    )
    monkeypatch.setattr(oa_pdf, "resolve_doi", lambda doi, scholar, http_client=None: resolution)

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://example.org/paper.pdf"
        return httpx.Response(200, content=PDF_BYTES)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    scholar = make_scholar(lambda request: httpx.Response(404))

    result = fetch_oa_pdf(
        "10.1000/journal.2024", make_arxiv(handler), scholar, tmp_path, http_client=http
    )

    assert result.source == "unpaywall"
    assert result.cached is False
    meta = json.loads((result.cache_path / "meta.json").read_text())
    assert meta["source_type"] == "local"
    assert meta["oa_doi"] == "10.1000/journal.2024"
    assert meta["title"] == "A Journal Paper"
    assert meta["id"].startswith("local:")


def test_fetch_doi_pdf_raises_when_no_oa_url(
    tmp_path: Path, stub_convert, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolution = DoiResolution(
        doi="10.1000/paywalled",
        arxiv_id=None,
        oa_pdf_url=None,
        title=None,
        paper=None,
    )
    monkeypatch.setattr(oa_pdf, "resolve_doi", lambda doi, scholar, http_client=None: resolution)

    scholar = make_scholar(lambda request: httpx.Response(404))
    with pytest.raises(OaPdfError, match="No open-access PDF"):
        fetch_oa_pdf(
            "10.1000/paywalled", make_arxiv(lambda r: httpx.Response(404)), scholar, tmp_path
        )
