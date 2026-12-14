"""Invocation tests for the DOI and local-PDF tool surfaces."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from mcp.server import MCPServer

from paper_machete import local_pdf, oa_pdf
from paper_machete.arxiv_client import ArxivClient, RateLimiter
from paper_machete.convert import ConversionResult
from paper_machete.scholar_client import ScholarClient
from paper_machete.tools_doi import register_doi_tools
from paper_machete.tools_local import register_local_tools
from tests.test_arxiv_client import ATOM_RESPONSE
from tests.test_scholar import DOI_PAPER_RESPONSE

PDF_BYTES = b"%PDF-1.4 fake open-access content"


def make_arxiv(handler) -> ArxivClient:
    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    return ArxivClient(http_client=http, rate_limiter=RateLimiter(min_interval=0.0))


def make_scholar(handler) -> ScholarClient:
    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    return ScholarClient(http_client=http, api_key="test-key", min_interval=0.0)


def make_server(
    tmp_path: Path,
    *,
    scholar_handler=None,
    arxiv_handler=None,
    metadata_only: bool = False,
) -> MCPServer[object]:
    server: MCPServer[object] = MCPServer(name="t", version="0.0.0")
    scholar = make_scholar(scholar_handler or (lambda request: httpx.Response(404)))
    arxiv = make_arxiv(arxiv_handler or (lambda request: httpx.Response(200, text=ATOM_RESPONSE)))
    register_doi_tools(server, scholar, arxiv, tmp_path, metadata_only=metadata_only)
    register_local_tools(server, tmp_path)
    return server


async def call(server: MCPServer[object], name: str, args: dict) -> str:
    tool = next(t for t in server._tool_manager.list_tools() if t.name == name)
    result = await tool.fn_metadata.call_fn(tool.fn, tool.is_async, args)
    return result[0]["text"]


class TestResolveDoi:
    @pytest.mark.anyio
    async def test_metadata_path(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.delenv("UNPAYWALL_EMAIL", raising=False)
        server = make_server(
            tmp_path, scholar_handler=lambda request: httpx.Response(200, json=DOI_PAPER_RESPONSE)
        )
        text = await call(server, "resolve_doi", {"doi": "10.1000/journal.2024"})
        assert "DOI: 10.1000/journal.2024" in text
        assert "arXiv ID: 2401.12345" in text
        assert "Unpaywall" in text  # skipped-lookup note

    @pytest.mark.anyio
    async def test_resolution_failure_is_surfaced(self, tmp_path: Path) -> None:
        server = make_server(tmp_path)  # scholar 404s
        text = await call(server, "resolve_doi", {"doi": "10.99999/nope"})
        assert "DOI resolution failed" in text or "Semantic Scholar error" in text


class TestFetchOaPdf:
    @pytest.fixture
    def stub_convert(self, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
        calls: list[Path] = []

        def fake_convert_pdf(pdf_path: Path) -> ConversionResult:
            calls.append(pdf_path)
            return ConversionResult(markdown="# Stubbed OA PDF\n\nBody text.", tier="pdf")

        monkeypatch.setattr(oa_pdf, "convert_pdf", fake_convert_pdf)
        return calls

    @pytest.mark.anyio
    async def test_fetch_and_bound(self, tmp_path: Path, stub_convert) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/pdf/2611.33214"):
                return httpx.Response(200, content=PDF_BYTES)
            return httpx.Response(200, text=ATOM_RESPONSE)

        server = make_server(tmp_path, arxiv_handler=handler)
        text = await call(server, "fetch_oa_pdf", {"ref": "2611.33214"})
        assert "OA PDF via" in text
        assert "Body text." in text

    @pytest.mark.anyio
    async def test_fetch_failure_is_surfaced(self, tmp_path: Path, stub_convert) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(404)

        server = make_server(tmp_path, arxiv_handler=handler)
        text = await call(server, "fetch_oa_pdf", {"ref": "9999.99999"})
        assert "Open-access PDF fetch failed" in text


class TestReadLocalPdf:
    @pytest.fixture
    def stub_convert(self, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
        calls: list[Path] = []

        def fake_convert_pdf(pdf_path: Path) -> ConversionResult:
            calls.append(pdf_path)
            return ConversionResult(markdown="# Stubbed PDF\n\nBody text.", tier="pdf")

        monkeypatch.setattr(local_pdf, "convert_pdf", fake_convert_pdf)
        return calls

    @pytest.mark.anyio
    async def test_read_and_cache(self, tmp_path: Path, stub_convert) -> None:
        pdf = tmp_path / "sample.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake content for hashing")
        server = make_server(tmp_path)
        text = await call(server, "read_local_pdf", {"path": str(pdf)})
        assert "Body text." in text

    @pytest.mark.anyio
    async def test_missing_file_is_surfaced(self, tmp_path: Path) -> None:
        server = make_server(tmp_path)
        text = await call(server, "read_local_pdf", {"path": str(tmp_path / "nope.pdf")})
        assert "Local PDF read failed" in text
        assert "not found" in text.lower()

    @pytest.mark.anyio
    async def test_non_pdf_is_surfaced(self, tmp_path: Path) -> None:
        txt = tmp_path / "notes.txt"
        txt.write_text("not a pdf")
        server = make_server(tmp_path)
        text = await call(server, "read_local_pdf", {"path": str(txt)})
        assert "Local PDF read failed" in text
        assert "not a PDF" in text
