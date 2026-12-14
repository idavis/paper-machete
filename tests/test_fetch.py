"""Tests for /src fetch and magic-byte classification."""

from __future__ import annotations

import gzip
import io
import json
import tarfile

import httpx
import pytest

from paper_machete.arxiv_client import ArxivClient, RateLimiter
from paper_machete.fetch import (
    EXTRACTOR_VERSION,
    SourceFormat,
    classify_payload,
    fetch_source,
    resolve_latest_version,
)
from paper_machete.ids import ArxivId, normalize_id
from tests.test_arxiv_client import ATOM_RESPONSE


def make_client(handler) -> ArxivClient:
    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    return ArxivClient(http_client=http, rate_limiter=RateLimiter(min_interval=0))


def make_tar_gz(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, content in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return gzip.compress(buf.getvalue())


class TestClassify:
    def test_pdf_magic(self) -> None:
        assert classify_payload(b"%PDF-1.7 ...") == SourceFormat.PDF

    def test_gzip_tar_latex(self) -> None:
        payload = make_tar_gz({"main.tex": b"\\documentclass{article}"})
        assert classify_payload(payload) == SourceFormat.LATEX

    def test_gzip_single_tex(self) -> None:
        payload = gzip.compress(b"\\documentclass{article}\n\\begin{document}")
        assert classify_payload(payload) == SourceFormat.SINGLE_TEX

    def test_gzip_pdf(self) -> None:
        payload = gzip.compress(b"%PDF-1.4 fake")
        assert classify_payload(payload) == SourceFormat.PDF

    def test_uncompressed_tex(self) -> None:
        assert classify_payload(b"\\documentclass{article}") == SourceFormat.SINGLE_TEX

    def test_unknown(self) -> None:
        assert classify_payload(b"random bytes") == SourceFormat.UNKNOWN


class TestResolveVersion:
    def test_explicit_version_passthrough(self) -> None:
        client = make_client(lambda request: httpx.Response(200, text=ATOM_RESPONSE))
        resolved = resolve_latest_version(client, ArxivId(bare="2611.33214", version=2))
        assert resolved == ArxivId(bare="2611.33214", version=2)

    def test_bare_id_resolved_from_api(self) -> None:
        client = make_client(lambda request: httpx.Response(200, text=ATOM_RESPONSE))
        resolved = resolve_latest_version(client, ArxivId(bare="2611.33214", version=None))
        assert resolved.version == 1


class TestFetchSource:
    def _handler(self, payload: bytes, calls: list):
        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            calls.append(url)
            if "export.arxiv.org/api/query" in url:
                return httpx.Response(200, text=ATOM_RESPONSE)
            if "/src/" in url:
                return httpx.Response(200, content=payload)
            return httpx.Response(404)

        return handler

    def test_latex_fetch_persists_tree_and_meta(self, tmp_path) -> None:
        payload = make_tar_gz({"main.tex": b"\\documentclass{article}\nHello"})
        calls: list = []
        client = make_client(self._handler(payload, calls))
        arxiv_id = normalize_id("2611.33214v1")

        result = fetch_source(client, arxiv_id, tmp_path)

        assert result.source_format == SourceFormat.LATEX
        assert not result.already_cached
        dest = result.cache_path
        assert (dest / "source.tar.gz").exists()
        assert (dest / "src" / "main.tex").exists()
        meta = json.loads((dest / "meta.json").read_text())
        assert meta["id"] == "2611.33214"
        assert meta["arxiv_version"] == 1
        assert meta["extractor_version"] == EXTRACTOR_VERSION
        assert meta["source_format"] == "latex"
        assert meta["title"]

    def test_pdf_only_fetch_persists_pdf(self, tmp_path) -> None:
        calls: list = []
        client = make_client(self._handler(b"%PDF-1.7 fake pdf", calls))
        arxiv_id = normalize_id("2611.33214v1")

        result = fetch_source(client, arxiv_id, tmp_path)

        assert result.source_format == SourceFormat.PDF
        assert (result.cache_path / "paper.pdf").exists()
        assert not (result.cache_path / "source.tar.gz").exists()

    def test_src_404_falls_back_to_pdf_endpoint(self, tmp_path) -> None:
        calls: list = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            calls.append(url)
            if "export.arxiv.org/api/query" in url:
                return httpx.Response(200, text=ATOM_RESPONSE)
            if "/src/" in url:
                return httpx.Response(404)  # PDF-only paper
            if "/pdf/" in url:
                return httpx.Response(200, content=b"%PDF-1.7 pdf-only paper")
            return httpx.Response(404)

        client = make_client(handler)
        result = fetch_source(client, normalize_id("2611.33214v1"), tmp_path)

        assert result.source_format == SourceFormat.PDF
        assert (result.cache_path / "paper.pdf").read_bytes() == b"%PDF-1.7 pdf-only paper"
        assert any("/pdf/" in url for url in calls)

    def test_warm_cache_skips_src_fetch(self, tmp_path) -> None:
        payload = make_tar_gz({"main.tex": b"\\documentclass{article}"})
        calls: list = []
        client = make_client(self._handler(payload, calls))
        arxiv_id = normalize_id("2611.33214v1")

        fetch_source(client, arxiv_id, tmp_path)
        src_calls = [u for u in calls if "/src/" in u]
        assert len(src_calls) == 1

        result = fetch_source(client, arxiv_id, tmp_path)
        assert result.already_cached
        src_calls_after = [u for u in calls if "/src/" in u]
        assert len(src_calls_after) == 1  # no second /src fetch

    def test_unsafe_tar_member_rejected(self, tmp_path) -> None:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            info = tarfile.TarInfo(name="../evil.tex")
            info.size = 3
            tar.addfile(info, io.BytesIO(b"abc"))
        payload = gzip.compress(buf.getvalue())
        calls: list = []
        client = make_client(self._handler(payload, calls))
        arxiv_id = normalize_id("2611.33214v1")

        with pytest.raises(ValueError, match="Unsafe tar member"):
            fetch_source(client, arxiv_id, tmp_path)

    def test_tar_symlink_member_rejected(self, tmp_path) -> None:
        # A symlink whose target escapes the extraction dir passes a naive
        # name-based traversal check; link members must be rejected outright.
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            info = tarfile.TarInfo(name="evil_link")
            info.type = tarfile.SYMTYPE
            info.linkname = "../../../etc/passwd"
            tar.addfile(info)
        payload = gzip.compress(buf.getvalue())
        calls: list = []
        client = make_client(self._handler(payload, calls))
        arxiv_id = normalize_id("2611.33214v1")

        with pytest.raises(ValueError, match="Unsafe tar member"):
            fetch_source(client, arxiv_id, tmp_path)
