"""Tests for local PDF ingestion (content-hash cache)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from paper_machete import local_pdf
from paper_machete.convert import ConversionResult
from paper_machete.fetch import EXTRACTOR_VERSION
from paper_machete.local_pdf import file_hash, local_dir, read_local_pdf


@pytest.fixture
def fake_pdf(tmp_path: Path) -> Path:
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake content for hashing")
    return pdf


@pytest.fixture
def stub_convert(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Replace the PDF conversion tier with a deterministic stub."""
    calls: list[Path] = []

    def fake_convert_pdf(pdf_path: Path) -> ConversionResult:
        calls.append(pdf_path)
        return ConversionResult(markdown="# Stubbed PDF\n\nBody text.", tier="pdf")

    monkeypatch.setattr(local_pdf, "convert_pdf", fake_convert_pdf)
    return calls


def test_file_hash_is_content_addressed(tmp_path: Path) -> None:
    a = tmp_path / "a.pdf"
    b = tmp_path / "b.pdf"
    a.write_bytes(b"same")
    b.write_bytes(b"same")
    assert file_hash(a) == file_hash(b)
    b.write_bytes(b"different")
    assert file_hash(a) != file_hash(b)


def test_read_local_pdf_converts_and_caches(
    tmp_path: Path, fake_pdf: Path, stub_convert: list[Path]
) -> None:
    cache_root = tmp_path / "cache"
    result = read_local_pdf(cache_root, fake_pdf)
    assert result.cached is False
    assert "Stubbed PDF" in result.markdown
    assert len(stub_convert) == 1
    # The cached copy lives under local/<prefix>/<hash>/ and holds the PDF.
    dest = local_dir(cache_root, result.cache_key)
    assert (dest / "paper.md").exists()
    assert (dest / "paper.pdf").exists()
    meta = json.loads((dest / "meta.json").read_text())
    assert meta["source_type"] == "local"
    assert meta["local_hash"] == result.cache_key
    assert meta["local_source_name"] == "sample.pdf"
    assert meta["extractor_version"] == EXTRACTOR_VERSION


def test_read_local_pdf_cache_hit_skips_conversion(
    tmp_path: Path, fake_pdf: Path, stub_convert: list[Path]
) -> None:
    cache_root = tmp_path / "cache"
    first = read_local_pdf(cache_root, fake_pdf)
    second = read_local_pdf(cache_root, fake_pdf)
    assert second.cached is True
    assert second.markdown == first.markdown
    assert len(stub_convert) == 1  # conversion ran only once


def test_read_local_pdf_refresh_forces_reconversion(
    tmp_path: Path, fake_pdf: Path, stub_convert: list[Path]
) -> None:
    cache_root = tmp_path / "cache"
    read_local_pdf(cache_root, fake_pdf)
    read_local_pdf(cache_root, fake_pdf, refresh=True)
    assert len(stub_convert) == 2


def test_read_local_pdf_stale_extractor_reconverts(
    tmp_path: Path, fake_pdf: Path, stub_convert: list[Path]
) -> None:
    cache_root = tmp_path / "cache"
    first = read_local_pdf(cache_root, fake_pdf)
    dest = local_dir(cache_root, first.cache_key)
    meta = json.loads((dest / "meta.json").read_text())
    meta["extractor_version"] = "0.0.1"
    (dest / "meta.json").write_text(json.dumps(meta))
    second = read_local_pdf(cache_root, fake_pdf)
    assert second.cached is False
    assert len(stub_convert) == 2


def test_read_local_pdf_rejects_non_pdf(tmp_path: Path, fake_pdf: Path) -> None:
    txt = tmp_path / "notes.txt"
    txt.write_text("not a pdf")
    with pytest.raises(ValueError, match="not a PDF"):
        read_local_pdf(tmp_path / "cache", txt)


def test_read_local_pdf_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_local_pdf(tmp_path / "cache", tmp_path / "nope.pdf")


def test_get_formats_supports_local_ids(
    tmp_path: Path, fake_pdf: Path, stub_convert: list[Path]
) -> None:
    from paper_machete.cache_ops import get_formats

    cache_root = tmp_path / "cache"
    result = read_local_pdf(cache_root, fake_pdf)
    local_id = f"local:{result.cache_key[:12]}"
    formats = get_formats(cache_root, local_id)
    assert formats["source_type"] == "local"
    assert "markdown" in formats
    assert "pdf" in formats
