"""Tests for cache listing/status/prune and multi-format output."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from paper_machete.cache_ops import (
    get_formats,
    list_cache,
    list_latex_sections,
    prune_sources,
    read_latex_section,
    read_latex_source,
    write_text_atomic,
)
from paper_machete.fetch import EXTRACTOR_VERSION, SourceFormat
from paper_machete.ids import normalize_id, paper_dir


def make_entry(
    cache_root: Path,
    arxiv_id: str = "2611.33214",
    version: int = 1,
    source_format: str = SourceFormat.LATEX,
    extractor: str = EXTRACTOR_VERSION,
    with_src: bool = True,
    with_pdf: bool = False,
) -> Path:
    dest = paper_dir(cache_root, normalize_id(arxiv_id))
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "paper.md").write_text("# Paper\n\nBody.")
    (dest / "meta.json").write_text(
        json.dumps(
            {
                "id": arxiv_id,
                "arxiv_version": version,
                "extractor_version": extractor,
                "source_format": source_format,
                "title": "Test Paper",
            }
        )
    )
    if with_src:
        (dest / "source.tar.gz").write_bytes(b"\x1f\x8b" + b"0" * 100)
        src = dest / "src"
        src.mkdir()
        (src / "main.tex").write_text(
            "\\documentclass{article}\n"
            "\\begin{document}\n"
            "\\section{Introduction}\nIntro body.\n"
            "\\subsection{Scope}\nScope body.\n"
            "\\section*{Acknowledgments}\nThanks.\n"
            "\\section{Methods}\nMethod body.\n"
            "\\end{document}\n"
        )
    if with_pdf:
        (dest / "paper.pdf").write_bytes(b"%PDF-1.4" + b"0" * 200)
    return dest


class TestListCache:
    def test_empty_cache(self, tmp_path) -> None:
        assert list_cache(tmp_path) == []

    def test_lists_entries_with_meta(self, tmp_path) -> None:
        make_entry(tmp_path)
        make_entry(
            tmp_path,
            arxiv_id="math.GT/0309136",
            source_format=SourceFormat.PDF,
            with_src=False,
            with_pdf=True,
        )
        entries = list_cache(tmp_path)
        assert len(entries) == 2
        ids = {e.id for e in entries}
        assert ids == {"2611.33214", "math.GT/0309136"}

    def test_status_fields(self, tmp_path) -> None:
        make_entry(tmp_path)
        entry = list_cache(tmp_path)[0]
        assert entry.title == "Test Paper"
        assert entry.source_format == SourceFormat.LATEX
        assert entry.extractor_current
        assert entry.disk_size() > 0
        assert entry.artifacts() == {
            "paper.md": True,
            "source.tar.gz": True,
            "src/": True,
            "paper.pdf": False,
        }

    def test_stale_extractor_flagged(self, tmp_path) -> None:
        make_entry(tmp_path, extractor="0")
        entry = list_cache(tmp_path)[0]
        assert not entry.extractor_current

    def test_corrupt_meta_skipped(self, tmp_path) -> None:
        dest = paper_dir(tmp_path, normalize_id("2611.33214"))
        dest.mkdir(parents=True)
        (dest / "meta.json").write_text("{not json")
        assert list_cache(tmp_path) == []


class TestPrune:
    def test_prune_keeps_markdown(self, tmp_path) -> None:
        dest = make_entry(tmp_path)
        pruned = prune_sources(tmp_path)
        assert pruned == ["2611.33214"]
        assert (dest / "paper.md").exists()
        assert (dest / "meta.json").exists()
        assert not (dest / "source.tar.gz").exists()
        assert not (dest / "src").exists()

    def test_prune_age_filter(self, tmp_path) -> None:
        dest = make_entry(tmp_path)
        # Entry is fresh; a 30-day filter must not prune it.
        assert prune_sources(tmp_path, older_than_days=30) == []
        # Age the entry's meta.json beyond the cutoff (prune keys off the
        # metadata file's mtime, not the directory's).
        old = time.time() - 40 * 86400
        import os

        os.utime(dest / "meta.json", (old, old))
        assert prune_sources(tmp_path, older_than_days=30) == ["2611.33214"]
        assert (dest / "paper.md").exists()

    def test_prune_dry_run_deletes_nothing(self, tmp_path) -> None:
        dest = make_entry(tmp_path)
        # Dry run reports the entry but leaves the sources on disk.
        assert prune_sources(tmp_path, dry_run=True) == ["2611.33214"]
        assert (dest / "source.tar.gz").exists()
        assert (dest / "src").is_dir()
        # The real run then prunes it.
        assert prune_sources(tmp_path) == ["2611.33214"]
        assert not (dest / "source.tar.gz").exists()


class TestFormats:
    def test_latex_entry_formats(self, tmp_path) -> None:
        make_entry(tmp_path)
        formats = get_formats(tmp_path, "2611.33214")
        assert "markdown" in formats
        assert "latex_source" in formats
        assert formats["latex_source"]["tex_files"] == ["main.tex"]
        assert "pdf" not in formats

    def test_pdf_entry_formats(self, tmp_path) -> None:
        make_entry(tmp_path, source_format=SourceFormat.PDF, with_src=False, with_pdf=True)
        formats = get_formats(tmp_path, "2611.33214")
        assert "pdf" in formats
        assert formats["pdf"]["size"] > 0
        assert "latex_source" not in formats

    def test_uncached_raises(self, tmp_path) -> None:
        with pytest.raises(LookupError):
            get_formats(tmp_path, "2611.33214")

    def test_read_latex_source(self, tmp_path) -> None:
        make_entry(tmp_path)
        text = read_latex_source(tmp_path, "2611.33214")
        assert "\\documentclass" in text
        assert "main.tex" in text

    def test_read_latex_source_missing(self, tmp_path) -> None:
        make_entry(tmp_path, source_format=SourceFormat.PDF, with_src=False, with_pdf=True)
        with pytest.raises(LookupError, match="No LaTeX source"):
            read_latex_source(tmp_path, "2611.33214")


class TestLatexSections:
    def test_list_latex_sections(self, tmp_path) -> None:
        make_entry(tmp_path)
        sections = list_latex_sections(tmp_path, "2611.33214")
        assert [(s.command, s.title) for s in sections] == [
            ("section", "Introduction"),
            ("subsection", "Scope"),
            ("section*", "Acknowledgments"),
            ("section", "Methods"),
        ]
        assert all(s.file == "main.tex" for s in sections)
        # Blocks are contiguous and ordered.
        for prev, nxt in zip(sections, sections[1:]):
            assert prev.end == nxt.start

    def test_list_latex_sections_missing_source(self, tmp_path) -> None:
        make_entry(tmp_path, source_format=SourceFormat.PDF, with_src=False, with_pdf=True)
        with pytest.raises(LookupError, match="No LaTeX source"):
            list_latex_sections(tmp_path, "2611.33214")

    def test_read_latex_section_exact_and_substring(self, tmp_path) -> None:
        make_entry(tmp_path)
        text = read_latex_section(tmp_path, "2611.33214", "Introduction")
        assert "Intro body." in text
        assert "Scope body." not in text
        assert "[section: Introduction]" in text

        text = read_latex_section(tmp_path, "2611.33214", "meth")
        assert "Method body." in text

    def test_read_latex_section_unknown_raises(self, tmp_path) -> None:
        make_entry(tmp_path)
        with pytest.raises(LookupError, match="No LaTeX section"):
            read_latex_section(tmp_path, "2611.33214", "Nope")

    def test_read_latex_section_bounded(self, tmp_path) -> None:
        make_entry(tmp_path)
        text = read_latex_section(tmp_path, "2611.33214", "Introduction", max_chars=5)
        assert "truncated" in text


class TestWriteTextAtomic:
    def test_writes_content_and_no_temp_left(self, tmp_path) -> None:
        target = tmp_path / "sub" / "state.json"
        write_text_atomic(target, '{"a": 1}')
        assert target.read_text(encoding="utf-8") == '{"a": 1}'
        assert list(tmp_path.glob("sub/*")) == [target]

    def test_overwrites_previous_content(self, tmp_path) -> None:
        target = tmp_path / "state.json"
        write_text_atomic(target, "old")
        write_text_atomic(target, "new")
        assert target.read_text(encoding="utf-8") == "new"
