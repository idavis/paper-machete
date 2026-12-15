"""Tests for the 3-tier conversion cascade."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from paper_machete.arxiv_client import PaperRecord
from paper_machete.convert import (
    ConversionError,
    _rewrite_media_paths,
    build_front_matter,
    convert_docling,
    convert_html,
    convert_latex,
    convert_paper,
    convert_pdf,
    find_compiled_pdf,
    find_main_tex,
    hifidelity_enabled,
    write_paper_md,
)
from paper_machete.fetch import EXTRACTOR_VERSION, SourceFormat

LATEX_SOURCE = r"""
\documentclass{article}
\usepackage{amsmath}
\title{Test Paper}
\begin{document}
\section{Intro}
Inline math $x^2$ and display:
\[ y = mx + b \]
\end{document}
"""

HTML_PAGE = """
<html><body>
<nav>skip me</nav>
<article>
<h1>Test Paper</h1>
<p>Some text with math <math alttext="x^2">ignored</math> inline.</p>
<p>Second paragraph.</p>
</article>
<footer>skip</footer>
</body></html>
"""


def make_record() -> PaperRecord:
    return PaperRecord(
        id="2611.33214v1",
        title="Test Paper",
        authors=["Alice Author", "Bob Builder"],
        abstract="An abstract.",
        categories=["hep-th", "gr-qc"],
        comment=None,
        journal_ref=None,
        doi=None,
        published="2026-11-18T00:00:00Z",
        updated="2026-11-20T10:00:00Z",
        primary_category="hep-th",
        links={},
    )


def make_latex_tree(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    src.mkdir()
    (src / "main.tex").write_text(LATEX_SOURCE)
    return tmp_path


class TestFrontMatter:
    def test_shape(self) -> None:
        fm = build_front_matter(make_record(), "2611.33214")
        assert fm.startswith("---")
        assert 'title: "Test Paper"' in fm
        assert "arxiv_id: 2611.33214" in fm
        assert "published: 2026-11-18T00:00:00Z" in fm
        assert fm.endswith("---")

    def test_no_record(self) -> None:
        fm = build_front_matter(None, "2611.33214")
        assert "arxiv_id: 2611.33214" in fm


class TestMainFileDetection:
    def test_documentclass_wins(self, tmp_path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        (src / "other.tex").write_text("\\input{main}")
        (src / "main.tex").write_text(LATEX_SOURCE)
        main = find_main_tex(src)
        assert main is not None and main.name == "main.tex"

    def test_readme_toplevel(self, tmp_path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        (src / "a.tex").write_text(LATEX_SOURCE)
        (src / "b.tex").write_text("\\documentclass{article}\\begin{document}x\\end{document}")
        (src / "00README.json").write_text(json.dumps({"toplevel": "b.tex"}))
        main = find_main_tex(src)
        assert main is not None and main.name == "b.tex"

    def test_no_tex(self, tmp_path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        assert find_main_tex(src) is None


class TestLatexTier:
    def test_conversion_preserves_math(self, tmp_path) -> None:
        pytest.importorskip("pypandoc", reason="pandoc extra not installed")
        cache = make_latex_tree(tmp_path)
        result = convert_latex(cache / "src")
        assert result.tier == "latex"
        # Verbatim LaTeX math preserved.
        assert "$x^2$" in result.markdown
        assert "$$" in result.markdown
        assert "y = mx + b" in result.markdown

    def test_missing_tex_raises(self, tmp_path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        with pytest.raises(ConversionError):
            convert_latex(src)

    def test_media_paths_are_rewritten_relative(self, tmp_path) -> None:
        # Regression: pandoc's --extract-media emits absolute paths under the
        # extraction directory; the cache is not relocatable and the absolute
        # path is machine-specific, so they must become src-tree-relative.
        src = tmp_path / "src"
        src.mkdir()
        # Join with os.sep: on Windows the resolved path uses backslashes,
        # which is also what pandoc emits there.
        absolute = str(src.resolve()) + os.sep + "img" + os.sep + "fig.pdf"
        markdown = (
            f'<img src="{absolute}" />\n'
            '<img src="/home/user/.cache/paper-machete/papers/2611.33214/src/img/other.pdf" />\n'
            '<img src="other/place/img/keep.png" />\n'
        )
        result = _rewrite_media_paths(markdown, src)
        expected = os.path.join("img", "fig.pdf")
        assert f'src="{expected}"' in result
        # A foreign absolute path under a different src/img tree is left alone.
        assert "/home/user" in result
        # A path that is not under the source tree is left alone.
        assert "other/place/img/keep.png" in result

    def test_multi_file_inputs_inlined_from_foreign_cwd(self, tmp_path, monkeypatch) -> None:
        """Regression: pandoc resolves \\input relative to process cwd.

        A multi-file LaTeX project must convert fully even when the process
        cwd is unrelated to the source tree (the old bug silently truncated
        the output to a stub with exit code 0).
        """
        pytest.importorskip("pypandoc", reason="pandoc extra not installed")
        src = tmp_path / "src"
        src.mkdir()
        (src / "main.tex").write_text(
            "\\documentclass{article}\n"
            "\\begin{document}\n"
            "\\input{intro}\n"
            "\\input{sections/body}\n"
            "\\end{document}\n"
        )
        (src / "intro.tex").write_text("\\section{Intro}\nIntro body text here.\n")
        (src / "sections").mkdir()
        (src / "sections" / "body.tex").write_text(
            "\\section{Body}\n" + "Body paragraph content. " * 50 + "\n"
        )
        monkeypatch.chdir(tmp_path.parent)  # foreign cwd
        result = convert_latex(src)
        assert "Intro body text here." in result.markdown
        assert result.markdown.count("Body paragraph content.") == 50

    def test_unbraced_ensuremath_does_not_break_parse(self, tmp_path) -> None:
        """Regression: pandoc's LaTeX parser rejects \\ensuremath followed
        by an unbraced token (e.g. \\newcommand{\\x}{\\ensuremath\\Omega})."""
        pytest.importorskip("pypandoc", reason="pandoc extra not installed")
        src = tmp_path / "src"
        src.mkdir()
        (src / "main.tex").write_text(
            "\\documentclass{article}\n"
            "\\newcommand{\\external}{\\ensuremath\\Omega\\xspace}\n"
            "\\begin{document}\n"
            "The external state \\external is analyzed.\n"
            "\\end{document}\n"
        )
        result = convert_latex(src)
        assert "external state" in result.markdown

    def test_bibliography_input_is_dropped_not_inlined(self, tmp_path) -> None:
        """A \\input of a .bib file must not be inlined as LaTeX text."""
        pytest.importorskip("pypandoc", reason="pandoc extra not installed")
        src = tmp_path / "src"
        src.mkdir()
        (src / "main.tex").write_text(
            "\\documentclass{article}\n"
            "\\begin{document}\n"
            "Citing work~\\cite{key}.\n"
            "\\input{main.bbl}\n"
            "\\end{document}\n"
        )
        (src / "main.bbl").write_text(
            "\\begin{thebibliography}{9}\n"
            "\\bibitem{key} Some Author. A Paper. 2020.\n"
            "\\end{thebibliography}\n"
        )
        result = convert_latex(src)
        assert "Citing work" in result.markdown
        # Raw bib LaTeX must not leak into the markdown body.
        assert "\\begin{thebibliography}" not in result.markdown

    def test_bib_input_is_dropped_before_candidate_resolution(self, tmp_path) -> None:
        """Regression: a .bib \\input must be dropped even when a same-named
        .tex file exists, instead of being inlined as LaTeX text."""
        from paper_machete.convert import _prepare_tex_for_pandoc

        src = tmp_path / "src"
        src.mkdir()
        (src / "main.tex").write_text("Body text.\\input{refs.bib}\nMore body.\n")
        # A decoy refs.tex exists; the .bib branch must win and drop the input.
        (src / "refs.tex").write_text("DECOY BIB CONTENT")
        prepared = _prepare_tex_for_pandoc(src / "main.tex")
        assert "DECOY BIB CONTENT" not in prepared
        assert "Body text." in prepared
        assert "\\input{refs.bib}" not in prepared

    def test_suspiciously_small_output_raises(self, tmp_path, monkeypatch) -> None:
        """Regression: silent truncation must raise so the cascade falls
        through instead of caching a stub as success."""
        pytest.importorskip("pypandoc", reason="pandoc extra not installed")
        src = tmp_path / "src"
        src.mkdir()
        (src / "main.tex").write_text(
            "\\documentclass{article}\n\\begin{document}\n"
            + "Real content paragraph. " * 200
            + "\n\\end{document}\n"
        )
        import paper_machete.convert as convert_mod

        monkeypatch.setattr(
            convert_mod,
            "_run_pandoc",
            lambda prepared, extra_args: "stub\n",
        )
        with pytest.raises(ConversionError, match="suspiciously small"):
            convert_latex(src)

    def test_missing_pypandoc_raises_conversion_error(self, tmp_path, monkeypatch) -> None:
        """Without the optional pandoc extra the tier must fail cleanly so the
        cascade falls through instead of crashing with ImportError."""
        import builtins

        src = tmp_path / "src"
        src.mkdir()
        (src / "main.tex").write_text(LATEX_SOURCE)

        real_import = builtins.__import__

        def no_pypandoc(name: str, *args: object, **kwargs: object) -> object:
            if name == "pypandoc":
                raise ImportError("No module named 'pypandoc'")
            return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(builtins, "__import__", no_pypandoc)
        with pytest.raises(ConversionError, match="pandoc tier unavailable"):
            convert_latex(src)


class TestCompiledPdfFallback:
    def test_picks_largest_unreferenced_pdf(self, tmp_path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        (src / "main.tex").write_text(
            "\\documentclass{article}\n"
            "\\begin{document}\n"
            "\\includegraphics{figure.pdf}\n"
            "\\end{document}\n"
        )
        (src / "figure.pdf").write_bytes(b"%PDF-" + b"x" * 500)
        (src / "paper-compiled.pdf").write_bytes(b"%PDF-" + b"y" * 5000)
        found = find_compiled_pdf(src)
        assert found is not None and found.name == "paper-compiled.pdf"

    def test_figure_only_tree_returns_none(self, tmp_path) -> None:
        """A tree of only \\includegraphics-referenced PDFs has no compiled
        paper; converting a figure would be wrong."""
        src = tmp_path / "src"
        src.mkdir()
        (src / "main.tex").write_text(
            "\\documentclass{article}\n"
            "\\begin{document}\n"
            "\\includegraphics{fig-a.pdf}\n"
            "\\includegraphics{fig-b.pdf}\n"
            "\\end{document}\n"
        )
        (src / "fig-a.pdf").write_bytes(b"%PDF-" + b"a" * 100)
        (src / "fig-b.pdf").write_bytes(b"%PDF-" + b"b" * 900)
        assert find_compiled_pdf(src) is None

    def test_no_pdfs_returns_none(self, tmp_path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        (src / "main.tex").write_text(LATEX_SOURCE)
        assert find_compiled_pdf(src) is None


class TestHtmlTier:
    def test_alttext_math_recovered(self) -> None:
        result = convert_html(HTML_PAGE)
        assert result.tier == "html"
        assert "$x^2$" in result.markdown
        assert "Some text with math" in result.markdown
        assert "skip me" not in result.markdown

    def test_empty_article_raises(self) -> None:
        with pytest.raises(ConversionError):
            convert_html("<html><body></body></html>")


class TestPdfTier:
    def test_small_pdf_converts(self, tmp_path) -> None:
        import fitz

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Hello PDF world")
        pdf_path = tmp_path / "paper.pdf"
        doc.save(pdf_path)
        doc.close()

        result = convert_pdf(pdf_path)
        assert result.tier == "pdf"
        assert "Hello PDF world" in result.markdown

    def test_parser_diagnostics_stay_off_stdout(self, tmp_path, capsys) -> None:
        # An MCP stdio server must keep stdout for protocol frames only:
        # pymupdf4llm's parser diagnostics are redirected to stderr.
        import fitz

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Hello PDF world")
        pdf_path = tmp_path / "paper.pdf"
        doc.save(pdf_path)
        doc.close()

        convert_pdf(pdf_path)
        captured = capsys.readouterr()
        assert captured.out == ""


class TestHifidelityTier:
    def test_missing_docling_raises_conversion_error(self, tmp_path, monkeypatch) -> None:
        import builtins

        real_import = builtins.__import__

        def no_docling(name, *args, **kwargs):
            if name == "docling" or name.startswith("docling."):
                raise ImportError("no docling here")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", no_docling)
        with pytest.raises(ConversionError, match="hifidelity"):
            convert_docling(tmp_path / "paper.pdf")

    def test_env_flag_truthy_values(self, monkeypatch) -> None:
        for value in ("1", "true", "YES", "on"):
            monkeypatch.setenv("PAPER_MACHETE_HIFIDELITY", value)
            assert hifidelity_enabled()
        for value in ("", "0", "false", "off", "maybe"):
            monkeypatch.setenv("PAPER_MACHETE_HIFIDELITY", value)
            assert not hifidelity_enabled()
        monkeypatch.delenv("PAPER_MACHETE_HIFIDELITY", raising=False)
        assert not hifidelity_enabled()

    def test_cascade_uses_docling_before_html(self, tmp_path, monkeypatch) -> None:
        import paper_machete.convert as convert_module

        cache = tmp_path / "cache"
        cache.mkdir()
        (cache / "paper.pdf").write_bytes(b"%PDF-1.7 fake")
        (cache / "meta.json").write_text(
            json.dumps({"source_format": SourceFormat.PDF, "id": "2611.33214"})
        )

        calls: list[str] = []

        def fake_docling(pdf_path):
            calls.append("docling")
            return convert_module.ConversionResult(markdown="# Hi fidelity", tier="docling-pdf")

        monkeypatch.setattr(convert_module, "convert_docling", fake_docling)
        result = convert_paper(
            cache,
            make_record(),
            "2611.33214",
            fetch_html=lambda aid: calls.append("html") or HTML_PAGE,
            hifidelity=True,
        )
        assert result.tier == "docling-pdf"
        assert calls == ["docling"]  # HTML tier never ran

    def test_cascade_falls_through_docling_failure(self, tmp_path, monkeypatch) -> None:
        import paper_machete.convert as convert_module

        cache = tmp_path / "cache"
        cache.mkdir()
        import fitz

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "PDF fallback text")
        doc.save(cache / "paper.pdf")
        doc.close()
        (cache / "meta.json").write_text(
            json.dumps({"source_format": SourceFormat.PDF, "id": "2611.33214"})
        )

        def failing_docling(pdf_path):
            raise convert_module.ConversionError("docling exploded")

        monkeypatch.setattr(convert_module, "convert_docling", failing_docling)
        result = convert_paper(
            cache,
            make_record(),
            "2611.33214",
            fetch_html=lambda aid: None,  # no HTML -> pymupdf4llm tier
            hifidelity=True,
        )
        assert result.tier == "pdf"
        assert any("docling tier failed" in w for w in result.warnings)

    def test_cascade_skips_docling_when_disabled(self, tmp_path, monkeypatch) -> None:
        import paper_machete.convert as convert_module

        cache = tmp_path / "cache"
        cache.mkdir()
        (cache / "paper.pdf").write_bytes(b"%PDF-1.7 fake")
        (cache / "meta.json").write_text(
            json.dumps({"source_format": SourceFormat.PDF, "id": "2611.33214"})
        )
        monkeypatch.delenv("PAPER_MACHETE_HIFIDELITY", raising=False)

        def exploding_docling(pdf_path):
            raise AssertionError("docling tier must not run when disabled")

        monkeypatch.setattr(convert_module, "convert_docling", exploding_docling)
        result = convert_paper(cache, make_record(), "2611.33214", fetch_html=lambda aid: HTML_PAGE)
        assert result.tier == "html"


class TestCascade:
    def _write_meta(self, cache: Path, source_format: str) -> None:
        (cache / "meta.json").write_text(
            json.dumps({"source_format": source_format, "id": "2611.33214"})
        )

    def test_latex_success_no_html_call(self, tmp_path) -> None:
        pytest.importorskip("pypandoc", reason="pandoc extra not installed")
        cache = make_latex_tree(tmp_path)
        self._write_meta(cache, SourceFormat.LATEX)
        called = []
        result = convert_paper(
            cache,
            make_record(),
            "2611.33214",
            fetch_html=lambda aid: called.append(aid) or "<html></html>",
        )
        assert result.tier == "latex"
        assert not called
        assert result.markdown.startswith("---")

    def test_latex_failure_falls_to_html(self, tmp_path) -> None:
        cache = tmp_path / "cache"
        (cache / "src").mkdir(parents=True)
        (cache / "src" / "broken.tex").write_text("\\documentclass")  # no \begin{document}
        self._write_meta(cache, SourceFormat.LATEX)
        result = convert_paper(
            cache,
            make_record(),
            "2611.33214",
            fetch_html=lambda aid: HTML_PAGE,
        )
        assert result.tier == "html"
        assert any("latex tier failed" in w for w in result.warnings)

    def test_latex_failure_uses_compiled_pdf_in_source_tree(self, tmp_path) -> None:
        """When latex and html tiers fail, a compiled PDF shipped in the
        source tree is converted before giving up."""
        import fitz

        cache = tmp_path / "cache"
        (cache / "src").mkdir(parents=True)
        (cache / "src" / "broken.tex").write_text("\\documentclass")  # no \begin{document}
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Compiled paper text")
        doc.save(cache / "src" / "compiled.pdf")
        doc.close()
        self._write_meta(cache, SourceFormat.LATEX)
        result = convert_paper(
            cache,
            make_record(),
            "2611.33214",
            fetch_html=lambda aid: None,
        )
        assert result.tier == "pdf"
        assert "Compiled paper text" in result.markdown
        assert any("compiled PDF in source tree" in w for w in result.warnings)

    def test_latex_failure_downloads_arxiv_pdf_last(self, tmp_path) -> None:
        """Last resort: download the official arXiv PDF build when the tex
        fails, no HTML exists, and the source tree ships no compiled PDF."""
        import fitz

        cache = tmp_path / "cache"
        (cache / "src").mkdir(parents=True)
        (cache / "src" / "broken.tex").write_text("\\documentclass")  # no \begin{document}
        self._write_meta(cache, SourceFormat.LATEX)

        def fetch_pdf(aid: str, dest_dir: Path) -> Path:
            doc = fitz.open()
            page = doc.new_page()
            page.insert_text((72, 72), "Downloaded arXiv PDF text")
            out = dest_dir / "paper.pdf"
            doc.save(out)
            doc.close()
            return out

        result = convert_paper(
            cache,
            make_record(),
            "2611.33214",
            fetch_html=lambda aid: None,
            fetch_pdf=fetch_pdf,
        )
        assert result.tier == "pdf"
        assert "Downloaded arXiv PDF text" in result.markdown
        assert any("downloaded arXiv PDF" in w for w in result.warnings)

    def test_figure_only_tree_skips_compiled_pdf_tier(self, tmp_path) -> None:
        """A source tree with only figure PDFs must not convert a figure as
        the paper; the cascade falls through to the download tier instead."""
        import fitz

        cache = tmp_path / "cache"
        (cache / "src").mkdir(parents=True)
        # Main file is large (>2000 chars) but its only content is an
        # unresolved include; the sanity check fires on the stub output while
        # figure.pdf sits unreferenced in the tree.
        (cache / "src" / "broken.tex").write_text(
            "\\documentclass{article}\n"
            "\\begin{document}\n"
            "\\input{missing-section}\n"
            "\\includegraphics{figure.pdf}\n"
            + "% filler to push the source past the sanity-check threshold\n" * 60
            + "\n\\end{document}\n"
        )
        (cache / "src" / "figure.pdf").write_bytes(b"%PDF-" + b"x" * 500)
        self._write_meta(cache, SourceFormat.LATEX)

        def fetch_pdf(aid: str, dest_dir: Path) -> Path:
            doc = fitz.open()
            page = doc.new_page()
            page.insert_text((72, 72), "Downloaded arXiv PDF text")
            out = dest_dir / "paper.pdf"
            doc.save(out)
            doc.close()
            return out

        result = convert_paper(
            cache,
            make_record(),
            "2611.33214",
            fetch_html=lambda aid: None,
            fetch_pdf=fetch_pdf,
        )
        assert "Downloaded arXiv PDF text" in result.markdown
        assert any("compiled-pdf" not in w for w in result.warnings)

    def test_pdf_only_uses_html_then_pdf(self, tmp_path) -> None:
        cache = tmp_path / "cache"
        cache.mkdir()
        import fitz

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "PDF fallback text")
        doc.save(cache / "paper.pdf")
        doc.close()
        self._write_meta(cache, SourceFormat.PDF)

        # HTML available -> html tier.
        result = convert_paper(cache, make_record(), "2611.33214", fetch_html=lambda aid: HTML_PAGE)
        assert result.tier == "html"

        # No HTML -> pdf tier.
        result = convert_paper(cache, make_record(), "2611.33214", fetch_html=lambda aid: None)
        assert result.tier == "pdf"
        assert "PDF fallback text" in result.markdown

    def test_write_paper_md_records_meta(self, tmp_path) -> None:
        pytest.importorskip("pypandoc", reason="pandoc extra not installed")
        cache = make_latex_tree(tmp_path)
        self._write_meta(cache, SourceFormat.LATEX)
        result = convert_paper(cache, make_record(), "2611.33214")
        write_paper_md(cache, result)
        assert (cache / "paper.md").exists()
        meta = json.loads((cache / "meta.json").read_text())
        assert meta["extractor_version"] == EXTRACTOR_VERSION
        assert meta["conversion_tier"] == "latex"
        assert meta["conversion_warnings"] == []
