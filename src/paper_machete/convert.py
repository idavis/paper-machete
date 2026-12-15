"""Conversion cascade: LaTeX→pandoc (optional `pandoc` extra), arXiv HTML,
pymupdf4llm, plus an opt-in high-fidelity docling tier for PDFs
(`hifidelity` extra).

Produces markdown with verbatim LaTeX math and YAML front matter.
Tiers fall through gracefully with recorded warnings.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from paper_machete.arxiv_client import PaperRecord
from paper_machete.fetch import EXTRACTOR_VERSION, SourceFormat

# Common main-file names get a heuristic bonus.
_COMMON_MAIN_NAMES: set[str] = {"main.tex", "paper.tex", "ms.tex", "manuscript.tex", "arxiv.tex"}

_INLINE_MATH_RE: re.Pattern[str] = re.compile(r"\$`(.*?)`\$", re.S)
_DISPLAY_MATH_RE: re.Pattern[str] = re.compile(r"``` math\n(.*?)\n```", re.S)
# pandoc's LaTeX parser rejects `\ensuremath` followed by an unbraced token
# (e.g. `\newcommand{\external}{\ensuremath\Omega\xspace}`); brace it instead.
_ENSUREMATH_RE: re.Pattern[str] = re.compile(r"\\ensuremath(?![a-zA-Z{}])(\s*)(\\[a-zA-Z]+)")


@dataclass
class ConversionResult:
    """Outcome of converting a fetched paper to markdown."""

    markdown: str
    tier: str  # "latex" | "html" | "pdf"
    warnings: list[str] = field(default_factory=list)


def build_front_matter(record: PaperRecord | None, arxiv_id: str) -> str:
    """YAML front matter with title, authors, abstract, categories, id, date."""
    lines = ["---"]
    if record is not None:
        lines.append(f"title: {_yaml_str(record.title)}")
        lines.append(f"authors: [{', '.join(_yaml_str(a) for a in record.authors)}]")
        lines.append(f"abstract: {_yaml_str(record.abstract)}")
        lines.append(f"categories: [{', '.join(record.categories)}]")
        lines.append(f"arxiv_id: {arxiv_id}")
        lines.append(f"published: {record.published}")
    else:
        lines.append(f"arxiv_id: {arxiv_id}")
    lines.append("---")
    return "\n".join(lines)


def _yaml_str(value: str | None) -> str:
    if value is None:
        return '""'
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def find_main_tex(src_dir: Path) -> Path | None:
    """Detect the LaTeX main file.

    `00README.json` `usage:"toplevel"` is the best-effort first signal;
    otherwise score candidates: `\\documentclass` +100, `\\begin{document}`
    +50, common name +20, length tiebreak.
    """
    readme = src_dir / "00README.json"
    if readme.exists():
        try:
            data = json.loads(readme.read_text(encoding="utf-8"))
            toplevel = data.get("toplevel") or data.get("usage", {}).get("toplevel")
            if isinstance(toplevel, str):
                candidate = src_dir / toplevel
                if candidate.suffix == ".tex" and candidate.exists():
                    return candidate
        except (json.JSONDecodeError, AttributeError):
            pass  # best-effort only

    candidates = sorted(src_dir.rglob("*.tex"))
    if not candidates:
        return None

    def score(path: Path) -> tuple[int, int, str]:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return (0, 0, path.name)
        s = 0
        if "\\documentclass" in text:
            s += 100
        if "\\begin{document}" in text:
            s += 50
        if path.name in _COMMON_MAIN_NAMES:
            s += 20
        return (s, len(text), path.name)

    return max(candidates, key=score)


def _normalize_math(markdown: str) -> str:
    """Restore verbatim LaTeX math from pandoc gfm output."""
    markdown = _INLINE_MATH_RE.sub(r"$\1$", markdown)
    markdown = _DISPLAY_MATH_RE.sub(lambda m: "$$\n" + m.group(1) + "\n$$", markdown)
    return markdown


# pandoc's --extract-media writes image references as absolute paths under
# the extraction directory (e.g. /home/user/.cache/paper-machete/papers/ID/
# src/img/file.pdf). The cache is not relocatable and the absolute path is
# machine-specific, so rewrite them to paths relative to the source tree.
# The separator class covers both / and \ so Windows paths (backslashes)
# match too.
_MEDIA_PATH_RE = re.compile(r"""([^\s"'(=)]*[/\\]src[/\\]img[/\\][^\s"')]+)""")


def _rewrite_media_paths(markdown: str, src_dir: Path) -> str:
    """Make pandoc's extracted-media references relative to the source tree."""
    prefix = str(src_dir.resolve()) + os.sep

    def replace(match: re.Match[str]) -> str:
        path = match.group(1)
        if path.startswith(prefix):
            return path[len(prefix) :]
        return path

    return _MEDIA_PATH_RE.sub(replace, markdown)


def _prepare_tex_for_pandoc(main: Path) -> str:
    """Read the main .tex and inline `\\input`/`\\include` files (recursively).

    pandoc resolves `\\input{}` relative to the process cwd, not the source
    directory, so multi-file LaTeX projects silently convert to a stub when
    the server runs from elsewhere. Inlining the includes removes that
    dependency. Also braces unbraced `\\ensuremath` tokens, which pandoc's
    LaTeX parser rejects outright.
    """
    main_text = main.read_text(encoding="utf-8", errors="replace")
    seen: set[Path] = {main.resolve()}

    def inline(text: str, base: Path, depth: int) -> str:
        if depth > 10:
            return text
        pattern = re.compile(r"\\(input|include)\{([^}]+)\}")

        def replace(match: re.Match[str]) -> str:
            name = match.group(2)
            if name.lower().endswith(".bib"):
                # Inlined .bib content is not valid LaTeX; drop it and let
                # pandoc's citeproc handle citations from the file instead.
                return ""
            candidate = base / (name if name.endswith(".tex") else name + ".tex")
            resolved = candidate.resolve()
            if resolved in seen or not resolved.is_file():
                return match.group(0)  # leave unresolved; pandoc will warn
            seen.add(resolved)
            inner = candidate.read_text(encoding="utf-8", errors="replace")
            inner = inline(inner, candidate.parent, depth + 1)
            return "\n" + inner + "\n"

        return pattern.sub(replace, text)

    prepared = inline(main_text, main.parent, 0)
    return _ENSUREMATH_RE.sub(r"\\ensuremath{\1\2}", prepared)


# pandoc can spin indefinitely on pathological LaTeX (observed on arXiv
# 2504.21458); bound the conversion so the cascade can fall through.
PANDOC_TIMEOUT_SECONDS: int = 120


def _run_pandoc(prepared: str, extra_args: list[str]) -> str:
    """Run the bundled pandoc binary with a hard timeout.

    pypandoc's `convert_text` has no timeout support, so invoke the binary it
    ships directly. Returns stdout markdown; raises ConversionError on a
    non-zero exit, timeout, or missing binary.
    """
    import subprocess

    try:
        import pypandoc
    except ImportError as exc:
        raise ConversionError(
            "pandoc tier unavailable: install the optional extra "
            "`pip install 'paper-machete[pandoc]'`"
        ) from exc

    pandoc_bin = pypandoc.get_pandoc_path()
    cmd = [pandoc_bin, "--from=latex", "--to=gfm", *extra_args]
    try:
        proc = subprocess.run(
            cmd,
            input=prepared.encode("utf-8"),
            capture_output=True,
            timeout=PANDOC_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ConversionError(f"pandoc timed out after {PANDOC_TIMEOUT_SECONDS}s") from exc
    except OSError as exc:
        raise ConversionError(f"could not run pandoc: {exc}") from exc
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ConversionError(f"pandoc exited {proc.returncode}: {stderr[:500]}")
    return proc.stdout.decode("utf-8", errors="replace")


def find_compiled_pdf(src_dir: Path) -> Path | None:
    """Find a compiled paper PDF shipped inside a LaTeX source tree.

    Some arXiv submissions include the compiled paper alongside the sources.
    Figure PDFs are usually smaller and referenced by `\\includegraphics`;
    prefer the largest PDF that is not referenced as a figure. Returns None
    when no unreferenced PDF exists - a tree of only figure PDFs does not
    contain the compiled paper, and converting a figure would be wrong.
    """
    pdfs = sorted(src_dir.rglob("*.pdf"))
    if not pdfs:
        return None
    referenced: set[str] = set()
    for tex in src_dir.rglob("*.tex"):
        try:
            text = tex.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for match in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
            referenced.add(Path(match.group(1)).name.lower())
    candidates = [p for p in pdfs if p.name.lower() not in referenced]
    # A file can vanish (or be a broken symlink) between rglob and stat.
    sized = []
    for p in candidates:
        try:
            sized.append((p.stat().st_size, p))
        except OSError:
            continue
    return max(sized)[1] if sized else None


def convert_latex(src_dir: Path) -> ConversionResult:
    """Tier 1: pandoc LaTeX→GFM from the extraction root."""
    main = find_main_tex(src_dir)
    if main is None:
        raise ConversionError("no .tex file found in source tree")

    bib = next(iter(sorted(src_dir.rglob("*.bib"))), None)
    extra_args = [
        f"--resource-path={src_dir}",
        f"--extract-media={src_dir}",
    ]
    if bib is not None:
        extra_args += ["--citeproc", f"--bibliography={bib}"]

    prepared = _prepare_tex_for_pandoc(main)
    markdown = _run_pandoc(prepared, extra_args)

    # Sanity check: a large source tree that converts to a stub means pandoc
    # silently dropped content (e.g. unresolved includes). Fail the tier so
    # the cascade falls through instead of caching truncated output.
    if (
        len(main.read_text(encoding="utf-8", errors="replace")) > 2000
        and len(markdown.strip()) < 200
    ):
        raise ConversionError(
            f"latex tier produced suspiciously small output "
            f"({len(markdown.strip())} chars from {main.name})"
        )

    return ConversionResult(
        markdown=_rewrite_media_paths(_normalize_math(markdown), src_dir),
        tier="latex",
    )


class ConversionError(Exception):
    """Raised when a conversion tier fails and should fall through."""


def convert_html(html_text: str) -> ConversionResult:
    """Tier 2: arXiv HTML with MathML `alttext` math recovery."""
    from html.parser import HTMLParser

    class ArticleExtractor(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.in_article: int = 0
            self.parts: list[str] = []
            self.skip: int = 0

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            attrs_map: dict[str, str | None] = dict(attrs)
            if tag == "article":
                self.in_article += 1
            if self.in_article and tag in ("script", "style", "nav", "header", "footer"):
                self.skip += 1
            if self.in_article and tag == "math":
                alttext: str | None = attrs_map.get("alttext")
                if alttext:
                    self.parts.append(f"${alttext}$")
                    self.skip += 1  # skip MathML internals

        def handle_endtag(self, tag: str) -> None:
            if tag == "article":
                self.in_article -= 1
            if self.in_article and tag in ("script", "style", "nav", "header", "footer"):
                self.skip = max(0, self.skip - 1)
            if self.in_article and tag == "math":
                self.skip = max(0, self.skip - 1)
            if self.in_article and tag in ("p", "div", "section", "h1", "h2", "h3", "h4", "li"):
                self.parts.append("\n")

        def handle_data(self, data: str) -> None:
            if self.in_article and not self.skip:
                self.parts.append(data)

    parser = ArticleExtractor()
    parser.feed(html_text)
    text = "".join(parser.parts).strip()
    if not text:
        raise ConversionError("HTML tier produced no content")
    # Collapse excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return ConversionResult(markdown=text, tier="html")


def convert_pdf(pdf_path: Path) -> ConversionResult:
    """Tier 3: pymupdf4llm on the PDF already in hand."""
    import pymupdf4llm

    try:
        # pymupdf4llm prints parser diagnostics to stdout by default; an MCP
        # stdio server must keep stdout for protocol frames only, so route
        # them to stderr (pymupdf honors PYMUPDF_MESSAGE).
        with contextlib.redirect_stdout(sys.stderr):
            markdown = str(pymupdf4llm.to_markdown(str(pdf_path)))
    except Exception as exc:  # pymupdf raises various types
        raise ConversionError(f"pymupdf4llm conversion failed: {exc}") from exc
    return ConversionResult(markdown=markdown, tier="pdf")


HIFIDELITY_ENV: str = "PAPER_MACHETE_HIFIDELITY"


def hifidelity_enabled() -> bool:
    """Whether the opt-in docling tier is enabled via `PAPER_MACHETE_HIFIDELITY`.

    Truthy values: `1`, `true`, `yes`, `on` (case-insensitive). Docling model
    weights are cached per docling's own `DOCLING_ARTIFACTS_PATH` /
    `DOCLING_CACHE_DIR` environment variables.
    """
    return os.environ.get(HIFIDELITY_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def convert_docling(pdf_path: Path) -> ConversionResult:
    """Opt-in high-fidelity tier: docling PDF→markdown (`hifidelity` extra).

    Requires `pip install 'paper-machete[hifidelity]'`; the ImportError is
    surfaced as a ConversionError so the cascade falls through.
    """
    try:
        from docling.document_converter import DocumentConverter
    except ImportError as exc:
        raise ConversionError(
            "docling is not installed; enable the high-fidelity tier with "
            "pip install 'paper-machete[hifidelity]'"
        ) from exc

    try:
        converter = DocumentConverter()
        result = converter.convert(str(pdf_path))
        markdown = result.document.export_to_markdown()
    except Exception as exc:  # docling raises various types
        raise ConversionError(f"docling conversion failed: {exc}") from exc
    if not markdown.strip():
        raise ConversionError("docling tier produced no content")
    return ConversionResult(markdown=markdown, tier="docling-pdf")


def convert_paper(
    cache_path: Path,
    record: PaperRecord | None,
    arxiv_id: str,
    fetch_html: Callable[[str], str | None] | None = None,
    fetch_pdf: Callable[[str, Path], Path] | None = None,
    hifidelity: bool | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> ConversionResult:
    """Run the cascade for a fetched paper and return the conversion result.

    `fetch_html` is an optional callable `(arxiv_id) -> str | None` used by
    the HTML tier; when absent the tier is skipped. `fetch_pdf` is an optional
    callable `(arxiv_id, cache_path) -> Path` that downloads the official
    arXiv PDF build; it is the last resort for LaTeX sources whose tex fails
    to parse and when no compiled PDF ships in the source tree. `hifidelity`
    opts into the docling tier for PDF-format papers (before HTML, which
    preserves verbatim math); when None it defaults to the
    `PAPER_MACHETE_HIFIDELITY` env var. `on_stage` is an optional callback
    invoked with a short label each time the cascade enters a new stage
    (fetch, convert, tier fallbacks); callers use it for progress reporting.
    """
    if hifidelity is None:
        hifidelity = hifidelity_enabled()
    stage = on_stage if on_stage is not None else (lambda _label: None)
    meta_path = cache_path / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    source_format = meta.get("source_format", SourceFormat.UNKNOWN)
    warnings: list[str] = []
    result: ConversionResult | None = None

    if source_format in (SourceFormat.LATEX, SourceFormat.SINGLE_TEX):
        stage("converting LaTeX source")
        try:
            result = convert_latex(cache_path / "src")
        except ConversionError as exc:
            warnings.append(f"latex tier failed: {exc}")
            if fetch_html is not None:
                stage("falling back to arXiv HTML")
                try:
                    html = fetch_html(arxiv_id)
                    if html:
                        result = convert_html(html)
                    else:
                        warnings.append("html tier unavailable (no content)")
                except ConversionError as exc2:
                    warnings.append(f"html tier failed: {exc2}")
            if result is None:
                # LaTeX sources sometimes ship the compiled paper PDF; use it
                # as a last resort before giving up entirely.
                compiled = find_compiled_pdf(cache_path / "src")
                if compiled is not None:
                    try:
                        result = convert_pdf(compiled)
                        warnings.append(
                            f"fell back to compiled PDF in source tree: {compiled.name}"
                        )
                    except ConversionError as exc3:
                        warnings.append(f"compiled-pdf tier failed: {exc3}")
            if result is None and fetch_pdf is not None:
                # Last resort: download the official /pdf build, which is
                # compiled by arXiv and always parses.
                stage("falling back to downloaded arXiv PDF")
                try:
                    pdf_path = fetch_pdf(arxiv_id, cache_path)
                    result = convert_pdf(pdf_path)
                    warnings.append("fell back to downloaded arXiv PDF")
                except ConversionError as exc4:
                    warnings.append(f"downloaded-pdf tier failed: {exc4}")
    elif source_format == SourceFormat.PDF:
        pdf_path = cache_path / "paper.pdf"
        if hifidelity:
            stage("converting PDF with docling (high-fidelity)")
            try:
                result = convert_docling(pdf_path)
            except ConversionError as exc:
                warnings.append(f"docling tier failed: {exc}")
        if result is None and fetch_html is not None:
            stage("converting arXiv HTML")
            try:
                html = fetch_html(arxiv_id)
                if html:
                    result = convert_html(html)
            except ConversionError as exc:
                warnings.append(f"html tier failed: {exc}")
        if result is None:
            stage("converting PDF")
            result = convert_pdf(pdf_path)

    if result is None:
        raise ConversionError(f"all conversion tiers failed for {arxiv_id}; warnings: {warnings}")

    result.warnings = warnings
    result.markdown = build_front_matter(record, arxiv_id) + "\n\n" + result.markdown
    return result


def write_paper_md(cache_path: Path, result: ConversionResult) -> None:
    """Persist `paper.md` and record conversion metadata in `meta.json`."""
    (cache_path / "paper.md").write_text(result.markdown, encoding="utf-8")
    meta_path = cache_path / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta["extractor_version"] = EXTRACTOR_VERSION
    meta["conversion_tier"] = result.tier
    meta["conversion_warnings"] = result.warnings
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
