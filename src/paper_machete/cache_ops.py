"""Cache listing, status, retention, and multi-format output.

Listing scans `papers/*/meta.json` sidecars; status reports formats,
extractor currency, and disk size; pruning is opt-in and always keeps
markdown; multi-format output serves cache contents without network.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from paper_machete.cache_read import read_meta
from paper_machete.fetch import EXTRACTOR_VERSION
from paper_machete.ids import paper_dir
from paper_machete.limits import DEFAULT_MAX_CHARS, MAX_ERROR_SUGGESTIONS


def write_text_atomic(path: Path, text: str) -> None:
    """Write `text` to `path` atomically via a temp file + `os.replace`.

    A crash mid-write leaves the previous content intact instead of a
    truncated file. `os.replace` is atomic on both POSIX and Windows.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


@dataclass
class CacheEntry:
    id: str
    path: Path
    meta: dict

    @property
    def title(self) -> str | None:
        return self.meta.get("title")

    @property
    def arxiv_version(self) -> int | None:
        return self.meta.get("arxiv_version")

    @property
    def source_format(self) -> str | None:
        return self.meta.get("source_format")

    @property
    def extractor_current(self) -> bool:
        stored = self.meta.get("extractor_version")
        return stored is not None and str(stored) == str(EXTRACTOR_VERSION)

    def disk_size(self) -> int:
        return sum(f.stat().st_size for f in self.path.rglob("*") if f.is_file())

    def artifacts(self) -> dict[str, bool]:
        return {
            "paper.md": (self.path / "paper.md").exists(),
            "source.tar.gz": (self.path / "source.tar.gz").exists(),
            "src/": (self.path / "src").is_dir(),
            "paper.pdf": (self.path / "paper.pdf").exists(),
        }


def list_cache(cache_root: Path) -> list[CacheEntry]:
    """List cached papers from `meta.json` sidecars."""
    papers_dir = cache_root / "papers"
    if not papers_dir.is_dir():
        return []
    entries: list[CacheEntry] = []
    for child in sorted(papers_dir.iterdir()):
        meta_path = child / "meta.json"
        if child.is_dir() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            entries.append(CacheEntry(id=meta.get("id", child.name), path=child, meta=meta))
    return entries


def prune_sources(
    cache_root: Path, older_than_days: float | None = None, dry_run: bool = False
) -> list[str]:
    """Drop `source.tar.gz` and `src/` while keeping markdown.

    When `older_than_days` is given, only entries whose `meta.json` mtime is
    older than that are pruned. With `dry_run`, report what would be pruned
    without deleting anything. Returns the pruned (or, in dry-run mode,
    would-be-pruned) paper IDs.
    """
    pruned: list[str] = []
    cutoff = time.time() - older_than_days * 86400 if older_than_days is not None else None
    for entry in list_cache(cache_root):
        if cutoff is not None:
            # Use meta.json's mtime: the directory's mtime changes whenever
            # any file inside it is added or removed, which would make an old
            # entry look fresh after a later write.
            meta_mtime = (entry.path / "meta.json").stat().st_mtime
            if meta_mtime >= cutoff:
                continue
        tar = entry.path / "source.tar.gz"
        src = entry.path / "src"
        if not (tar.exists() or src.is_dir()):
            continue
        if dry_run:
            pruned.append(entry.id)
            continue
        removed = False
        if tar.exists():
            tar.unlink()
            removed = True
        if src.is_dir():
            shutil.rmtree(src)
            removed = True
        if removed:
            pruned.append(entry.id)
    return pruned


def get_formats(cache_root: Path, raw_id: str) -> dict:
    """Report available formats and sizes for a cached paper.

    Served from cache; no network. Large binaries are reported as path plus
    size rather than inline bytes; `path` is relative to the cache root so
    the report does not leak machine-specific absolute paths. Local PDF
    entries (`local:<hash>` IDs) are resolved from the local cache tree.
    """
    from paper_machete.ids import normalize_id

    if raw_id.strip().startswith("local:"):
        dest = _find_local_dir(cache_root, raw_id.strip())
        meta = read_meta(dest)
        formats: dict = {"id": raw_id.strip(), "source_type": "local"}
        paper_md = dest / "paper.md"
        if paper_md.exists():
            formats["markdown"] = {
                "path": str(paper_md.relative_to(cache_root)),
                "size": paper_md.stat().st_size,
            }
        pdf = dest / "paper.pdf"
        if pdf.exists():
            formats["pdf"] = {"path": str(pdf.relative_to(cache_root)), "size": pdf.stat().st_size}
        return formats

    arxiv_id = normalize_id(raw_id)
    dest = paper_dir(cache_root, arxiv_id)
    if not dest.is_dir():
        raise LookupError(f"No cached paper for {raw_id}; read it first with read_paper.")

    meta = read_meta(dest)
    formats: dict = {"id": arxiv_id.bare, "source_format": meta.get("source_format")}

    paper_md = dest / "paper.md"
    if paper_md.exists():
        formats["markdown"] = {
            "path": str(paper_md.relative_to(cache_root)),
            "size": paper_md.stat().st_size,
        }
    pdf = dest / "paper.pdf"
    if pdf.exists():
        formats["pdf"] = {"path": str(pdf.relative_to(cache_root)), "size": pdf.stat().st_size}
    src = dest / "src"
    if src.is_dir():
        tex_files = sorted(str(p.relative_to(src)) for p in src.rglob("*.tex"))
        formats["latex_source"] = {"path": str(src.relative_to(cache_root)), "tex_files": tex_files}
    return formats


def _find_local_dir(cache_root: Path, local_id: str) -> Path:
    """Resolve a `local:<hash-prefix>` ID to its cache directory."""
    from paper_machete.local_pdf import LOCAL_DIR_NAME

    prefix = local_id.split(":", 1)[1]
    root = cache_root / LOCAL_DIR_NAME
    if root.is_dir():
        for bucket in sorted(root.iterdir()):
            if bucket.is_dir() and bucket.name.startswith(prefix[:2]):
                for entry in bucket.iterdir():
                    if entry.is_dir() and entry.name.startswith(prefix):
                        return entry
    raise LookupError(f"No local cache entry for {local_id}.")


def read_latex_source(cache_root: Path, raw_id: str) -> str:
    """Return concatenated LaTeX source for a cached paper, if present."""
    from paper_machete.ids import normalize_id

    arxiv_id = normalize_id(raw_id)
    dest = paper_dir(cache_root, arxiv_id)
    src = dest / "src"
    if not src.is_dir():
        raise LookupError(
            f"No LaTeX source cached for {raw_id} (source_format: "
            f"{read_meta(dest).get('source_format')})."
        )
    parts: list[str] = []
    for tex in sorted(src.rglob("*.tex")):
        parts.append(
            f"% ---- {tex.relative_to(src)} ----\n"
            + tex.read_text(encoding="utf-8", errors="replace")
        )
    if not parts:
        raise LookupError(f"No .tex files in cached source for {raw_id}.")
    return "\n\n".join(parts)


@dataclass(frozen=True)
class LatexSection:
    r"""One `\section`-family block inside a cached LaTeX source file."""

    file: str  # path relative to the paper's src/ directory
    command: str  # e.g. "section", "subsection", "section*"
    title: str
    start: int  # character offset of the command
    end: int  # character offset where the block ends (next block or EOF)


# Title group allows one level of nested braces (e.g. \section{The
# \textbf{main} result}) so common macro-wrapped titles still match.
_LATEX_SECTION_RE: re.Pattern[str] = re.compile(
    r"\\(part|chapter|section|subsection|subsubsection|paragraph)(\*?)\s*(?:\[[^\]]*\])?\{"
    r"((?:[^{}]|\{[^{}]*\})*)"
    r"\}"
)


def _latex_src_dir(cache_root: Path, raw_id: str) -> Path:
    from paper_machete.ids import normalize_id

    arxiv_id = normalize_id(raw_id)
    dest = paper_dir(cache_root, arxiv_id)
    src = dest / "src"
    if not src.is_dir():
        raise LookupError(
            f"No LaTeX source cached for {raw_id} (source_format: "
            f"{read_meta(dest).get('source_format')})."
        )
    return src


def list_latex_sections(cache_root: Path, raw_id: str) -> list[LatexSection]:
    r"""Outline of `\section`-family blocks across the cached LaTeX source."""
    src = _latex_src_dir(cache_root, raw_id)
    sections: list[LatexSection] = []
    for tex in sorted(src.rglob("*.tex")):
        text = tex.read_text(encoding="utf-8", errors="replace")
        matches = list(_LATEX_SECTION_RE.finditer(text))
        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            sections.append(
                LatexSection(
                    file=str(tex.relative_to(src)),
                    command=m.group(1) + m.group(2),
                    title=" ".join(m.group(3).split()),
                    start=m.start(),
                    end=end,
                )
            )
    return sections


def read_latex_section(
    cache_root: Path,
    raw_id: str,
    section: str,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> str:
    """Read one LaTeX section block by exact title, then substring match.

    When several files define the same title, all matching blocks are
    returned, each bounded to `max_chars`.
    """
    sections = list_latex_sections(cache_root, raw_id)
    if not sections:
        raise LookupError(f"No \\section commands found in cached LaTeX source for {raw_id}.")
    needle = section.strip().lower()
    matches = [s for s in sections if s.title.lower() == needle]
    if not matches:
        matches = [s for s in sections if needle in s.title.lower()]
    if not matches:
        available = ", ".join(s.title for s in sections[:MAX_ERROR_SUGGESTIONS])
        raise LookupError(f"No LaTeX section matching {section!r}. Sections: {available}")
    src = _latex_src_dir(cache_root, raw_id)
    parts: list[str] = []
    for s in matches:
        text = (src / s.file).read_text(encoding="utf-8", errors="replace")[s.start : s.end]
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n\n% [... truncated at {max_chars} chars of {len(text)}]"
        parts.append(f"% ---- {s.file} [{s.command}: {s.title}] ----\n{text}")
    return "\n\n".join(parts)
