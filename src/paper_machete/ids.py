"""Cache-path resolution and arXiv ID normalization."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from platformdirs import user_cache_dir

APP_NAME: str = "paper-machete"
CACHE_DIR_ENV: str = "PAPER_MACHETE_CACHE_DIR"

# New style: YYMM.NNNNN, optionally with an archive/class prefix (math.GT/0309136,
# cond-mat/0701234). Old style: archive/YYMMNNN (e.g. math.GT/0309136,
# cond-mat/9901001) - 4-digit YYMM + 3-5 digit sequence, no dot.
_ARCHIVE: str = r"[a-z-]+(?:\.[A-Z-Za-z-]+)?"
_NEW_ID_RE: re.Pattern[str] = re.compile(rf"^(?:({_ARCHIVE})/)?(?P<id>\d{{4}}\.\d{{4,5}})$")
_OLD_ID_RE: re.Pattern[str] = re.compile(rf"^(?P<archive>{_ARCHIVE})/(?P<id>\d{{4}}\d{{3,5}})$")
_VERSION_RE: re.Pattern[str] = re.compile(r"v(?P<version>\d+)$")


@dataclass(frozen=True)
class ArxivId:
    """A normalized arXiv identifier.

    `bare` is the canonical cache key (no version). `version` is the optional
    explicit version number, or None when the request did not specify one.
    """

    bare: str
    version: int | None

    @property
    def fetch_key(self) -> str:
        """Version-addressed key for /src and /html fetches."""
        if self.version is None:
            return self.bare
        return f"{self.bare}v{self.version}"

    @property
    def cache_dir_name(self) -> str:
        """Directory name under papers/ ('/' replaced by '__')."""
        return self.bare.replace("/", "__")


def normalize_id(raw: str) -> ArxivId:
    """Normalize any arXiv ID form to a canonical bare ID plus optional version.

    Accepts old (`archive/YYMMNNN`) and new (`YYMM.NNNNN`, optional archive
    prefix) forms, with or without a `vN` version suffix, and with or without
    surrounding whitespace. Raises ValueError on unrecognized forms.
    """
    text = raw.strip()
    if not text:
        raise ValueError("empty arXiv ID")

    version: int | None = None
    match = _VERSION_RE.search(text)
    if match:
        version = int(match.group("version"))
        text = text[: match.start()]

    match = _NEW_ID_RE.match(text)
    if match is None:
        match = _OLD_ID_RE.match(text)
    if match is None:
        raise ValueError(f"unrecognized arXiv ID form: {raw!r}")

    archive = match.groupdict().get("archive")
    identifier = match.group("id")
    bare = f"{archive}/{identifier}" if archive else identifier
    return ArxivId(bare=bare, version=version)


def resolve_cache_root(storage_path: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the cache root with the override chain:

    `--storage-path` flag > `PAPER_MACHETE_CACHE_DIR` env > OS user-cache default.
    """
    if storage_path is not None:
        return Path(storage_path).expanduser().resolve()
    env = os.environ.get(CACHE_DIR_ENV)
    if env:
        return Path(env).expanduser().resolve()
    return Path(user_cache_dir(APP_NAME)).resolve()


def paper_dir(cache_root: Path, arxiv_id: ArxivId) -> Path:
    """O(1) local path resolution for a paper's cache directory."""
    return cache_root / "papers" / arxiv_id.cache_dir_name
