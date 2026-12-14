"""Unit tests for review-fix behaviors: rate limiter, OA cache, coercion, regex, guards."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from paper_machete.arxiv_client import RateLimiter
from paper_machete.cache_ops import _LATEX_SECTION_RE
from paper_machete.fetch import EXTRACTOR_VERSION
from paper_machete.oa_pdf import _pdf_cache_current
from paper_machete.scholar_client import _as_int
from paper_machete.sections import search_text


class TestRateLimiterThreadSafety:
    def test_concurrent_waiters_observe_min_spacing(self) -> None:
        """Concurrent callers must not both pass the interval check at once."""
        limiter = RateLimiter(min_interval=0.05)
        stamps: list[float] = []
        lock = threading.Lock()

        def worker() -> None:
            limiter.wait()
            with lock:
                stamps.append(time.monotonic())

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(stamps) == 4
        stamps.sort()
        gaps = [b - a for a, b in zip(stamps, stamps[1:])]
        # Every gap must respect the minimum interval (allow small clock slack).
        assert all(gap >= 0.04 for gap in gaps), gaps


class TestPdfCacheCurrent:
    def test_meta_without_markdown_is_a_miss(self, tmp_path: Path) -> None:
        # Regression: a pruned or half-written entry (meta.json but no
        # paper.md) must be treated as a miss, not a cache hit.
        (tmp_path / "meta.json").write_text(json.dumps({"extractor_version": EXTRACTOR_VERSION}))
        assert _pdf_cache_current(tmp_path) is False

    def test_complete_entry_is_a_hit(self, tmp_path: Path) -> None:
        (tmp_path / "meta.json").write_text(json.dumps({"extractor_version": EXTRACTOR_VERSION}))
        (tmp_path / "paper.md").write_text("# Paper")
        assert _pdf_cache_current(tmp_path) is True

    def test_stale_extractor_is_a_miss(self, tmp_path: Path) -> None:
        (tmp_path / "meta.json").write_text(json.dumps({"extractor_version": "ancient"}))
        (tmp_path / "paper.md").write_text("# Paper")
        assert _pdf_cache_current(tmp_path) is False


class TestAsInt:
    def test_coercion(self) -> None:
        assert _as_int(2017) == 2017
        assert _as_int("2017") == 2017
        assert _as_int(None) is None
        assert _as_int("not a number") is None
        assert _as_int(object()) is None


class TestLatexSectionRegex:
    def test_nested_braces_in_title(self) -> None:
        # Regression: titles with one nesting level of braces (e.g. math or
        # \textbf) must still be matched.
        match = _LATEX_SECTION_RE.search(r"\section{Methods using $\mathrm{XOR}$ gates}")
        assert match is not None
        assert match.group(3) == "Methods using $\\mathrm{XOR}$ gates"

    def test_starred_and_optional_arg(self) -> None:
        match = _LATEX_SECTION_RE.search(r"\section*[Short]{Long Title}")
        assert match is not None
        assert match.group(2) == "*"
        assert match.group(3) == "Long Title"


class TestSearchTextGuards:
    def test_empty_query_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="empty"):
            search_text(None, tmp_path, "2611.33214", "")  # type: ignore[arg-type]
