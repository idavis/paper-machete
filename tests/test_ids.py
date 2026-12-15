"""Tests for cache-path resolution and ID normalization. No network."""

from __future__ import annotations

from pathlib import Path

import pytest

from paper_machete.ids import (
    APP_NAME,
    CACHE_DIR_ENV,
    ArxivId,
    normalize_id,
    paper_dir,
    resolve_cache_root,
)


class TestNormalizeId:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            # New style, bare
            ("2611.33214", ArxivId(bare="2611.33214", version=None)),
            ("2611.33214v2", ArxivId(bare="2611.33214", version=2)),
            ("  2611.33214v12  ", ArxivId(bare="2611.33214", version=12)),
            # New style with archive prefix
            ("math.GT/0309136", ArxivId(bare="math.GT/0309136", version=None)),
            ("cond-mat/9901001v3", ArxivId(bare="cond-mat/9901001", version=3)),
            # Old style numeric-only (no archive) is not a valid new-style ID
            # (9901001 has no dot), so old style requires the archive prefix.
        ],
    )
    def test_accepts_valid_forms(self, raw: str, expected: ArxivId) -> None:
        assert normalize_id(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        ["", "   ", "not-an-id", "2611.332", "261133214", "2611.33214x", "v2"],
    )
    def test_rejects_invalid_forms(self, raw: str) -> None:
        with pytest.raises(ValueError):
            normalize_id(raw)

    def test_fetch_key(self) -> None:
        assert ArxivId(bare="2611.33214", version=None).fetch_key == "2611.33214"
        assert ArxivId(bare="2611.33214", version=3).fetch_key == "2611.33214v3"

    def test_cache_dir_name_replaces_slash(self) -> None:
        assert ArxivId(bare="math.GT/0309136", version=None).cache_dir_name == ("math.GT__0309136")


class TestResolveCacheRoot:
    def test_flag_overrides_env_and_default(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path / "env"))
        flag = tmp_path / "flag"
        assert resolve_cache_root(flag) == flag.resolve()

    def test_env_overrides_default(self, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
        env = tmp_path / "env"
        monkeypatch.setenv(CACHE_DIR_ENV, str(env))
        assert resolve_cache_root() == env.resolve()

    def test_default_when_no_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(CACHE_DIR_ENV, raising=False)
        root = resolve_cache_root()
        # platformdirs names the directory per-OS (e.g. "Cache" on Windows);
        # assert it is the platform-appropriate app cache directory.
        from platformdirs import user_cache_dir

        assert root == Path(user_cache_dir(APP_NAME)).resolve()
        assert root.is_absolute()


class TestPaperDir:
    def test_o1_path_resolution(self, tmp_path) -> None:
        arxiv_id = ArxivId(bare="2611.33214", version=None)
        assert paper_dir(tmp_path, arxiv_id) == tmp_path / "papers" / "2611.33214"
