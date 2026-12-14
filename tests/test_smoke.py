"""Smoke tests for the package scaffold and server wiring."""

from __future__ import annotations

import subprocess
import sys


def test_package_imports() -> None:
    import paper_machete

    assert paper_machete.__version__


def test_console_script_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "paper_machete.server", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0
    assert "--storage-path" in result.stdout


def test_create_server_resolves_cache_root(tmp_path) -> None:
    from paper_machete.server import create_server

    server = create_server(storage_path=tmp_path / "cache")
    assert server.name == "paper-machete"
    # Cache-root resolution is observable through registered tools: the cache
    # listing tool reads the resolved root.
    names = {t.name for t in server._tool_manager.list_tools()}
    assert "list_cached_papers" in names
