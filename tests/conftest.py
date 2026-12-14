"""Shared pytest fixtures."""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--live",
        action="store_true",
        default=False,
        help="include live tests that hit the real arXiv API (skipped by default)",
    )
    parser.addoption(
        "--persona",
        action="store_true",
        default=False,
        help="include researcher-persona end-to-end tests (skipped by default)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Deselect `live`/`persona`-marked tests unless their flag is passed.

    Keeps the safe default (no network) without requiring `-m "not live"`
    on every invocation.
    """
    include_live = config.getoption("--live")
    include_persona = config.getoption("--persona")
    selected = []
    deselected = []
    for item in items:
        markers = {m.name for m in item.iter_markers()}
        if ("live" in markers and not include_live) or (
            "persona" in markers and not include_persona
        ):
            deselected.append(item)
        else:
            selected.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
