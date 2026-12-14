"""Pytest wrapper for the researcher-persona end-to-end scenarios.

Deselected by default; run with `pytest --persona` (or execute
`tests/persona/run_persona_tests.py` directly). Each scenario runs against
the built server in a fresh stdio session, in the full-featured environment.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from run_persona_tests import (
    SCENARIOS,
    Harness,
    run_scenario,
)

pytestmark = pytest.mark.persona


@pytest.fixture(scope="module")
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_persona_scenarios() -> None:
    params = StdioServerParameters(
        command=str(Harness.server_command()),
        args=[],
        env=Harness.full_env(),
    )
    results = []
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            harness = Harness(session, "full")
            for name, description, fn in SCENARIOS:
                results.append(await run_scenario(harness, name, description, fn))

    failures = [f"{r.name}: {f}" for r in results for f in r.failures]
    assert not failures, "persona scenario failures:\n" + "\n".join(failures)
