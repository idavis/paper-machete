"""Researcher-persona scenario tests against the built paper-machete server.

Drives the real stdio server (same path a generic MCP client takes) through
the researcher workflows discussed during design:

  P1  Compiler/IR researcher: fetch a list of IR papers, outline + section
      reads, in-paper search, state-of-the-art survey, related-paper follow-up.
  P2  Quantum-error-correction reader: layman summary path (TLDR + abstract +
      outline) and open-access PDF fetch.
  P3  Multi-paper synthesis: metadata + TLDRs + semantic ranking over the
      cache, then a synthesize_papers prompt.
  P4  Follow-up research: find_related_papers + semantic_search + watch flow.

These are opt-in end-to-end tests: they hit the live arXiv/Semantic Scholar
APIs and need the built server at `.venv/bin/paper-machete`. They are
deselected by the default pytest run (see tests/conftest.py) and can also be
run directly:

  ./.venv/bin/python tests/persona/run_persona_tests.py [--env full|degraded] [--only P1,P2]

Results JSON and per-env caches land under tests/persona/results/ (gitignored).
Add new scenarios by appending a function to SCENARIOS.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

REPO = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Papers used across personas (real, stable arXiv IDs).
IR_PAPERS = ["2002.11054", "1802.04799", "1805.00907"]  # MLIR, TVM, Glow
QEC_PAPER = "1208.0928"  # Fowler et al., surface codes (PDF-format paper)
SYNTH_PAPERS = ["2002.11054", "1802.04799", "1805.00907"]

FULL_ENV = {
    "PAPER_MACHETE_CACHE_DIR": str(RESULTS_DIR / "cache-full"),
    "PAPER_MACHETE_EMBED_MODEL": "all-MiniLM-L6-v2",
    "PAPER_MACHETE_HIFIDELITY": "1",
    "UNPAYWALL_EMAIL": "user@example.com",
}
DEGRADED_ENV = {
    "PAPER_MACHETE_CACHE_DIR": str(RESULTS_DIR / "cache-degraded"),
    # No embed model, no hifidelity, no unpaywall email.
}


@dataclass
class CallRecord:
    tool: str
    args: dict
    ok: bool
    duration_s: float
    output_chars: int
    preview: str
    error: str | None = None


@dataclass
class ScenarioResult:
    name: str
    description: str
    calls: list[CallRecord] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)


def text_of(result) -> str:
    parts = []
    for block in result.content:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "\n".join(parts)


def is_error(result) -> bool:
    # The wire result uses the MCP `is_error` field (the SDK model attribute);
    # checking the camelCase `isError` alias silently reported every failed
    # call as OK.
    return bool(getattr(result, "is_error", False))


class Harness:
    def __init__(self, session: ClientSession, env_label: str):
        self.session = session
        self.env_label = env_label
        self.records: list[CallRecord] = []

    @staticmethod
    def server_command() -> Path:
        """Path to the built server entry point (platform-aware venv layout)."""
        if os.name == "nt":
            return REPO / ".venv" / "Scripts" / "paper-machete.exe"
        return REPO / ".venv" / "bin" / "paper-machete"

    @staticmethod
    def full_env() -> dict[str, str]:
        """Environment for the full-featured run (all optional features on)."""
        env = dict(os.environ)
        env.update(FULL_ENV)
        return env

    @staticmethod
    def degraded_env() -> dict[str, str]:
        """Environment with optional features stripped (fallback paths only)."""
        env = dict(os.environ)
        env.update(DEGRADED_ENV)
        # Degraded mode must not inherit optional-feature env from the shell.
        for key in (
            "PAPER_MACHETE_EMBED_MODEL",
            "PAPER_MACHETE_HIFIDELITY",
            "UNPAYWALL_EMAIL",
            "SEMANTIC_SCHOLAR_API_KEY",
            "PAPER_MACHETE_EMBED_URL",
            "PAPER_MACHETE_EMBED_API_KEY",
        ):
            env.pop(key, None)
        return env

    async def call(
        self, tool: str, args: dict, scenario: ScenarioResult, *, tolerate_rate_limit: bool = False
    ) -> str:
        t0 = time.monotonic()
        error = None
        try:
            result = await self.session.call_tool(tool, args)
            text = text_of(result)
            ok = not is_error(result)
            if not ok and tolerate_rate_limit:
                # A rate-limited Semantic Scholar call is an environment
                # condition (the shared unauthenticated pool answers 429s
                # aggressively), not a server defect: the classified,
                # retryable error is the correct behavior. Record it as a
                # note instead of a failure.
                if "rate limit" in text.lower():
                    ok = True
                    s_note = f"{tool} rate-limited (environment condition)"
                    if s_note not in scenario.notes:
                        scenario.notes.append(s_note)
        except Exception as exc:  # noqa: BLE001
            text = ""
            ok = False
            error = f"{type(exc).__name__}: {exc}"
        duration = time.monotonic() - t0
        self.records.append(
            CallRecord(
                tool=tool,
                args=args,
                ok=ok,
                duration_s=round(duration, 2),
                output_chars=len(text),
                preview=text[:400],
                error=error,
            )
        )
        status = "OK " if ok else "ERR"
        print(
            f"  [{status}] {tool}({json.dumps(args, default=str)[:90]}) "
            f"{duration:.1f}s {len(text)} chars"
        )
        if not ok:
            scenario.failures.append(f"{tool}: {error or text[:200]}")
        return text


async def run_scenario(harness: Harness, name: str, description: str, fn) -> ScenarioResult:
    print(f"\n=== {name}: {description} ===")
    scenario = ScenarioResult(name=name, description=description)
    await fn(harness, scenario)
    scenario.calls = list(harness.records)
    harness.records = []
    return scenario


# ---------------------------------------------------------------- scenarios


async def p1_compiler_ir(h: Harness, s: ScenarioResult) -> None:
    # 1. Fetch the IR paper list.
    for pid in IR_PAPERS:
        await h.call("read_paper", {"id": pid, "max_chars": 3000}, s)
    # 2. Outline + targeted section reads (state-of-the-art analysis inputs).
    for pid in IR_PAPERS:
        await h.call("get_paper_outline", {"id": pid}, s)
    # "Introduction" is a stable heading in the IR papers (a hardcoded
    # "Background" broke when the paper's headings changed).
    await h.call("read_paper_section", {"id": IR_PAPERS[0], "section": "Introduction"}, s)
    # 3. In-paper search for IR design details.
    await h.call("search_paper_text", {"id": IR_PAPERS[0], "query": "dialect"}, s)
    await h.call("search_paper_text", {"id": IR_PAPERS[1], "query": "compilation"}, s)
    # 4. State-of-the-art survey: live search + semantic rerank.
    await h.call(
        "search_papers",
        {"query": 'ti:"intermediate representation" AND cat:cs.PL', "max_results": 5},
        s,
    )
    await h.call(
        "search_papers_semantic",
        {"query": "compiler intermediate representation design tradeoffs", "max_results": 5},
        s,
    )
    # 5. Scholar cross-check with TLDRs. The unauthenticated pool answers
    # 429s aggressively; a rate-limited call is an environment condition,
    # not a server defect (the classified retryable error is correct).
    await h.call(
        "search_scholar",
        {"query": "MLIR compiler intermediate representation", "limit": 3},
        s,
        tolerate_rate_limit=True,
    )
    await h.call(
        "get_paper_tldr", {"paper_ref": f"arXiv:{IR_PAPERS[0]}"}, s, tolerate_rate_limit=True
    )


async def p2_qec_reader(h: Harness, s: ScenarioResult) -> None:
    # Layman summary path: TLDR + abstract + outline (no full read needed).
    await h.call("get_paper_tldr", {"paper_ref": f"arXiv:{QEC_PAPER}"}, s, tolerate_rate_limit=True)
    await h.call("get_metadata", {"ids": [QEC_PAPER]}, s)
    await h.call("read_paper", {"id": QEC_PAPER, "max_chars": 4000}, s)
    await h.call("get_paper_outline", {"id": QEC_PAPER}, s)
    # Circuit-derivation support: search the paper for code details.
    await h.call("search_paper_text", {"id": QEC_PAPER, "query": "syndrome"}, s)
    # Open-access PDF path (exercises Unpaywall when configured).
    await h.call("fetch_oa_pdf", {"ref": QEC_PAPER, "max_chars": 3000}, s)


async def p3_multi_paper_synthesis(h: Harness, s: ScenarioResult) -> None:
    # Ensure the papers are cached (degraded runs use a separate cache root).
    for pid in SYNTH_PAPERS:
        await h.call("read_paper", {"id": pid, "max_chars": 1500}, s)
    await h.call("list_cached_papers", {}, s)
    await h.call(
        "semantic_search", {"query": "efficient compiler optimization passes", "max_results": 5}, s
    )
    for pid in SYNTH_PAPERS:
        await h.call("get_paper_tldr", {"paper_ref": f"arXiv:{pid}"}, s, tolerate_rate_limit=True)
    # The synthesize_papers prompt should render a usable multi-paper workflow.
    result = await h.session.get_prompt("synthesize_papers", {"ids": ", ".join(SYNTH_PAPERS)})
    rendered = "\n".join(getattr(m.content, "text", "") for m in result.messages)
    s.notes.append(f"synthesize_papers prompt rendered {len(rendered)} chars")
    if len(rendered) < 100:
        s.failures.append("synthesize_papers prompt rendered too little")


async def p4_followup_research(h: Harness, s: ScenarioResult) -> None:
    # Related-paper discovery off the IR seed.
    await h.call("find_related_papers", {"id": IR_PAPERS[0], "max_results": 5}, s)
    # Citation graph both directions.
    await h.call(
        "get_citations",
        {"paper_ref": f"arXiv:{IR_PAPERS[0]}", "direction": "citations", "limit": 5},
        s,
        tolerate_rate_limit=True,
    )
    await h.call(
        "get_citations",
        {"paper_ref": f"arXiv:{IR_PAPERS[0]}", "direction": "references", "limit": 5},
        s,
        tolerate_rate_limit=True,
    )
    # Watch flow: add, check, resource read, remove.
    add_text = await h.call(
        "add_watch", {"query": "machine learning compilers", "category": "cs.DC"}, s
    )
    m = re.search(r"[0-9a-f]{8,}", add_text)
    watch_id = m.group(0) if m else None
    if watch_id:
        await h.call("check_watches", {}, s)
        try:
            content = await h.session.read_resource(f"arxiv://watch/{watch_id}")
            chars = sum(len(getattr(c, "text", "")) for c in content.contents)
            s.notes.append(f"arxiv://watch/{watch_id} resource read {chars} chars")
            if chars < 50:
                s.failures.append("watch resource returned too little")
        except Exception as exc:  # noqa: BLE001
            s.failures.append(f"watch resource read failed: {exc}")
        await h.call("remove_watch", {"watch_id": watch_id}, s)
    else:
        s.notes.append(f"could not parse watch id from: {add_text[:120]!r}")
    # Cache resource listing.
    try:
        content = await h.session.read_resource("arxiv://cache")
        chars = sum(len(getattr(c, "text", "")) for c in content.contents)
        s.notes.append(f"arxiv://cache resource read {chars} chars")
    except Exception as exc:  # noqa: BLE001
        s.failures.append(f"cache resource read failed: {exc}")


SCENARIOS = [
    ("P1", "Compiler/IR researcher: paper list -> analysis inputs -> SOTA survey", p1_compiler_ir),
    ("P2", "QEC reader: layman summary + OA PDF fetch", p2_qec_reader),
    ("P3", "Multi-paper synthesis: cache + semantic ranking + prompt", p3_multi_paper_synthesis),
    ("P4", "Follow-up research: related papers, citations, watches", p4_followup_research),
]


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", choices=["full", "degraded"], default="full")
    parser.add_argument("--only", default="", help="comma-separated scenario names")
    args = parser.parse_args()

    env_label = args.env
    env = Harness.full_env() if env_label == "full" else Harness.degraded_env()

    params = StdioServerParameters(
        command=str(Harness.server_command()),
        args=[],
        env=env,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results: list[ScenarioResult] = []
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            tools = await session.list_tools()
            print(
                f"server: {init.server_info.name} {init.server_info.version}, "
                f"{len(tools.tools)} tools, env={env_label}"
            )
            harness = Harness(session, env_label)
            wanted = {x.strip().upper() for x in args.only.split(",") if x.strip()}
            for name, description, fn in SCENARIOS:
                if wanted and name not in wanted:
                    continue
                results.append(await run_scenario(harness, name, description, fn))

    out_path = RESULTS_DIR / f"persona-results-{env_label}.json"
    out_path.write_text(
        json.dumps(
            [
                {
                    "scenario": r.name,
                    "description": r.description,
                    "failures": r.failures,
                    "notes": r.notes,
                    "calls": [c.__dict__ for c in r.calls],
                }
                for r in results
            ],
            indent=2,
        )
    )
    total = sum(len(r.calls) for r in results)
    failed = sum(1 for r in results for c in r.calls if not c.ok)
    # A scenario with recorded failures must exit non-zero: a green exit code
    # with failures in the record is a misleading smoke signal.
    scenario_failures = sum(len(r.failures) for r in results)
    print(f"\n{total} calls, {failed} failed. Results: {out_path}")
    for r in results:
        if r.failures:
            print(f"  {r.name} failures: {r.failures}")
    return 1 if (failed or scenario_failures) else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
