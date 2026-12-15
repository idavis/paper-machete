"""Live smoke test of the full paper-machete MCP surface.

Drives the built stdio server (the same path a generic MCP client takes)
against the live arXiv and Semantic Scholar APIs and exercises every tool,
resource, and prompt, with follow-up calls derived from each response.
Unlike the persona scenarios (which walk one researcher workflow), this is
a surface sweep: it checks that every tool answers, that structured payloads
and `next_actions` arrive intact, and that error results are classified.

Run it directly (needs the built server at `.venv/bin/paper-machete`):

    ./.venv/bin/python tests/persona/run_smoke_tests.py

Options:
    --keep-cache   reuse the previous run's cache (faster; skips re-fetches)
    --only NAME    run only checks whose name contains NAME (repeatable)
    --json PATH    write the full record to PATH (default: results/smoke.json)

Results land under tests/persona/results/ (gitignored). A check fails when a
tool call raises, returns is_error unexpectedly, or violates an invariant
(missing structured payload, missing next_actions, unclassified error).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

REPO = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(__file__).resolve().parent / "results"
CACHE_DIR = RESULTS_DIR / "cache-smoke"
SERVER = REPO / ".venv" / "bin" / "paper-machete"
if os.name == "nt":
    SERVER = REPO / ".venv" / "Scripts" / "paper-machete.exe"

# Stable, real arXiv IDs used across the sweep.
MLIR = "2002.11054"  # LaTeX-source paper
QEC = "1208.0928"  # PDF-format paper (exercises the OA PDF path)
TVM = "1802.04799"
BOGUS = "9999.99999"

# Semantic Scholar's shared unauthenticated pool answers 429s aggressively;
# pace the scholar calls so one run does not exhaust it.
SCHOLAR_PACE_SECONDS = 2.0

# Where the run record is written (overridable with --json).
OUT_PATH = RESULTS_DIR / "smoke.json"


@dataclass
class Check:
    """One named check: a tool call (or resource/prompt read) plus assertions."""

    name: str
    calls: list[dict[str, Any]] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)


def text_of(result: Any) -> str:
    return "\n".join(b.text for b in result.content if getattr(b, "type", "") == "text")


def resource_text(contents: Any) -> str:
    """Text of the first text resource content (resources may be blobs)."""
    for item in contents or []:
        text = getattr(item, "text", None)
        if text is not None:
            return text
    return ""


class Harness:
    """Records every call and enforces the surface invariants."""

    def __init__(self, session: ClientSession, check: Check):
        self.session = session
        self.check = check

    async def call(self, tool: str, args: dict, *, expect_ok: bool = True) -> dict:
        """Call a tool, record it, and enforce the structured-output contract."""
        t0 = time.monotonic()
        record: dict[str, Any] = {"tool": tool, "args": args}
        try:
            result = await self.session.call_tool(tool, args)
            text = text_of(result)
            structured = getattr(result, "structured_content", None)
            record.update(
                ok=not result.is_error,
                duration_s=round(time.monotonic() - t0, 2),
                chars=len(text),
                has_structured=structured is not None,
                preview=text[-400:],
                structured=structured,
            )
            if result.is_error:
                # Domain errors carry a classified payload; input-validation
                # mistakes raise a protocol ToolError instead, which has none.
                kind = (structured or {}).get("result", structured or {}).get("error_kind")
                if kind is None and "Error executing tool" not in text:
                    self.check.failures.append(f"{tool}: error without error_kind: {text[:160]}")
                if expect_ok and kind != "rate_limited":
                    # A rate-limited call is an environment condition (the
                    # shared unauthenticated pool), not a server defect; the
                    # classified, retryable error above is the correct behavior.
                    self.check.failures.append(f"{tool}({args}): unexpected error: {text[:160]}")
            elif structured is None:
                self.check.failures.append(f"{tool}: no structured_content in response")
            elif expect_ok and "next_actions" not in json.dumps(structured, default=str):
                self.check.failures.append(f"{tool}: structured payload lacks next_actions")
        except Exception as exc:  # noqa: BLE001 - a raised tool error is a failure
            record.update(ok=False, error=f"{type(exc).__name__}: {exc}")
            if expect_ok:
                self.check.failures.append(f"{tool}({args}) raised {type(exc).__name__}: {exc}")
        self.check.calls.append(record)
        status = "OK " if record.get("ok") else "ERR"
        print(
            f"  [{status}] {tool}({json.dumps(args, default=str)[:80]}) "
            f"{record.get('duration_s', '?')}s {record.get('chars', '?')} chars"
        )
        return record

    async def read(self, kind: str, target: str, fn) -> None:
        """Run a resource/prompt read, record it, and report failures."""
        try:
            await fn()
        except Exception as exc:  # noqa: BLE001
            self.check.failures.append(f"{kind} {target} failed: {exc}")
            self.check.calls.append({"tool": f"{kind}:{target}", "ok": False, "error": str(exc)})
            print(f"  [ERR] {kind} {target}: {exc}")


def payload(record: dict) -> dict:
    """The structured payload, unwrapping the {"result": ...} envelope."""
    structured = record.get("structured") or {}
    return structured.get("result", structured)


# --------------------------------------------------------------------- checks


async def check_discovery(h: Harness) -> None:
    """Search, metadata, and semantic ranking."""
    rec = await h.call("search_papers", {"query": "ti:MLIR", "max_results": 3})
    papers = payload(rec).get("papers") or []
    if not papers:
        h.check.failures.append("search_papers returned no papers")
    elif not papers[0].get("abstract"):
        h.check.failures.append("search_papers hits lack abstract snippets")

    await h.call("get_metadata", {"ids": [MLIR, TVM]})
    await h.call(
        "search_papers_semantic", {"query": "compiler infrastructure for ML", "max_results": 3}
    )


async def check_reading(h: Harness) -> None:
    """Summary orientation, windowed reads, outline, sections, in-paper search."""
    rec = await h.call("get_paper_summary", {"id": MLIR})
    summary = payload(rec)
    if not summary.get("sections"):
        h.check.failures.append("get_paper_summary produced no outline sections")

    # First read fetches and converts; the second must be a pure cache hit.
    await h.call("read_paper", {"id": MLIR, "max_chars": 2000})
    rec = await h.call("read_paper", {"id": MLIR, "max_chars": 500})
    if "chars 0-500" not in rec.get("preview", ""):
        h.check.failures.append("second read_paper did not report the window position")
    # The structured payload must agree with the readable footer, and a
    # truncated read must suggest a continuation that carries the window size.
    read_struct = payload(rec)
    if read_struct.get("returned_chars") != 500 or read_struct.get("is_truncated") is not True:
        h.check.failures.append(f"read_paper structured window facts are wrong: {read_struct}")
    cont = (read_struct.get("next_actions") or [{}])[0]
    if cont.get("tool") != "read_paper" or cont.get("args", {}).get("max_chars") != 500:
        h.check.failures.append(f"truncated read_paper continuation is wrong: {cont}")

    # A mid-document window must say where it is.
    rec = await h.call("read_paper", {"id": MLIR, "start": 40000, "max_chars": 400})
    if "chars 40000-" not in rec.get("preview", ""):
        h.check.failures.append("read_paper window lacks position context")

    # A batch read: one good ID and one bogus ID; the failure must not fail
    # the batch, and the failed entry must carry the same error vocabulary.
    rec = await h.call("read_papers", {"ids": [MLIR, BOGUS], "max_chars": 300})
    batch = payload(rec).get("papers") or []
    statuses = {p.get("id"): p.get("status") for p in batch}
    if statuses.get(MLIR) != "ok":
        h.check.failures.append("read_papers did not read the good ID")
    failed = next((p for p in batch if p.get("id") == BOGUS), None)
    if not failed or failed.get("error_kind") != "not_found":
        h.check.failures.append("read_papers bogus ID lacks a classified not_found error")

    rec = await h.call("get_paper_outline", {"id": MLIR})
    sections = payload(rec).get("sections") or []
    if not sections:
        h.check.failures.append("get_paper_outline produced no sections")
    else:
        rec = await h.call("read_paper_section", {"id": MLIR, "section": sections[0]["title"]})
        # content_length is the full section length; returned_chars the window.
        sec = payload(rec)
        if sec.get("content_length", 0) < sec.get("returned_chars", 0):
            h.check.failures.append(
                "read_paper_section content_length is smaller than returned_chars"
            )

    rec = await h.call("search_paper_text", {"id": MLIR, "query": "dialect"})
    if "match" not in rec.get("preview", "").lower():
        h.check.failures.append("search_paper_text found no matches for 'dialect'")


async def check_cache_tools(h: Harness) -> None:
    """Cache listing, cache text search, formats, semantic cache search."""
    await h.call("list_cached_papers", {})
    await h.call("search_cache_text", {"query": "MLIR"})
    rec = await h.call("get_paper_formats", {"id": MLIR})
    formats = payload(rec).get("formats") or {}
    markdown = formats.get("markdown") or {}
    path = markdown.get("path", "")
    if path.startswith("/") or (len(path) > 1 and path[1:2] == ":"):
        h.check.failures.append(f"get_paper_formats leaked an absolute path: {path}")
    await h.call("semantic_search", {"query": "compilation infrastructure", "max_results": 3})


async def check_latex_tools(h: Harness) -> None:
    """LaTeX source tools (the source must be present; prune runs later).

    With --keep-cache a previous run may have pruned the source, so a
    missing-source error here is expected state, not a defect.
    """
    for tool, args in [
        ("list_latex_sections", {"id": MLIR}),
        ("get_latex_section", {"id": MLIR, "section": "Introduction", "max_chars": 600}),
        ("get_latex_source", {"id": MLIR, "max_chars": 600}),
    ]:
        rec = await h.call(tool, args, expect_ok=False)
        if not rec.get("ok") and "prune_cache_sources" not in rec.get("preview", ""):
            h.check.failures.append(f"{tool}: missing-source error lacks the prune explanation")


async def check_scholar(h: Harness) -> None:
    """Semantic Scholar tools, paced for the shared unauthenticated pool.

    The unauthenticated pool answers 429s aggressively and the server's
    retry budget is deliberately small, so a rate-limited call is recorded
    as a warning rather than a failure (the error itself must still be
    classified and retryable, which the harness enforces).
    """

    async def paced(tool: str, args: dict) -> dict:
        rec = await h.call(tool, args)
        await asyncio.sleep(SCHOLAR_PACE_SECONDS)
        return rec

    rec = await paced("search_scholar", {"query": "MLIR compiler", "limit": 3})
    if not rec.get("ok") and payload(rec).get("error_kind") != "rate_limited":
        h.check.failures.append("search_scholar failed for a non-rate-limit reason")
    rec = await paced("get_paper_tldr", {"paper_ref": f"ArXiv:{MLIR}"})
    # A rate-limited TLDR is an environment condition, but the error must
    # still be classified and retryable (the harness enforces the envelope).
    if not rec.get("ok") and payload(rec).get("error_kind") != "rate_limited":
        h.check.failures.append("get_paper_tldr failed for a non-rate-limit reason")
    rec = await paced("get_citations", {"paper_ref": f"ArXiv:{MLIR}", "limit": 3})
    if rec.get("ok"):
        citations = payload(rec)
        if citations.get("has_more") and citations.get("next_offset") is None:
            h.check.failures.append("get_citations has_more without next_offset")
    await paced("get_citation_contexts", {"paper_ref": f"ArXiv:{MLIR}", "limit": 2})


async def check_doi_and_pdf(h: Harness) -> None:
    """DOI resolution and the open-access PDF path."""
    rec = await h.call("resolve_doi", {"doi": "10.1145/3434304"})
    resolution = payload(rec)
    actions = resolution.get("next_actions") or []
    if not resolution.get("arxiv_id") and not actions:
        h.check.failures.append("resolve_doi without an arXiv version returned no next_actions")
    # The PDF-format paper has no LaTeX source: fetch_oa_pdf is its path.
    rec = await h.call("fetch_oa_pdf", {"ref": QEC, "max_chars": 1500})
    oa = payload(rec)
    if oa.get("is_truncated"):
        # The suggested continuation must carry the caller's window size,
        # or following it would return the default 20k window instead.
        cont = (oa.get("next_actions") or [{}])[0]
        if cont.get("args", {}).get("max_chars") != 1500:
            h.check.failures.append(f"fetch_oa_pdf continuation lost the window size: {cont}")


async def check_local_pdf(h: Harness) -> None:
    """read_local_pdf on a generated PDF, then a cache-hit re-read."""
    import pymupdf

    pdf_path = RESULTS_DIR / "smoke-sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Local PDF smoke test.\n\nThis is a locally generated PDF to exercise read_local_pdf.",
    )
    doc.save(pdf_path)
    doc.close()
    await h.call("read_local_pdf", {"path": str(pdf_path)})
    rec = await h.call("read_local_pdf", {"path": str(pdf_path)})
    if not payload(rec).get("cached"):
        h.check.failures.append("read_local_pdf re-read was not a cache hit")
    # The payload carries the content-hash cache key, not the input path:
    # results can be echoed into logs or shared sessions.
    if "path" in payload(rec):
        h.check.failures.append("read_local_pdf payload leaks the input path")
    # A missing file must be a classified not_found error, not a protocol error.
    rec = await h.call(
        "read_local_pdf", {"path": str(RESULTS_DIR / "no-such-file.pdf")}, expect_ok=False
    )
    if payload(rec).get("error_kind") != "not_found":
        h.check.failures.append(
            f"read_local_pdf missing file was not a classified not_found: "
            f"{rec.get('preview', '')[:120]}"
        )


async def check_watches(h: Harness) -> None:
    """Watch lifecycle: create (with a name), list, check, remove."""
    rec = await h.call("add_watch", {"query": "ti:MLIR", "name": "smoke-watch"})
    watch_id = payload(rec).get("watch", {}).get("id")
    if not watch_id:
        h.check.failures.append("add_watch returned no watch id")
        return
    await h.call("list_watches", {})
    await h.call("check_watches", {})
    await h.call("remove_watch", {"watch_id": watch_id})


async def check_citations_and_related(h: Harness) -> None:
    """Citation export and related-paper discovery with signals."""
    await h.call("export_citations", {"ids": [MLIR, TVM], "format": "bibtex"})
    rec = await h.call("find_related_papers", {"id": MLIR, "max_results": 3})
    papers = payload(rec).get("papers") or []
    if papers and not papers[0].get("signals"):
        h.check.failures.append("find_related_papers results lack relevance signals")


async def check_prune_and_recovery(h: Harness) -> None:
    """prune_cache_sources, then the LaTeX tools must explain the gap."""
    await h.call("prune_cache_sources", {})
    rec = await h.call("get_latex_source", {"id": MLIR}, expect_ok=False)
    text = rec.get("preview", "")
    if rec.get("ok"):
        h.check.failures.append("get_latex_source succeeded after pruning (unexpected)")
    elif "prune_cache_sources" not in text or "read_paper" not in text:
        h.check.failures.append("post-prune LaTeX error does not explain the recovery path")


async def check_errors(h: Harness) -> None:
    """Error classification: bogus IDs and input-validation mistakes."""
    rec = await h.call("read_paper", {"id": BOGUS}, expect_ok=False)
    kind = payload(rec).get("error_kind")
    if kind != "not_found":
        h.check.failures.append(f"bogus ID error_kind was {kind!r}, expected 'not_found'")
    if payload(rec).get("retryable") is not False:
        h.check.failures.append("not_found error marked retryable")
    # Input-validation mistakes are classified bad_request errors (not
    # protocol ToolErrors), so a model can read error_kind/retryable.
    rec = await h.call("read_papers", {"ids": []}, expect_ok=False)
    if payload(rec).get("error_kind") != "bad_request":
        h.check.failures.append(
            f"empty read_papers batch was not a classified bad_request: "
            f"{rec.get('preview', '')[:120]}"
        )
    rec = await h.call("export_citations", {"ids": []}, expect_ok=False)
    if payload(rec).get("error_kind") != "bad_request":
        h.check.failures.append(
            f"empty export_citations batch was not a classified bad_request: "
            f"{rec.get('preview', '')[:120]}"
        )
    rec = await h.call(
        "add_watch", {"query": "compilers", "category": "not a category!"}, expect_ok=False
    )
    if payload(rec).get("error_kind") != "bad_request":
        h.check.failures.append(
            f"invalid watch category was not a classified bad_request: "
            f"{rec.get('preview', '')[:120]}"
        )


async def check_resources_and_prompts(h: Harness) -> None:
    """Resources and prompt templates."""
    session = h.session

    async def read_cache() -> None:
        res = await session.read_resource("arxiv://cache")
        text = resource_text(res.contents)
        print(f"  [OK ] resource arxiv://cache ({len(text)} chars)")
        h.check.calls.append({"tool": "resource:arxiv://cache", "ok": True, "chars": len(text)})

    async def read_paper_resource() -> None:
        res = await session.read_resource(f"arxiv://paper/{MLIR}")
        text = resource_text(res.contents)
        if len(text) < 1000:
            h.check.failures.append("arxiv://paper resource returned suspiciously little content")
        print(f"  [OK ] resource arxiv://paper/{MLIR} ({len(text)} chars)")
        h.check.calls.append(
            {"tool": f"resource:arxiv://paper/{MLIR}", "ok": True, "chars": len(text)}
        )

    await h.read("resource", "arxiv://cache", read_cache)
    await h.read("resource", f"arxiv://paper/{MLIR}", read_paper_resource)

    # Prompt arguments travel as strings on the wire (the MCP prompt schema).
    for name, args in [
        ("summarize_paper", {"id": MLIR}),
        ("literature_review", {"topic": "ML compilers", "max_papers": "5"}),
        ("compare_papers", {"ids": f"{MLIR},{TVM}"}),
        ("synthesize_papers", {"ids": f"{MLIR},{TVM}", "focus": "optimizations"}),
        ("research_question", {"topic": "MLIR dialect design", "max_questions": "3"}),
    ]:

        async def read_prompt(name: str = name, args: dict = args) -> None:
            pres = await session.get_prompt(name, args)
            # Prompt messages carry a single TextContent (not a list), so
            # iterate the content directly instead of treating it as a list.
            contents = pres.messages[0].content if pres.messages else []
            if isinstance(contents, (list, tuple)):
                chars = sum(len(getattr(c, "text", "") or "") for c in contents)
            else:
                chars = len(getattr(contents, "text", "") or "")
            if chars == 0:
                h.check.failures.append(f"prompt {name} rendered no content")
            print(f"  [OK ] prompt {name} ({chars} chars)")
            h.check.calls.append({"tool": f"prompt:{name}", "ok": chars > 0, "chars": chars})

        await h.read("prompt", name, read_prompt)


CHECKS = {
    "discovery": check_discovery,
    "reading": check_reading,
    "cache": check_cache_tools,
    "latex": check_latex_tools,
    "scholar": check_scholar,
    "doi": check_doi_and_pdf,
    "local": check_local_pdf,
    "watches": check_watches,
    "citations": check_citations_and_related,
    "prune": check_prune_and_recovery,
    "errors": check_errors,
    "resources": check_resources_and_prompts,
}


async def run(only: list[str], keep_cache: bool) -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not keep_cache and CACHE_DIR.exists():
        import shutil

        shutil.rmtree(CACHE_DIR)

    env = dict(os.environ)
    env.update(
        {
            "PAPER_MACHETE_CACHE_DIR": str(CACHE_DIR),
            "PAPER_MACHETE_EMBED_MODEL": "all-MiniLM-L6-v2",
            "PAPER_MACHETE_HIFIDELITY": "1",
            "UNPAYWALL_EMAIL": "user@example.com",
        }
    )
    params = StdioServerParameters(command=str(SERVER), env=env)

    selected = {name: fn for name, fn in CHECKS.items() if not only or any(o in name for o in only)}
    if not selected:
        print(f"No checks match {only}; available: {', '.join(CHECKS)}")
        return 2

    results: list[dict[str, Any]] = []
    total_failures = 0
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            print(
                f"server exposes {len(tools)} tools, "
                f"{len((await session.list_resources()).resources)} resources, "
                f"{len((await session.list_prompts()).prompts)} prompts"
            )
            for name, fn in selected.items():
                print(f"\n=== {name} ===")
                check = Check(name=name)
                await fn(Harness(session, check))
                total_failures += len(check.failures)
                results.append(
                    {
                        "name": name,
                        "failures": check.failures,
                        "calls": check.calls,
                    }
                )
                for failure in check.failures:
                    print(f"  FAIL: {failure}")

    out_path = OUT_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"results": results, "failures": total_failures}, indent=2, default=str)
    )
    print(f"\n== smoke complete: {total_failures} failure(s); records at {out_path} ==")
    return 1 if total_failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Live smoke test of the MCP surface")
    parser.add_argument("--keep-cache", action="store_true", help="reuse the previous run's cache")
    parser.add_argument("--only", action="append", default=[], help="run only checks matching NAME")
    parser.add_argument("--json", default=None, help="write the record to PATH")
    args = parser.parse_args()
    if args.json:
        global OUT_PATH
        OUT_PATH = Path(args.json)
    return asyncio.run(run(args.only, args.keep_cache))


if __name__ == "__main__":
    sys.exit(main())
