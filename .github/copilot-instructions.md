# paper-machete

MCP server for searching, reading, and analyzing arXiv papers as
LLM-readable markdown, with caching and citation tools. Python 3.11+,
MIT-licensed, distributed via PyPI (`uvx paper-machete`), pip, and Docker.

## Repository layout

- `src/paper_machete/` - the server package (hatchling build, `packages = ["src/paper_machete"]`)
  - `server.py` - process wiring, CLI flags (`--storage-path`, `--http`, `--host`, `--port`), stdio run loop, and `SERVER_INSTRUCTIONS` (the instructions MCP clients receive; keep them in sync with the tool surface)
  - `tools_*.py` - tool registration, grouped by domain: `tools_paper.py` (read/search/cache/LaTeX), `tools_baseline.py` (search/metadata/related), `tools_scholar.py` (Semantic Scholar), `tools_doi.py` (DOI/OA PDF), `tools_local.py` (`read_local_pdf`), `tools_resources.py` (`arxiv://` resources), `tools_prompts.py` (multi-paper workflow prompts)
  - `arxiv_client.py`, `scholar_client.py`, `doi_resolve.py`, `oa_pdf.py` - network clients
  - `fetch.py`, `convert.py`, `sections.py`, `cache_ops.py`, `cache_read.py`, `ids.py`, `limits.py`, `local_pdf.py` - fetch/convert/cache pipeline
  - `semantic.py` - embedding backends (local sentence-transformers or remote API)
  - `citations.py`, `watches.py` - citation export and topic watches
- `tests/` - pytest suite; `tests/persona/` - end-to-end researcher-persona harness
- `build.py` + `build.sh` / `build.bat` - single build entrypoint (setup, lint, typecheck, test, build, docker)
- `Dockerfile` - container image; `EXTRAS` build arg bakes in optional extras
- `.mcp.json` - example client config for local development from a clone

## Commands

Use `./build.sh` (macOS/Linux) or `build.bat` (Windows); all flags forward to
`build.py`. Run `./build.sh --help` for the full reference.

```bash
./build.sh setup       # create .venv and install with dev extras
./build.sh lint        # ruff check + format --check
./build.sh format      # rewrite with ruff format + check --fix
./build.sh typecheck   # pyright (basic mode)
./build.sh test        # pytest (live/persona tests deselected by default)
./build.sh build       # sdist + wheel into dist/
./build.sh package     # setup -> lint -> typecheck -> test -> build
./build.sh all         # clean -> package -> docker-test
```

Targeted runs: `.venv/bin/pytest tests/test_fetch.py -q`,
`.venv/bin/ruff check src`, `.venv/bin/pyright`.

## Testing conventions

- Live arXiv API tests are marked `live` and deselected by default; run with
  `pytest --live`. Persona tests are marked `persona` (`pytest --persona`).
- Persona tests (`tests/persona/run_persona_tests.py`) drive the built server
  over stdio against live APIs; they support `--env full|degraded` and
  `--only P1`. Results go to `tests/persona/results/` (gitignored).
- Before publishing or merging substantial changes, `./build.sh package` is
  the full gate; `./build.sh all` adds the Docker handshake test.

## Code conventions

- Ruff: line length 100, target py311, rules `E`, `F`, `I`, `W`.
- Pyright: `basic` mode; several `report*` rules are relaxed in
  `pyproject.toml` because optional heavy extras (e.g. sentence-transformers)
  are imported lazily and may be absent - the code must degrade gracefully
  when an extra is not installed. Never add a hard dependency on an optional
  extra at module import time.
- Optional extras: `pandoc` (GPLv2+ binary, kept out of the default install),
  `semantic`, `hifidelity` (+ `hifidelity-cpu` / `hifidelity-cuda` for the
  container torch stack). The default install must stay MIT-only and small.
- Torch index routing for the hifidelity extras lives in
  `[tool.uv.sources]` / `[[tool.uv.index]]` in `pyproject.toml`; Linux-only
  markers keep macOS/Windows on normal wheels.

## Domain rules that are easy to break

- **Cache semantics**: a cache hit is a pure local read; cached papers are
  never re-fetched (arXiv versions are immutable). Papers live under
  `<cache root>/papers/<id>/`, local PDFs under
  `<cache root>/local/<hash prefix>/<sha256>/`. Don't add paths that bypass
  `ids.py` / `cache_read.py`.
- **Conversion cascade**: pandoc (optional extra) -> arXiv HTML -> compiled
  PDF in the source tree -> downloaded arXiv PDF, with docling first for
  PDF-only papers when `hifidelity` is enabled. Each fallback records a
  warning; preserve the fall-through behavior.
- **HTTP mode is metadata-only by design** (arXiv ToS): e-print-content tools
  and the `arxiv://paper/{id}` resource are disabled under `--http`. Don't
  expose content tools over HTTP.
- **Rate limits**: arXiv ~1 request / 3 s (server rate-limits automatically),
  Semantic Scholar ~1 request / s without an API key. Keep client-side
  throttling in `arxiv_client.py` / `scholar_client.py`.
- **Mutating tools** are only `add_watch`, `remove_watch`, `check_watches`,
  and `prune_cache_sources`; everything else is read-only. Keep that
  invariant when adding tools.
- **Env vars**: `PAPER_MACHETE_CACHE_DIR`, `PAPER_MACHETE_EMBED_MODEL`,
  `PAPER_MACHETE_EMBED_URL`, `PAPER_MACHETE_EMBED_API_KEY`,
  `PAPER_MACHETE_HIFIDELITY`, `SEMANTIC_SCHOLAR_API_KEY`, `UNPAYWALL_EMAIL`,
  plus docling's own `DOCLING_CACHE_DIR` / `DOCLING_ARTIFACTS_PATH`. New
  settings belong in the README configuration table and the code that reads
  them.

## Documentation sync

When the tool surface, CLI flags, env vars, or extras change, update all of:
`README.md` (tool table, configuration table, extras table),
`SERVER_INSTRUCTIONS` in `server.py`, and the package description in
`pyproject.toml`. `.copilot-tracking/` holds dated research/plan/review
records - treat them as historical, not living docs.