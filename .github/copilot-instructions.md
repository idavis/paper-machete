# paper-machete

MCP server for searching, reading, and analyzing arXiv papers as
LLM-readable markdown, with caching and citation tools. Python 3.11+,
MIT-licensed, distributed via PyPI (`uvx paper-machete`), pip, and Docker.

## Repository layout

- `src/paper_machete/` - the server package (hatchling build, `packages = ["src/paper_machete"]`)
  - `server.py` - process wiring, CLI flags (`--storage-path`, `--http`, `--host`, `--port`), stdio run loop, and `SERVER_INSTRUCTIONS` (the instructions MCP clients receive; keep them in sync with the tool surface)
  - `tools_*.py` - tool registration, grouped by domain: `tools_paper.py` (read/search/cache/LaTeX/watches/citations/related), `tools_baseline.py` (search/metadata/semantic arXiv search), `tools_scholar.py` (Semantic Scholar search/citations/TLDR), `tools_doi.py` (DOI/OA PDF), `tools_local.py` (`read_local_pdf`), `tools_resources.py` (`arxiv://` resources), `tools_prompts.py` (multi-paper workflow prompts)
  - `arxiv_client.py`, `scholar_client.py`, `doi_resolve.py`, `oa_pdf.py` - network clients
  - `fetch.py`, `convert.py`, `sections.py`, `cache_ops.py`, `cache_read.py`, `ids.py`, `limits.py`, `local_pdf.py` - fetch/convert/cache pipeline
  - `semantic.py` - embedding backends (local sentence-transformers or remote API)
  - `citations.py`, `watches.py` - citation export and topic watches
- `tests/` - pytest suite; `tests/persona/` - end-to-end researcher-persona harness
- `build.py` + `build.sh` / `build.bat` - single build entrypoint (setup, lint,
  format, typecheck, test, build, docker, docker-test, package, clean, all)
- `Dockerfile` - container image; `EXTRAS` build arg bakes in optional extras
- `.mcp.json` - example **workspace** client config for local development
  from a clone (users configure the `uvx` release in their user MCP settings;
  see the README "Client configuration" section)
- `README.md` - consumer-facing doc (what PyPI renders); `CONTRIBUTING.md` -
  development setup, cooldown policy, and release procedure
- `.github/workflows/` - CI (lint/typecheck/test matrix + docker) and Release
  (tag-triggered PyPI publish via trusted publishing + GitHub Release
  creation); both call `build.py` directly and pin official actions to full
  commit SHAs
- `.github/dependabot.yml` - weekly grouped updates (github-actions, pip, docker)
- `uv.toml` - 7-day dependency cooldown for `uv pip` (it does not read
  `[tool.uv]` from pyproject.toml); installs also pass the cooldown
  explicitly (`--exclude-newer` / `UV_EXCLUDE_NEWER` / pip's
  `--uploaded-prior-to=P7D`)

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
./build.sh docker      # build the container image
./build.sh docker-test # build the image and verify a stdio handshake inside it
./build.sh package     # setup -> lint -> typecheck -> test -> build
./build.sh clean       # remove dist/ and caches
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
  `<cache root>/local/<first-2-of-sha256>/<full-sha256>/`. Don't add paths
  that bypass `ids.py` / `cache_read.py`.
- **Conversion cascade**: pandoc (optional extra) -> arXiv HTML -> compiled
  PDF in the source tree -> downloaded arXiv PDF, with docling first for
  PDF-only papers when `hifidelity` is enabled (before HTML, which
  preserves verbatim math). Each fallback records a warning; preserve the
  fall-through behavior.
- **HTTP mode is metadata-only by design** (arXiv ToS): e-print-content tools
  (including `read_local_pdf`), the LaTeX/format tools, and the
  `arxiv://paper/{id}` resource are disabled under `--http`; the cache and
  watch resources stay (they serve metadata). Don't expose content tools
  over HTTP.
- **Rate limits**: arXiv ~1 request / 3 s (server rate-limits automatically),
  Semantic Scholar ~1 request / s without an API key. Keep client-side
  throttling in `arxiv_client.py` / `scholar_client.py`.
- **Mutating tools** are only `add_watch`, `remove_watch`, `check_watches`
  (updates `last_checked` / `seen_ids`), and `prune_cache_sources`;
  everything else is read-only (read tools may lazily populate the paper
  cache on a miss, but that is cache-fill, not user state). Keep that
  invariant when adding tools.
- **Env vars**: `PAPER_MACHETE_CACHE_DIR`, `PAPER_MACHETE_EMBED_MODEL`,
  `PAPER_MACHETE_EMBED_URL`, `PAPER_MACHETE_EMBED_API_KEY`,
  `PAPER_MACHETE_HIFIDELITY`, `SEMANTIC_SCHOLAR_API_KEY`, `UNPAYWALL_EMAIL`,
  plus docling's own `DOCLING_CACHE_DIR` / `DOCLING_ARTIFACTS_PATH`. New
  settings belong in the README configuration table and the code that reads
  them.
- **Dependency cooldown**: every install path (build.py, workflows,
  Dockerfile) enforces a 7-day cooldown against freshly-published
  packages. Keep it on new install commands: uv via `--exclude-newer
  "7 days"` (or `UV_EXCLUDE_NEWER`; `uv pip` does not read `[tool.uv]`,
  the repo-root `uv.toml` is the backstop), pip via
  `--uploaded-prior-to=P7D` (needs pip >= 26.1). Exemptions: hatchling,
  torch, torchvision.

## Documentation sync

When the tool surface, CLI flags, env vars, or extras change, update all of:
`README.md` (tool table, configuration table, extras table - the
consumer-facing doc that PyPI renders), `CONTRIBUTING.md` (development
setup, cooldown policy, CI/release procedure), `SERVER_INSTRUCTIONS` in
`server.py`, and the package description in `pyproject.toml`.
`.copilot-tracking/` holds dated research/plan/review records - treat them
as historical, not living docs.