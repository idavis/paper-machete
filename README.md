# paper-machete

MCP server for searching, reading, and analyzing arXiv papers as
LLM-readable markdown, with caching and citation tools. Any standard MCP
client (Copilot, Claude, generic) can run it via `uvx` or Docker.

## Install and launch

### uvx (recommended)

```bash
uvx paper-machete
```

### pip

```bash
pip install paper-machete
paper-machete
```

### Docker

> [!IMPORTANT]
> **Mount a volume for the cache.** Without `-v` + `PAPER_MACHETE_CACHE_DIR` the
> cache vanishes between container runs and every paper is re-fetched.

```bash
docker build -t paper-machete .
docker run --rm -i \
  -v ~/.cache/paper-machete:/cache \
  -e PAPER_MACHETE_CACHE_DIR=/cache \
  paper-machete
```

Optional dependency extras can be baked into the image with the `EXTRAS`
build argument (comma-separated):

```bash
docker build -t paper-machete --build-arg EXTRAS=semantic .
```

| Extra | Adds |
|-------|------|
| `pandoc` | `pypandoc-binary` - pandoc LaTeX→GFM tier (GPLv2+ binary; optional to keep the default install MIT-only) |
| `semantic` | `sentence-transformers` - powers `semantic_search` with meaning-based matching (finds papers by topic, not just keywords) using a model that runs entirely on your machine; no API key or network needed, but the first search downloads the model (~100 MB) |
| `hifidelity` | `docling` - high-fidelity PDF conversion tier |
| `hifidelity-cpu` | `docling` + CPU-only `torch` (default container build) |
| `hifidelity-cuda` | `docling` + CUDA-enabled `torch` from the PyTorch cu128 index |

The `./build.sh docker` / `docker-test` commands expose the same thing via
repeatable `--extra` flags (see Development below). Use `--extra all` to bake
in every available extra. When `--extra hifidelity` is passed, build.py
automatically selects `hifidelity-cpu` (CPU-only torch, the default) or
`hifidelity-cuda` (with `--cuda`). `docker-test` verifies that each requested
extra imports inside the image, and for `hifidelity` it additionally exercises
the docling tier wiring and asserts the torch build type. The image sets
`DOCLING_CACHE_DIR=/cache/docling`, so docling model weights persist on the
cache volume across container runs. To enable the high-fidelity tier by default
in a container, pass `-e PAPER_MACHETE_HIFIDELITY=1`
at run time.

When `PIP_INDEX_URL` is set in the environment (e.g. an organization's secure
PyPI mirror), build.py does not pass the PyTorch index URL and the Dockerfile
uses `--no-sources` so that uv resolves all packages - including torch - from
the configured mirror. This ensures compliance with feed-override policies.

## Client configuration

### GitHub Copilot (VS Code `.mcp.json`)

For local development from a clone, this repository ships a ready-made
`.mcp.json` at the repo root that runs the server from the workspace
virtualenv:

```json
{
  "mcpServers": {
    "paper-machete": {
      "type": "stdio",
      "command": "/path/to/.venv/bin/paper-machete",
      "args": [],
      "tools": ["*"]
    }
  }
}
```

Set it up with `uv venv .venv && uv pip install -e '.[dev]'` (or
`pip install -e .`), then open the server from the VS Code chat
**Tools** menu or restart the chat session. Optional env vars
(`SEMANTIC_SCHOLAR_API_KEY`, `UNPAYWALL_EMAIL`, `PAPER_MACHETE_HIFIDELITY`)
can be added under an `"env"` key.

For an installed release, use `uvx`:

```json
{
  "servers": {
    "arxiv": {
      "type": "stdio",
      "command": "uvx",
      "args": ["paper-machete"]
    }
  }
}
```

To enable high-fidelity PDF conversion for all papers, install with the
`hifidelity` extra and set the environment variable in the server config:

```bash
pip install 'paper-machete[hifidelity]'
```

```json
{
  "servers": {
    "arxiv": {
      "type": "stdio",
      "command": "paper-machete",
      "env": {
        "PAPER_MACHETE_HIFIDELITY": "1"
      }
    }
  }
}
```

> **Note:** `uvx` does not support extras. For a zero-install setup without
> the hifidelity extra, use `uvx paper-machete` - the docling tier is only
> used when the LLM explicitly passes `hifidelity=true` to `read_paper`
> (and will fail gracefully if docling is not installed).

### Generic MCP client

```json
{
  "mcpServers": {
    "arxiv": {
      "command": "uvx",
      "args": ["paper-machete"]
    }
  }
}
```

Docker variant: replace `command`/`args` with `docker`, `run`, `--rm -i`,
`-v ~/.cache/paper-machete:/cache`, `-e PAPER_MACHETE_CACHE_DIR=/cache`, `paper-machete`.

For a Docker container with high-fidelity conversion enabled:

```json
{
  "mcpServers": {
    "arxiv": {
      "command": "docker",
      "args": [
        "run", "--rm", "-i",
        "-v", "paper-machete-cache:/cache",
        "-e", "PAPER_MACHETE_CACHE_DIR=/cache",
        "-e", "PAPER_MACHETE_HIFIDELITY=1",
        "paper-machete:hifidelity"
      ]
    }
  }
}
```

Build the image with the hifidelity extra first:
`./build.sh docker --extra hifidelity --image paper-machete:hifidelity`

## Tool surface

| Tool | Purpose |
|------|---------|
| `search_papers` | Keyword/author/category search via the arXiv API |
| `get_metadata` | Full metadata for one or more arXiv IDs |
| `read_paper` | Paper as markdown (fetch + convert + cache on first read); `hifidelity=true` opts into the docling tier for PDF-only papers |
| `get_paper_outline` | Heading outline with character offsets |
| `read_paper_section` | Bounded section or character-range read |
| `search_paper_text` | Case-insensitive substring search inside one paper's markdown, with offsets and enclosing headings |
| `list_cached_papers` | Local cache listing (no network) |
| `get_paper_formats` | Cached formats per paper with paths/sizes |
| `get_latex_source` | Concatenated LaTeX source of a cached paper (bounded; `full=true` for everything) |
| `list_latex_sections` | `\section`-family blocks in the cached LaTeX source, with offsets |
| `get_latex_section` | One LaTeX section block verbatim, matched by title |
| `prune_cache_sources` | Opt-in: drop source archives, keep markdown |
| `export_citations` | BibTeX / plain citations (prefers real `.bib` when cached) |
| `find_related_papers` | Related papers via arXiv API signals (cached 6h) |
| `semantic_search` | Embedding similarity over the cache (keyword fallback) |
| `search_papers_semantic` | Rerank live arXiv search results by embedding similarity |
| `add_watch` / `list_watches` / `remove_watch` / `check_watches` | Topic watches, poll-on-demand |
| `read_local_pdf` | Convert a local PDF file to markdown and cache it by content hash (re-reads are cache hits; `refresh=true` re-converts) |
| `search_scholar` | Search papers via the Semantic Scholar Graph API |
| `get_citations` | Citations or references for a paper (DOI, arXiv ID, or Semantic Scholar ID) |
| `get_citation_contexts` | The sentences in which other papers cite a paper, with intent labels |
| `get_paper_tldr` | Semantic Scholar TLDR summary for a paper |
| `resolve_doi` | Resolve a DOI to an arXiv ID and/or open-access PDF URL (optionally reading the paper) |
| `fetch_oa_pdf` | Download and read an open-access PDF (arXiv ID or DOI) as markdown |

Prompts: `summarize_paper`, `literature_review`, `compare_papers`,
`synthesize_papers`, `research_question` - packaged multi-paper workflows.

Resources: `arxiv://paper/{id}` (cached markdown), `arxiv://cache` (cache
listing), `arxiv://watch/{id}` (a watch's latest results).

### Recommended configuration

**Default (zero-config)** - `uvx paper-machete` or `pip install paper-machete`
is the recommended setup for most users. It covers discovery, reading,
section reads, in-paper search, citation graphs, DOI resolution, watches, and
the local cache, with the pymupdf4llm/arXiv-HTML conversion tiers. No API
keys, no extra downloads.

**Opt in for conversion quality** - when PDF-only papers convert poorly
(mangled tables, lost layout), install the `hifidelity` extra
(`pip install 'paper-machete[hifidelity]'`, ~1 GB) and set
`PAPER_MACHETE_HIFIDELITY=1`, or pass `hifidelity=true` per call. Docling
downloads model weights (~1–2 GB) on first use; set `DOCLING_CACHE_DIR` to
control where they live.

**Opt in for semantic search** - install the `semantic` extra
(`pip install 'paper-machete[semantic]'`) to rank cached papers and rerank
arXiv results by meaning. The first search downloads a ~100 MB model; later
searches run fully offline. Set `PAPER_MACHETE_EMBED_MODEL` to any
sentence-transformers model name to change the embedding model, or
substitute a remote embedding API with `PAPER_MACHETE_EMBED_URL` +
`PAPER_MACHETE_EMBED_API_KEY` (sends query and cache text to a third party).

**Opt in for better metadata** - set `SEMANTIC_SCHOLAR_API_KEY` for a
dedicated Semantic Scholar quota (without it, the shared unauthenticated pool
applies and heavy use may hit rate limits), and `UNPAYWALL_EMAIL` to enable
open-access PDF lookup in `resolve_doi` and `fetch_oa_pdf`.

**Opt in for LaTeX fidelity** - install the `pandoc` extra
(`pip install 'paper-machete[pandoc]'`) for the pandoc LaTeX→GFM tier. The
default install stays MIT-only; without the extra, LaTeX sources convert
through the fallback tiers.

**Deployment** - `--http` mode serves metadata-only operations over
streamable-HTTP for shared/remote deployments; use stdio for full
functionality. See the HTTP mode section below.

### HTTP mode (metadata-only)

`paper-machete --http [--host 127.0.0.1] [--port 8000]` runs over
streamable-HTTP. To stay within arXiv's Terms of Service, HTTP mode serves
**only CC0 metadata operations** - e-print-content tools (`read_paper`,
outline, section read, in-paper search, formats, LaTeX source tools,
`read_local_pdf`, `fetch_oa_pdf`, and the `resolve_doi` read path) and the
`arxiv://paper/{id}` resource are disabled.
Use stdio for full functionality.

## Cache model

Each paper lives under `<cache root>/papers/<id>/`:

* `source.tar.gz` - raw `/src/{id}vN` payload (kept by default)
* `src/` - extracted source tree
* `paper.md` - converted markdown with YAML front matter
* `meta.json` - id, version, format, converter version, conversion tier
* `paper.pdf` - only when the source payload was a PDF

A cache hit is a pure local read - cached papers are never re-fetched. arXiv
versions are immutable, so cached content stays valid. `prune_cache_sources`
is the opt-in retention control.

Local PDFs converted with `read_local_pdf` live under
`<cache root>/local/<2-char hash prefix>/<full SHA-256>/` with the same
`paper.md` / `meta.json` layout. The cache key is the file's content hash, so
identical files convert once and re-reads are instant; `refresh=true` forces
re-conversion (for example after a converter upgrade).

## Configuration

| Setting | Kind | Default | Purpose |
|---------|------|---------|---------|
| `--storage-path` | flag | - | Override the cache root |
| `--http` / `--host` / `--port` | flags | stdio / 127.0.0.1 / 8000 | HTTP mode binding |
| `PAPER_MACHETE_CACHE_DIR` | env | OS user-cache dir | Cache root |
| `PAPER_MACHETE_EMBED_URL` | env | - | Opt in to a remote embedding API for `semantic_search` (sends query and cache text to a third party) |
| `PAPER_MACHETE_EMBED_API_KEY` | env | - | API key for the remote embedding backend |
| `PAPER_MACHETE_EMBED_MODEL` | env | `all-MiniLM-L6-v2` | Any sentence-transformers model name for the local embedding backend (e.g. `all-mpnet-base-v2`, `BAAI/bge-small-en`); a different model changes ranking, not stored data |
| `PAPER_MACHETE_HIFIDELITY` | env | off | Enable the docling high-fidelity tier for PDF-only papers (`1`/`true`/`yes`/`on`); same effect as `read_paper(hifidelity=true)` |
| `DOCLING_ARTIFACTS_PATH` | env | - | Where docling reads pre-downloaded model weights (docling's own variable) |
| `DOCLING_CACHE_DIR` | env | `~/.cache/docling` | Docling model cache directory (docling's own variable) |
| `SEMANTIC_SCHOLAR_API_KEY` | env | - | API key for the Semantic Scholar Graph API; without it the shared unauthenticated pool applies and heavy use may hit rate limits (the client retries a 429 once after a short delay before surfacing an error) |
| `UNPAYWALL_EMAIL` | env | - | Contact email for Unpaywall lookups in `resolve_doi`; when unset, open-access PDF lookup is skipped |

### High-fidelity PDF conversion (hifidelity extra)

PDF-only papers (no LaTeX source) normally convert through the arXiv HTML tier
when available, falling back to pymupdf4llm. For higher-fidelity results -
tables, layout, figures-as-text - install the `hifidelity` extra
(`pip install 'paper-machete[hifidelity]'`, ~1 GB) and either pass
`hifidelity=true` to `read_paper` or set `PAPER_MACHETE_HIFIDELITY=1`. The
docling tier runs before the HTML tier for PDF-format papers; failures fall
through to the normal tiers with a recorded warning.

### LaTeX conversion fallback cascade

LaTeX sources convert through pandoc (LaTeX → GFM) with `\input` inlining,
`.bib` handling, and a sanity check that rejects suspiciously small output.
Pandoc is GPLv2+, so it ships as an **optional extra** - install it with
`pip install 'paper-machete[pandoc]'` to enable the LaTeX tier; the default
install stays MIT-only with no bundled binaries. Without the extra, LaTeX
sources skip straight to the fallback tiers below. When the LaTeX tier fails -
unparseable tex, a pandoc timeout, or dropped content - the cascade falls
through, recording a warning for each step:

1. **HTML tier** - the arXiv HTML rendering of the paper, when available.
2. **Compiled PDF in the source tree** - some submissions ship the compiled
   paper alongside the sources; the largest PDF not referenced by
   `\includegraphics` is converted. A tree containing only figure PDFs is
   skipped (converting a figure would be wrong).
3. **Downloaded arXiv PDF** - the official `/pdf` build, compiled by arXiv
   and reliably parseable, is downloaded and converted as the last resort.

Docling downloads its model weights (~1–2 GB) on first use. To control where
they live, set `DOCLING_CACHE_DIR` (default `~/.cache/docling`) or pre-fetch
them with `docling-tools models download -o <dir>` and point
`DOCLING_ARTIFACTS_PATH` at that directory for fully offline conversion.

Semantic search uses the local `sentence-transformers` backend by default;
install the extra with `pip install "paper-machete[semantic]"`. The backend
converts cached papers and your queries into numeric vectors ("embeddings")
so results can be ranked by meaning rather than exact keyword matches; the
first search downloads the model (~100 MB) and later searches run fully
offline.

## Development

```bash
./build.sh setup       # create .venv and install with dev extras
./build.sh lint        # ruff check + format --check
./build.sh format      # rewrite source files with ruff format + check --fix
./build.sh typecheck   # pyright static type checks
./build.sh test        # run the test suite
./build.sh build       # sdist + wheel into dist/
./build.sh docker      # build the container image
./build.sh docker-test # build the image and verify a stdio handshake inside it
./build.sh package     # setup -> lint -> typecheck -> test -> build
./build.sh clean       # remove dist/ and caches
./build.sh all         # clean -> package -> docker-test
```

`build.sh` (macOS/Linux) and `build.bat` (Windows) forward all arguments to
[build.py](build.py). Flags:

| Flag | Default | Purpose |
|------|---------|---------|
| `--venv PATH` | `.venv` | Virtualenv path |
| `--image NAME` | `paper-machete:dev` | Container image name |
| `--tag TAG` | - | Extra image tag (repeatable) |
| `--python-image IMG` | `python:3.12-slim` | Base image for the container build |
| `--extra NAME` | - | Optional dependency extra to bake into the image (repeatable: `pandoc`, `semantic`, `hifidelity`, `all`); `all` expands to every extra; `docker-test` verifies each one imports inside the image |
| `--cuda` | off | With `--extra hifidelity`, pull CUDA-enabled torch from the PyTorch cu128 index instead of the CPU-only default |
| `--no-cache` | off | Pass `--no-cache` to the container build |
| `--live` | off | Include live arXiv API tests |
| `--strict` | off | Treat lint findings as errors |
| `--jobs N` | - | pytest-xdist worker count |
| `--dry-run` | off | Print commands without running them |
| `-q` / `--quiet` | - | Less output |
| `-v` / `--verbose` | - | More output |

The container CLI auto-detects docker or podman. Run `./build.sh --help` for
the same reference from the command line.

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
pytest
```

Live tests that hit the real arXiv API are deselected by default; run them
with `pytest --live`.

### Persona scenario tests

Researcher-persona end-to-end tests live in
[tests/persona/run_persona_tests.py](tests/persona/run_persona_tests.py).
They drive the built server over stdio (the same path a generic MCP client
takes) through four researcher workflows: compiler/IR state-of-the-art
analysis, a layman QEC summary with open-access PDF fetch, multi-paper
synthesis with semantic ranking, and follow-up research with related papers
and watches. They hit the live APIs and need the built server, so they are
deselected by the default pytest run.

```bash
# Full-featured environment (embed model, hifidelity tier, Unpaywall):
./.venv/bin/python tests/persona/run_persona_tests.py --env full

# Degraded environment (no optional features; verifies fallbacks):
./.venv/bin/python tests/persona/run_persona_tests.py --env degraded

# A single scenario:
./.venv/bin/python tests/persona/run_persona_tests.py --only P1

# Via pytest (full environment only):
pytest --persona
```

Results JSON and per-environment caches are written under
`tests/persona/results/` (gitignored). Add new scenarios by appending a
function to the `SCENARIOS` list in the harness.

## License

MIT - see [LICENSE](LICENSE). Copyright (c) 2026 Ian Davis.
