# paper-machete

MCP server for searching, reading, and analyzing arXiv papers as
LLM-readable markdown, with caching and citation tools. Any standard MCP
client (Copilot, Claude, generic) can run it via `uvx` or Docker.

## Quick start

The fastest path to a working setup is three steps:

1. **Install [uv](https://docs.astral.sh/uv/)** (provides `uvx`, which runs
   the server without a manual install step).
2. **Add the server to your MCP client.** For GitHub Copilot in VS Code, open
   your **user** MCP settings (Settings → MCP → `mcp.json`, or the
   "MCP: Open User Configuration" command) and add:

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

   Other clients: see [Client configuration](#client-configuration).
3. **Restart the client** and ask it to search arXiv for a paper. The first
   `read_paper` call fetches and converts the paper; every later read is a
   pure local cache hit.

That default setup needs no API keys, no extra downloads, and covers
discovery, reading, section reads, in-paper search, citation graphs, DOI
resolution, watches, and the local cache. The rest of this page documents
the optional upgrades (better PDF conversion, semantic search, a Semantic
Scholar API key) and the Docker deployment path.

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

> Podman works as a drop-in replacement for `docker` in every command here
> (`podman build` / `podman run`); the flags are compatible.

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
repeatable `--extra` flags (see [CONTRIBUTING.md](CONTRIBUTING.md)). Use
`--extra all` to bake in every available extra. When `--extra hifidelity` is
passed, build.py automatically selects `hifidelity-cpu` (CPU-only torch, the
default) or `hifidelity-cuda` (with `--cuda`). `docker-test` verifies that
each requested extra imports inside the image, and for `hifidelity` it
additionally exercises the docling tier wiring and asserts the torch build
type. The image sets `DOCLING_CACHE_DIR=/cache/docling`, so docling model
weights persist on the cache volume across container runs. To enable the
high-fidelity tier by default in a container, pass `-e PAPER_MACHETE_HIFIDELITY=1`
at run time.

When `PIP_INDEX_URL` is set in the environment (e.g. an organization's secure
PyPI mirror), build.py does not pass the PyTorch index URL and the Dockerfile
uses `--no-sources` so that uv resolves all packages - including torch - from
the configured mirror. This ensures compliance with feed-override policies.

## Client configuration

### GitHub Copilot (VS Code)

The user-settings snippet from the [Quick start](#quick-start) is the
recommended setup: `uvx` runs the published release with no clone and no
install step.

To enable high-fidelity PDF conversion for all papers, install with the
`hifidelity` extra and point the config at the installed command instead:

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

Optional env vars (`SEMANTIC_SCHOLAR_API_KEY`, `UNPAYWALL_EMAIL`,
`PAPER_MACHETE_CACHE_DIR`) can be added under an `"env"` key.

For **local development from a clone**, use a **workspace** `.mcp.json` at
the repo root that runs the server from the workspace virtualenv. This
repository ships a ready-made example (relative paths resolve against the
workspace folder, so it works as-is after setup):

```json
{
  "mcpServers": {
    "paper-machete": {
      "type": "stdio",
      "command": ".venv/bin/paper-machete",
      "args": [],
      "tools": ["*"]
    }
  }
}
```

Set it up with `uv venv .venv && uv pip install -e '.[dev]'` (or
`pip install -e .`), then open the server from the VS Code chat
**Tools** menu or restart the chat session. On Windows the entry point is
`.venv\Scripts\paper-machete.exe`. If your client does not resolve relative
`command` paths against the workspace, use the absolute path to
`.venv/bin/paper-machete` instead.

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
| `get_paper_summary` | One-call orientation: metadata, outline, and cache/conversion status (fetches on first use) |
| `read_paper` | Paper as markdown (fetch + convert + cache on first read); `hifidelity=true` opts into the docling tier for PDF-only papers |
| `read_papers` | Batched bounded reads of several papers in one call (compare/synthesize workflows); one failure does not fail the batch |
| `get_paper_outline` | Heading outline with character offsets |
| `read_paper_section` | Bounded section or character-range read |
| `search_paper_text` | Case-insensitive substring search inside one paper's markdown (one term or several), with offsets, enclosing headings, and the matched term |
| `search_cache_text` | Case-insensitive substring search across every cached paper (local only, no network) |
| `list_cached_papers` | Local cache listing (no network) |
| `get_paper_formats` | Cached formats per paper with cache-relative paths/sizes |
| `get_latex_source` | Concatenated LaTeX source of a cached paper (bounded; `full=true` for everything) |
| `list_latex_sections` | `\section`-family blocks in the cached LaTeX source, with offsets |
| `get_latex_section` | One LaTeX section block verbatim, matched by title |
| `prune_cache_sources` | Opt-in: drop source archives, keep markdown (`dry_run=true` previews without deleting) |
| `export_citations` | BibTeX / plain citations (prefers real `.bib` when cached) |
| `find_related_papers` | Related papers via arXiv API signals, each with the signals that surfaced it (cached 6h) |
| `semantic_search` | Embedding similarity over the cache (keyword fallback) |
| `search_papers_semantic` | Rerank live arXiv search results by embedding similarity |
| `add_watch` / `list_watches` / `remove_watch` / `check_watches` | Topic watches (optional `name` label), poll-on-demand |
| `read_local_pdf` | Convert a local PDF file to markdown and cache it by content hash (re-reads are cache hits; `refresh=true` re-converts; bounded reads page with `start`) |
| `search_scholar` | Search papers via the Semantic Scholar Graph API (abstracts default to a bounded snippet; `abstract_mode='full'` for complete abstracts) |
| `get_citations` | Citations or references for a paper (DOI, arXiv ID, or Semantic Scholar ID) |
| `get_citation_contexts` | The sentences in which other papers cite a paper, with intent labels (paginated with `offset`) |
| `get_paper_tldr` | Semantic Scholar TLDR summary for a paper |
| `resolve_doi` | Resolve a DOI to an arXiv ID and/or open-access PDF URL (optionally reading the paper) |
| `fetch_oa_pdf` | Download and read an open-access PDF (arXiv ID or DOI) as markdown |

The discovery and lookup tools (`search_papers`, `get_metadata`,
`search_papers_semantic`, `semantic_search`, `search_scholar`, `get_citations`,
`get_citation_contexts`, `get_paper_tldr`, `get_paper_outline`,
`read_paper`, `read_paper_section`, `search_paper_text`, `search_cache_text`,
`find_related_papers`, `get_paper_summary`, `read_papers`, `resolve_doi`,
`fetch_oa_pdf`, `read_local_pdf`, `get_paper_formats`, `get_latex_source`,
`list_latex_sections`, `get_latex_section`, `list_cached_papers`,
`export_citations`, `prune_cache_sources`, `add_watch`, `list_watches`,
`remove_watch`, `check_watches`) return a machine-readable
`structured_content` payload alongside their readable text, with a published
output schema. Each payload includes a `next_actions` list of concrete,
state-derived follow-up calls (for example, paging a search, reading the top
hit, or opening the section around the first match) so a client can act on a
result without re-deriving the workflow. Failed calls on these tools return a
classified error payload (`error_kind`, `retryable`, and `retry_after` when
known) with `isError=true` set on the result, so a client can tell a
transient failure worth retrying from a permanent one - whether it reads the
standard `isError` flag or the structured payload.

Tools whose return type is a union of a success payload and the error payload
(`read_paper`, `get_paper_summary`, `read_papers`, `get_paper_outline`,
`read_paper_section`, `search_paper_text`, `get_paper_formats`,
`get_latex_source`, `list_latex_sections`, `get_latex_section`,
`export_citations`, `check_watches`, and the Semantic Scholar tools) wrap
their `structured_content` in a `{"result": ...}` envelope, because the MCP
output-schema validation for union types requires it; the remaining tools
return their payload directly.

Content-returning tools also report an `approx_tokens` budget hint next to
the character counts: a rough estimate at the ~4-characters-per-token ratio
from OpenAI's tokenizer documentation, measured within roughly +/-10% on
arXiv paper markdown and LaTeX source (slightly conservative on prose,
slightly optimistic on math-heavy text). It is a planning hint, not an exact
tokenizer count - real counts vary by model and encoding.

Prompts: `summarize_paper`, `literature_review`, `compare_papers`,
`synthesize_papers`, `research_question` - packaged multi-paper workflows.

Resources: `arxiv://paper/{id}` (cached markdown; a discoverable resource
template, stdio mode only), `arxiv://cache` (cache listing), `arxiv://watch/{id}`
(a watch's latest results).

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

**Opt in for better metadata** - set `SEMANTIC_SCHOLAR_API_KEY` if you use
the Semantic Scholar tools (`search_scholar`, `get_citations`,
`get_citation_contexts`, `get_paper_tldr`, and the DOI resolution behind
`resolve_doi` / `fetch_oa_pdf`). Without a key you share Semantic Scholar's
unauthenticated pool, which throttles aggressively (~1 request/second and
frequent 429s under any real use); the server retries a 429 once after a
short delay, but heavy use will still hit rate limits. A free key from
[a request form](https://www.semanticscholar.org/product/api#api-key-form)
gives you a dedicated quota and makes these tools reliable - it is the
single highest-value configuration change for citation-heavy workflows.
Also set `UNPAYWALL_EMAIL` to enable open-access PDF lookup in `resolve_doi`
and `fetch_oa_pdf` (Unpaywall requires a contact email; without it that tier
is skipped).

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
is the opt-in retention control; after pruning, the markdown stays readable
but the LaTeX source tools report the source as missing (they cannot
re-download it, because a cache hit never re-fetches).

Local PDFs converted with `read_local_pdf` live under
`<cache root>/local/<2-char hash prefix>/<full SHA-256>/` with the same
`paper.md` / `meta.json` layout (plus the cached copy of the PDF itself). The
cache key is the file's content hash, so identical files convert once and
re-reads are instant; `refresh=true` forces re-conversion (for example after
a converter upgrade). `fetch_oa_pdf` caches DOI-sourced PDFs under the same
`local/` tree, keyed by the downloaded content hash.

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
| `SEMANTIC_SCHOLAR_API_KEY` | env | - | API key for the Semantic Scholar Graph API. **Recommended for anyone using the scholar tools**: without it you share the unauthenticated pool (~1 req/s, aggressive 429s under real use; the client retries a 429 once after a short delay before surfacing an error). Get a free key via the [Semantic Scholar API request form](https://www.semanticscholar.org/product/api#api-key-form) for a dedicated quota |
| `UNPAYWALL_EMAIL` | env | - | Contact email for Unpaywall lookups in `resolve_doi` and `fetch_oa_pdf`; when unset, the Unpaywall tier is skipped |

### High-fidelity PDF conversion (hifidelity extra)

PDF-only papers (no LaTeX source) normally convert through the arXiv HTML tier
when available, falling back to pymupdf4llm. For higher-fidelity results -
tables, layout, figures-as-text - install the `hifidelity` extra
(`pip install 'paper-machete[hifidelity]'`, ~1 GB) and either pass
`hifidelity=true` to `read_paper` or set `PAPER_MACHETE_HIFIDELITY=1`. The
docling tier runs before the HTML tier for PDF-format papers; failures fall
through to the normal tiers with a recorded warning.

Docling downloads its model weights (~1–2 GB) on first use. To control where
they live, set `DOCLING_CACHE_DIR` (default `~/.cache/docling`) or pre-fetch
them with `docling-tools models download -o <dir>` and point
`DOCLING_ARTIFACTS_PATH` at that directory for fully offline conversion.

### LaTeX sources (pandoc extra)

LaTeX sources convert through pandoc (LaTeX → GFM) with `\input` inlining and
`.bib` handling. Pandoc is GPLv2+, so it ships as an **optional extra** -
install it with `pip install 'paper-machete[pandoc]'` to enable the LaTeX
tier; the default install stays MIT-only with no bundled binaries. Without
the extra, LaTeX sources fall through to the arXiv HTML tier, then a
compiled PDF in the source tree, then the downloaded arXiv PDF - each
fallback recorded as a warning in the result.

### Semantic search (semantic extra)

Semantic search uses the local `sentence-transformers` backend by default;
install the extra with `pip install "paper-machete[semantic]"`. The backend
converts cached papers and your queries into numeric vectors ("embeddings")
so results can be ranked by meaning rather than exact keyword matches; the
first search downloads the model (~100 MB) and later searches run fully
offline. Without the extra (and without a remote embedding API),
`semantic_search` degrades to keyword matching over cached metadata and says
so in its result.

## License

MIT - see [LICENSE](LICENSE). Copyright (c) 2026 Ian Davis.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup, test
harness, dependency cooldown policy, and the release procedure.
