# Contributing to paper-machete

Development guide for working on the server itself. For installing and using
paper-machete as an MCP server, see [README.md](README.md).

## Development setup

Requirements: Python 3.11+ and, ideally, [uv](https://docs.astral.sh/uv/) on
PATH (build.py prefers `uv pip` for installs and enforces the dependency
cooldown below; it falls back to pip >= 26.1 when uv is absent).

```bash
git clone https://github.com/idavis/paper-machete.git
cd paper-machete
./build.sh setup       # create .venv and install with dev extras
```

`setup` is the only command you need before developing: it creates `.venv`
and installs the package with dev extras. The other commands then run
against that venv:

```bash
./build.sh lint        # ruff check + format --check
./build.sh format      # rewrite with ruff format + check --fix
./build.sh typecheck   # pyright (basic mode)
./build.sh test        # run the test suite
./build.sh build       # sdist + wheel into dist/
./build.sh docker      # build the container image
./build.sh docker-test # build the image and verify a stdio handshake inside it
./build.sh package     # setup -> lint -> typecheck -> test -> build
./build.sh clean       # remove dist/ and caches
./build.sh all         # clean -> package -> docker-test
```

Before opening a pull request, run `./build.sh package` - the full local
gate. `./build.sh all` adds the Docker handshake test.

`build.sh` (macOS/Linux) and `build.bat` (Windows) forward all arguments to
[build.py](build.py). Every step runs against the project `.venv` and
creates it on demand when missing (installing just what the step needs,
with the dependency cooldown below); `setup` does the full dev install.
Flags:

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
| `--strict` | off | Fail `lint` on any finding (CI and the release pipeline use it; the default reports without failing - run `format` to fix) |
| `--jobs N` | - | pytest-xdist worker count |
| `--dry-run` | off | Print commands without running them |
| `-q` / `--quiet` | - | Less output |
| `-v` / `--verbose` | - | More output |

The container CLI auto-detects docker or podman. Run `./build.sh --help` for
the same reference from the command line.

### Targeted runs

`test`, `lint`, `format`, and `typecheck` accept extra arguments after `--`,
forwarded to the underlying tool:

```bash
./build.sh test -- tests/test_ids.py -k normalize   # one test file, filtered
./build.sh lint -- src/paper_machete/ids.py         # lint one path
./build.sh typecheck -- src/paper_machete/ids.py    # typecheck one path
```

For `test`, the arguments are appended to the pytest invocation; for `lint`
and `format` they replace the default target paths; for `typecheck` they are
appended to the pyright invocation. Passing them to any other command is an
error.

If you prefer driving the tools directly instead of through build.py, the
equivalent manual setup is:

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
.venv/bin/pytest
```

Live tests that hit the real arXiv API are deselected by default; run them
with `pytest --live`.

## Dependency cooldown (supply-chain hardening)

All installs in `build.py`, the CI/release workflows, and the Dockerfile
refuse to install any distribution published less than **7 days** ago, so a
freshly-published (possibly compromised) version is not pulled in until it
has had time to be caught:

- **uv** is the preferred installer everywhere it is available: the
  Dockerfile, the CI/release workflows, and `build.py` (which prefers
  `uv pip` and falls back to pip only when uv is absent). `uv pip` does
  not read `[tool.uv]` from `pyproject.toml`, so the cooldown for it is
  declared in [uv.toml](uv.toml) (discovered from the working directory)
  and also passed explicitly (`--exclude-newer "7 days"`, or
  `UV_EXCLUDE_NEWER` in the Dockerfile); `hatchling`, `torch`, and
  `torchvision` are exempt.
- **pip** (>= 26.1) is passed `--uploaded-prior-to=P7D` explicitly on the
  fallback paths (including the Dockerfile's uv bootstrap). On indexes
  without upload-time metadata (e.g. some organization mirrors) pip
  silently skips the filter; uv enforces it regardless.

## Persona scenario tests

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

## Live surface smoke test

A surface sweep lives in
[tests/persona/run_smoke_tests.py](tests/persona/run_smoke_tests.py). Where
the persona scenarios walk one researcher workflow, the smoke test exercises
every tool, resource, and prompt against the live APIs and enforces the
surface contract: structured payloads and `next_actions` arrive intact,
errors are classified, and known rough edges (window position context,
pruned-source explanations, related-paper signals) stay fixed. Run it before
publishing or after changing the tool surface:

```bash
./.venv/bin/python tests/persona/run_smoke_tests.py            # cold cache
./.venv/bin/python tests/persona/run_smoke_tests.py --keep-cache  # reuse the cache
./.venv/bin/python tests/persona/run_smoke_tests.py --only scholar,doi
```

It exits non-zero on any failure and writes the full call record to
`tests/persona/results/smoke.json`. Semantic Scholar's shared
unauthenticated pool answers 429s aggressively, so **set
`SEMANTIC_SCHOLAR_API_KEY` before running these harnesses** - a free key
from the [Semantic Scholar API request form](https://www.semanticscholar.org/product/api#api-key-form)
gives the run a dedicated quota and keeps rate-limited calls from polluting
the results. Without a key, rate-limited calls are recorded as warnings (the
classified, retryable error is the correct behavior), but a clean run is much
harder to get.

## CI and releases

GitHub Actions runs the same gates as `build.py`, with no separate
dependency-install step: `build.py` creates the project `.venv` on the
runner and installs what each step needs (cooldown enforced):

- **CI** (`.github/workflows/ci.yml`) - lint + typecheck, then the test
  matrix (Ubuntu/macOS/Windows x Python 3.11-3.13) and the Docker
  handshake test. Runs on pushes to `main` and pull requests.
- **Release** (`.github/workflows/release.yml`) - to cut a release, bump
  `version` in `pyproject.toml` on `main`, then tag the release commit
  and push the tag (`git tag v1.2.3 && git push origin v1.2.3`). The
  `v*` tag push triggers the `build` job (`build.py package`: setup,
  lint, typecheck, test, build, plus `twine check`), which uploads the
  `dist/` artifacts; the `publish` job then uploads to PyPI via trusted
  publishing (OIDC, no stored API tokens, with sigstore attestations),
  bound to the `pypi` GitHub environment; finally the `release` job
  creates the GitHub Release for the tag with the sdist + wheel attached
  and auto-generated notes. A manual `workflow_dispatch` run builds and
  uploads the artifact but does not publish or create a release.
  One-time setup: register the repo + `release.yml` as a trusted
  publisher on pypi.org for the `paper-machete` project, with the `pypi`
  GitHub environment.
- **Dependabot** (`.github/dependabot.yml`) - weekly grouped updates for
  GitHub Actions (keeping the SHA pins current), pip, and Docker.

## Conversion cascade (internal detail)

The full LaTeX conversion cascade, in order:

1. **LaTeX tier** - LaTeX sources convert through pandoc (LaTeX → GFM) with
   `\input` inlining, `.bib` handling, and a sanity check that rejects
   suspiciously small output. Pandoc is GPLv2+, so it ships as an optional
   extra (`pip install 'paper-machete[pandoc]'`); without it, LaTeX sources
   skip straight to the fallback tiers.
2. **HTML tier** - the arXiv HTML rendering of the paper, when available.
3. **Compiled PDF in the source tree** - some submissions ship the compiled
   paper alongside the sources; the largest PDF not referenced by
   `\includegraphics` is converted. A tree containing only figure PDFs is
   skipped (converting a figure would be wrong).
4. **Downloaded arXiv PDF** - the official `/pdf` build, compiled by arXiv
   and reliably parseable, is downloaded and converted as the last resort.

Each fallback records a warning; preserve the fall-through behavior when
changing `convert.py`. For PDF-only papers, the docling tier (hifidelity
extra) runs before the HTML tier when enabled.