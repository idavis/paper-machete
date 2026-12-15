#!/usr/bin/env python3
"""Build, test, lint, and package driver for paper-machete.

Single entry point for the development workflow. `build.sh` and `build.bat`
forward their arguments here unchanged, so every command works the same on
macOS/Linux and Windows.

Commands
--------
  setup            Create/refresh the .venv and install the package with dev extras.
  lint             Run ruff check (and format --check when available).
  test             Run the pytest suite (live arXiv tests deselected by default).
  build            Build sdist + wheel into dist/.
  docker           Build the container image (cache lives on a mounted volume).
  docker-test      Build the image, then run a stdio handshake inside the container.
  package          setup -> lint -> test -> build (full local pipeline).
  clean            Remove dist/, build caches, and __pycache__ trees.
  all              clean -> package -> docker-test (full release pipeline).

Global flags
------------
  --python PATH    Interpreter used to run this script (default: current python3).
  --venv PATH      Virtualenv location (default: .venv).
  --image NAME     Docker image name (default: paper-machete:dev).
  --tag TAG        Extra image tag, repeatable.
  --python-image   Base image for the container build (default: python:3.12-slim).
  --extra NAME     Optional dependency extra to bake into the image, repeatable
                   (pandoc, semantic, hifidelity). docker-test verifies the extras.
  --cuda           With --extra hifidelity, pull CUDA-enabled torch from the
                   PyTorch cu128 index instead of the CPU-only default.
  --no-cache       Pass --no-cache to the container build.
  --live           Include live arXiv API tests.
  --strict         Fail lint on any finding (CI/release use this; the default
                   reports without failing - use `format` to fix).
  --jobs N         Parallel workers for pytest-xdist when installed.
  -q, --quiet      Less output.
  -v, --verbose    More output.
  -h, --help       Show this help.

Pass-through
------------
  test/lint/format/typecheck accept extra arguments after `--`, forwarded to
  the underlying tool for targeted runs, e.g.:
    ./build.sh test -- tests/test_ids.py -k normalize
    ./build.sh lint -- src/paper_machete/ids.py
    ./build.sh typecheck -- src/paper_machete/ids.py
  For test, the arguments are appended to the pytest invocation; for lint and
  format they replace the default target paths; for typecheck they are
  appended to the pyright invocation.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_IMAGE = "paper-machete:dev"
DEFAULT_VENV = ".venv"
DEFAULT_PYTHON_IMAGE = "python:3.12-slim"
# PyTorch CUDA wheel index used when --cuda is passed with --extra hifidelity.
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu128"
# Optional dependency extras declared in pyproject.toml; keep in sync with
# [project.optional-dependencies] (dev is host-only and not a container extra).
# The value is the import module name used by docker-test to verify the extra.
EXTRAS: dict[str, str] = {
    "pandoc": "pypandoc",
    "semantic": "sentence_transformers",
    "hifidelity": "docling",
}

ALL_EXTRAS: list[str] = sorted(EXTRAS)


# --------------------------------------------------------------------------
# Process helpers
# --------------------------------------------------------------------------


@dataclass
class Options:
    venv: Path = Path(DEFAULT_VENV)
    image: str = DEFAULT_IMAGE
    python_image: str = DEFAULT_PYTHON_IMAGE
    extras: list[str] = field(default_factory=list)
    cuda: bool = False
    tags: list[str] = field(default_factory=list)
    no_cache: bool = False
    live: bool = False
    strict: bool = False
    jobs: int | None = None
    quiet: bool = False
    verbose: bool = False
    dry_run: bool = False
    # Extra arguments forwarded to the underlying tool after `--` (test/lint/
    # format/typecheck only); e.g. `./build.sh test -- tests/test_ids.py -k ids`.
    passthrough: list[str] = field(default_factory=list)


class BuildError(RuntimeError):
    """A pipeline step failed; the driver stops with a non-zero exit code."""


def log(msg: str, opts: Options) -> None:
    if not opts.quiet:
        print(msg, flush=True)


def run(
    cmd: list[str],
    opts: Options,
    *,
    cwd: Path = ROOT,
    check: bool = True,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a command, streaming output. Raises BuildError when check and it fails."""
    display = " ".join(cmd)
    log(f"$ {display}", opts)
    if opts.dry_run:
        return subprocess.CompletedProcess(cmd, 0, "", "")
    merged = {**os.environ, **(env or {})}
    # This script is named build.py, which shadows the PyPI `build` package
    # for any child process started from the repo root. Run such commands
    # from a scratch directory instead.
    result = subprocess.run(cmd, cwd=cwd, env=merged, text=True)
    if check and result.returncode != 0:
        raise BuildError(f"command failed with exit {result.returncode}: {display}")
    return result


def venv_python(opts: Options) -> Path:
    """Interpreter inside the project virtualenv.

    Every step runs against the venv; when it does not exist yet, the
    steps create it on demand (setup does the full dev install, the other
    steps install just the tool they need).
    """
    if venv_python_or_none(opts) is None:
        log(f"Creating virtualenv at {opts.venv}", opts)
        run([sys.executable, "-m", "venv", str(opts.venv)], opts)
    return venv_python_or_none(opts)  # type: ignore[return-value]


def venv_python_or_none(opts: Options) -> Path | None:
    """Interpreter inside the project virtualenv, or None when absent."""
    if os.name == "nt":
        py = opts.venv / "Scripts" / "python.exe"
    else:
        py = opts.venv / "bin" / "python"
    return py if py.exists() else None


def venv_bin(opts: Options, name: str) -> str:
    """Executable name inside the venv, resolved for the host platform."""
    if os.name == "nt":
        return str(opts.venv / "Scripts" / f"{name}.exe")
    return str(opts.venv / "bin" / name)


def venv_module(opts: Options, module: str) -> list[str]:
    """`python -m <module>` for the venv interpreter."""
    return [str(venv_python(opts)), "-m", module]


def pip_supports_cooldown(python: Path) -> bool:
    """Whether this interpreter's pip accepts --uploaded-prior-to (pip >= 26.1).

    Older pips treat the option as unknown and exit with a usage error, so
    the cooldown flag must only be passed when the installed pip supports
    it. The probe runs from a scratch cwd (this script is named build.py
    and would shadow a same-named installed package at the repo root).
    """
    with tempfile.TemporaryDirectory() as scratch:
        probe = subprocess.run(
            [str(python), "-m", "pip", "install", "--help"],
            cwd=scratch,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    return probe.returncode == 0 and "--uploaded-prior-to" in probe.stdout


def ensure_pip_cooldown(opts: Options, py: Path) -> None:
    """Make sure the venv's pip supports the cooldown flag, upgrading it if not.

    The pip fallback path always installs with --uploaded-prior-to=P7D,
    which requires pip >= 26.1. When the venv's pip is older, upgrade it
    (the cooldown applies to dependency resolution, not to upgrading pip
    itself) and fail loudly if the upgrade cannot produce a supporting pip
    - never silently drop the cooldown.
    """
    if pip_supports_cooldown(py):
        return
    log("venv pip lacks --uploaded-prior-to; upgrading pip", opts)
    run([str(py), "-m", "pip", "install", "--upgrade", "pip>=26.1"], opts)
    if not pip_supports_cooldown(py):
        raise BuildError(
            f"pip in {opts.venv} still does not support --uploaded-prior-to "
            "after the upgrade; the 7-day dependency cooldown cannot be "
            "enforced. Install uv (preferred) or upgrade pip manually."
        )


def venv_pip(opts: Options) -> list[str]:
    """Install command for the venv: `uv pip` when uv is on PATH, else pip.

    Both forms carry the 7-day dependency cooldown: uv via --exclude-newer
    (it does not read [tool.uv] from pyproject.toml; the repo-root uv.toml
    is a backstop for bare invocations), pip via --uploaded-prior-to
    (pip >= 26.1; ensure_pip_cooldown upgrades an older pip on demand).
    uv is preferred because it enforces the cooldown on every index, while
    pip silently skips the filter on indexes without upload-time metadata.
    """
    uv = shutil.which("uv")
    if uv:
        # The explicit --exclude-newer is required: `uv pip` does not read
        # [tool.uv] from pyproject.toml (only uv.toml / CLI / env), so the
        # cooldown must be passed on the command line.
        return [
            uv,
            "pip",
            "install",
            "--python",
            str(venv_python(opts)),
            "--exclude-newer",
            "7 days",
        ]
    py = venv_python(opts)
    if (
        subprocess.run(
            [str(py), "-m", "pip", "--version"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    ):
        ensure_pip_cooldown(opts, py)
        return [str(py), "-m", "pip", "install", "--uploaded-prior-to=P7D"]
    raise BuildError(
        f"no uv on PATH and no pip in {opts.venv}; install uv or recreate "
        "the venv with `python -m venv`"
    )


def have(module: str, python: Path) -> bool:
    # Probe from a scratch cwd: this script is named build.py and would
    # shadow a same-named installed package when the repo root is on the path.
    with tempfile.TemporaryDirectory() as scratch:
        return (
            subprocess.run(
                [str(python), "-c", f"import {module}"],
                cwd=scratch,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        )


def container_cli() -> str:
    """Container CLI to use: docker when present, else podman."""
    for candidate in ("docker", "podman"):
        if shutil.which(candidate):
            return candidate
    raise BuildError("neither docker nor podman is on PATH")


# --------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------


def step_setup(opts: Options) -> None:
    """Create the virtualenv and install the package with dev extras."""
    # venv_pip upgrades an old pip to one that supports the cooldown flag.
    pip = venv_pip(opts)
    run([*pip, "-e", ".[dev]"], opts)


def step_lint(opts: Options) -> None:
    """Ruff check, plus format --check when ruff supports it.

    With pass-through arguments (`-- ...`), they replace the default target
    paths for both ruff invocations, e.g. `./build.sh lint -- src/paper_machete`.

    Default (non-strict) mode reports findings without failing the step, so
    a user can run it as a quick health check; `--strict` (used by CI and
    the release pipeline) fails on any lint error or unformatted file.
    `./build.sh format` rewrites everything in place.
    """
    py = venv_python(opts)
    if not have("ruff", py):
        log("ruff not installed in the venv; installing it", opts)
        run([*venv_pip(opts), "ruff"], opts)
    targets = opts.passthrough or ["src", "tests", "build.py"]
    run([venv_bin(opts, "ruff"), "check", *targets], opts, check=opts.strict)
    run([venv_bin(opts, "ruff"), "format", "--check", *targets], opts, check=opts.strict)


def step_format(opts: Options) -> None:
    """Rewrite source files with ruff format and ruff check --fix.

    With pass-through arguments (`-- ...`), they replace the default target
    paths for both ruff invocations.
    """
    py = venv_python(opts)
    if not have("ruff", py):
        log("ruff not installed in the venv; installing it", opts)
        run([*venv_pip(opts), "ruff"], opts)
    targets = opts.passthrough or ["src", "tests", "build.py"]
    run([venv_bin(opts, "ruff"), "format", *targets], opts)
    run([venv_bin(opts, "ruff"), "check", "--fix", *targets], opts)


def step_test(opts: Options) -> None:
    """Pytest suite. Live arXiv tests are deselected unless --live.

    With pass-through arguments (`-- ...`), they are appended to the pytest
    invocation, e.g. `./build.sh test -- tests/test_ids.py -k normalize`.
    """
    py = venv_python(opts)
    if not have("pytest", py) or not have("mcp", py):
        # The suite needs the package itself plus its dev extras; a bare
        # venv (created on demand by an earlier step) only has the tool.
        log("dev dependencies missing from the venv; installing them", opts)
        run([*venv_pip(opts), "-e", ".[dev]"], opts)
    args = [str(py), "-m", "pytest", "-q"]
    if opts.jobs:
        args += ["-n", str(opts.jobs)]
    if opts.verbose:
        args.append("-v")
    if opts.live:
        args.append("--live")
    args += opts.passthrough
    run(args, opts)


def step_typecheck(opts: Options) -> None:
    """Pyright static type checking over src, tests, and build.py.

    With pass-through arguments (`-- ...`), they are appended to the pyright
    invocation, e.g. `./build.sh typecheck -- src/paper_machete/ids.py`.
    """
    py = venv_python(opts)
    if not have("pyright", py) or not have("mcp", py):
        # Pyright needs the package's own dependencies resolvable (mcp,
        # httpx, ...); a bare venv (created on demand by an earlier step)
        # only has pyright itself.
        log("dependencies missing from the venv; installing them", opts)
        run([*venv_pip(opts), "-e", ".[dev]"], opts)
    run([venv_bin(opts, "pyright"), *opts.passthrough], opts)


def step_build(opts: Options) -> None:
    """Build sdist and wheel with the declared hatchling backend."""
    py = venv_python(opts)
    if not have("build", py):
        run([*venv_pip(opts), "build"], opts)
    dist = ROOT / "dist"
    if dist.is_dir() and not opts.dry_run:
        shutil.rmtree(dist)
    # Run from a scratch cwd: this script is named build.py and would shadow
    # the PyPI `build` package when the repo root is on sys.path.
    with tempfile.TemporaryDirectory() as scratch:
        run([*venv_module(opts, "build"), str(ROOT)], opts, cwd=Path(scratch))
    wheels = sorted(dist.glob("*.whl"))
    sdists = sorted(dist.glob("*.tar.gz"))
    log(f"Built {len(wheels)} wheel(s) and {len(sdists)} sdist(s) in dist/", opts)
    for artifact in [*sdists, *wheels]:
        log(f"  {artifact.relative_to(ROOT)}", opts)


def step_docker(opts: Options) -> None:
    """Build the container image."""
    cli = container_cli()
    # Expand "all" to every known extra.
    build_extras = list(opts.extras)
    if "all" in build_extras:
        build_extras = sorted(set(build_extras) | set(ALL_EXTRAS))
    # Map the user-facing "hifidelity" extra to the CPU or CUDA variant that
    # actually pulls torch. The Dockerfile uses the index URL to select which
    # PyTorch wheel set uv resolves from.
    if "hifidelity" in build_extras:
        build_extras.remove("hifidelity")
        build_extras.append("hifidelity-cuda" if opts.cuda else "hifidelity-cpu")
    # Respect PIP_INDEX_URL: when an organization sets a secure mirror override,
    # don't pass our torch index URL - let the mirror handle all resolution.
    torch_index = ""
    if opts.cuda and not os.environ.get("PIP_INDEX_URL"):
        torch_index = TORCH_CUDA_INDEX
    cmd = [
        cli,
        "build",
        "-t",
        opts.image,
        "-f",
        "Dockerfile",
        "--build-arg",
        f"PYTHON_IMAGE={opts.python_image}",
        "--build-arg",
        f"EXTRAS={','.join(build_extras)}",
        "--build-arg",
        f"TORCH_INDEX_URL={torch_index}",
    ]
    # Forward PIP_INDEX_URL into the build so the Dockerfile can detect it.
    pip_index_url = os.environ.get("PIP_INDEX_URL", "")
    if pip_index_url:
        cmd += ["--build-arg", f"PIP_INDEX_URL={pip_index_url}"]
    cmd.append(".")
    if opts.no_cache:
        cmd.append("--no-cache")
    for tag in opts.tags:
        cmd += ["-t", tag]
    run(cmd, opts)
    log(f"Image {opts.image} built with {cli}", opts)


def step_docker_test(opts: Options) -> None:
    """Build the image, then verify a real stdio MCP handshake inside it."""
    step_docker(opts)
    cli = container_cli()
    # Expand "all" for the import checks below.
    effective_extras = set(opts.extras)
    if "all" in effective_extras:
        effective_extras |= set(ALL_EXTRAS)
    # The handshake script drives the server over stdio and asserts the tool
    # surface, which is the check that the image is actually runnable. When
    # extras were requested, it also verifies their modules import inside the
    # image, that the semantic backend resolves to the local backend, and that
    # the docling tier is wired (raises a ConversionError on a missing PDF).
    checks = "".join(
        f"import {module}  # extra: {extra}\n"
        for extra, module in sorted(EXTRAS.items())
        if extra in effective_extras
    )
    semantic_check = (
        "from paper_machete.semantic import resolve_backend\n"
        "backend = resolve_backend()\n"
        'assert backend is not None and backend.name.startswith("local:"), backend\n'
        if "semantic" in effective_extras
        else ""
    )
    # Torch build assertion: the default image must carry the CPU-only wheel
    # (no CUDA deps); --cuda images carry a CUDA build.
    if "hifidelity" in effective_extras:
        if opts.cuda:
            torch_assert = (
                "import torch\n"
                'assert "+cu" in torch.__version__, (\n'
                '    f"expected a CUDA torch build, got {torch.__version__}")\n'
                'print(f"torch build: {torch.__version__} (CUDA)")\n'
            )
        else:
            torch_assert = (
                "import torch\n"
                'assert "+cpu" in torch.__version__, (\n'
                '    f"expected a CPU-only torch build, got {torch.__version__}")\n'
                'print(f"torch build: {torch.__version__} (CPU)")\n'
            )
        hifidelity_check = (
            "from paper_machete.convert import convert_docling, hifidelity_enabled\n"
            "from paper_machete.convert import ConversionError\n"
            "import pathlib\n"
            "assert not hifidelity_enabled()  # tier is opt-in per call\n"
            "try:\n"
            '    convert_docling(pathlib.Path("/nonexistent.pdf"))\n'
            "except ConversionError as exc:\n"
            '    assert "docling conversion failed" in str(exc), exc\n'
            "else:\n"
            "    raise AssertionError('docling tier did not raise on a missing PDF')\n"
            + torch_assert
        )
    else:
        hifidelity_check = ""
    handshake = f"""
import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

EXPECTED = {{
    "search_papers", "get_metadata", "read_paper", "get_paper_outline",
    "read_paper_section", "list_cached_papers", "get_paper_formats",
    "get_latex_source", "prune_cache_sources", "export_citations",
    "find_related_papers", "semantic_search", "add_watch", "list_watches",
    "remove_watch", "check_watches",
}}

{checks}{semantic_check}{hifidelity_check}
async def main() -> None:
    params = StdioServerParameters(command="paper-machete", args=[])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            info = await session.initialize()
            assert info.server_info.name == "paper-machete", info.server_info
            tools = await session.list_tools()
            names = {{t.name for t in tools.tools}}
            missing = EXPECTED - names
            assert not missing, f"missing tools: {{sorted(missing)}}"
            templates = await session.list_resource_templates()
            uris = {{t.uri_template for t in templates.resource_templates}}
            assert "arxiv://paper/{{id}}" in uris, uris
            print(f"handshake OK: {{len(names)}} tools, {{len(uris)}} resource template")

anyio.run(main)
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as handle:
        handle.write(handshake)
        script = handle.name
    try:
        run(
            [
                cli,
                "run",
                "--rm",
                "-i",
                "--entrypoint",
                "python",
                # The image runs as the non-root `mcp` user; the handshake
                # script is a host temp file owned by the invoking user, so
                # run as that user's uid to keep the bind mount readable.
                # (Docker Desktop on Windows maps host files through its VM
                # in a way the non-root user can read, so no -u there.)
                *(["-u", f"{os.getuid()}:{os.getgid()}"] if os.name != "nt" else []),
                "-v",
                f"{script}:/tmp/handshake.py:ro",
                "-e",
                "PAPER_MACHETE_CACHE_DIR=/cache",
                opts.image,
                "/tmp/handshake.py",
            ],
            opts,
        )
    finally:
        Path(script).unlink(missing_ok=True)


def step_clean(opts: Options) -> None:
    """Remove build artifacts and caches (keeps .venv)."""
    targets = ["dist", "build", ".pytest_cache", ".ruff_cache"]
    for name in targets:
        path = ROOT / name
        if path.exists() and not opts.dry_run:
            shutil.rmtree(path)
            log(f"Removed {name}/", opts)
    if not opts.dry_run:
        removed = 0
        for cache in ROOT.rglob("__pycache__"):
            if ".venv" in cache.parts:
                continue
            shutil.rmtree(cache, ignore_errors=True)
            removed += 1
        if removed:
            log(f"Removed {removed} __pycache__ director{'y' if removed == 1 else 'ies'}", opts)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

COMMANDS: dict[str, tuple[str, object]] = {
    "setup": ("Create the venv and install the package with dev extras", step_setup),
    "lint": ("Run ruff check over src, tests, and build.py", step_lint),
    "format": ("Rewrite source files with ruff format and ruff check --fix", step_format),
    "typecheck": ("Run pyright static type checks", step_typecheck),
    "test": ("Run the pytest suite", step_test),
    "build": ("Build sdist and wheel into dist/", step_build),
    "docker": ("Build the container image", step_docker),
    "docker-test": ("Build the image and run a stdio handshake inside it", step_docker_test),
    "package": ("setup -> lint -> typecheck -> test -> build", None),
    "clean": ("Remove dist/ and caches", step_clean),
    "all": ("clean -> package -> docker-test", None),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build.py",
        description="Build, test, lint, and package driver for paper-machete.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Commands:\n"
        + "\n".join(f"  {name:<12} {desc}" for name, (desc, _) in COMMANDS.items()),
    )
    parser.add_argument("command", choices=sorted(COMMANDS), help="what to do")
    parser.add_argument(
        "--venv",
        type=Path,
        default=Path(DEFAULT_VENV),
        help=f"virtualenv path (default: {DEFAULT_VENV})",
    )
    parser.add_argument(
        "--image", default=DEFAULT_IMAGE, help=f"container image name (default: {DEFAULT_IMAGE})"
    )
    parser.add_argument("--tag", action="append", default=[], help="extra image tag (repeatable)")
    parser.add_argument(
        "--python-image",
        default=DEFAULT_PYTHON_IMAGE,
        help=f"base image for the container build (default: {DEFAULT_PYTHON_IMAGE})",
    )
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        choices=[*sorted(EXTRAS), "all"],
        help=f"optional dependency extra to bake into the image (repeatable; one of: "
        f"{', '.join([*sorted(EXTRAS), 'all'])}; 'all' expands to every extra)",
    )
    parser.add_argument(
        "--cuda",
        action="store_true",
        help="with --extra hifidelity, pull CUDA-enabled torch from the PyTorch "
        "cu128 index instead of the CPU-only default",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="pass --no-cache to the container build"
    )
    parser.add_argument("--live", action="store_true", help="include live arXiv API tests")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="fail lint on any finding (CI/release use this; the default "
        "reports without failing - use `format` to fix)",
    )
    parser.add_argument("--jobs", type=int, default=None, help="pytest-xdist worker count")
    parser.add_argument(
        "--dry-run", action="store_true", help="print commands without running them"
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="less output")
    parser.add_argument("-v", "--verbose", action="store_true", help="more output")
    # NARGS="*" (not REMAINDER): REMAINDER swallows every later token, so
    # `lint --strict -- src/x.py` would forward --strict to the tool. With
    # "*", build.py's own flags parse normally and only the tokens after
    # `--` are forwarded.
    parser.add_argument(
        "passthrough",
        nargs="*",
        metavar="-- ARGS",
        help=(
            "extra arguments forwarded to the underlying tool after '--' "
            "(test/lint/format/typecheck only), e.g. "
            "`./build.sh test -- tests/test_ids.py -k normalize`"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Drop the leading '--' separator; everything after it is pass-through.
    passthrough = [a for a in args.passthrough if a != "--"]
    if args.command not in ("test", "lint", "format", "typecheck") and passthrough:
        print(
            f"error: pass-through arguments are only supported for test, lint, "
            f"format, and typecheck (got: {args.command})",
            file=sys.stderr,
        )
        return 2
    opts = Options(
        venv=args.venv,
        image=args.image,
        python_image=args.python_image,
        extras=list(args.extra),
        cuda=args.cuda,
        tags=list(args.tag),
        no_cache=args.no_cache,
        live=args.live,
        strict=args.strict,
        jobs=args.jobs,
        quiet=args.quiet,
        verbose=args.verbose,
        dry_run=args.dry_run,
        passthrough=passthrough,
    )
    if not opts.venv.is_absolute():
        opts.venv = ROOT / opts.venv

    pipelines: dict[str, list[str]] = {
        "package": ["setup", "lint", "typecheck", "test", "build"],
        "all": ["clean", "setup", "lint", "typecheck", "test", "build", "docker-test"],
    }
    steps = pipelines.get(args.command, [args.command])
    # The package pipelines are the release gate: lint must fail on any
    # finding there, regardless of whether --strict was passed.
    if args.command in pipelines:
        opts.strict = True

    log(f"paper-machete build: {' -> '.join(steps)}", opts)
    try:
        for name in steps:
            _, fn = COMMANDS[name]
            log(f"\n=== {name} ===", opts)
            fn(opts)  # type: ignore[misc]
    except BuildError as exc:
        print(f"\nFAILED: {exc}", file=sys.stderr)
        return 1
    log("\nOK", opts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
