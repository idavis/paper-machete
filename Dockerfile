# paper-machete runs the MCP server; the cache MUST live on a mounted volume.
#
# Without a volume mount the cache vanishes between container runs:
#   docker run --rm -v ~/.cache/paper-machete:/cache -e PAPER_MACHETE_CACHE_DIR=/cache ghcr.io/<owner>/paper-machete
#
# The base image is a build argument; build.py sets it via --build-arg
# PYTHON_IMAGE (see ./build.sh docker --help).
ARG PYTHON_IMAGE=python:3.12-slim
FROM ${PYTHON_IMAGE}

WORKDIR /app

# Optional dependency extras baked into the image (comma-separated, e.g.
# "semantic,hifidelity"); build.py sets this via --build-arg EXTRAS.
# The shell expands the empty value to nothing, so the default install is
# plain `pip install .`.
ARG EXTRAS=""

# Install the package first so Docker layer caching survives source edits.
COPY pyproject.toml README.md ./
COPY src ./src
# uv resolves the hifidelity extra CPU-only by default (see [tool.uv] in
# pyproject.toml); TORCH_INDEX_URL lets a CUDA build opt back in via
# --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128.
# When PIP_INDEX_URL is set (organization mirror override), the torch index
# is not passed and --no-sources disables [tool.uv.sources] so the mirror
# handles all resolution including torch. PIP_INDEX_URL is passed as an ENV
# prefix on each install command so pip/uv read it as their standard
# feed-override variable (ARG alone is not visible to subprocesses).
ARG TORCH_INDEX_URL=""
ARG PIP_INDEX_URL=""
RUN PIP_INDEX_URL="${PIP_INDEX_URL}" pip install --no-cache-dir uv
RUN if [ -n "${EXTRAS}" ]; then \
        if [ -n "${PIP_INDEX_URL}" ]; then \
            PIP_INDEX_URL="${PIP_INDEX_URL}" \
            uv pip install --system --index-strategy unsafe-best-match \
                --no-sources ".[${EXTRAS}]"; \
        elif [ -n "${TORCH_INDEX_URL}" ]; then \
            uv pip install --system --index-strategy unsafe-best-match \
                --extra-index-url "${TORCH_INDEX_URL}" ".[${EXTRAS}]"; \
        else \
            uv pip install --system --index-strategy unsafe-best-match ".[${EXTRAS}]"; \
        fi; \
    else \
        PIP_INDEX_URL="${PIP_INDEX_URL}" \
        pip install --no-cache-dir .; \
    fi

# When the hifidelity extra is baked in, keep docling's model weights on the
# cache volume (persisted across runs) instead of the container's home dir.
# The tier itself is enabled per call via read_paper(hifidelity=true) or by
# passing -e PAPER_MACHETE_HIFIDELITY=1 at run time.
ENV DOCLING_CACHE_DIR=/cache/docling

# Run as an unprivileged user; the cache volume is owned by it.
RUN useradd --create-home mcp
USER mcp

ENV PAPER_MACHETE_CACHE_DIR=/cache
VOLUME /cache

ENTRYPOINT ["paper-machete"]
CMD []