"""Semantic search over the local cache and live API results.

Local sentence-transformers default backend, optional remote embedding
API opt-in via config. Degrades gracefully to keyword matching over cached
metadata when no backend is available. `rank_by_similarity` reranks any
list of (label, text) candidates by embedding similarity to a query.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

from paper_machete.cache_ops import CacheEntry, list_cache


@runtime_checkable
class EmbeddingBackend(Protocol):
    """Backend interface so local/remote choice is configuration, not code."""

    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


# Default local embedding model: any sentence-transformers model name works.
# Small (~80 MB), fast, 384-dim; override with PAPER_MACHETE_EMBED_MODEL.
DEFAULT_EMBED_MODEL: str = "all-MiniLM-L6-v2"
EMBED_MODEL_ENV: str = "PAPER_MACHETE_EMBED_MODEL"


@dataclass
class LocalBackend:
    """sentence-transformers backend."""

    model_name: str = DEFAULT_EMBED_MODEL
    _model: Any = None

    @property
    def name(self) -> str:
        return f"local:{self.model_name}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        from sentence_transformers import SentenceTransformer

        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return [list(map(float, v)) for v in self._model.encode(texts)]


@dataclass
class RemoteBackend:
    """Optional remote embedding API (explicit opt-in; sends text to a third party)."""

    url: str
    api_key_env: str = "PAPER_MACHETE_EMBED_API_KEY"
    _http: Any = None

    @property
    def name(self) -> str:
        return f"remote:{self.url}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        import httpx

        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise RuntimeError(f"Remote embedding backend requires {self.api_key_env} to be set.")
        if self._http is None:
            self._http = httpx.Client(timeout=30.0)
        response = self._http.post(
            self.url,
            json={"input": texts},
            headers={"Authorization": f"Bearer {api_key}"},
        )
        response.raise_for_status()
        data = response.json()
        items = data.get("data") if isinstance(data, dict) else None
        if not isinstance(items, list):
            raise RuntimeError(
                f"Remote embedding API at {self.url} returned an unexpected "
                "response shape (no 'data' list)."
            )
        try:
            return [item["embedding"] for item in items]
        except (KeyError, TypeError) as exc:
            raise RuntimeError(
                f"Remote embedding API at {self.url} returned entries without 'embedding' fields."
            ) from exc

    def close(self) -> None:
        """Release the underlying HTTP client, if one was created."""
        if self._http is not None:
            self._http.close()
            self._http = None


# Cached resolved backend so repeated searches reuse one instance (and one
# HTTP client for RemoteBackend) instead of leaking a client per call.
_backend: EmbeddingBackend | None = None


def resolve_backend() -> EmbeddingBackend | None:
    """Resolve the configured backend, or None when unavailable.

    The resolved backend is cached process-wide; `close_backend()` releases
    it (wired into the server lifespan).
    """
    global _backend
    if _backend is None:
        _backend = _create_backend()
    return _backend


def _create_backend() -> EmbeddingBackend | None:
    remote_url = os.environ.get("PAPER_MACHETE_EMBED_URL")
    if remote_url:
        return cast(EmbeddingBackend, RemoteBackend(url=remote_url))
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return None
    model_name = os.environ.get(EMBED_MODEL_ENV) or DEFAULT_EMBED_MODEL
    return cast(EmbeddingBackend, LocalBackend(model_name=model_name))


def close_backend() -> None:
    """Close and clear the cached backend, if one was created."""
    global _backend
    if _backend is not None:
        close = getattr(_backend, "close", None)
        if callable(close):
            close()
        _backend = None


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _entry_text(entry: CacheEntry) -> str:
    """Index abstracts by default; full markdown only when cheaply available."""
    abstract = entry.meta.get("abstract") or ""
    title = entry.title or ""
    return f"{title}\n{abstract}".strip()


def semantic_search(
    cache_root: Path,
    query: str,
    backend: EmbeddingBackend | None = None,
    max_results: int = 10,
) -> tuple[list[tuple[CacheEntry, float]], str | None]:
    """Rank cached papers by embedding similarity to `query`.

    Returns `(ranked, degradation_note)`. When no backend is available, falls
    back to keyword matching over cached metadata and returns a note explaining
    how to enable a backend.
    """
    entries = list_cache(cache_root)
    if not entries:
        return [], None

    if backend is None:
        backend = resolve_backend()

    if backend is None:
        note = (
            "No embedding backend available. Enable semantic search by "
            "installing the 'semantic' extra (pip install 'paper-machete[semantic]') "
            "for the local sentence-transformers backend, or set "
            "PAPER_MACHETE_EMBED_URL to opt in to a remote embedding API (note: "
            "this sends query and cache text to a third party). "
            "Falling back to keyword matching."
        )
        return _keyword_fallback(entries, query, max_results), note

    query_vec = backend.embed([query])[0]
    texts = [_entry_text(e) for e in entries]
    doc_vecs = backend.embed(texts)
    scored = sorted(
        ((entry, _cosine(query_vec, vec)) for entry, vec in zip(entries, doc_vecs)),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return scored[:max_results], None


def _keyword_fallback(
    entries: list[CacheEntry], query: str, max_results: int
) -> list[tuple[CacheEntry, float]]:
    """Keyword matching over cached metadata (fallback)."""
    terms = [t.lower() for t in query.split() if len(t) > 2]
    scored: list[tuple[CacheEntry, float]] = []
    for entry in entries:
        haystack = " ".join(
            str(entry.meta.get(k, "")) for k in ("title", "abstract", "categories")
        ).lower()
        score = sum(1 for t in terms if t in haystack)
        if score > 0:
            scored.append((entry, score / max(len(terms), 1)))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:max_results]


def rank_by_similarity(
    query: str,
    candidates: list[tuple[str, str]],
    backend: EmbeddingBackend | None = None,
    max_results: int = 10,
) -> tuple[list[tuple[str, float]], str | None]:
    """Rerank `(label, text)` candidates by embedding similarity to `query`.

    Returns `(ranked, degradation_note)` where `ranked` pairs each label with
    its cosine similarity. When no embedding backend is available, falls back
    to keyword matching and returns a note explaining how to enable a backend.
    """
    if not candidates:
        return [], None

    if backend is None:
        backend = resolve_backend()

    if backend is None:
        note = (
            "No embedding backend available. Enable semantic search by "
            "installing the 'semantic' extra (pip install 'paper-machete[semantic]') "
            "for the local sentence-transformers backend, or set "
            "PAPER_MACHETE_EMBED_URL to opt in to a remote embedding API (note: "
            "this sends query and candidate text to a third party). "
            "Falling back to keyword matching."
        )
        return _keyword_rank(candidates, query, max_results), note

    query_vec = backend.embed([query])[0]
    doc_vecs = backend.embed([text for _label, text in candidates])
    scored = sorted(
        ((label, _cosine(query_vec, vec)) for (label, _text), vec in zip(candidates, doc_vecs)),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return scored[:max_results], None


def _keyword_rank(
    candidates: list[tuple[str, str]], query: str, max_results: int
) -> list[tuple[str, float]]:
    """Keyword matching over candidate text (fallback)."""
    terms = [t.lower() for t in query.split() if len(t) > 2]
    scored: list[tuple[str, float]] = []
    for label, text in candidates:
        haystack = text.lower()
        score = sum(1 for t in terms if t in haystack)
        if score > 0:
            scored.append((label, score / max(len(terms), 1)))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:max_results]
