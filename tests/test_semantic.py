"""Tests for semantic search over the local cache."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from paper_machete.semantic import (
    EmbeddingBackend,
    RemoteBackend,
    _keyword_fallback,
    close_backend,
    resolve_backend,
    semantic_search,
)


@pytest.fixture(autouse=True)
def _reset_backend_cache():
    """Keep the process-wide backend cache from leaking between tests."""
    yield
    close_backend()


class StubBackend:
    """Deterministic stub backend: maps keywords to fixed vectors."""

    name = "stub"

    def __init__(self) -> None:
        self.queries: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.queries.append(texts)
        vecs = []
        for text in texts:
            low = text.lower()
            if "quantum" in low:
                vecs.append([1.0, 0.0, 0.0])
            elif "graph" in low:
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.5, 0.5, 0.5])
        return vecs


def _cache_with_papers(cache_root: Path) -> None:
    papers = cache_root / "papers"
    papers.mkdir(parents=True)
    for pid, title, abstract in [
        ("2611.00001", "Quantum Everything", "A study of quantum phenomena."),
        ("2611.00002", "Graph Theory Basics", "Foundations of graph algorithms."),
        ("2611.00003", "Unrelated Cooking", "Recipes for pasta."),
    ]:
        d = papers / pid
        d.mkdir()
        (d / "meta.json").write_text(
            json.dumps(
                {
                    "id": pid,
                    "title": title,
                    "abstract": abstract,
                    "categories": ["quant-ph"],
                }
            )
        )


def test_semantic_search_ranks_by_similarity(tmp_path: Path) -> None:
    _cache_with_papers(tmp_path)
    backend = StubBackend()
    ranked, note = semantic_search(tmp_path, "quantum", backend=backend)
    assert note is None
    assert ranked[0][0].id == "2611.00001"
    assert ranked[0][1] == pytest.approx(1.0)
    assert ranked[-1][0].id == "2611.00002"


def test_semantic_search_empty_cache(tmp_path: Path) -> None:
    ranked, note = semantic_search(tmp_path, "anything", backend=StubBackend())
    assert ranked == []
    assert note is None


def test_semantic_search_max_results(tmp_path: Path) -> None:
    _cache_with_papers(tmp_path)
    ranked, _ = semantic_search(tmp_path, "quantum", backend=StubBackend(), max_results=2)
    assert len(ranked) == 2


def test_semantic_search_fallback_without_backend(tmp_path: Path) -> None:
    _cache_with_papers(tmp_path)
    ranked, note = _fallback_call(tmp_path, "quantum")
    assert note is not None
    assert "semantic" in note.lower()
    assert ranked and ranked[0][0].id == "2611.00001"


def _fallback_call(tmp_path: Path, query: str):
    import paper_machete.semantic as sem

    original = sem.resolve_backend
    sem.resolve_backend = lambda: None  # type: ignore[assignment]
    try:
        return sem.semantic_search(tmp_path, query, backend=None)
    finally:
        sem.resolve_backend = original  # type: ignore[assignment]


def test_keyword_fallback_scores() -> None:
    from paper_machete.cache_ops import CacheEntry

    entries = [
        CacheEntry(
            id="a",
            path=Path("/tmp/a"),
            meta={"title": "Quantum graphs", "abstract": "", "categories": "quant-ph"},
        ),
        CacheEntry(
            id="b",
            path=Path("/tmp/b"),
            meta={"title": "Cooking", "abstract": "pasta", "categories": ""},
        ),
    ]
    scored = _keyword_fallback(entries, "quantum graphs", 10)
    assert scored[0][0].id == "a"
    assert all(e.id != "b" for e, _ in scored)


def test_resolve_backend_remote_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAPER_MACHETE_EMBED_URL", "https://embed.example/v1")
    backend = resolve_backend()
    assert isinstance(backend, RemoteBackend)
    assert backend.url == "https://embed.example/v1"


def test_resolve_backend_local_when_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PAPER_MACHETE_EMBED_URL", raising=False)
    try:
        import sentence_transformers  # noqa: F401

        installed = True
    except ImportError:
        installed = False
    backend = resolve_backend()
    if installed:
        assert backend is not None and backend.name.startswith("local:")
    else:
        assert backend is None


def test_create_backend_honors_embed_model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import paper_machete.semantic as sem

    monkeypatch.delenv("PAPER_MACHETE_EMBED_URL", raising=False)
    monkeypatch.setenv(sem.EMBED_MODEL_ENV, "all-mpnet-base-v2")
    backend = sem._create_backend()
    if isinstance(backend, sem.LocalBackend):
        assert backend.model_name == "all-mpnet-base-v2"
    monkeypatch.delenv(sem.EMBED_MODEL_ENV, raising=False)
    backend = sem._create_backend()
    if isinstance(backend, sem.LocalBackend):
        assert backend.model_name == sem.DEFAULT_EMBED_MODEL


def test_backend_protocol_satisfied() -> None:
    assert isinstance(StubBackend(), EmbeddingBackend)


class TestBackendCache:
    def test_resolve_backend_is_cached(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import paper_machete.semantic as sem

        calls: list[int] = []

        def fake_create() -> StubBackend:
            calls.append(1)
            return StubBackend()

        monkeypatch.setattr(sem, "_create_backend", fake_create)
        sem.close_backend()
        first = sem.resolve_backend()
        second = sem.resolve_backend()
        assert first is second
        assert len(calls) == 1
        sem.close_backend()

    def test_close_backend_calls_close_and_clears(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import paper_machete.semantic as sem

        closed: list[bool] = []

        class ClosableBackend(StubBackend):
            def close(self) -> None:
                closed.append(True)

        monkeypatch.setattr(sem, "_create_backend", ClosableBackend)
        sem.close_backend()
        backend = sem.resolve_backend()
        assert sem._backend is backend
        sem.close_backend()
        assert closed == [True]
        assert sem._backend is None
