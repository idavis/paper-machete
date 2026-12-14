"""Tests for topic watches and new-paper alerts."""

from __future__ import annotations

import json
from pathlib import Path

from paper_machete.arxiv_client import PaperRecord
from paper_machete.watches import (
    add_watch,
    check_watches,
    load_watches,
    remove_watch,
)


def _record(pid: str, title: str) -> PaperRecord:
    return PaperRecord(
        id=pid,
        title=title,
        authors=["A. Author"],
        abstract="",
        categories=["cs.LG"],
        comment=None,
        journal_ref=None,
        doi=None,
        published="2026-12-01",
        updated="2026-12-01",
        primary_category="cs.LG",
        links={},
    )


class StubClient:
    """Stubbed API client returning scripted search results."""

    def __init__(self, pages: list[list[PaperRecord]]) -> None:
        self.pages = pages
        self.calls: list[str] = []

    def search(
        self,
        query: str,
        start: int = 0,
        max_results: int = 20,
        sort_by: str = "relevance",
        order: str = "descending",
    ) -> list[PaperRecord]:
        self.calls.append(query)
        return self.pages.pop(0) if self.pages else []


def test_watch_crud_persists(tmp_path: Path) -> None:
    watch = add_watch(tmp_path, "diffusion models", category="cs.LG")
    assert watch.id and watch.query == "diffusion models"

    # Reload from disk (server is stateless between calls).
    watches = load_watches(tmp_path)
    assert len(watches) == 1
    assert watches[0].id == watch.id
    assert watches[0].category == "cs.LG"

    assert remove_watch(tmp_path, watch.id) is True
    assert remove_watch(tmp_path, watch.id) is False
    assert load_watches(tmp_path) == []


def test_watch_state_file_shape(tmp_path: Path) -> None:
    add_watch(tmp_path, "quantum")
    data = json.loads((tmp_path / "watches.json").read_text())
    assert "watches" in data
    assert data["watches"][0]["query"] == "quantum"
    assert data["watches"][0]["seen_ids"] == []


def test_check_watches_first_check_reports_current(tmp_path: Path) -> None:
    add_watch(tmp_path, "graph neural", category="cs.LG")
    client = StubClient([[_record("2611.00001", "New GNN paper")]])
    results = check_watches(tmp_path, client)
    assert len(results) == 1
    watch, new = results[0]
    assert [r.id for r in new] == ["2611.00001"]
    assert watch.last_checked is not None
    # Category is folded into the search query.
    assert client.calls == ["cat:cs.LG AND graph neural"]


def test_check_watches_delta_detection(tmp_path: Path) -> None:
    add_watch(tmp_path, "transformers")
    client = StubClient(
        [
            [_record("2611.00001", "Paper one"), _record("2611.00002", "Paper two")],
            [_record("2611.00001", "Paper one"), _record("2611.00003", "Paper three")],
        ]
    )
    # First check: both current results are new.
    _, new1 = check_watches(tmp_path, client)[0]
    assert {r.id for r in new1} == {"2611.00001", "2611.00002"}
    # Second check: only the unseen paper is new.
    _, new2 = check_watches(tmp_path, client)[0]
    assert [r.id for r in new2] == ["2611.00003"]


def test_check_watches_no_watches(tmp_path: Path) -> None:
    client = StubClient([])
    assert check_watches(tmp_path, client) == []
    assert client.calls == []


def test_check_watches_updates_seen_ids_on_disk(tmp_path: Path) -> None:
    add_watch(tmp_path, "rl")
    client = StubClient([[_record("2611.00009", "RL paper")]])
    check_watches(tmp_path, client)
    watch = load_watches(tmp_path)[0]
    assert watch.seen_ids == ["2611.00009"]
    assert watch.last_checked is not None


def test_save_watches_leaves_no_temp_file(tmp_path: Path) -> None:
    add_watch(tmp_path, "atomic write")
    leftovers = list(tmp_path.glob("watches.json*"))
    assert [p.name for p in leftovers] == ["watches.json"]
