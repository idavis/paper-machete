"""Topic watches and new-paper alerts.

Poll-on-demand - `check_watches` is invoked by the client; the server
runs no background scheduler. Watch state persists as JSON under the cache
root.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

from paper_machete.arxiv_client import PaperRecord
from paper_machete.cache_ops import write_text_atomic
from paper_machete.limits import DEFAULT_WATCH_RESULTS


class SearchClient(Protocol):
    """The search surface `check_watches` needs, so test stubs can stand in."""

    def search(
        self,
        query: str,
        start: int = 0,
        max_results: int = DEFAULT_WATCH_RESULTS,
        sort_by: str = "relevance",
        order: str = "descending",
    ) -> list[PaperRecord]: ...


@dataclass
class Watch:
    """A topic watch: query + optional category + cadence hint."""

    id: str
    query: str
    category: str | None = None
    cadence: str = "daily"  # informational hint; checks are poll-on-demand
    last_checked: float | None = None
    seen_ids: list[str] = field(default_factory=list)
    name: str | None = None  # optional caller-chosen label

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Watch":
        return cls(
            id=data["id"],
            query=data["query"],
            category=data.get("category"),
            cadence=data.get("cadence", "daily"),
            last_checked=data.get("last_checked"),
            seen_ids=list(data.get("seen_ids", [])),
            name=data.get("name"),
        )


# Cap on remembered IDs per watch so the state file stays bounded while
# still covering more than one page of results between checks.
SEEN_IDS_CAP: int = 500


def _watches_path(cache_root: Path) -> Path:
    return cache_root / "watches.json"


def load_watches(cache_root: Path) -> list[Watch]:
    path = _watches_path(cache_root)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return [Watch.from_dict(item) for item in data.get("watches", [])]


def _save_watches(cache_root: Path, watches: list[Watch]) -> None:
    cache_root.mkdir(parents=True, exist_ok=True)
    write_text_atomic(
        _watches_path(cache_root),
        json.dumps({"watches": [w.to_dict() for w in watches]}, indent=2),
    )


def add_watch(
    cache_root: Path,
    query: str,
    category: str | None = None,
    cadence: str = "daily",
    name: str | None = None,
) -> Watch:
    """Create a watch. `name` is an optional caller-chosen label."""
    watch = Watch(
        id=uuid.uuid4().hex[:8], query=query, category=category, cadence=cadence, name=name
    )
    watches = load_watches(cache_root)
    watches.append(watch)
    _save_watches(cache_root, watches)
    return watch


def remove_watch(cache_root: Path, watch_id: str) -> bool:
    """Remove a watch by ID; returns True when it existed."""
    watches = load_watches(cache_root)
    remaining = [w for w in watches if w.id != watch_id]
    if len(remaining) == len(watches):
        return False
    _save_watches(cache_root, remaining)
    return True


def check_watches(
    cache_root: Path, client: SearchClient, max_results: int = DEFAULT_WATCH_RESULTS
) -> list[tuple[Watch, list[PaperRecord]]]:
    """Poll each watch for new matching papers since the last check.

    Uses the rate-limited client. Updates `last_checked` and
    `seen_ids` after each check. Returns `(watch, new_records)` pairs; the
    first check of a watch reports its current results as new.
    """
    results: list[tuple[Watch, list[PaperRecord]]] = []
    watches = load_watches(cache_root)
    if not watches:
        return results

    for watch in watches:
        search_query = watch.query
        if watch.category:
            search_query = f"cat:{watch.category} AND {watch.query}"
        records = client.search(search_query, max_results=max_results)
        new_records = [r for r in records if r.id not in watch.seen_ids]
        # Append to history (newest first) and cap it: replacing with only
        # the current page would forget older unseen IDs and re-report them.
        merged = list(dict.fromkeys([r.id for r in records] + watch.seen_ids))
        watch.seen_ids = merged[:SEEN_IDS_CAP]
        watch.last_checked = time.time()
        results.append((watch, new_records))

    _save_watches(cache_root, watches)
    return results
