"""Citation export and related-paper discovery.

BibTeX from arXiv metadata with optional `.bib` extraction from
cached source; related-paper discovery from arXiv API signals with
brief result caching.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict
from pathlib import Path

from paper_machete.arxiv_client import ArxivClient, PaperRecord
from paper_machete.cache_ops import write_text_atomic
from paper_machete.ids import normalize_id, paper_dir

# Related-paper results change slowly; cache briefly to respect rate limits.
RELATED_CACHE_TTL_SECONDS: int = 6 * 3600


def _bibtex_key(record: PaperRecord) -> str:
    first_author = record.authors[0].split()[-1].lower() if record.authors else "unknown"
    first_word = re.sub(r"[^a-z]", "", (record.title.split() or ["paper"])[0].lower())
    year = record.year or "xxxx"
    return f"{first_author}{year}{first_word}"


def _escape(value: str) -> str:
    return value.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def record_to_bibtex(record: PaperRecord) -> str:
    """BibTeX entry from arXiv metadata."""
    key = _bibtex_key(record)
    authors = " and ".join(_escape(a) for a in record.authors)
    lines = [
        "@misc{" + key + ",",
        f"  title = {{{_escape(record.title)}}},",
        f"  author = {{{authors}}},",
        f"  year = {{{record.year or ''}}},",
        f"  eprint = {{{record.id}}},",
        "  archivePrefix = {arXiv},",
    ]
    if record.primary_category:
        lines.append(f"  primaryClass = {{{record.primary_category}}},")
    if record.doi:
        lines.append(f"  doi = {{{record.doi}}},")
    if record.journal_ref:
        lines.append(f"  journal = {{{_escape(record.journal_ref)}}},")
    lines.append(f"  url = {{https://arxiv.org/abs/{record.id}}}")
    lines.append("}")
    return "\n".join(lines)


def export_citations(client: ArxivClient, ids: list[str]) -> str:
    """BibTeX for one or more arXiv IDs."""
    records = client.get_by_ids(ids)
    if not records:
        raise LookupError(f"No records found for: {', '.join(ids)}")
    return "\n\n".join(record_to_bibtex(record) for record in records)


def extract_bib_from_cache(cache_root: Path, raw_id: str) -> str | None:
    """Extract the paper's own bibliography from a cached `.bib`."""
    arxiv_id = normalize_id(raw_id)
    dest = paper_dir(cache_root, arxiv_id)
    src = dest / "src"
    if not src.is_dir():
        return None
    bibs = sorted(src.rglob("*.bib"))
    if not bibs:
        return None
    contents = [b.read_text(encoding="utf-8", errors="replace") for b in bibs]
    return "\n\n".join(contents)


def record_to_citation(record: PaperRecord) -> str:
    """Plain citation string."""
    authors = ", ".join(record.authors) if record.authors else "Unknown"
    year = record.year or "n.d."
    return f"{authors} ({year}). {_escape(record.title)}. arXiv:{record.id}."


# ---------------------------------------------------------------------------
# Related-paper discovery
# ---------------------------------------------------------------------------


def _related_cache_path(cache_root: Path, bare_id: str) -> Path:
    name = bare_id.replace("/", "__")
    return paper_dir(cache_root, normalize_id(bare_id)).parent / "_related" / f"{name}.json"


def find_related_papers(
    client: ArxivClient,
    cache_root: Path,
    raw_id: str,
    max_results: int = 8,
) -> list[PaperRecord]:
    """Related papers from arXiv API signals, with brief result caching.

    Relatedness = category + author overlap and abstract-similarity search,
    all through the rate-limited client. Results are cached for
    `RELATED_CACHE_TTL_SECONDS` to respect rate limits.
    """
    arxiv_id = normalize_id(raw_id)
    cache_path = _related_cache_path(cache_root, arxiv_id.bare)
    if cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if time.time() - data.get("fetched_at", 0) < RELATED_CACHE_TTL_SECONDS:
                return [PaperRecord(**r) for r in data["records"]]
        except (json.JSONDecodeError, TypeError, KeyError):
            pass  # stale or corrupt cache: refetch

    seed_records = client.get_by_ids([arxiv_id.bare])
    if not seed_records:
        raise LookupError(f"arXiv ID not found: {arxiv_id.bare}")
    seed = seed_records[0]

    # Signal 1: same primary category, recent.
    query_parts = []
    if seed.primary_category:
        query_parts.append(f"cat:{seed.primary_category}")
    # Signal 2: shared authors.
    if seed.authors:
        last = seed.authors[0].split()[-1]
        query_parts.append(f"au:{last}")

    seen = {seed.id}
    related: list[PaperRecord] = []
    if query_parts:
        query = " AND ".join(query_parts[:2])
        for record in client.search(query=query, max_results=max_results * 2):
            if record.id in seen:
                continue
            seen.add(record.id)
            related.append(record)
            if len(related) >= max_results:
                break

    # Signal 3: abstract-similarity search on distinctive title words.
    if len(related) < max_results and seed.title:
        words = [w for w in re.split(r"\W+", seed.title) if len(w) > 6][:3]
        if words:
            query = " AND ".join(f"all:{w}" for w in words)
            for record in client.search(query=query, max_results=max_results):
                if record.id in seen:
                    continue
                seen.add(record.id)
                related.append(record)
                if len(related) >= max_results:
                    break

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(
        cache_path,
        json.dumps(
            {
                "fetched_at": time.time(),
                "records": [asdict(r) for r in related],
            }
        ),
    )
    return related
