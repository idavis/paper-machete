"""DOI resolution: map a DOI to an arXiv paper or an open-access PDF.

Resolution order:
1. Semantic Scholar `externalIds.ArXiv` - the paper has an arXiv version, so
   the caller can `read_paper` it through the normal cache.
2. Unpaywall `best_oa_location.url_for_pdf` - a legitimate open-access PDF
   exists off arXiv (Unpaywall requires a contact email; set `UNPAYWALL_EMAIL`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx

from paper_machete.scholar_client import ScholarClient, ScholarPaper

UNPAYWALL_API: str = "https://api.unpaywall.org/v2/{doi}"
UNPAYWALL_EMAIL_ENV: str = "UNPAYWALL_EMAIL"


def unpaywall_configured() -> bool:
    """Whether the Unpaywall tier can run (requires a contact email)."""
    return bool(os.environ.get(UNPAYWALL_EMAIL_ENV))


class DoiResolutionError(Exception):
    """DOI could not be resolved through any tier."""


@dataclass(frozen=True)
class DoiResolution:
    """Outcome of DOI resolution."""

    doi: str
    arxiv_id: str | None
    oa_pdf_url: str | None
    title: str | None
    paper: ScholarPaper | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "doi": self.doi,
            "arxivId": self.arxiv_id,
            "openAccessPdf": self.oa_pdf_url,
            "title": self.title,
        }


def resolve_doi(
    doi: str,
    scholar: ScholarClient,
    http_client: httpx.Client | None = None,
) -> DoiResolution:
    """Resolve a DOI to an arXiv ID and/or open-access PDF URL.

    Raises `DoiResolutionError` when the DOI is not found in Semantic Scholar
    and no Unpaywall record exists (or no contact email is configured).
    """
    clean = _clean_doi(doi)
    paper = scholar.find_by_doi(clean)

    oa_pdf: str | None = None
    title: str | None = paper.title if paper else None
    if paper and paper.open_access_pdf:
        oa_pdf = paper.open_access_pdf

    unpaywall_pdf = _unpaywall_pdf(clean, http_client)
    if unpaywall_pdf:
        oa_pdf = oa_pdf or unpaywall_pdf

    if paper is None and not oa_pdf:
        raise DoiResolutionError(
            f"DOI {clean} not found in Semantic Scholar and no Unpaywall record "
            f"was available. Set {UNPAYWALL_EMAIL_ENV} to enable Unpaywall lookup."
        )
    return DoiResolution(
        doi=clean,
        arxiv_id=paper.arxiv_id if paper else None,
        oa_pdf_url=oa_pdf,
        title=title,
        paper=paper,
    )


def _clean_doi(doi: str) -> str:
    text = doi.strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix) :]
    if not text:
        raise DoiResolutionError(f"empty DOI: {doi!r}")
    return text


def _unpaywall_pdf(doi: str, http_client: httpx.Client | None) -> str | None:
    """Best open-access PDF URL from Unpaywall, or None.

    Unpaywall requires a contact email; without `UNPAYWALL_EMAIL` this tier
    is skipped rather than sending a fake address.
    """
    email = os.environ.get(UNPAYWALL_EMAIL_ENV)
    if not email:
        return None
    client = http_client
    owns_client = client is None
    if client is None:
        client = httpx.Client(timeout=30.0, follow_redirects=True)
    try:
        response = client.get(UNPAYWALL_API.format(doi=doi), params={"email": email})
        if response.status_code in (404, 422):
            return None
        response.raise_for_status()
        data: dict[str, Any] = response.json()
        best = data.get("best_oa_location") or {}
        url = best.get("url_for_pdf")
        return str(url) if url else None
    except httpx.HTTPError:
        return None
    finally:
        if owns_client:
            client.close()
