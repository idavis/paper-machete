"""Tests for the Semantic Scholar client and DOI resolution (mocked HTTP)."""

from __future__ import annotations

import httpx
import pytest

from paper_machete.doi_resolve import DoiResolutionError, resolve_doi
from paper_machete.scholar_client import (
    ScholarClient,
    ScholarNotFoundError,
    ScholarRateLimitError,
)

SEARCH_RESPONSE = {
    "data": [
        {
            "paperId": "abc123",
            "title": "Attention Is All You Need",
            "authors": [{"name": "A. Vaswani"}],
            "year": 2017,
            "venue": "NeurIPS",
            "url": "https://semanticscholar.org/paper/abc123",
            "externalIds": {"ArXiv": "1706.03762", "DOI": "10.5555/3295222.3295349"},
            "tldr": {"text": "The transformer architecture."},
            "abstract": "We propose a new architecture.",
            "citationCount": 90000,
            "openAccessPdf": {"url": "https://arxiv.org/pdf/1706.03762"},
        }
    ]
}

CONTEXTS_RESPONSE = {
    "data": [
        {
            "contexts": ["The transformer is widely used."],
            "intents": ["background"],
            "isInfluential": True,
            "citingPaper": {"paperId": "c1", "title": "Citing Paper", "year": 2020},
        }
    ]
}

CITATIONS_RESPONSE = {
    "offset": 0,
    "next": 1,
    "data": [
        {"citingPaper": {"paperId": "c1", "title": "Citing Paper", "year": 2020}},
    ],
}

REFERENCES_RESPONSE = {
    "offset": 0,
    "next": 1,
    "data": [
        {"citedPaper": {"paperId": "r1", "title": "Cited Paper", "year": 2015}},
    ],
}

DOI_PAPER_RESPONSE = {
    "paperId": "doi1",
    "title": "A Journal Paper",
    "externalIds": {"ArXiv": "2401.12345", "DOI": "10.1000/journal.2024"},
    "openAccessPdf": None,
}


def make_client(handler) -> ScholarClient:
    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    return ScholarClient(http_client=http, api_key="test-key", min_interval=0.0)


def test_search_parses_papers() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/graph/v1/paper/search"
        assert request.url.params["query"] == "transformers"
        assert request.headers.get("x-api-key") == "test-key"
        return httpx.Response(200, json=SEARCH_RESPONSE)

    with make_client(handler) as client:
        papers = client.search("transformers")
    assert len(papers) == 1
    paper = papers[0]
    assert paper.arxiv_id == "1706.03762"
    assert paper.doi == "10.5555/3295222.3295349"
    assert paper.tldr == "The transformer architecture."
    assert paper.abstract == "We propose a new architecture."
    assert paper.open_access_pdf == "https://arxiv.org/pdf/1706.03762"


def test_rate_limit_raises_typed_error() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"Retry-After": "9"})

    with make_client(handler) as client:
        with pytest.raises(ScholarRateLimitError, match="SEMANTIC_SCHOLAR_API_KEY") as excinfo:
            client.search("anything")
    # One initial attempt plus one bounded retry.
    assert calls == 2
    # The server's Retry-After hint is carried on the typed error.
    assert excinfo.value.retry_after == 9.0


def test_rate_limit_retries_then_succeeds() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429)
        return httpx.Response(200, json=SEARCH_RESPONSE)

    with make_client(handler) as client:
        papers = client.search("transformers")
    assert len(papers) == 1
    assert calls == 2


def test_rate_limit_retry_delay_is_configurable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429)

    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    client = ScholarClient(
        http_client=http, api_key="test-key", min_interval=0.0, rate_limit_retry_delay=0.0
    )
    with client:
        with pytest.raises(ScholarRateLimitError):
            client.search("anything")


def test_find_by_doi_strips_url_prefix() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/graph/v1/paper/DOI:10.1000/journal.2024"
        return httpx.Response(200, json=DOI_PAPER_RESPONSE)

    with make_client(handler) as client:
        paper = client.find_by_doi("https://doi.org/10.1000/journal.2024")
    assert paper is not None
    assert paper.arxiv_id == "2401.12345"


def test_find_by_doi_returns_none_on_404() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    with make_client(handler) as client:
        assert client.find_by_doi("10.9999/missing") is None


def test_get_paper_raises_not_found() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    with make_client(handler) as client:
        with pytest.raises(ScholarNotFoundError):
            client.get_paper("ArXiv:9999.99999")


def test_citations_and_references() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/citations"):
            return httpx.Response(200, json=CITATIONS_RESPONSE)
        return httpx.Response(200, json=REFERENCES_RESPONSE)

    with make_client(handler) as client:
        citing, citing_total = client.get_citations("ArXiv:1706.03762")
        cited, cited_total = client.get_references("ArXiv:1706.03762")
    assert citing[0].title == "Citing Paper"
    assert cited[0].title == "Cited Paper"
    # The fixtures carry no `total`, so the total is None.
    assert citing_total is None
    assert cited_total is None


def test_get_tldr() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"tldr": {"text": "One sentence."}})

    with make_client(handler) as client:
        assert client.get_tldr("ArXiv:1706.03762") == "One sentence."


def test_get_tldr_none_when_absent() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"tldr": None})

    with make_client(handler) as client:
        assert client.get_tldr("ArXiv:1706.03762") is None


def test_search_requests_and_parses_abstracts() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "abstract" in request.url.params["fields"]
        return httpx.Response(200, json=SEARCH_RESPONSE)

    with make_client(handler) as client:
        papers = client.search("transformers")
    assert papers[0].abstract == "We propose a new architecture."


def test_get_citation_contexts() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        # Contexts come from the /citations endpoint with context fields,
        # not a dedicated /contexts path (which does not exist).
        assert request.url.path.endswith("/citations")
        assert "contexts" in request.url.params.get("fields", "")
        return httpx.Response(200, json=CONTEXTS_RESPONSE)

    with make_client(handler) as client:
        contexts, total = client.get_citation_contexts("ArXiv:1706.03762")
    assert total is None  # the fixture omits the API total
    assert len(contexts) == 1
    entry = contexts[0]
    assert entry["citing"]["title"] == "Citing Paper"
    assert entry["citing"]["influential"] is True
    assert entry["contexts"] == ["The transformer is widely used."]
    assert entry["intents"] == ["background"]


def test_resolve_doi_prefers_arxiv_mapping(monkeypatch) -> None:
    monkeypatch.setenv("UNPAYWALL_EMAIL", "user@example.com")

    def scholar_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=DOI_PAPER_RESPONSE)

    def unpaywall_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"best_oa_location": {"url_for_pdf": "https://example.org/paper.pdf"}}
        )

    with make_client(scholar_handler) as scholar:
        transport = httpx.MockTransport(unpaywall_handler)
        http = httpx.Client(transport=transport)
        resolution = resolve_doi("10.1000/journal.2024", scholar, http_client=http)
        http.close()
    assert resolution.arxiv_id == "2401.12345"
    assert resolution.oa_pdf_url == "https://example.org/paper.pdf"
    assert resolution.title == "A Journal Paper"


def test_resolve_doi_skips_unpaywall_without_email(monkeypatch) -> None:
    monkeypatch.delenv("UNPAYWALL_EMAIL", raising=False)

    def scholar_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=DOI_PAPER_RESPONSE)

    with make_client(scholar_handler) as scholar:
        resolution = resolve_doi("10.1000/journal.2024", scholar)
    assert resolution.arxiv_id == "2401.12345"
    assert resolution.oa_pdf_url is None


def test_resolve_doi_raises_when_unresolvable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    with make_client(handler) as scholar:
        with pytest.raises(DoiResolutionError, match="not found"):
            resolve_doi("10.9999/missing", scholar)


def test_resolve_doi_uses_unpaywall_pdf_when_no_arxiv(monkeypatch) -> None:
    monkeypatch.setenv("UNPAYWALL_EMAIL", "user@example.com")
    paper_no_arxiv = {
        "paperId": "x1",
        "title": "No ArXiv Paper",
        "externalIds": {"DOI": "10.1000/noarxiv"},
        "openAccessPdf": None,
    }

    def scholar_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=paper_no_arxiv)

    def unpaywall_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["email"] == "user@example.com"
        return httpx.Response(
            200, json={"best_oa_location": {"url_for_pdf": "https://example.org/oa.pdf"}}
        )

    with make_client(scholar_handler) as scholar:
        transport = httpx.MockTransport(unpaywall_handler)
        http = httpx.Client(transport=transport)
        resolution = resolve_doi("10.1000/noarxiv", scholar, http_client=http)
        http.close()
    assert resolution.arxiv_id is None
    assert resolution.oa_pdf_url == "https://example.org/oa.pdf"
