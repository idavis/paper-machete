"""Tests for the shared structured-output helpers, especially error_result."""

from __future__ import annotations

import httpx
import pytest

from paper_machete.scholar_client import ScholarError, ScholarNotFoundError, ScholarRateLimitError
from paper_machete.structured import error_result


def _http_status_error(status: int, headers: dict[str, str] | None = None) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://example.org")
    response = httpx.Response(status, request=request, headers=headers or {})
    return httpx.HTTPStatusError("boom", request=request, response=response)


def _kind(result) -> dict:
    # error_result wraps its payload in the `result` envelope that union
    # return types require.
    assert result.structured_content is not None
    return result.structured_content["result"]


def _text(result) -> str:
    """The first content block's text (error_result always emits one text block)."""
    block = result.content[0]
    assert isinstance(block.text, str)
    return block.text


def test_rate_limit_is_retryable() -> None:
    result = error_result(ScholarRateLimitError("slow down"), "Rate limited: slow down")
    sc = _kind(result)
    assert sc["error_kind"] == "rate_limited"
    assert sc["retryable"] is True
    assert sc["message"] == "Rate limited: slow down"
    assert _text(result) == "Rate limited: slow down"


def test_rate_limit_carries_retry_after() -> None:
    result = error_result(ScholarRateLimitError("slow down", retry_after=12.5))
    assert _kind(result)["retry_after"] == 12.5


def test_classified_failures_set_is_error() -> None:
    # The standard MCP failure signal must be set so clients that only
    # inspect isError still see the failure.
    for exc in (
        ScholarRateLimitError("slow down"),
        ScholarNotFoundError("gone"),
        ValueError("bad input"),
        _http_status_error(500),
    ):
        assert error_result(exc).is_error is True


def test_http_429_carries_retry_after() -> None:
    result = error_result(_http_status_error(429, {"Retry-After": "7"}))
    sc = _kind(result)
    assert sc["error_kind"] == "rate_limited"
    assert sc["retry_after"] == 7.0
    assert sc["retryable"] is True


def test_http_429_without_header_has_no_retry_after() -> None:
    result = error_result(_http_status_error(429))
    assert _kind(result)["retry_after"] is None


def test_not_found_is_permanent() -> None:
    for exc in (ScholarNotFoundError("gone"), _http_status_error(404)):
        sc = _kind(error_result(exc))
        assert sc["error_kind"] == "not_found"
        assert sc["retryable"] is False


def test_missing_file_is_not_found() -> None:
    # FileNotFoundError is an OSError (not a LookupError): a missing local
    # PDF (or any missing file) must still classify as not_found, not the
    # unknown catch-all.
    sc = _kind(error_result(FileNotFoundError("PDF not found: /nope.pdf")))
    assert sc["error_kind"] == "not_found"
    assert sc["retryable"] is False


def test_client_errors_are_bad_request() -> None:
    sc = _kind(error_result(_http_status_error(400)))
    assert sc["error_kind"] == "bad_request"
    assert sc["retryable"] is False


def test_server_errors_are_retryable() -> None:
    sc = _kind(error_result(_http_status_error(503)))
    assert sc["error_kind"] == "server_error"
    assert sc["retryable"] is True


def test_network_errors_are_retryable() -> None:
    request = httpx.Request("GET", "https://example.org")
    sc = _kind(error_result(httpx.ConnectError("dns", request=request)))
    assert sc["error_kind"] == "network"
    assert sc["retryable"] is True


def test_unknown_errors_are_not_retryable() -> None:
    sc = _kind(error_result(ScholarError("weird"), "Semantic Scholar error: weird"))
    assert sc["error_kind"] == "unknown"
    assert sc["retryable"] is False
    assert sc["message"] == "Semantic Scholar error: weird"


@pytest.mark.anyio
async def test_scholar_tool_returns_classified_error(tmp_path) -> None:
    """A rate-limited scholar tool call carries error_kind in structured_content."""
    from mcp.server import MCPServer

    from paper_machete.scholar_client import ScholarClient
    from paper_machete.tools_scholar import register_scholar_tools

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="slow down")

    scholar = ScholarClient(
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        api_key="k",
        min_interval=0.0,
        rate_limit_retries=0,
    )
    server: MCPServer[object] = MCPServer(name="t", version="0.0.0")
    register_scholar_tools(server, scholar)
    tool = next(t for t in server._tool_manager.list_tools() if t.name == "search_scholar")
    result = await tool.fn_metadata.call_fn(tool.fn, tool.is_async, {"query": "x"})
    sc = _kind(result)
    assert sc["error_kind"] == "rate_limited"
    assert sc["retryable"] is True
    assert "Rate limited" in _text(result)


def test_estimate_tokens() -> None:
    from paper_machete.structured import estimate_tokens

    assert estimate_tokens(None) is None
    assert estimate_tokens("") == 0
    # ~4 characters per token, rounded up.
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


def test_bad_input_is_classified_and_permanent() -> None:
    # Input-validation failures use the classified vocabulary (not a protocol
    # ToolError) so a model can read error_kind/retryable and fix its args.
    from paper_machete.structured import bad_input

    result = bad_input("ids must not be empty")
    sc = _kind(result)
    assert sc["error_kind"] == "bad_request"
    assert sc["retryable"] is False
    assert sc["message"] == "ids must not be empty"
    assert _text(result) == "ids must not be empty"
    assert result.is_error is True
