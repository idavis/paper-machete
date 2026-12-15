"""Shared structured-output helpers for the MCP tool surface.

Tools that return machine-readable data publish a `structured_content` payload
alongside their readable text rendering, using the MCP `CallToolResult` hybrid:
`content` carries the text a model reads, `structured_content` carries typed
facts validated against a published `outputSchema`.

To publish a schema, a tool annotates its return as
`Annotated[CallToolResult, SomeResultTypedDict]` and returns the result of
`text_result(...)` with a `structured` payload. A bare `CallToolResult`
annotation publishes no schema, so the `Annotated[...]` form is required.

`next_actions` are concrete, state-derived follow-up calls: the server knows
the result state, so it can suggest the exact next tool invocation instead of
leaving the model to recall the workflow.

`error_result` classifies failures into a small `error_kind` vocabulary
(`rate_limited`, `not_found`, `bad_request`, `server_error`, `network`,
`unknown`) with an optional `retry_after`, so a model can tell a transient
failure worth retrying from a permanent one. Classified failures also set
`is_error=True` on the wire result.
"""

from __future__ import annotations

from typing import Any

import httpx
from mcp_types import CallToolResult, TextContent
from typing_extensions import TypedDict

from paper_machete.scholar_client import ScholarError, ScholarNotFoundError, ScholarRateLimitError


def estimate_tokens(text: str | None) -> int | None:
    """Rough token estimate for a text payload (~4 characters per token).

    The 4-chars-per-token ratio is the rule of thumb from OpenAI's
    tokenizer documentation for common English text with BPE tokenizers.
    Measured against arXiv paper markdown and LaTeX source with a BPE
    tokenizer, the estimate lands within roughly +/-10%: it slightly
    overestimates tokens on prose (conservative for budgeting) and
    slightly underestimates on math-heavy or non-English text.

    A budget hint for context planning, not an exact tokenizer count -
    real counts vary by model and encoding; None passes through (e.g. an
    absent or errored payload).
    """
    if text is None:
        return None
    return (len(text) + 3) // 4


class NextAction(TypedDict):
    """A concrete, copy-pasteable follow-up the server suggests from result state."""

    tool: str
    args: dict[str, Any]
    why: str


class PaperSummary(TypedDict):
    """Machine-readable view of one arXiv paper record (facts only)."""

    id: str
    title: str
    authors: list[str]
    categories: list[str]
    published: str | None
    updated: str | None
    doi: str | None
    abstract: str | None


def render_action(action: NextAction) -> str:
    """One-line, copy-pasteable rendering of a suggested next call."""
    args = ", ".join(f"{k}={v!r}" for k, v in action["args"].items())
    return f"{action['tool']}({args}) - {action['why']}"


def next_actions_footer(actions: list[NextAction]) -> str:
    """Render a `[next: ...]` footer for appending to a text result."""
    if not actions:
        return ""
    return "\n\n[next: " + "; ".join(render_action(a) for a in actions) + "]"


def text_result(text: str, structured: object = None) -> CallToolResult:
    """A result carrying both a readable text block and (optionally) structured data.

    When `structured` is provided the tool publishes an output schema and the
    payload is validated against it on the wire; otherwise the result is plain
    text, exactly as an unstructured tool would return.
    """
    if structured is None:
        return CallToolResult(content=[TextContent(type="text", text=text)])
    return CallToolResult(
        content=[TextContent(type="text", text=text)], structured_content=structured
    )


class ErrorResult(TypedDict):
    """Structured payload for a failed tool call."""

    error_kind: str
    message: str
    retry_after: float | None
    retryable: bool


def classify_error(exc: BaseException) -> tuple[str, float | None]:
    """Map an exception to an `error_kind` and an optional retry-after hint."""
    if isinstance(exc, ScholarRateLimitError):
        return "rate_limited", exc.retry_after
    if isinstance(exc, ScholarNotFoundError):
        return "not_found", None
    if isinstance(exc, ScholarError):
        return "unknown", None
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status == 429:
            retry_after = exc.response.headers.get("Retry-After")
            try:
                return "rate_limited", float(retry_after) if retry_after else None
            except ValueError:
                return "rate_limited", None
        if status == 404:
            return "not_found", None
        if 400 <= status < 500:
            return "bad_request", None
        return "server_error", None
    if isinstance(exc, httpx.HTTPError):
        return "network", None
    # Domain errors: a missing paper or section is permanent; anything else
    # (conversion failures, malformed input) is a bad request. A missing file
    # is a missing thing too: FileNotFoundError is an OSError (not a
    # LookupError), so it is classified as not_found explicitly.
    if isinstance(exc, LookupError):
        return "not_found", None
    if isinstance(exc, FileNotFoundError):
        return "not_found", None
    if isinstance(exc, ValueError):
        return "bad_request", None
    return "unknown", None


def is_retryable(kind: str) -> bool:
    """Whether an `error_kind` describes a transient failure worth retrying."""
    return kind in ("rate_limited", "server_error", "network")


def error_payload(exc: BaseException, message: str | None = None) -> ErrorResult:
    """The classified error payload for an exception (see `ErrorResult`)."""
    kind, retry_after = classify_error(exc)
    return {
        "error_kind": kind,
        "message": message if message is not None else str(exc),
        "retry_after": retry_after,
        "retryable": is_retryable(kind),
    }


def bad_input(message: str) -> CallToolResult:
    """A classified `bad_request` failure for input-validation mistakes.

    Input-validation failures (an empty batch, an over-long batch, an
    invalid category) are permanent, so they use the same classified
    vocabulary as domain errors instead of raising a protocol `ToolError`:
    a model reading the result can see `error_kind='bad_request'` and
    `retryable=false` and fix its arguments, rather than receiving an
    opaque protocol error with no machine-readable classification.
    """
    return error_result(ValueError(message))


def error_result(exc: BaseException, message: str | None = None) -> CallToolResult:
    """A structured error result: readable text plus a classified payload.

    The text keeps the original message (so prose-reading models still get the
    detail); the structured payload adds `error_kind`, `retryable`, and an
    optional `retry_after` so a model can tell a transient failure worth
    retrying from a permanent one.

    The payload is wrapped in a `result` envelope because every tool that uses
    `error_result` declares a union return type (`Union[SomeResult,
    ErrorResult]`), and the MCP SDK validates union returns against a
    `{"result": ...}` envelope.

    The result also sets `is_error=True`, the standard MCP failure signal, so
    clients that only inspect `isError` still see the failure; the readable
    text and the classified payload carry the detail.
    """
    payload = error_payload(exc, message)
    result = text_result(payload["message"], {"result": payload})
    result.is_error = True
    return result
