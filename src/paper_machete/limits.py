"""Shared response-size and result-count limits.

Single source of truth for the bounds applied to tool inputs, so every
tool clamps and defaults consistently. Sized to keep LLM responses
readable: one default window is roughly 5k tokens of markdown, and the
hard cap is the largest single response any tool will return.
"""

from __future__ import annotations

# Default character window for bounded document reads (~5k tokens).
DEFAULT_MAX_CHARS: int = 20_000

# Hard cap on characters any single tool response may return.
HARD_MAX_CHARS: int = 200_000

# Default result count for search-style tools.
DEFAULT_SEARCH_RESULTS: int = 10

# Hard cap on results for search-style tools (arXiv, Semantic Scholar,
# semantic cache search, watches).
MAX_SEARCH_RESULTS: int = 50

# Default result count for citation-graph tools.
DEFAULT_CITATION_LIMIT: int = 20

# Hard cap on citation-graph results (Semantic Scholar allows up to 1000
# per page; 100 keeps responses readable).
MAX_CITATION_LIMIT: int = 100

# Default and hard cap for in-paper search match count.
DEFAULT_MAX_MATCHES: int = 10
MAX_MAX_MATCHES: int = 50

# Default and hard cap for in-paper search context window (chars per match).
DEFAULT_CONTEXT_CHARS: int = 200
MAX_CONTEXT_CHARS: int = 2_000

# How many titles to list in a "did you mean" error before truncating.
MAX_ERROR_SUGGESTIONS: int = 20

# Abstract snippet length in rendered search results (chars).
ABSTRACT_SNIPPET_CHARS: int = 200

# Abstract snippet length in Semantic Scholar results (chars). Scholar
# abstracts are often longer than arXiv's, and a page of results multiplies
# them, so the bound keeps a search page readable for a model.
SCHOLAR_SNIPPET_CHARS: int = 400

# Default per-watch result count when checking topic watches.
DEFAULT_WATCH_RESULTS: int = 20
