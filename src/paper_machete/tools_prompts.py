"""User-invocable prompt templates showcasing multi-tool workflows.

Prompts are static templates: they embed guidance and arguments for the
client's model to act on with the tool surface, so they never hit the
network themselves.
"""

from __future__ import annotations

from typing import Any

from mcp.server import MCPServer


def register_prompts(server: MCPServer[Any]) -> None:
    """Register the summarize_paper, literature_review, compare_papers,
    synthesize_papers, and research_question prompts."""

    @server.prompt(
        name="summarize_paper",
        title="Summarize a paper",
        description="Summarize one arXiv paper: outline, key sections, contributions.",
    )
    def summarize_paper(id: str) -> list[dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": (
                    f"Summarize the arXiv paper {id}.\n\n"
                    "Workflow:\n"
                    "1. Call read_paper with this ID (the first read fetches and "
                    "converts; later reads are cache hits).\n"
                    "2. For a long paper, call get_paper_outline first, then "
                    "read_paper_section for the sections you need.\n"
                    "3. Produce: a one-paragraph overview, the main contributions "
                    "as bullets, the method in a few sentences, and limitations "
                    "the authors state."
                ),
            }
        ]

    @server.prompt(
        name="literature_review",
        title="Literature review",
        description="Survey recent papers on a topic and synthesize themes.",
    )
    def literature_review(topic: str, max_papers: int = 10) -> list[dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": (
                    f"Write a short literature review on: {topic}\n\n"
                    "Workflow:\n"
                    f"1. Call search_papers (or search_scholar for citation "
                    f"counts and TLDRs) for '{topic}'; use "
                    f"sort_by='submittedDate' when recency matters, and "
                    f"search_papers_semantic for concept-level queries that "
                    f"keyword search misses. Take up to {max_papers} "
                    "relevant results.\n"
                    "2. Call get_metadata or get_paper_tldr for each candidate "
                    "to filter for relevance.\n"
                    "3. read_paper the most relevant ones (outline + key sections "
                    "for long papers).\n"
                    "4. Synthesize: shared themes, differing approaches, and "
                    "gaps. Cite papers by arXiv ID."
                ),
            }
        ]

    @server.prompt(
        name="compare_papers",
        title="Compare papers",
        description="Compare two or more arXiv papers along shared dimensions.",
    )
    def compare_papers(ids: str) -> list[dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": (
                    f"Compare these arXiv papers: {ids}\n\n"
                    "Workflow:\n"
                    "1. read_paper each ID (comma- or space-separated).\n"
                    "2. For long papers, use get_paper_outline and "
                    "read_paper_section to pull the method and results sections.\n"
                    "3. Produce a comparison covering: problem addressed, method, "
                    "datasets/benchmarks, main results, and strengths/weaknesses "
                    "of each. Use a table when the dimensions line up."
                ),
            }
        ]

    @server.prompt(
        name="synthesize_papers",
        title="Synthesize papers",
        description=(
            "Deep multi-paper synthesis: read each paper, build a comparison "
            "matrix, and identify agreements, contradictions, and open problems."
        ),
    )
    def synthesize_papers(ids: str, focus: str = "") -> list[dict[str, Any]]:
        focus_line = f"\nFocus the synthesis on: {focus}" if focus else ""
        return [
            {
                "role": "user",
                "content": (
                    f"Synthesize these papers into a single analysis: {ids}"
                    f"{focus_line}\n\n"
                    "Workflow:\n"
                    "1. For each ID (comma- or space-separated), call "
                    "get_paper_outline, then read_paper_section for the "
                    "sections most relevant to the focus (typically method, "
                    "experiments, and related work). Use read_paper for short "
                    "papers.\n"
                    "2. If a paper is not on arXiv or has no LaTeX source, "
                    "try fetch_oa_pdf with its DOI, or get_metadata / "
                    "get_paper_tldr for a summary-level view.\n"
                    "3. Build a comparison matrix: for each paper record the "
                    "problem, core idea/technique, assumptions, evaluation "
                    "setup, headline results, and stated limitations.\n"
                    "4. Analyze across papers: where do they agree, where do "
                    "they contradict, what does each assume the others do not, "
                    "and what open problems remain?\n"
                    "5. Derive: what new insights, combinations, or follow-up "
                    "experiments follow from reading these papers together?\n"
                    "6. Cite every claim by arXiv ID. Optionally call "
                    "get_citations or find_related_papers on the most "
                    "load-bearing paper to check for newer work that changes "
                    "the picture."
                ),
            }
        ]

    @server.prompt(
        name="research_question",
        title="Research question",
        description=(
            "Formulate grounded, falsifiable research questions from a set of "
            "papers and a topic, each tied to specific evidence."
        ),
    )
    def research_question(
        topic: str, ids: str = "", max_questions: int = 3
    ) -> list[dict[str, Any]]:
        grounding = (
            f"Ground the questions in these papers: {ids}."
            if ids
            else "Ground the questions in recent literature you discover."
        )
        return [
            {
                "role": "user",
                "content": (
                    f"Formulate up to {max_questions} research questions on: "
                    f"{topic}\n{grounding}\n\n"
                    "Workflow:\n"
                    "1. If paper IDs were given, read them (get_paper_outline "
                    "then read_paper_section for the relevant sections; "
                    "read_paper for short papers). Otherwise call "
                    "search_papers or search_scholar on the topic and read "
                    "the most relevant results.\n"
                    "2. Identify what is established, what is contested, and "
                    "what the papers leave open or assume without proof.\n"
                    "3. For each question, produce:\n"
                    "   - the question, phrased so a positive or negative "
                    "answer is possible (falsifiable);\n"
                    "   - why it matters and what would change if answered;\n"
                    "   - the specific evidence grounding it, cited by arXiv "
                    "ID and section;\n"
                    "   - a concrete first experiment or analysis that would "
                    "make progress.\n"
                    "4. Prefer questions the cited papers make answerable "
                    "over speculative ones; say explicitly when grounding is "
                    "thin."
                ),
            }
        ]
