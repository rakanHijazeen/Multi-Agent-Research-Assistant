"""Analyzer Agent — turns retrieved source documents into a report outline.

Input (from state): query, retrieved_documents (Role A's shape)
Output (added to state): outline
"""

from typing import Callable, Optional

from orchestration.state import GraphState
from role_c.retrieval_utils import filter_relevant, format_sources_with_content


ANALYZER_PROMPT = """You are a research analyst preparing an academic report.

Research question:
{query}

Retrieved source excerpts:
{sources_block}

Identify the main themes discussed across the sources that help answer the
research question, and produce a short structured outline.

Base every theme strictly on what the excerpts above actually say. Do not
infer, generalize, or add a theme the sources don't support just because it
would plausibly belong to the topic — if the excerpts don't cover it, leave
it out of the outline rather than guessing at it.

Return ONLY markdown in exactly this structure:
# Outline
## Introduction
(one sentence: what the report will cover)
## Themes
1. <theme name> — sources: [<source numbers used>]
2. <theme name> — sources: [<source numbers used>]
## Conclusion
(one sentence: what the conclusion should establish)
"""


class AnalyzerAgent:
    """Builds a report outline from Role A's retrieved documents."""

    def __init__(self, llm: Optional[Callable[[str], str]] = None):
        # `llm` is any callable: prompt string -> text.
        # Pass a real model's `.invoke` (wrapped to return plain text) in
        # production. Falls back to a deterministic stub for offline dev/tests.
        self.llm = llm or self._stub_llm

    @staticmethod
    def _stub_llm(prompt: str) -> str:
        return (
            "# Outline\n"
            "## Introduction\n"
            "This report reviews the retrieved sources relevant to the research question.\n"
            "## Themes\n"
            "1. Key findings from the sources — sources: [1, 2]\n"
            "## Conclusion\n"
            "Summarize how the sources answer the research question.\n"
        )

    def run(self, state: GraphState) -> dict:
        retrieved_documents = filter_relevant(state.get("retrieved_documents") or [])

        if not retrieved_documents:
            raise ValueError(
                "Analyzer requires at least one *relevant* retrieved document "
                "in state (all retrieved documents were marked irrelevant, or "
                "none were provided)."
            )

        prompt = ANALYZER_PROMPT.format(
            query=state.get("query", ""),
            sources_block=format_sources_with_content(retrieved_documents),
        )

        outline = self.llm(prompt)

        return {"outline": outline}
