"""Writer Agent — produces an academic-style draft with citations.

Input (from state): outline, retrieved_documents, critic_feedback (optional, on revision)
Output (added to state): draft, citations, revision_count (incremented only
when this call is a revision in response to critic_feedback — the initial
draft does not count as a revision)
"""

from typing import Callable, Optional

from orchestration.state import GraphState
from role_c.retrieval_utils import filter_relevant, format_sources_with_content


WRITER_PROMPT = """You are an academic writer. Using the outline and sources below,
write a well-structured report section in formal academic prose. Cite sources
inline using bracket numbers like [1], [2] that match the source list.
Never cite a number that isn't in the source list below.

Every claim you write must be something the cited excerpt actually says, not
something that is merely true of the topic in general or that you believe
yourself. Read each source's excerpt before attaching its number to a
sentence: if no excerpt actually supports a point you want to make, do not
make that point at all rather than stating it and tagging it with the
nearest-seeming citation — an unsupported claim with a citation attached is
worse than no claim, because it misrepresents what the source says.

Outline:
{outline}

Sources:
{sources_block}
{feedback_block}
Write the full report now, in markdown, with inline [n] citations.
"""


def _format_citation_list(retrieved_documents: list) -> list:
    """Build a numbered reference list from Role A's citation fields."""
    citations = []
    for i, doc in enumerate(retrieved_documents, start=1):
        citation_text = doc.get("citation") or doc.get("citation_title") or doc.get("source")
        citations.append(f"[{i}] {citation_text}")
    return citations


def _default_stub_draft(num_sources: int) -> str:
    """Deterministic placeholder draft, offline-testable with no API key.

    Only cites sources that actually exist (never hardcodes [1][2] — a
    fixed string would produce a dangling citation whenever fewer sources
    are passed in, e.g. after irrelevant ones are filtered out).
    """
    intro_cites = "".join(f"[{i}]" for i in range(1, min(num_sources, 2) + 1))
    finding_cite = "[1]" if num_sources else ""
    return (
        "## Introduction\n\n"
        f"This report examines the available sources on the research question {intro_cites}.\n\n"
        "## Findings\n\n"
        f"The evidence indicates several recurring points of relevance {finding_cite}.\n"
    )


class WriterAgent:
    """Writes the report draft and compiles its citation list."""

    def __init__(self, llm: Optional[Callable[[str], str]] = None):
        self.llm = llm  # None => use the dynamic stub (sized to the sources)

    def run(self, state: GraphState) -> dict:
        outline = state.get("outline")
        # Never cite a source Role A's classifier marked irrelevant, and
        # never let it shape the draft's sources either.
        retrieved_documents = filter_relevant(state.get("retrieved_documents") or [])

        if not outline:
            raise ValueError("Writer requires an outline in state (run Analyzer first).")

        if not retrieved_documents:
            raise ValueError(
                "Writer requires at least one *relevant* retrieved document."
            )

        feedback = state.get("critic_feedback")
        feedback_block = (
            f"\nRevision feedback from the previous draft (address this):\n{feedback}\n"
            "\nIf the feedback above flags a claim the sources don't actually support, "
            "the fix is to remove that claim from the draft entirely, not to leave it "
            "in and attach a citation number to it -- a citation only belongs on a "
            "claim once you've checked the excerpt really supports it.\n"
            if feedback else ""
        )

        prompt = WRITER_PROMPT.format(
            outline=outline,
            sources_block=format_sources_with_content(retrieved_documents),
            feedback_block=feedback_block,
        )

        if self.llm:
            draft = self.llm(prompt)
        else:
            draft = _default_stub_draft(len(retrieved_documents))

        citations = _format_citation_list(retrieved_documents)

        result = {"draft": draft, "citations": citations}

        # Only a call made in response to critic feedback is a real
        # revision — the initial draft (no feedback yet) doesn't count.
        if feedback:
            result["revision_count"] = state.get("revision_count", 0) + 1

        return result
