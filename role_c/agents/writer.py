"""Writer Agent — produces an academic-style draft with citations.

Input (from state): outline, retrieved_documents, critic_feedback (optional, on revision)
Output (added to state): draft, citations, revision_count (incremented only
when this call is a revision in response to critic_feedback — the initial
draft does not count as a revision)
"""

import re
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

Write only the report body with inline [n] citations. Do NOT add a
"References" or "Bibliography" section, heading, or list of any kind — the
report's single References section is assembled separately from the source
list, after your draft, by another step in the pipeline. Ending your draft
with your own References/Bibliography section would create a duplicate.

Outline:
{outline}

Sources:
{sources_block}
{feedback_block}
Write the full report now, in markdown, with inline [n] citations and no
References or Bibliography section.
"""


# The Illustration Agent (see agents/illustration.py) is the single
# authoritative place that appends the report's References section, built
# from state["citations"]. WRITER_PROMPT above tells the LLM not to add its
# own, but LLMs don't always follow that instruction, so this is a
# deterministic backstop that strips a *trailing* References/Bibliography
# section (or a run of several) if the LLM adds one anyway, while leaving
# the report body, its inline [n] citations, and any legitimate section
# that genuinely follows a References heading untouched.
#
# Two things count as a "heading" line for this purpose:
#   - ATX style: 1-6 leading '#'s + a space + title text, with an optional
#     closing '#' sequence of its own (e.g. "## References",
#     "### Bibliography ###").
#   - A fully bold line: "**Title**" with nothing else on the line.
# A bare, unmarked line consisting of only the word "References" or
# "Bibliography" (optionally with a trailing colon) is also recognized,
# but *only* as a References/Bibliography heading -- an unmarked line is
# too ambiguous to treat as a generic section heading in general, so it
# can never by itself protect a later section from being misread as
# trailing reference content (see the README's "Testing" section for the
# resulting limitation).
# \r?$ (rather than plain $) makes every pattern tolerant of CRLF line
# endings, since re.MULTILINE's $ matches just before the \n but a
# preceding \r would otherwise be left dangling off the end of the match.
_ATX_OR_BOLD_HEADING_RE = re.compile(
    r"(?im)^[ \t]*(?:"
    r"#{1,6}[ \t]+(?P<atx_title>\S.*?)[ \t]*#{0,6}"
    r"|"
    r"(?P<bold_title>\*\*[ \t]*\S.*\S[ \t]*\*\*)"
    r")[ \t]*\r?$"
)

_BARE_REFERENCE_HEADING_RE = re.compile(
    r"(?im)^[ \t]*(references|bibliography)[ \t]*:?[ \t]*\r?$"
)


def _heading_kind(match: "re.Match") -> str:
    """Classify an _ATX_OR_BOLD_HEADING_RE match as "ref" (a References or
    Bibliography heading) or "other" (any other real section heading)."""
    raw = match.group("atx_title")
    if raw is None:
        raw = match.group("bold_title")
    title = (raw or "").strip().strip("*").strip("#").strip()
    if title.endswith(":"):
        title = title[:-1].strip()
    return "ref" if title.lower() in ("references", "bibliography") else "other"


def _collect_headings(draft: str) -> list:
    """Return [(start_offset, "ref" | "other"), ...] for every heading-like
    line in the draft, in document order."""
    headings = [
        (match.start(), _heading_kind(match))
        for match in _ATX_OR_BOLD_HEADING_RE.finditer(draft)
    ]
    headings.extend(
        (match.start(), "ref")
        for match in _BARE_REFERENCE_HEADING_RE.finditer(draft)
    )
    headings.sort(key=lambda pair: pair[0])
    return headings


def _strip_trailing_references_section(draft: str) -> str:
    """Remove the References/Bibliography section(s) the LLM added on its
    own, if any -- but only when they are genuinely trailing.

    Walking the document's headings from the end backwards, this finds
    the earliest point at which an unbroken run of References/Bibliography
    headings begins and runs all the way to the end of the draft (this
    also removes several such headings back to back, e.g. the LLM writing
    both a "## References" and a separate "## Bibliography" section). If
    the very last heading in the draft is anything else -- meaning a real
    section follows a References heading somewhere -- nothing is stripped
    at all, so that legitimate content is never accidentally deleted.
    Returns the draft unchanged if there's nothing to strip (the normal
    case, and always the case for the offline stub).
    """
    if not draft:
        return draft

    headings = _collect_headings(draft)
    if not headings:
        return draft

    cut_at = None
    for start, kind in reversed(headings):
        if kind == "ref":
            cut_at = start
        else:
            break

    if cut_at is None:
        return draft

    newline = "\r\n" if "\r\n" in draft else "\n"
    return draft[:cut_at].rstrip() + newline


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

        # Deterministic backstop: strip a References/Bibliography section
        # if the LLM added one despite WRITER_PROMPT's instruction not to.
        # The offline stub never produces one, so this is a no-op there.
        draft = _strip_trailing_references_section(draft)

        citations = _format_citation_list(retrieved_documents)

        result = {"draft": draft, "citations": citations}

        # Only a call made in response to critic feedback is a real
        # revision — the initial draft (no feedback yet) doesn't count.
        if feedback:
            result["revision_count"] = state.get("revision_count", 0) + 1

        return result
