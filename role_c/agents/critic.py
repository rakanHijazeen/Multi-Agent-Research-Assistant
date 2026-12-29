"""Critic Agent — scores the draft and decides APPROVE / REVISE.

Input (from state): query, outline, draft, citations
Output (added to state): critic_scores, critic_feedback, critic_verdict

The Critic always gives its honest verdict and scores. Two checks are never
left to the LLM alone, because they're exactly the failure modes a Critic
exists to catch:
  1. An APPROVE with missing scores is not trusted — it's downgraded to
     REVISE, since we can't verify a draft we have no scores for.
  2. Citation numbers are checked against the real citation list
     independently of what the model says, so a hallucinated [n] forces
     REVISE even if the model claimed APPROVE.

`revision_count` is owned by the Writer (it only increments when the
Writer actually produces a revision — see agents/writer.py), not by the
Critic, so the counter always reflects revisions truly performed.
`route_after_critic` (used by graph.py's conditional edge) is what forces
the pipeline to stop looping once MAX_REVISIONS real revisions have
happened; it never overwrites the Critic's own judgment with a fake
APPROVE — the final report (see agents/illustration.py) notes it plainly
when a draft ships without full editorial approval.
"""

import re
from typing import Callable, Optional

from orchestration.state import GraphState
from role_c.retrieval_utils import filter_relevant, format_sources_with_content

MAX_REVISIONS = 3

SCORE_KEYS = ["relevance", "citation_accuracy", "completeness", "writing_quality"]

CRITIC_PROMPT = """You are an editor reviewing an academic report draft against its
research question, outline, and the sources it was allowed to use.

Research question:
{query}

Outline:
{outline}

Numbered sources available to the writer — title and the actual excerpt
each [n] must be checked against (only these may be cited):
{sources_block}

Draft to review (cites sources inline as [n]):
{draft}

Score the draft from 0-100 on each of these dimensions:
- relevance: does it stay on-topic for the research question?
- citation_accuracy: for each [n] citation, check it against that
  source's excerpt above — does the excerpt actually support the claim
  next to it? A citation number that exists but points to content that
  doesn't support the claim is just as wrong as an invented one. Every
  major claim must carry a citation; an uncited claim, or a draft with no
  citations at all, is not acceptable.
- completeness: does it cover the outline's themes?
- writing_quality: is it clear, academic prose?

Return ONLY this exact format, with ALL FOUR scores present:
SCORES:
relevance: <0-100>
citation_accuracy: <0-100>
completeness: <0-100>
writing_quality: <0-100>
VERDICT: APPROVE or REVISE
FEEDBACK: <one or two sentences of concrete feedback; required when REVISE>
"""


def _parse_critic_response(text: str):
    scores = {}
    verdict = "REVISE"
    feedback = ""

    for line in text.splitlines():
        line = line.strip()

        if not line or ":" not in line:
            continue

        key, _, value = line.partition(":")
        key = key.strip().lower()
        value = value.strip()

        if key in SCORE_KEYS:
            try:
                scores[key] = max(0, min(100, int(value)))
            except ValueError:
                continue
        elif key == "verdict":
            verdict = "APPROVE" if value.upper().startswith("APPROVE") else "REVISE"
        elif key == "feedback":
            feedback = value

    return scores, verdict, feedback


def _citation_numbers_used(draft: str) -> set:
    return {int(n) for n in re.findall(r"\[(\d+)\]", draft or "")}


def _invalid_citation_numbers(draft: str, citations: list) -> list:
    """Citation markers like [2] in the draft with no matching numbered
    source in `citations` (e.g. citations got filtered down after the
    draft was written, or the model invented a source)."""
    valid = set(range(1, len(citations) + 1))
    return sorted(_citation_numbers_used(draft) - valid)


class CriticAgent:
    """Reviews the Writer's draft: scores it and decides APPROVE/REVISE."""

    def __init__(self, llm: Optional[Callable[[str], str]] = None):
        self.llm = llm or self._stub_llm

    @staticmethod
    def _stub_llm(prompt: str) -> str:
        # Deterministic placeholder so the pipeline runs end-to-end offline.
        return (
            "SCORES:\n"
            "relevance: 85\n"
            "citation_accuracy: 90\n"
            "completeness: 80\n"
            "writing_quality: 85\n"
            "VERDICT: APPROVE\n"
            "FEEDBACK: Looks good.\n"
        )

    def run(self, state: GraphState) -> dict:
        draft = state.get("draft")

        if not draft:
            raise ValueError("Critic requires a draft in state (run Writer first).")

        citations = state.get("citations") or []
        # Same filter + ordering the Writer used, so source [i] here lines
        # up with citations[i-1] exactly.
        source_documents = filter_relevant(state.get("retrieved_documents") or [])

        prompt = CRITIC_PROMPT.format(
            query=state.get("query", ""),
            outline=state.get("outline", ""),
            sources_block=format_sources_with_content(source_documents) or "(none)",
            draft=draft,
        )
        response = self.llm(prompt)
        scores, verdict, feedback = _parse_critic_response(response)

        # Never trust an APPROVE that skipped one or more required scores —
        # we have nothing to verify that judgment against.
        if verdict == "APPROVE" and not all(k in scores for k in SCORE_KEYS):
            verdict = "REVISE"
            feedback = (
                "Critic response was missing required scores "
                f"({sorted(set(SCORE_KEYS) - scores.keys())}); treating as "
                "not approved."
            )

        # Independently verify citation numbers — don't rely on the model
        # to notice its own hallucinated or stale citation.
        invalid = _invalid_citation_numbers(draft, citations)
        if invalid:
            verdict = "REVISE"
            scores["citation_accuracy"] = 0
            feedback = (
                f"Citation marker(s) {invalid} in the draft don't match any "
                f"numbered source (only 1-{len(citations)} are valid). "
                + feedback
            ).strip()

        # A draft with zero inline citations is never acceptable when
        # sources were actually available — don't let an APPROVE through
        # just because the model didn't flag the omission itself.
        elif citations and not _citation_numbers_used(draft):
            verdict = "REVISE"
            scores["citation_accuracy"] = 0
            feedback = (
                "Draft contains no inline [n] citations even though "
                f"{len(citations)} source(s) are available; every major "
                "claim must cite a source. " + feedback
            ).strip()

        return {
            "critic_verdict": verdict,
            "critic_scores": scores,
            "critic_feedback": feedback or (
                "Looks good." if verdict == "APPROVE" else "Needs revision."
            ),
        }


def route_after_critic(state: GraphState) -> str:
    """LangGraph conditional-edge function: where to go after the Critic.

    APPROVE -> illustration.
    REVISE, with revision budget left (`revision_count` < MAX_REVISIONS,
        incremented by the Writer each time it actually revises) -> writer.
    REVISE, budget spent -> illustration anyway (the pipeline must
        terminate), but `critic_verdict` stays "REVISE" so the final report
        can say so honestly instead of claiming approval it never got.
    """
    if state.get("critic_verdict") == "APPROVE":
        return "illustration"

    if state.get("revision_count", 0) >= MAX_REVISIONS:
        return "illustration"

    return "writer"
