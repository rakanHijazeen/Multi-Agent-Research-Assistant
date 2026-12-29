"""Illustration Agent — turns report sections into generated figures.

Input (from state): draft, research_topic, critic_verdict, revision_count
Output (added to state): figures, final_report

NOTE: the actual diffusion-model API (Stability AI / Replicate / HF Inference)
is not wired yet — the team hasn't picked one (open question in the plan).
`image_generator` is injected so swapping in the real API later needs no
changes to the rest of the pipeline: just pass a callable prompt -> image_url.
"""

from typing import Callable, Optional

from orchestration.state import GraphState
from role_c.agents.critic import MAX_REVISIONS


PROMPT_OPTIMIZATION_TEMPLATE = (
    "A clean, modern illustration for an academic report about {topic}. "
    "The report discusses: {draft_excerpt} "
    "Minimal, flat style, no text in the image."
)


class IllustrationAgent:
    """Generates one figure per draft and assembles the final report."""

    def __init__(self, image_generator: Optional[Callable[[str], str]] = None):
        # `image_generator` is any callable: prompt string -> image URL/path.
        self.image_generator = image_generator or self._stub_image_generator

    @staticmethod
    def _stub_image_generator(prompt: str) -> str:
        # Placeholder until the team picks a diffusion API + key.
        return "https://placehold.co/600x400?text=figure"

    @staticmethod
    def _build_prompt(state: GraphState) -> str:
        topic = state.get("research_topic", "the report topic")
        # Base the prompt on what the report actually says, not just the
        # topic label, so the figure matches the draft's real content.
        draft_excerpt = (state.get("draft") or "")[:300].replace("\n", " ")
        return PROMPT_OPTIMIZATION_TEMPLATE.format(
            topic=topic,
            draft_excerpt=draft_excerpt,
        )

    @staticmethod
    def _approval_note(state: GraphState) -> str:
        """Flag honestly when a draft shipped without full Critic approval."""
        if (
            state.get("critic_verdict") == "REVISE"
            and state.get("revision_count", 0) >= MAX_REVISIONS
        ):
            return (
                f"\n> ⚠️ This draft reached the {MAX_REVISIONS}-revision limit "
                "without the Critic's final approval. Outstanding feedback: "
                f"{state.get('critic_feedback', 'none recorded')}\n"
            )
        return ""

    def run(self, state: GraphState) -> dict:
        draft = state.get("draft")

        if not draft:
            raise ValueError("Illustration requires a draft in state.")

        prompt = self._build_prompt(state)
        image_url = self.image_generator(prompt)

        figure = {
            "image_url": image_url,
            "caption": f"Illustration of {state.get('research_topic', 'the topic')}",
            "section": "Introduction",
            "prompt": prompt,
        }

        citations_block = "\n".join(state.get("citations") or [])
        final_report = (
            f"{draft}\n\n"
            f"![{figure['caption']}]({figure['image_url']})\n"
            f"{self._approval_note(state)}\n"
            f"## References\n{citations_block}\n"
        )

        return {"figures": [figure], "final_report": final_report}
