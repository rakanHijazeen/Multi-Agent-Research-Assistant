"""End-to-end tests of the Role C pipeline using mock data (no real LLM / API)."""

import copy
import re

from role_c.graph import build_graph
from role_c.mock_data import mock_state_solar_energy
from role_c.retrieval_utils import filter_relevant
from role_c.agents.analyzer import AnalyzerAgent
from role_c.agents.writer import WriterAgent, _strip_trailing_references_section
from role_c.agents.critic import CriticAgent, MAX_REVISIONS


def test_filter_relevant():
    docs = [
        {"document_id": "a", "relevance": {"label": "relevant", "score": -1.0, "threshold": -10.0}},
        {"document_id": "b", "relevance": {"label": "irrelevant", "score": -15.0, "threshold": -10.0}},
        {"document_id": "c", "relevance": {}},  # empty relevance -> no label
        {"document_id": "d"},  # relevance never set at all
    ]

    kept = filter_relevant(docs)

    assert [doc["document_id"] for doc in kept] == ["a"]


def test_analyzer_produces_outline():
    state = mock_state_solar_energy()
    result = AnalyzerAgent().run(state)
    assert "outline" in result
    assert "# Outline" in result["outline"]


def test_writer_requires_outline():
    state = mock_state_solar_energy()
    try:
        WriterAgent().run(state)
        assert False, "Writer should require an outline first"
    except ValueError:
        pass


def test_writer_excludes_irrelevant_documents():
    state = mock_state_solar_energy()
    state["outline"] = "# Outline\n## Introduction\n...\n"

    # Mark one of the two mock sources irrelevant.
    state["retrieved_documents"][1]["relevance"] = {
        "label": "irrelevant", "score": -15.0, "threshold": -10.0,
    }

    result = WriterAgent().run(state)

    # Only the one remaining relevant source should be cited.
    assert len(result["citations"]) == 1
    assert "Ahmed, R." in result["citations"][0]
    # No dangling citation for the excluded source.
    assert "[2]" not in result["draft"]


def test_full_pipeline_end_to_end():
    app = build_graph()
    state = mock_state_solar_energy()

    result = app.invoke(state)

    assert result["critic_verdict"] == "APPROVE"
    assert "critic_scores" in result
    assert "final_report" in result
    assert "References" in result["final_report"]
    assert len(result["figures"]) == 1
    assert len(result["citations"]) == len(state["retrieved_documents"])


def test_critic_rejects_approve_missing_scores():
    """An APPROVE with no scores block must not be trusted at face value."""

    def malformed_llm(prompt):
        return "VERDICT: APPROVE\nFEEDBACK: Great job.\n"

    state = mock_state_solar_energy()
    state["outline"] = "# Outline\n## Introduction\n...\n"
    state["draft"] = "This report examines solar energy [1][2]."
    state["citations"] = ["[1] Ahmed, R. (2023)...", "[2] Nasser, L. (2022)..."]

    result = CriticAgent(llm=malformed_llm).run(state)
    assert result["critic_verdict"] == "REVISE"


def test_critic_catches_invalid_citation_number():
    """A citation number with no matching source must force REVISE, even
    when the (stub/real) LLM itself claimed APPROVE."""

    def overclaiming_llm(prompt):
        return (
            "SCORES:\nrelevance: 90\ncitation_accuracy: 90\ncompleteness: 90\n"
            "writing_quality: 90\nVERDICT: APPROVE\nFEEDBACK: Looks good.\n"
        )

    state = mock_state_solar_energy()
    state["outline"] = "# Outline\n## Introduction\n...\n"
    state["draft"] = "This report examines solar energy [1][2][3]."
    state["citations"] = ["[1] Ahmed, R. (2023)...", "[2] Nasser, L. (2022)..."]  # no [3]

    result = CriticAgent(llm=overclaiming_llm).run(state)
    assert result["critic_verdict"] == "REVISE"
    assert result["critic_scores"]["citation_accuracy"] == 0


def test_critic_rejects_draft_with_no_citations():
    """A draft that cites nothing must be rejected when sources exist,
    even if the (stub/real) LLM itself said APPROVE."""

    def approve_anyway(prompt):
        return (
            "SCORES:\nrelevance: 90\ncitation_accuracy: 90\ncompleteness: 90\n"
            "writing_quality: 90\nVERDICT: APPROVE\nFEEDBACK: Looks good.\n"
        )

    state = mock_state_solar_energy()
    state["outline"] = "# Outline\n## Introduction\n...\n"
    state["draft"] = "This report examines solar energy in general terms."  # no [n] at all
    state["citations"] = ["[1] Ahmed, R. (2023)...", "[2] Nasser, L. (2022)..."]

    result = CriticAgent(llm=approve_anyway).run(state)
    assert result["critic_verdict"] == "REVISE"
    assert result["critic_scores"]["citation_accuracy"] == 0


def test_critic_prompt_includes_source_content_not_just_citation_text():
    """The Critic must see each source's actual excerpt (to check a claim
    is really supported by it), not only the formatted citation string."""

    captured_prompts = []

    def capturing_llm(prompt):
        captured_prompts.append(prompt)
        return (
            "SCORES:\nrelevance: 85\ncitation_accuracy: 90\ncompleteness: 80\n"
            "writing_quality: 85\nVERDICT: APPROVE\nFEEDBACK: Looks good.\n"
        )

    state = mock_state_solar_energy()
    state["outline"] = "# Outline\n## Introduction\n...\n"
    state["draft"] = "Solar panels convert sunlight into electricity [1][2]."
    state["citations"] = ["[1] Ahmed, R. (2023)...", "[2] Nasser, L. (2022)..."]

    CriticAgent(llm=capturing_llm).run(state)

    prompt = captured_prompts[0]
    # The real excerpt text from mock_data's retrieved_documents, not just
    # the authors/title citation string.
    assert "photovoltaic effect" in prompt
    assert "intermittency" in prompt


def test_revision_count_reflects_actual_revisions():
    """revision_count must equal how many times the Writer actually
    revised, not how many times the Critic said REVISE (those used to be
    off by one: the MAX_REVISIONS-th REVISE stopped the loop before the
    Writer ever acted on that feedback)."""

    def always_revise(prompt):
        return (
            "SCORES:\nrelevance: 20\ncitation_accuracy: 20\ncompleteness: 20\n"
            "writing_quality: 20\nVERDICT: REVISE\nFEEDBACK: Not good enough.\n"
        )

    drafts_written = []

    class CountingWriter(WriterAgent):
        def run(self, state):
            result = super().run(state)
            drafts_written.append(result["draft"])
            return result

    critic = CriticAgent(llm=always_revise)
    app = build_graph(writer=CountingWriter(), critic=critic)

    result = app.invoke(mock_state_solar_energy())

    # 1 initial draft + MAX_REVISIONS real revisions.
    assert len(drafts_written) == MAX_REVISIONS + 1
    assert result["revision_count"] == MAX_REVISIONS


def test_revision_loop_runs_then_approves():
    """A critic that REVISEs twice, then APPROVEs, should loop exactly twice."""

    responses = iter([
        "SCORES:\nrelevance: 40\ncitation_accuracy: 30\ncompleteness: 40\n"
        "writing_quality: 50\nVERDICT: REVISE\nFEEDBACK: Add more citations.\n",
        "SCORES:\nrelevance: 60\ncitation_accuracy: 50\ncompleteness: 60\n"
        "writing_quality: 60\nVERDICT: REVISE\nFEEDBACK: Still thin on evidence.\n",
        "SCORES:\nrelevance: 90\ncitation_accuracy: 90\ncompleteness: 90\n"
        "writing_quality: 90\nVERDICT: APPROVE\nFEEDBACK: Looks good.\n",
    ])

    critic = CriticAgent(llm=lambda prompt: next(responses))
    app = build_graph(critic=critic)

    result = app.invoke(mock_state_solar_energy())

    assert result["critic_verdict"] == "APPROVE"
    assert result["revision_count"] == 2
    assert "⚠️" not in result["final_report"]


def test_analyzer_prompt_instructs_against_inferring_beyond_the_evidence():
    """The Analyzer must be told to stick to what the excerpts actually
    say, not to infer or generalize a theme the sources don't support."""

    captured_prompts = []

    def capturing_llm(prompt):
        captured_prompts.append(prompt)
        return (
            "# Outline\n## Introduction\n...\n## Themes\n"
            "1. Theme — sources: [1]\n## Conclusion\n...\n"
        )

    AnalyzerAgent(llm=capturing_llm).run(mock_state_solar_energy())

    prompt = captured_prompts[0]
    assert "Do not\ninfer" in prompt
    assert "sources don't support" in prompt


def test_writer_prompt_instructs_only_excerpt_supported_claims():
    """The Writer must be told every claim has to be something the cited
    excerpt actually says, not just something true of the topic generally,
    and that an unsupported claim with a citation attached is worse than
    no claim at all."""

    captured_prompts = []

    def capturing_llm(prompt):
        captured_prompts.append(prompt)
        return "## Introduction\nSolar panels convert sunlight into electricity [1].\n"

    state = mock_state_solar_energy()
    state["outline"] = "# Outline\n## Introduction\n...\n"

    WriterAgent(llm=capturing_llm).run(state)

    prompt = captured_prompts[0]
    assert "actually says" in prompt
    assert "misrepresents what the source says" in prompt


def test_writer_revision_prompt_instructs_removing_unsupported_claims():
    """On a revision, the feedback block must tell the Writer to *remove*
    a claim the sources don't support, rather than leave it in and just
    attach a (still-unsupported) citation number to it."""

    captured_prompts = []

    def capturing_llm(prompt):
        captured_prompts.append(prompt)
        return "## Introduction\nSolar panels convert sunlight into electricity [1].\n"

    state = mock_state_solar_energy()
    state["outline"] = "# Outline\n## Introduction\n...\n"
    state["critic_feedback"] = (
        "The claim about reduced maintenance isn't supported by the cited excerpt."
    )

    WriterAgent(llm=capturing_llm).run(state)

    prompt = captured_prompts[0]
    assert "remove that claim from the draft entirely" in prompt
    assert "not to leave it" in prompt


def test_revision_limit_is_honest_not_a_fake_approval():
    """A critic that always says REVISE must stop after MAX_REVISIONS,
    without the pipeline pretending the draft was actually approved."""

    def always_revise(prompt):
        return (
            "SCORES:\nrelevance: 20\ncitation_accuracy: 20\ncompleteness: 20\n"
            "writing_quality: 20\nVERDICT: REVISE\nFEEDBACK: Not good enough.\n"
        )

    critic = CriticAgent(llm=always_revise)
    app = build_graph(critic=critic)

    result = app.invoke(mock_state_solar_energy())

    # The pipeline must still terminate...
    assert "final_report" in result
    # ...but the Critic's honest verdict is preserved, not overwritten.
    assert result["critic_verdict"] == "REVISE"
    assert result["revision_count"] == MAX_REVISIONS
    # ...and the final report says so plainly.
    assert "revision limit" in result["final_report"].lower()


def test_writer_prompt_instructs_no_references_section():
    """The Writer must be told to write inline-cited body text only and
    never add its own References/Bibliography section, since the
    Illustration Agent is the single place that appends one."""

    captured_prompts = []

    def capturing_llm(prompt):
        captured_prompts.append(prompt)
        return "## Introduction\nSolar panels convert sunlight into electricity [1].\n"

    state = mock_state_solar_energy()
    state["outline"] = "# Outline\n## Introduction\n...\n"

    WriterAgent(llm=capturing_llm).run(state)

    prompt = captured_prompts[0]
    assert "Do NOT add" in prompt
    assert "References" in prompt
    assert "Bibliography" in prompt


def test_writer_strips_references_section_if_llm_adds_one_anyway():
    """If the LLM ignores the instruction and appends its own References
    section, the Writer must strip it deterministically -- the final
    report's References section is assembled once, by the Illustration
    Agent, from state["citations"]."""

    def noncompliant_llm(prompt):
        return (
            "## Introduction\n"
            "Solar panels convert sunlight into electricity [1].\n\n"
            "## References\n"
            "[1] Some Author. Some Title.\n"
        )

    state = mock_state_solar_energy()
    state["outline"] = "# Outline\n## Introduction\n...\n"

    result = WriterAgent(llm=noncompliant_llm).run(state)

    # The body and its inline citation must survive untouched...
    assert "Solar panels convert sunlight into electricity [1]." in result["draft"]
    # ...but the LLM's own References heading and list must be gone.
    assert "References" not in result["draft"]
    assert "Some Author" not in result["draft"]


def test_writer_leaves_draft_unchanged_when_llm_adds_no_references_section():
    """When the LLM correctly omits a References section, the Writer must
    not alter the draft at all (no accidental trimming of real content)."""

    def compliant_llm(prompt):
        return "## Introduction\nSolar panels convert sunlight into electricity [1].\n"

    state = mock_state_solar_energy()
    state["outline"] = "# Outline\n## Introduction\n...\n"

    result = WriterAgent(llm=compliant_llm).run(state)

    assert result["draft"] == compliant_llm(None)


def test_strip_trailing_references_section_does_not_touch_inline_mentions():
    """The stripping helper must not be fooled by the word 'references'
    appearing in ordinary prose rather than as a standalone heading."""

    draft = (
        "## Introduction\n"
        "Many references were consulted for this report [1].\n"
    )
    assert _strip_trailing_references_section(draft) == draft


def test_final_report_contains_exactly_one_references_section():
    """End-to-end: even if the Writer's LLM adds its own References
    section, the final report assembled by the Illustration Agent must
    contain exactly one -- the authoritative one built from citations."""

    def noncompliant_llm(prompt):
        return (
            "## Introduction\n"
            "Solar panels convert sunlight into electricity [1].\n\n"
            "**References**\n"
            "[1] Some Author. Some Title.\n"
        )

    def always_approve(prompt):
        return (
            "SCORES:\nrelevance: 90\ncitation_accuracy: 90\ncompleteness: 90\n"
            "writing_quality: 90\nVERDICT: APPROVE\nFEEDBACK: Looks good.\n"
        )

    writer = WriterAgent(llm=noncompliant_llm)
    critic = CriticAgent(llm=always_approve)
    app = build_graph(writer=writer, critic=critic)

    result = app.invoke(mock_state_solar_energy())

    final_report = result["final_report"]
    # Exactly one References heading of any supported style, not zero, not two.
    heading_count = len(
        re.findall(r"(?im)^[ \t]*#{0,6}[ \t]*\*{0,2}references\*{0,2}[ \t]*:?[ \t]*$",
                    final_report)
    )
    assert heading_count == 1
    assert "Some Author" not in final_report  # the Writer's own list is gone
    assert "[1] Ahmed, R." in final_report or "Ahmed, R." in final_report  # the real one remains


def test_strip_trailing_references_section_handles_crlf_line_endings():
    """The stripper must work on CRLF-terminated drafts (e.g. produced on
    Windows or by some APIs), not just LF-terminated ones, and must keep
    CRLF endings in what it returns."""

    draft = (
        "## Introduction\r\n"
        "Solar panels convert sunlight into electricity [1].\r\n"
        "\r\n"
        "## References\r\n"
        "[1] Some Author. Some Title.\r\n"
    )

    stripped = _strip_trailing_references_section(draft)

    assert "References" not in stripped
    assert "Some Author" not in stripped
    assert "Solar panels convert sunlight into electricity [1]." in stripped
    # The kept portion's line endings are still CRLF, not silently
    # converted to bare LF.
    assert "\r\n" in stripped
    assert "electricity [1].\r\n" in stripped


def test_strip_trailing_references_section_removes_multiple_trailing_sections():
    """If the LLM writes *both* a References section and a separate
    Bibliography section back to back at the end, both must be removed --
    the final report must still end up with exactly one (the Illustration
    Agent's), not a leftover second one."""

    draft = (
        "## Introduction\n"
        "Solar panels convert sunlight into electricity [1].\n\n"
        "## References\n"
        "[1] Some Author. Some Title.\n\n"
        "## Bibliography\n"
        "[2] Another Author. Another Title.\n"
    )

    stripped = _strip_trailing_references_section(draft)

    assert "References" not in stripped
    assert "Bibliography" not in stripped
    assert "Some Author" not in stripped
    assert "Another Author" not in stripped
    assert "Solar panels convert sunlight into electricity [1]." in stripped


def test_strip_trailing_references_section_handles_closing_hash_heading_style():
    """A Markdown heading written with a closing hash sequence, such as
    "## References ##", must be recognized and stripped the same as the
    more common "## References" style."""

    draft = (
        "## Introduction\n"
        "Solar panels convert sunlight into electricity [1].\n\n"
        "## References ##\n"
        "[1] Some Author. Some Title.\n"
    )

    stripped = _strip_trailing_references_section(draft)

    assert "References" not in stripped
    assert "Some Author" not in stripped
    assert "Solar panels convert sunlight into electricity [1]." in stripped


def test_strip_trailing_references_section_preserves_real_section_after_atx_heading():
    """If a References heading is followed by a genuine further section
    (not just a references list) written as another ATX heading, nothing
    may be stripped -- deleting it would destroy real report content, and
    there is no way to tell apart "reference list entry" from "unrelated
    paragraph" once a real section heading has intervened."""

    draft = (
        "## Introduction\n"
        "Solar panels convert sunlight into electricity [1].\n\n"
        "## References\n"
        "[1] Some Author. Some Title.\n\n"
        "## Conclusion\n"
        "This technology continues to mature rapidly.\n"
    )

    assert _strip_trailing_references_section(draft) == draft


def test_strip_trailing_references_section_preserves_real_section_after_bold_heading():
    """The same protection must hold when the genuine trailing section is
    written as a fully-bolded heading line rather than an ATX one."""

    draft = (
        "## Introduction\n"
        "Solar panels convert sunlight into electricity [1].\n\n"
        "## References\n"
        "[1] Some Author. Some Title.\n\n"
        "**Conclusion**\n"
        "This technology continues to mature rapidly.\n"
    )

    assert _strip_trailing_references_section(draft) == draft


def test_strip_trailing_references_section_handles_closing_hashes_with_crlf():
    """Closing-hash heading style and CRLF line endings must compose
    correctly together, not just in isolation."""

    draft = (
        "## Introduction\r\n"
        "Solar panels convert sunlight into electricity [1].\r\n"
        "\r\n"
        "## References ##\r\n"
        "[1] Some Author. Some Title.\r\n"
    )

    stripped = _strip_trailing_references_section(draft)

    assert "References" not in stripped
    assert "Some Author" not in stripped
    assert "Solar panels convert sunlight into electricity [1]." in stripped


if __name__ == "__main__":
    test_filter_relevant()
    test_analyzer_produces_outline()
    test_writer_requires_outline()
    test_writer_excludes_irrelevant_documents()
    test_full_pipeline_end_to_end()
    test_critic_rejects_approve_missing_scores()
    test_critic_catches_invalid_citation_number()
    test_critic_rejects_draft_with_no_citations()
    test_critic_prompt_includes_source_content_not_just_citation_text()
    test_revision_count_reflects_actual_revisions()
    test_revision_loop_runs_then_approves()
    test_revision_limit_is_honest_not_a_fake_approval()
    print("All Role C pipeline tests passed.")
