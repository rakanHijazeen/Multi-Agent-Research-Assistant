# Multi-Agent Research Assistant

# Role C — Writing and Visual Agents

## 1. Overview

Role C is responsible for turning retrieved research sources into a final,
illustrated academic report. It owns four agents, wired together with
LangGraph:

- Analyzer Agent — builds a report outline from retrieved sources
- Writer Agent — writes the academic draft with inline citations
- Critic Agent — reviews the draft and runs the revision loop
- Illustration Agent — generates a figure and assembles the final report

## 2. Status

This is a working skeleton built against **mock data that matches Role A's
real output shape** (see `mock_data.py`), so it can be developed and tested
in parallel while Role A and Role B finish their parts. Swapping mock data
for the live pipeline/state requires no changes to the agents themselves —
only to how `GraphState` is populated before `analyzer` runs.

**Shared State: now imported directly from `orchestration/state.py`
(Role B / Aya).** Every Role C file that used to do
`from role_c.state import GraphState` (`agents/analyzer.py`,
`agents/writer.py`, `agents/critic.py`, `agents/illustration.py`,
`graph.py`, `mock_data.py`) now does
`from orchestration.state import GraphState`. The old local copy,
`role_c/state.py`, has been deleted — one Shared State, not two. Field
names match exactly: `query`, per-chunk `classification` inside
`retrieved_documents`, `relevance`, `critic_scores` (the same four keys,
0–100), `critic_feedback`, `critic_verdict`, `revision_count` (owned by
the Writer — `orchestration/state.py`'s own comment confirms this), and
`figures` keyed as `image_url`. **Requires `orchestration/` to be present
in the project (e.g. from `git pull` of Role B's branch/main) for Role C's
imports to resolve** — it is not bundled inside this zip.

**Integration verified against Role B at commit `569819e`:** all 12 tests
in `role_c/tests/test_pipeline.py` pass unchanged against the real
`orchestration.state.GraphState` — no Role C code had to change, only the
import. Running the integrated graph end-to-end on mock data gives
`critic_verdict = APPROVE` with `revision_count = 0` (the mock draft is
clean on the first pass); a separate run with a critic forced to always
return `REVISE` confirms the loop stops after exactly `MAX_REVISIONS = 3`
revisions, with `critic_verdict` still honestly `REVISE` (see §5).

**`orchestration/graph.py` is the team's Main Graph** — the one the
real pipeline runs end-to-end, wiring Role A → Role B's orchestration →
Role C → Role D together. **`role_c/graph.py` is for Role C's own
standalone testing** (see §9): it lets the Analyzer → Writer → Critic →
Illustration loop be built and tested in isolation, without needing the
rest of the team's nodes wired in. The two are not alternatives to each
other — Role C's graph is a development/test harness, not a replacement
for the Main Graph.

**Still pending** (unchanged by this integration):
- Real LLM integration — agents accept any `prompt -> text` callable
  (`llm=`), so wiring in `ChatOpenAI`, `ChatAnthropic`, etc. is a one-line
  change per agent. Until then, each agent falls back to a deterministic
  stub so the pipeline runs offline with no API key.
- Real diffusion-model API integration for Illustration — same pattern,
  `image_generator=` accepts any `prompt -> image_url` callable; currently
  stubbed, and the output stays keyed as `image_url` either way (see §6).
- Testing against real data (all mock-data testing above is offline,
  synthetic, and limited to the Solar Energy topic).

## 3. Analyzer Agent

Input: `query`, `retrieved_documents` (Role A's shape: `content`,
`citation_title`, etc.)
Output: `outline` — markdown with Introduction / Themes / Conclusion.

## 4. Writer Agent

Input: `outline`, `retrieved_documents`, and `critic_feedback` when revising.
Output: `draft` (markdown, inline `[n]` citations), `citations` (a
numbered reference list built from Role A's `citation` / `citation_title`
fields), and `revision_count` (incremented only when this call is a
revision, i.e. `critic_feedback` is present — the first draft doesn't
count as a revision). The offline stub draft is sized to the actual
number of sources passed in, so it never produces a dangling citation
like `[2]` when only one relevant source remains.

Both the Analyzer and the Writer (and the Critic — see §5) filter
`retrieved_documents` through `retrieval_utils.filter_relevant` before
building the outline, the sources shown to the LLM, or the citation list.
**The filter is strict**: it keeps only a document whose
`relevance.label` is exactly `"relevant"`. An explicit `"irrelevant"`, an
empty `relevance`, and a missing `relevance`/`label` altogether are all
excluded the same way — nothing defaults to "relevant" (agreed with
Role B/Aya). An irrelevant or unclassified chunk is never allowed to
shape or be cited in the report.

## 5. Critic Agent and Revision Loop

Input: `query`, `outline`, `draft`, `citations`, and `retrieved_documents`
(filtered the same way the Writer filters them) — the Critic sees the
research question, the outline, the citation list, **and each source's
actual excerpt text**, not just the draft. That last part matters: without
the real source content, the Critic can only check that a citation number
*exists*, not that the source actually *says* what the draft claims it
does.
Output: `critic_scores` (0–100 on `relevance`, `citation_accuracy`,
`completeness`, `writing_quality` — matches the rubric's "scores,
APPROVE/REVISE" requirement), `critic_verdict` (`APPROVE` / `REVISE`), and
`critic_feedback`.

Three checks are never left to the LLM alone:
- **An APPROVE missing any of the four scores is downgraded to REVISE** —
  a malformed critic response is never accepted at face value.
- **Citation numbers are verified independently**: if the draft cites
  `[n]` and there's no source `n` in `citations`, the Critic forces
  `REVISE` and zeroes `citation_accuracy`, regardless of what the model said.
- **A draft with zero inline citations is rejected** when sources were
  actually available, instead of letting an APPROVE through just because
  the model didn't flag the omission itself.

(What's still *not* independently checked, and genuinely needs a real LLM
rather than a rule: whether a citation's content *semantically supports*
the specific claim next to it. The prompt now gives the Critic the
excerpt to judge that — the deterministic offline stub can't, since it
has no real language understanding — so this becomes meaningful once the
team's LLM is wired in.)

The LangGraph conditional edge (`route_after_critic` in `agents/critic.py`)
sends `REVISE` back to the Writer and `APPROVE` on to Illustration. A hard
cap of `MAX_REVISIONS = 3` guarantees the loop terminates. `revision_count`
is incremented by the **Writer** (`agents/writer.py`), only on a call made
in response to `critic_feedback` — so it always equals the number of
revisions actually written, not the number of times the Critic said
REVISE (an earlier version conflated the two, which silently cut off the
last allowed revision before the Writer ever acted on it). Hitting the cap
does **not** fake an approval: `critic_verdict` stays `REVISE` so the
final report can say so honestly — the pipeline is only forced to stop
looping, not to pretend the draft passed review.

## 6. Illustration Agent

Input: `draft`, `research_topic`, `critic_verdict`, `revision_count`.
Output: `figures` (one figure: `image_url`, `caption`, `section`, `prompt`)
and `final_report` — the draft with the figure and reference list appended,
ready for Role D's UI. The image prompt is built from the first ~300
characters of the actual draft (not just the topic label), so the figure
reflects what the report says. If the draft shipped at the revision cap
without approval, `final_report` includes a visible
`⚠️ This draft reached the 3-revision limit...` note with the outstanding
feedback, instead of silently presenting it as finished.

## 7. Shared State

See `orchestration/state.py` (Role B / Aya) for the full `GraphState`
TypedDict — the single Shared State all four roles import from. The input
fields (`classification`, `entities`, `retrieved_documents`) are copied directly
from Role A's confirmed `ResearchPipeline.process_document()` output
shape, plus two additions agreed in the latest sync with Aya:
- Each item in `retrieved_documents` now also carries its own per-chunk
  `classification` (same shape as the document-level one), not just the
  document-level classification.
- Each `entities` item carries `canonical_id` (from Role A's
  `EntityRegistry`; may be an empty string for now until real entity
  resolution is wired in).

`citation_year` is always `int` or `None`, never a string.

## 8. Testing

```bash
python -m pytest role_c/tests -v
```

`tests/test_pipeline.py` covers:
- `filter_relevant` accepting `"relevant"` and rejecting `"irrelevant"`,
  an empty `relevance`, and a missing `relevance`/`label` altogether
- the happy path end-to-end (outline → draft → citations → scores →
  figure → final report)
- the Writer excluding a source marked irrelevant (and not leaving a
  dangling citation for it)
- the Critic rejecting an APPROVE with no scores
- the Critic catching a citation number with no matching source
- the Critic rejecting a draft with zero inline citations
- the Critic's prompt actually containing each source's real excerpt text
  (not just the formatted citation string)
- `revision_count` matching the number of drafts the Writer actually wrote
- a 2-round REVISE → APPROVE loop (using a scripted fake LLM)
- hitting the `MAX_REVISIONS` cap with a critic that always says REVISE,
  confirming the pipeline still terminates *and* `critic_verdict` is not
  silently overwritten with a fake APPROVE

No API key is required — everything runs offline against mock data and
stub/fake LLM callables.

## 9. Project Structure

```text
orchestration/          # Role B / Aya — owns GraphState and the Main Graph
    state.py             # Shared State, imported by Role C (not owned here)
    graph.py              # the Main Graph — full pipeline, all four roles wired together
role_c/
    mock_data.py
    retrieval_utils.py
    graph.py              # Role C's own graph — standalone test harness only,
                           # not a substitute for orchestration/graph.py
    agents/
        analyzer.py
        writer.py
        critic.py
        illustration.py
    tests/
        test_pipeline.py
```

## 10. Dependencies

```bash
pip install langgraph langchain-core pytest
```

(Add `langchain-openai` / `langchain-anthropic` once the team picks an LLM.)
