# Role B — Orchestration

## 1. Overview

Role B owns the shared state schema, the LangGraph pipeline and its routing,
the Research Agent's ReAct loop, the per-agent LLM settings, the per-node
timing metrics, and the adapter that converts Role A's outputs into the
shared state.

## 2. Shared State

`orchestration/state.py` defines `GraphState`, the one schema every role
reads and writes. Field names follow Role C's agents, which already use them.

- **Inputs:** `query`, `research_topic`, `classification` (run-level topic),
  `entities`, `retrieved_documents`.
- **Retrieved documents:** one entry per chunk, with `document_id`, `chunk_id`,
  `content`, citation fields, `classification` (per chunk) and `relevance`.
- **Relevance:** `label` is `relevant`, `irrelevant`, or `""` when no query is given.
- **Role B:** `plan`, `react_steps`, `browser_results`.
- **Role C:** `outline` (markdown), `draft`, `citations`, `critic_scores`
  (0–100), `critic_feedback`, `critic_verdict`, `revision_count`, `figures`,
  `final_report`.
- **Run info:** `metrics`, `status`.

Changes to this file are shared with every role, so they're agreed in the group first.

## 3. Adapter

`orchestration/adapter.py` converts Role A's outputs into the shared state:

- `to_classification` and `to_relevance` rename Role A's keys.
- `to_retrieved_document` builds one chunk entry with its text and citation fields.
- `compute_run_classification` derives the run-level topic from the relevant chunks.
- `to_entities` converts NER output. `canonical_id` is set later by the entity registry.

## 4. LLM Configuration

`orchestration/llm_config.py` holds `MAX_REVISIONS = 3`, `REACT_STEP_LIMIT = 12`,
and `AGENT_LLM_CONFIG` (model, temperature and token limit for each agent).
Model names are placeholders until the team chooses a provider.

## 5. Research Agent (ReAct Loop)

`orchestration/research_agent.py` runs a think, act, observe loop and returns
`react_steps` and `retrieved_documents`. The search tool is a stub. The real
search (Tavily or Brave) and the scraper are pending.

## 6. Graph and Routing

`orchestration/graph.py` builds the pipeline:

```
research → classification → NER → analyzer → writer → critic
critic → writer                 (on REVISE, while revision_count < 3)
critic → illustration → browser → end   (on APPROVE, or when the limit is reached)
```

The Writer owns `revision_count`. `route_after_critic` (from Role C's critic)
enforces the cap of 3.

## 7. Stubs

`orchestration/stubs.py` holds the classification, NER and browser nodes. They
return results in the shared format, using the adapter. Replace the stub models
with the real ClassificationAgent and NERAgent when they're wired in.

## 8. Metrics

`orchestration/metrics.py` provides a `timed` wrapper that records each node's
run time in `metrics.node_seconds` and the ReAct step count in `metrics.react_steps`.
Token counts, cost and model type are recorded once real LLM calls exist.

## 9. Run

```bash
python -c "from orchestration.graph import build_graph; r = build_graph().invoke({'query': 'How does solar energy generate electricity?', 'revision_count': 0}); print(r['critic_verdict'], r['revision_count'])"
```

## 10. Testing

Role C's agents are tested in `role_c/tests` (12 tests):

```bash
python -m pytest role_c/tests -q
```

Tests for Role B's own code (the revision cap, the ReAct step limit and the adapter)
are pending.

## 11. Project Structure

```text
orchestration/
    state.py
    adapter.py
    llm_config.py
    research_agent.py
    stubs.py
    metrics.py
    graph.py
    README.md
role_c/
    agents/        (Analyzer, Writer, Critic, Illustration)
    tests/
```

## 12. Dependencies

- langgraph, langchain-core, streamlit, requests, beautifulsoup4, python-dotenv, pytest

Install with: `pip install langgraph langchain-core streamlit requests beautifulsoup4 python-dotenv pytest`

## 13. Status

- Done: unified state schema, adapter, LLM settings, ReAct loop with stub search,
  full graph connected to Role C's agents, per-node timings.
- Pending: the real search tool and scraper; relevance scoring in the ReAct loop;
  real LLM calls with token and cost tracking; Role B tests; the design document.