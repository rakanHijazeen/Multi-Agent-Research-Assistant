# Multi-Agent-Research-Assistant



## Role B — Orchestration



### 1. Overview



Role B owns the shared state schema, the LangGraph graph and conditional routing, the Research Agent's ReAct loop, the LLM settings for each agent, and the per-node timing metrics. Every other role reads and writes through the state defined here.



### 2. Shared State Schema



`orchestration/state.py` defines `ResearchState` as a `TypedDict` with these fields:



- `question`, `plan`: the research question and its sub-questions.

- `sources`: `SourceRecord` entries (document ID, chunk IDs, title, URL, DOI, rank, distance).

- `classifications`: `Classification` entries (topic, topic confidence, document type, relevance, relevance score).

- `entities`: `EntityMention` entries (text, type, offsets, method, score, canonical ID).

- `react_steps`: thought, action, action input and observation for each ReAct step.

- `browser_results`, `outline`, `draft`, `figures`.

- `critic_verdict` (APPROVE or REVISE), `critic_notes`, `critic_scores`, `revision_count`.

- `metrics`: `RunMetrics` (node seconds, tokens, cost, ReAct steps, model type).



Changes to this file are shared with every role, so they must be agreed in the group first.



### 3. LLM Configuration



`orchestration/llm_config.py` holds:



- `MAX_REVISIONS = 3`: the Critic can send a draft back to the Writer at most 3 times.

- `REACT_STEP_LIMIT = 12`: the ReAct loop stops after 12 steps even if the agent hasn't chosen `finish`.

- `AGENT_LLM_CONFIG`: the model, temperature and token limit for each agent. Model names are placeholders until the team chooses a provider.



### 4. Research Agent (ReAct Loop)



`orchestration/research_agent.py` runs a think, act, observe loop. Each step records a thought, an action and an observation. The loop stops when the agent chooses `finish` or the step limit is reached. The search tool is a stub for now. The real search (Tavily or Brave), the scraper and relevance scoring are pending.



### 5. Graph and Routing



`orchestration/graph.py` builds the LangGraph `StateGraph`:



```

research → classification → NER → analyzer → writer → critic

critic → revise → writer          (on REVISE, while revisions < 3)

critic → illustration → browser → end   (on APPROVE, or when the limit is reached)

```



### 6. Stub Agents



`orchestration/stubs.py` contains fake agents that return fixed data in the same shape as the real agents. They let the graph run before the other roles finish. Each stub is replaced with the real agent when that agent is ready.



### 7. Metrics



`orchestration/metrics.py` provides a `timed` wrapper that records each node's run time in `metrics.node_seconds`, and the ReAct step count in `metrics.react_steps`. Token counts, cost and the model type are recorded once the real LLM calls exist.



### 8. Run



```bash

python -c "from orchestration.graph import build_graph; r = build_graph().invoke({'question': 'test question', 'revision_count': 0}); print(r['critic_verdict'], r['metrics']['node_seconds'])"

```



### 9. Testing



Tests for the orchestration code are pending. The planned tests cover the revision limit, the ReAct step limit and a full graph run. Run them with:



```bash

python -m pytest -v

```



### 10. Project Structure



```text

orchestration/

&#x20;   __init__.py

&#x20;   state.py

&#x20;   llm_config.py

&#x20;   stubs.py

&#x20;   research_agent.py

&#x20;   graph.py

&#x20;   metrics.py

```



### 11. Dependencies



- langgraph

- langchain-core

- streamlit

- requests

- beautifulsoup4

- python-dotenv

- pytest



Install with: `pip install langgraph langchain-core streamlit requests beautifulsoup4 python-dotenv pytest`



### 12. Status



- Done: state schema, LLM settings, ReAct loop with stub tools, graph with the revision loop, per-node timings, classification and NER stubs.

- Pending: the real search tool, scraper and relevance scoring; real LLM calls with token and cost tracking; the real agents from Roles A, C and D; tests; the design document.

