"""Research Agent: ReAct loop that collects retrieved chunks for the query.

Output: react_steps and retrieved_documents (one entry per chunk, in the
unified shape from orchestration/state.py). Classification and relevance are
filled in later by the classification node.
"""

from orchestration.llm_config import REACT_STEP_LIMIT
from orchestration.adapter import to_retrieved_document

# Placeholder topic until the classification node runs.
EMPTY_TOPIC = {"label": "", "confidence": 0.0, "scores": {}}


def stub_search(query):
    """Returns hits in the shape ResearchVectorStore.search() produces. Replace with Tavily/Brave or Chroma."""
    return [
        {
            "metadata": {
                "source": "knowledge_base/solar_energy/solar_energy_paper_01.pdf",
                "document_id": "doc-se-001",
                "chunk_id": "doc-se-001-c0",
                "chunk_index": 0,
                "title": "A Review of Solar Photovoltaic Systems",
                "doi": "10.1109/ACCESS.2025.3558539",
                "url": "https://doi.org/10.1109/ACCESS.2025.3558539",
                "publication_year": 2025,
            },
            "content": "Photovoltaic solar panels convert sunlight directly into electrical energy through the photovoltaic effect.",
            "rank": 1,
            "distance": 0.18,
        },
        {
            "metadata": {
                "source": "knowledge_base/solar_energy/solar_energy_paper_02.pdf",
                "document_id": "doc-se-002",
                "chunk_id": "doc-se-002-c1",
                "chunk_index": 1,
                "title": "Grid Integration of Solar Power",
                "doi": "10.1234/se02",
                "url": "https://doi.org/10.1234/se02",
                "publication_year": 2022,
            },
            "content": "A key disadvantage of solar energy is its intermittency, which requires battery storage or grid backup.",
            "rank": 2,
            "distance": 0.25,
        },
    ]


TOOLS = {"search": stub_search}


def stub_decide(question, history):
    # Stub decision: search once, then finish. Replace with the LLM's decision.
    if not any(step["action"] == "search" for step in history):
        return "search", question
    return "finish", ""


def run_react(question, decide=stub_decide, tools=TOOLS, step_limit=REACT_STEP_LIMIT):
    steps = []
    hits = []
    while len(steps) < step_limit:
        action, action_input = decide(question, steps)
        if action == "finish":
            steps.append({
                "thought": "enough information",
                "action": "finish",
                "action_input": "",
                "observation": "",
            })
            break
        if action not in tools:
            observation = f"unknown tool: {action}"
        else:
            new_hits = tools[action](action_input)
            hits.extend(new_hits)
            observation = f"{len(new_hits)} result(s)"
        steps.append({
            "thought": "need more information",
            "action": action,
            "action_input": action_input,
            "observation": observation,
        })
    return steps, hits


def research_agent(state):
    query = state.get("query", "")
    steps, hits = run_react(query)
    documents = [
        to_retrieved_document(
            hit["metadata"], hit["content"], hit["rank"], hit["distance"],
            topic_result=EMPTY_TOPIC, relevance_result=None,
        )
        for hit in hits
    ]
    return {"react_steps": steps, "retrieved_documents": documents}