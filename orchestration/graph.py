from langgraph.graph import StateGraph, START, END

from orchestration.llm_config import MAX_REVISIONS
from orchestration.state import ResearchState
from orchestration import stubs
from orchestration.research_agent import research_agent
from orchestration.metrics import timed


def route_after_critic(state):
    if state.get("critic_verdict") == "REVISE" and state.get("revision_count", 0) < MAX_REVISIONS:
        return "revise"
    return "illustration"


def build_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("research", timed("research")(research_agent))
    graph.add_node("classification", timed("classification")(stubs.classification_stub))
    graph.add_node("ner", timed("ner")(stubs.ner_stub))
    graph.add_node("analyzer", timed("analyzer")(stubs.analyzer_stub))
    graph.add_node("writer", timed("writer")(stubs.writer_stub))
    graph.add_node("critic", timed("critic")(stubs.critic_stub))
    graph.add_node("revise", stubs.revise_stub)
    graph.add_node("illustration", timed("illustration")(stubs.illustration_stub))
    graph.add_node("browser", timed("browser")(stubs.browser_stub))

    graph.add_edge(START, "research")
    graph.add_edge("research", "classification")
    graph.add_edge("classification", "ner")
    graph.add_edge("ner", "analyzer")
    graph.add_edge("analyzer", "writer")
    graph.add_edge("writer", "critic")
    graph.add_conditional_edges("critic", route_after_critic, {
        "revise": "revise",
        "illustration": "illustration",
    })
    graph.add_edge("revise", "writer")
    graph.add_edge("illustration", "browser")
    graph.add_edge("browser", END)

    return graph.compile()