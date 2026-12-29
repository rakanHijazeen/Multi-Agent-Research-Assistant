from langgraph.graph import StateGraph, START, END

from orchestration.llm_config import MAX_REVISIONS
from orchestration.state import ResearchState
from orchestration import stubs


def route_after_critic(state):
    # Loop back to the Writer only on REVISE and only while under the limit.
    if state.get("critic_verdict") == "REVISE" and state.get("revision_count", 0) < MAX_REVISIONS:
        return "revise"
    return "illustration"


def build_graph():
    graph = StateGraph(ResearchState)

    graph.add_node("research", stubs.research_stub)
    graph.add_node("analyzer", stubs.analyzer_stub)
    graph.add_node("writer", stubs.writer_stub)
    graph.add_node("critic", stubs.critic_stub)
    graph.add_node("revise", stubs.revise_stub)
    graph.add_node("illustration", stubs.illustration_stub)
    graph.add_node("browser", stubs.browser_stub)

    graph.add_edge(START, "research")
    graph.add_edge("research", "analyzer")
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