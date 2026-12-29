"""LangGraph wiring for Role C: Analyzer -> Writer -> Critic -> (loop | Illustration).

Usage:
    from role_c.graph import build_graph
    app = build_graph()
    result = app.invoke(mock_state_solar_energy())
    print(result["final_report"])
"""

from langgraph.graph import StateGraph, END

from orchestration.state import GraphState
from role_c.agents.analyzer import AnalyzerAgent
from role_c.agents.writer import WriterAgent
from role_c.agents.critic import CriticAgent, route_after_critic
from role_c.agents.illustration import IllustrationAgent


def build_graph(
    analyzer: AnalyzerAgent = None,
    writer: WriterAgent = None,
    critic: CriticAgent = None,
    illustration: IllustrationAgent = None,
):
    analyzer = analyzer or AnalyzerAgent()
    writer = writer or WriterAgent()
    critic = critic or CriticAgent()
    illustration = illustration or IllustrationAgent()

    workflow = StateGraph(GraphState)

    workflow.add_node("analyzer", analyzer.run)
    workflow.add_node("writer", writer.run)
    workflow.add_node("critic", critic.run)
    workflow.add_node("illustration", illustration.run)

    workflow.set_entry_point("analyzer")
    workflow.add_edge("analyzer", "writer")
    workflow.add_edge("writer", "critic")

    # Revision loop: REVISE -> back to writer, APPROVE -> illustration.
    workflow.add_conditional_edges(
        "critic",
        route_after_critic,
        {"writer": "writer", "illustration": "illustration"},
    )

    workflow.add_edge("illustration", END)

    return workflow.compile()
