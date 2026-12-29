"""Full pipeline: Research -> Classification -> NER -> Analyzer -> Writer -> Critic -> (loop | Illustration) -> Browser.

Roles A and B supply the research, classification and NER nodes. Role C
supplies the Analyzer, Writer, Critic and Illustration agents (role_c/).
The Writer owns revision_count; route_after_critic enforces the cap of 3.
"""

from langgraph.graph import StateGraph, START, END

from orchestration.state import GraphState
from orchestration.metrics import timed
from orchestration.research_agent import research_agent
from orchestration.stubs import classification_node, ner_node, browser_stub

from role_c.agents.analyzer import AnalyzerAgent
from role_c.agents.writer import WriterAgent
from role_c.agents.critic import CriticAgent, route_after_critic
from role_c.agents.illustration import IllustrationAgent


def build_graph(analyzer=None, writer=None, critic=None, illustration=None):
    analyzer = analyzer or AnalyzerAgent()
    writer = writer or WriterAgent()
    critic = critic or CriticAgent()
    illustration = illustration or IllustrationAgent()

    workflow = StateGraph(GraphState)

    workflow.add_node("research", timed("research")(research_agent))
    workflow.add_node("classification", timed("classification")(classification_node))
    workflow.add_node("ner", timed("ner")(ner_node))
    workflow.add_node("analyzer", timed("analyzer")(analyzer.run))
    workflow.add_node("writer", timed("writer")(writer.run))
    workflow.add_node("critic", timed("critic")(critic.run))
    workflow.add_node("illustration", timed("illustration")(illustration.run))
    workflow.add_node("browser", timed("browser")(browser_stub))

    workflow.add_edge(START, "research")
    workflow.add_edge("research", "classification")
    workflow.add_edge("classification", "ner")
    workflow.add_edge("ner", "analyzer")
    workflow.add_edge("analyzer", "writer")
    workflow.add_edge("writer", "critic")
    workflow.add_conditional_edges(
        "critic",
        route_after_critic,
        {"writer": "writer", "illustration": "illustration"},
    )
    workflow.add_edge("illustration", "browser")
    workflow.add_edge("browser", END)

    return workflow.compile()