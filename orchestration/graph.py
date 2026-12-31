"""Full pipeline: Research -> Classification -> NER -> Analyzer -> Writer -> Critic -> (loop | Illustration) -> Browser.

Roles A and B supply the research, classification and NER nodes. Role C
supplies the Analyzer, Writer, Critic and Illustration agents (role_c/).
The Writer owns revision_count; route_after_critic enforces the cap of 3.

Retrieval: pass retrieval=<callable(state) -> dict> to replace the research,
classification and NER nodes with one step. Role A's ResearchPipeline.run_query
is wrapped by orchestration.run_setup.make_retrieval_node for this.

Token counting: create one UsageTracker per run, build each LLM agent with
make_llm(name, on_usage=tracker.record_usage), and pass the same tracker to
build_graph(usage=tracker). Token totals then appear in the final state's metrics.
"""

from langgraph.graph import StateGraph, START, END

from orchestration.state import GraphState
from orchestration.metrics import UsageTracker, timed
from orchestration.research_agent import research_agent
from orchestration.stubs import classification_node, ner_node, browser_stub

from role_c.agents.analyzer import AnalyzerAgent
from role_c.agents.writer import WriterAgent
from role_c.agents.critic import CriticAgent, route_after_critic
from role_c.agents.illustration import IllustrationAgent


def build_graph(analyzer=None, writer=None, critic=None, illustration=None, usage=None, retrieval=None):
    analyzer = analyzer or AnalyzerAgent()
    writer = writer or WriterAgent()
    critic = critic or CriticAgent()
    illustration = illustration or IllustrationAgent()
    usage = usage or UsageTracker()

    workflow = StateGraph(GraphState)

    if retrieval is None:
        workflow.add_node("research", timed("research", usage)(research_agent))
        workflow.add_node("classification", timed("classification", usage)(classification_node))
        workflow.add_node("ner", timed("ner", usage)(ner_node))
        workflow.add_edge(START, "research")
        workflow.add_edge("research", "classification")
        workflow.add_edge("classification", "ner")
        workflow.add_edge("ner", "analyzer")
    else:
        workflow.add_node("retrieval", timed("retrieval", usage)(retrieval))
        workflow.add_edge(START, "retrieval")
        workflow.add_edge("retrieval", "analyzer")

    workflow.add_node("analyzer", timed("analyzer", usage)(analyzer.run))
    workflow.add_node("writer", timed("writer", usage)(writer.run))
    workflow.add_node("critic", timed("critic", usage)(critic.run))
    workflow.add_node("illustration", timed("illustration", usage)(illustration.run))
    workflow.add_node("browser", timed("browser", usage)(browser_stub))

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
