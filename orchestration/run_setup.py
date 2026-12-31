"""Builds the real agents for a run: Groq LLMs, the default image generator, and the retrieval step.

Call build_real_agents() once per run, then pass the result to build_graph:

    usage = UsageTracker()
    agents = build_real_agents(usage)
    graph = build_graph(usage=usage, retrieval=make_retrieval_node(ResearchPipeline().run_query), **agents)
"""

from dotenv import load_dotenv

load_dotenv()  # read .env before any agent is built

from orchestration.llm_factory import make_llm  # noqa: E402
from orchestration.metrics import UsageTracker  # noqa: E402
from role_c.agents.analyzer import AnalyzerAgent  # noqa: E402
from role_c.agents.writer import WriterAgent  # noqa: E402
from role_c.agents.critic import CriticAgent  # noqa: E402
from role_c.agents.illustration import IllustrationAgent  # noqa: E402
from role_c.diffusion import get_default_image_generator  # noqa: E402

RETRIEVAL_KEYS = ("query", "research_topic", "classification", "entities", "retrieved_documents")


def build_real_agents(usage: UsageTracker):
    """Return the keyword arguments build_graph expects, with real LLMs and image generator."""
    return {
        "analyzer": AnalyzerAgent(llm=make_llm("analyzer", on_usage=usage.record_usage)),
        "writer": WriterAgent(llm=make_llm("writer", on_usage=usage.record_usage)),
        "critic": CriticAgent(llm=make_llm("critic", on_usage=usage.record_usage)),
        "illustration": IllustrationAgent(image_generator=get_default_image_generator()),
    }


def make_retrieval_node(run_query):
    """Wrap Role A's run_query(query) so it fills the five GraphState retrieval keys."""

    def retrieval(state):
        result = run_query(state["query"])
        return {key: result[key] for key in RETRIEVAL_KEYS}

    return retrieval
