"""Builds the real agents for a run: Groq LLMs and the default image generator.

Call build_real_agents() once per run, then pass the result to build_graph:

    usage = UsageTracker()
    agents = build_real_agents(usage)
    graph = build_graph(usage=usage, **agents)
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


def build_real_agents(usage: UsageTracker):
    """Return the keyword arguments build_graph expects, with real LLMs and image generator."""
    return {
        "analyzer": AnalyzerAgent(llm=make_llm("analyzer", on_usage=usage.record_usage)),
        "writer": WriterAgent(llm=make_llm("writer", on_usage=usage.record_usage)),
        "critic": CriticAgent(llm=make_llm("critic", on_usage=usage.record_usage)),
        "illustration": IllustrationAgent(image_generator=get_default_image_generator()),
    }
