import sys
import types

import pytest


def _install_role_c_stubs(monkeypatch):
    """Stand in for role_c so the graph can be built without Role C's real dependencies."""

    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    class Stub:
        def __init__(self, *args, **kwargs):
            pass

    class Analyzer(Stub):
        def run(self, state):
            return {"outline": "outline"}

    class Writer(Stub):
        def run(self, state):
            return {"draft": "draft", "revision_count": state.get("revision_count", 0)}

    class Critic(Stub):
        def run(self, state):
            return {"critic_verdict": "APPROVE"}

    class Illustration(Stub):
        def run(self, state):
            return {"figures": []}

    def route_after_critic(state):
        return "illustration"

    module("role_c")
    module("role_c.agents")
    module("role_c.agents.analyzer", AnalyzerAgent=Analyzer)
    module("role_c.agents.writer", WriterAgent=Writer)
    module("role_c.agents.critic", CriticAgent=Critic, route_after_critic=route_after_critic)
    module("role_c.agents.illustration", IllustrationAgent=Illustration)
    module("role_c.diffusion", get_default_image_generator=lambda: None)


def _fake_run_query(query):
    return {
        "query": query,
        "research_topic": "SOLAR_ENERGY",
        "classification": {"label": "SOLAR_ENERGY", "confidence": 0.9, "scores": {}},
        "entities": [],
        "retrieved_documents": [{"chunk_id": "c1", "content": "text", "relevance": {"label": "relevant"}}],
    }


def test_retrieval_replaces_research_classification_and_ner(monkeypatch):
    _install_role_c_stubs(monkeypatch)
    for name in ("orchestration.graph", "orchestration.run_setup"):
        sys.modules.pop(name, None)
    from orchestration.graph import build_graph
    from orchestration.run_setup import make_retrieval_node

    graph = build_graph(retrieval=make_retrieval_node(_fake_run_query))
    assert "retrieval" in graph.nodes
    assert "research" not in graph.nodes
    assert "classification" not in graph.nodes
    assert "ner" not in graph.nodes

    final = graph.invoke({"query": "solar energy", "metrics": {}})
    assert final["research_topic"] == "SOLAR_ENERGY"
    assert final["retrieved_documents"][0]["chunk_id"] == "c1"
    assert "retrieval" in final["metrics"]["node_seconds"]


def test_default_graph_keeps_stub_nodes(monkeypatch):
    _install_role_c_stubs(monkeypatch)
    sys.modules.pop("orchestration.graph", None)
    from orchestration.graph import build_graph

    graph = build_graph()
    assert "research" in graph.nodes
    assert "classification" in graph.nodes
    assert "ner" in graph.nodes
    assert "retrieval" not in graph.nodes
