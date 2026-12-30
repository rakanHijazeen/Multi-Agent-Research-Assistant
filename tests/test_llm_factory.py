from types import SimpleNamespace

import pytest

from orchestration import llm_config
from orchestration.llm_config import PLACEHOLDER
from orchestration.llm_factory import make_llm


class FakeClient:
    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content="fake reply")
        usage = SimpleNamespace(prompt_tokens=7, completion_tokens=3)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def test_placeholder_model_is_refused(monkeypatch):
    monkeypatch.setitem(llm_config.AGENT_LLM_CONFIG["writer"], "model", PLACEHOLDER)
    with pytest.raises(ValueError, match="not chosen yet"):
        make_llm("writer", client=FakeClient())


def test_callable_takes_prompt_and_returns_string(monkeypatch):
    monkeypatch.setitem(llm_config.AGENT_LLM_CONFIG["writer"], "model", "test-model")
    client = FakeClient()
    seen = []
    llm = make_llm("writer", client=client, on_usage=lambda *args: seen.append(args))
    reply = llm("hello")
    assert isinstance(reply, str) and reply == "fake reply"
    assert client.calls[0]["model"] == "test-model"
    assert client.calls[0]["max_tokens"] == 3000
    assert seen == [("writer", 7, 3)]


def test_missing_key_gives_clear_error(monkeypatch):
    monkeypatch.setitem(llm_config.AGENT_LLM_CONFIG["writer"], "model", "test-model")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        make_llm("writer")


def test_active_model_is_a_known_benchmark_model():
    assert llm_config.ACTIVE_MODEL in llm_config.MODELS
    assert llm_config.AGENT_LLM_CONFIG["writer"]["model"] == llm_config.MODELS[llm_config.ACTIVE_MODEL]["id"]
