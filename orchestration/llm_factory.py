"""Builds the LLM callables that agents receive through llm=.

Usage:
    llm = make_llm("writer")          # callable: prompt (str) -> text (str)
    text = llm("Write an intro about solar energy.")

Each call records its token usage through an optional on_usage callback,
so metrics can count tokens and cost per agent.
"""

import os

from orchestration.llm_config import AGENT_LLM_CONFIG, PLACEHOLDER, PROVIDERS, get_llm_config


def make_llm(agent_name, client=None, on_usage=None):
    """Return a prompt -> text callable for one agent.

    client: an OpenAI-compatible client. Pass one in tests; leave None in real runs.
    on_usage: optional callable(agent_name, prompt_tokens, completion_tokens).
    """
    config = get_llm_config(agent_name)
    if config["model"] == PLACEHOLDER:
        raise ValueError(
            f"Model for '{agent_name}' is not chosen yet. "
            "Set it in orchestration/llm_config.py after the team decides."
        )

    provider = PROVIDERS[config["provider"]]
    if client is None:
        from openai import OpenAI  # imported here so tests need no network or key
        api_key = os.environ.get(provider["api_key_env"])
        if not api_key:
            raise RuntimeError(f"Set {provider['api_key_env']} in your .env file.")
        client = OpenAI(base_url=provider["base_url"], api_key=api_key)

    def llm(prompt: str) -> str:
        response = client.chat.completions.create(
            model=config["model"],
            messages=[{"role": "user", "content": prompt}],
            temperature=config["temperature"],
            max_tokens=config["max_tokens"],
        )
        if on_usage is not None and getattr(response, "usage", None) is not None:
            on_usage(agent_name, response.usage.prompt_tokens, response.usage.completion_tokens)
        return response.choices[0].message.content or ""

    return llm
