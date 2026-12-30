"""LLM settings for each agent.

Each entry says which provider and model an agent uses, and whether the model
is dense or MoE (recorded in metrics for the benchmarks).

Model IDs marked TEAM_DECIDES must be filled in after the team agrees on them.
The factory refuses to run with a placeholder, so no request goes to the wrong model.
"""

MAX_REVISIONS = 3
REACT_STEP_LIMIT = 12

PLACEHOLDER = "TEAM_DECIDES"

AGENT_LLM_CONFIG = {
    "research": {
        "provider": "groq",
        "model": PLACEHOLDER,
        "model_type": "dense",   # or "MoE"; confirm on the model card
        "temperature": 0.2,
        "max_tokens": 1024,
    },
    "analyzer": {
        "provider": "groq",
        "model": PLACEHOLDER,
        "model_type": "dense",
        "temperature": 0.2,
        "max_tokens": 1500,
    },
    "writer": {
        "provider": "groq",
        "model": PLACEHOLDER,
        "model_type": "dense",
        "temperature": 0.7,
        "max_tokens": 3000,
    },
    "critic": {
        "provider": "groq",
        "model": PLACEHOLDER,
        "model_type": "dense",
        "temperature": 0.0,
        "max_tokens": 800,
    },
    "illustration": {
        "provider": "groq",
        "model": PLACEHOLDER,
        "model_type": "dense",
        "temperature": 0.0,
        "max_tokens": 300,
    },
}

PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
    },
}


def get_llm_config(agent_name):
    if agent_name not in AGENT_LLM_CONFIG:
        raise KeyError(f"No LLM config for agent: {agent_name}")
    return AGENT_LLM_CONFIG[agent_name]
