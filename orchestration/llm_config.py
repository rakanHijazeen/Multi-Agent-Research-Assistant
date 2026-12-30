"""LLM settings for each agent.

MODELS holds the two benchmark models. Each entry has the Groq model ID, its
architecture (Dense or MoE), and the Groq prices per 1M tokens, so cost can be
calculated from token counts in the benchmark.

ACTIVE_MODEL picks which model every agent uses in a run. Change it to "moe"
for the MoE benchmark run. Prices were read from the Groq models API on
30 Dec 2026; check them again before the final benchmark runs.
"""

MAX_REVISIONS = 3
REACT_STEP_LIMIT = 12

MODELS = {
    "dense": {
        "id": "qwen/qwen3.8-27b",
        "architecture": "Dense",        # 27B parameters, 64 layers (Groq model page)
        "input_price_per_m": 0.80,
        "output_price_per_m": 4.00,
    },
    "moe": {
        "id": "openai/gpt-oss-120b",
        "architecture": "MoE",          # 120B total, 5.1B active (Groq model page)
        "input_price_per_m": 0.33,
        "output_price_per_m": 0.71,
    },
}

ACTIVE_MODEL = "dense"

PLACEHOLDER = "TEAM_DECIDES"

AGENT_LLM_CONFIG = {
    "research": {
        "provider": "groq",
        "model": MODELS[ACTIVE_MODEL]["id"],
        "model_type": MODELS[ACTIVE_MODEL]["architecture"],
        "temperature": 0.2,
        "max_tokens": 1024,
    },
    "analyzer": {
        "provider": "groq",
        "model": MODELS[ACTIVE_MODEL]["id"],
        "model_type": MODELS[ACTIVE_MODEL]["architecture"],
        "temperature": 0.2,
        "max_tokens": 1500,
    },
    "writer": {
        "provider": "groq",
        "model": MODELS[ACTIVE_MODEL]["id"],
        "model_type": MODELS[ACTIVE_MODEL]["architecture"],
        "temperature": 0.7,
        "max_tokens": 3000,
    },
    "critic": {
        "provider": "groq",
        "model": MODELS[ACTIVE_MODEL]["id"],
        "model_type": MODELS[ACTIVE_MODEL]["architecture"],
        "temperature": 0.0,
        "max_tokens": 800,
    },
    "illustration": {
        "provider": "groq",
        "model": MODELS[ACTIVE_MODEL]["id"],
        "model_type": MODELS[ACTIVE_MODEL]["architecture"],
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
