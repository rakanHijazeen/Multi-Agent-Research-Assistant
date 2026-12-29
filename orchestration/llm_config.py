MAX_REVISIONS = 3
REACT_STEP_LIMIT = 12

# One entry per agent: which model it uses and its settings.
# Model names are placeholders until the team agrees on the provider.
AGENT_LLM_CONFIG = {
    "research": {"model": "placeholder-model", "temperature": 0.2, "max_tokens": 1024},
    "analyzer": {"model": "placeholder-model", "temperature": 0.2, "max_tokens": 1500},
    "writer": {"model": "placeholder-model", "temperature": 0.7, "max_tokens": 3000},
    "critic": {"model": "placeholder-model", "temperature": 0.0, "max_tokens": 800},
    "illustration": {"model": "placeholder-model", "temperature": 0.0, "max_tokens": 300},
}


def get_llm_config(agent_name):
    if agent_name not in AGENT_LLM_CONFIG:
        raise KeyError(f"No LLM config for agent: {agent_name}")
    return AGENT_LLM_CONFIG[agent_name]