import time
from functools import wraps


class UsageTracker:
    """Counts LLM tokens per agent for one run.

    Pass tracker.record_usage to make_llm as on_usage, so every LLM call
    adds its prompt and completion tokens to that agent's totals.
    """

    def __init__(self):
        self._totals = {}

    def record_usage(self, agent, prompt_tokens, completion_tokens):
        entry = self._totals.setdefault(
            agent, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        )
        entry["calls"] += 1
        entry["prompt_tokens"] += int(prompt_tokens or 0)
        entry["completion_tokens"] += int(completion_tokens or 0)

    def totals(self):
        return {agent: dict(entry) for agent, entry in self._totals.items()}

    def total_tokens(self):
        return sum(e["prompt_tokens"] + e["completion_tokens"] for e in self._totals.values())


def timed(node_name, usage=None):
    """Wrap a graph node so it records wall time, and token usage if a tracker is given."""
    def decorator(func):
        @wraps(func)
        def wrapper(state):
            start = time.perf_counter()
            update = dict(func(state))
            elapsed = time.perf_counter() - start

            metrics = dict(state.get("metrics") or {})
            node_seconds = dict(metrics.get("node_seconds", {}))
            node_seconds[node_name] = round(node_seconds.get(node_name, 0.0) + elapsed, 4)
            metrics["node_seconds"] = node_seconds
            metrics.setdefault("llm_tokens", 0)
            metrics.setdefault("llm_cost_usd", 0.0)
            metrics.setdefault("react_steps", 0)
            metrics.setdefault("model_type", "")
            if usage is not None:
                metrics["usage"] = usage.totals()
                metrics["llm_tokens"] = usage.total_tokens()
            if "react_steps" in update:
                metrics["react_steps"] = len(update["react_steps"])

            update["metrics"] = metrics
            return update
        return wrapper
    return decorator
