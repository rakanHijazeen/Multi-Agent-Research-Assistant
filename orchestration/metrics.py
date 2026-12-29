import time
from functools import wraps


def timed(node_name):
    """Wrap a graph node so it records how many seconds it takes."""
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
            if "react_steps" in update:
                metrics["react_steps"] = len(update["react_steps"])

            update["metrics"] = metrics
            return update
        return wrapper
    return decorator