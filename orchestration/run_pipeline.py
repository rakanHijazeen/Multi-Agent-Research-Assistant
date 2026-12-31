"""Run the full pipeline for one query, with real models and real retrieval.

Run from the project folder, on the merged test branch (it needs Role A's code):

    python -m orchestration.run_pipeline "How do solar panels generate electricity?"

Needs a .env file with GROQ_API_KEY (and the Cloudflare keys for images).
Saves the full run (report, verdict, revisions, metrics, figures) to runs/run-<time>.json.
Metrics include model_type, model_id and llm_cost_usd, calculated from the
token counts and the Groq prices in llm_config.py.
"""

import json
import sys
import time
from pathlib import Path

from orchestration.run_setup import build_real_agents, make_retrieval_node  # loads .env first
from orchestration.metrics import UsageTracker
from orchestration.graph import build_graph
from orchestration.llm_config import ACTIVE_MODEL, MODELS


def llm_cost_usd(usage: UsageTracker) -> float:
    """Theoretical cost: prompt and completion tokens times the Groq price per 1M tokens."""
    price = MODELS[ACTIVE_MODEL]
    cost = 0.0
    for entry in usage.totals().values():
        cost += entry["prompt_tokens"] * price["input_price_per_m"] / 1_000_000
        cost += entry["completion_tokens"] * price["output_price_per_m"] / 1_000_000
    return round(cost, 6)


def run(query: str) -> dict:
    # Role A's pipeline. Only exists on the merged test branch.
    from agents.document_processing.research_pipeline import ResearchPipeline

    usage = UsageTracker()
    agents = build_real_agents(usage)
    pipeline = ResearchPipeline()
    graph = build_graph(usage=usage, retrieval=make_retrieval_node(pipeline.run_query), **agents)

    started = time.perf_counter()
    final = graph.invoke({"query": query, "metrics": {}, "revision_count": 0})
    metrics = final.setdefault("metrics", {})
    metrics["wall_seconds"] = round(time.perf_counter() - started, 2)
    metrics["model_id"] = MODELS[ACTIVE_MODEL]["id"]
    metrics["model_type"] = MODELS[ACTIVE_MODEL]["architecture"]
    metrics["llm_cost_usd"] = llm_cost_usd(usage)
    metrics["llm_tokens"] = usage.total_tokens()
    return final


def main():
    if len(sys.argv) < 2:
        print('Usage: python -m orchestration.run_pipeline "your research question"')
        sys.exit(1)

    query = " ".join(sys.argv[1:])
    final = run(query)

    out_dir = Path("runs")
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"run-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out_file.write_text(json.dumps(final, indent=2, default=str), encoding="utf-8")

    metrics = final.get("metrics", {})
    print("Verdict:", final.get("critic_verdict"))
    print("Revisions:", final.get("revision_count"))
    print("Model:", metrics.get("model_id"), "(" + str(metrics.get("model_type")) + ")")
    print("Wall seconds:", metrics.get("wall_seconds"))
    print("LLM tokens:", metrics.get("llm_tokens"))
    print("Estimated cost (USD):", metrics.get("llm_cost_usd"))
    print("Figures:", len(final.get("figures") or []))
    print("Saved to:", out_file)


if __name__ == "__main__":
    main()
