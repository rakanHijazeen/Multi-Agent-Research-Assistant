from orchestration.metrics import UsageTracker, timed


def test_tracker_adds_tokens_per_agent():
    tracker = UsageTracker()
    tracker.record_usage("writer", 100, 50)
    tracker.record_usage("writer", 20, 10)
    tracker.record_usage("critic", 5, 2)
    assert tracker.totals()["writer"] == {"calls": 2, "prompt_tokens": 120, "completion_tokens": 60}
    assert tracker.totals()["critic"]["calls"] == 1
    assert tracker.total_tokens() == 120 + 60 + 5 + 2


def test_timed_node_copies_token_totals_into_metrics():
    tracker = UsageTracker()

    def fake_writer(state):
        tracker.record_usage("writer", 30, 12)
        return {"draft": "text"}

    node = timed("writer", tracker)(fake_writer)
    update = node({"metrics": {}})
    assert update["draft"] == "text"
    assert update["metrics"]["llm_tokens"] == 42
    assert update["metrics"]["usage"]["writer"]["calls"] == 1
    assert "writer" in update["metrics"]["node_seconds"]


def test_timed_without_tracker_leaves_tokens_alone():
    node = timed("research")(lambda state: {})
    update = node({"metrics": {"llm_tokens": 0}})
    assert update["metrics"]["llm_tokens"] == 0
    assert "usage" not in update["metrics"]
