"""Tests for the AI Horde diffusion client.

These tests mock requests.Session entirely -- no real network call is made,
so the suite stays fast, deterministic, and runnable with no internet access
or API key (consistent with the rest of role_c's test suite).
"""

import os
from pathlib import Path

from role_c.diffusion._common import build_placeholder_png
from role_c.diffusion.ai_horde import (
    FALLBACK_FILENAME_PREFIX,
    generate_image_ai_horde,
)

# A genuinely valid, decodable PNG (not just the right magic bytes) --
# needed now that save_validated_image structurally decodes the IDAT
# stream, not just sniffs the header.
FAKE_PNG_BYTES = build_placeholder_png(width=4, height=3)


class FakeResponse:
    def __init__(self, status_code=200, json_data=None, content=b""):
        self.status_code = status_code
        self._json_data = json_data or {}
        self.content = content
        self.text = str(json_data)

    def json(self):
        return self._json_data


class FakeSession:
    """Scripted responses for post()/get()/delete() calls, in call order."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def _next(self, method, url, **kwargs):
        self.calls.append((method, url))
        return self._responses.pop(0) if self._responses else FakeResponse(200, {})

    def post(self, url, **kwargs):
        return self._next("POST", url, **kwargs)

    def get(self, url, **kwargs):
        return self._next("GET", url, **kwargs)

    def delete(self, url, **kwargs):
        return self._next("DELETE", url, **kwargs)


def _is_fallback_path(path: str) -> bool:
    return Path(path).name.startswith(FALLBACK_FILENAME_PREFIX)


def test_successful_generation_saves_file_and_returns_relative_path(tmp_path):
    output_dir = tmp_path / "figures"
    # The URL itself has no meaningful suffix here -- the saved extension
    # must come from what the downloaded bytes actually are, not a guess
    # from the URL (see the dedicated mismatch test below for the case
    # where the URL's suffix actively disagrees with the real content).
    session = FakeSession([
        FakeResponse(202, {"id": "job-123"}),                                   # submit
        FakeResponse(200, {"done": True, "faulted": False}),                     # check
        FakeResponse(200, {"generations": [{"img": "https://cdn.example/generate/x"}]}),  # status
        FakeResponse(200, content=FAKE_PNG_BYTES),                               # download
    ])

    result = generate_image_ai_horde(
        "a solar panel on a rooftop",
        output_dir=str(output_dir),
        session=session,
    )

    assert not _is_fallback_path(result), "a successful generation must not look like a fallback"
    saved_files = list(output_dir.glob("*.png"))
    assert len(saved_files) == 1
    assert saved_files[0].read_bytes() == FAKE_PNG_BYTES


def test_saved_extension_matches_real_content_not_the_source_urls_suffix(tmp_path):
    """AI Horde's R2 URLs don't reliably end in a suffix that matches the
    bytes actually served -- the saved file's extension must reflect what
    was really downloaded (PNG here), never a ".webp" merely copied from
    a URL that claims otherwise."""
    output_dir = tmp_path / "figures"
    session = FakeSession([
        FakeResponse(202, {"id": "job-123"}),
        FakeResponse(200, {"done": True, "faulted": False}),
        FakeResponse(200, {"generations": [{"img": "https://cdn.example/x.webp"}]}),
        FakeResponse(200, content=FAKE_PNG_BYTES),  # real bytes are PNG, not WEBP
    ])

    result = generate_image_ai_horde(
        "a solar panel on a rooftop",
        output_dir=str(output_dir),
        session=session,
    )

    assert not _is_fallback_path(result)
    assert result.endswith(".png"), f"expected a .png file (real content), got {result!r}"
    assert not list(output_dir.glob("*.webp")), "must not save real PNG bytes under a .webp name"
    assert (output_dir / Path(result).name).read_bytes() == FAKE_PNG_BYTES
    # Submitted, polled once, fetched status, then downloaded: 4 calls, no cancellation.
    assert len(session.calls) == 4
    assert all(call[0] != "DELETE" for call in session.calls)


def test_rejected_submission_falls_back_to_local_placeholder_file(tmp_path):
    output_dir = tmp_path / "figures"
    session = FakeSession([
        FakeResponse(403, {"message": "no eligible workers"}),
    ])
    failures = []

    result = generate_image_ai_horde(
        "a solar panel on a rooftop",
        output_dir=str(output_dir),
        session=session,
        on_failure=failures.append,
    )

    assert _is_fallback_path(result)
    saved_path = output_dir / Path(result).name
    assert saved_path.exists()
    assert saved_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), "fallback must be a real PNG"
    # The failure must be explicitly reported, not swallowed silently.
    assert len(failures) == 1
    assert "403" in failures[0] or "rejected" in failures[0]


def test_timeout_cancels_job_and_falls_back_to_local_placeholder(tmp_path):
    output_dir = tmp_path / "figures"
    # "check" never reports done -> _poll_until_done must time out and cancel.
    session = FakeSession([
        FakeResponse(202, {"id": "job-123"}),
        FakeResponse(200, {"done": False, "faulted": False}),
        FakeResponse(200, {}),  # the DELETE cancel call
    ])

    result = generate_image_ai_horde(
        "a solar panel on a rooftop",
        output_dir=str(output_dir),
        session=session,
        timeout=0.01,
        poll_interval=0.01,
    )

    assert _is_fallback_path(result)
    assert (output_dir / Path(result).name).exists()
    assert any(call[0] == "DELETE" for call in session.calls), "timed-out job must be cancelled"


def test_timeout_is_configurable_via_env_var(tmp_path, monkeypatch):
    monkeypatch.setenv("AI_HORDE_TIMEOUT_SECONDS", "0.01")
    output_dir = tmp_path / "figures"
    session = FakeSession([
        FakeResponse(202, {"id": "job-123"}),
        FakeResponse(200, {"done": False, "faulted": False}),
        FakeResponse(200, {}),
    ])

    # No explicit timeout passed -> must fall back to the env var, not the
    # 300s default (this test would hang for 300s if that fell through).
    result = generate_image_ai_horde(
        "a solar panel on a rooftop",
        output_dir=str(output_dir),
        session=session,
        poll_interval=0.01,
    )

    assert _is_fallback_path(result)


def test_faulted_job_falls_back_to_local_placeholder(tmp_path):
    output_dir = tmp_path / "figures"
    session = FakeSession([
        FakeResponse(202, {"id": "job-123"}),
        FakeResponse(200, {"done": False, "faulted": True}),
    ])

    result = generate_image_ai_horde(
        "a solar panel on a rooftop",
        output_dir=str(output_dir),
        session=session,
        timeout=5.0,
        poll_interval=0.01,
    )

    assert _is_fallback_path(result)
    assert (output_dir / Path(result).name).exists()


class TestInvalidTimeoutFallsBackInsteadOfCrashing:
    """A malformed AI_HORDE_TIMEOUT_SECONDS (or an invalid explicit
    argument) is a configuration failure like any other -- it must be
    handled by the same fallback mechanism, never raise out of
    generate_image_ai_horde and crash the whole pipeline run."""

    def test_non_numeric_env_var_falls_back_to_local_placeholder(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AI_HORDE_TIMEOUT_SECONDS", "not-a-number")
        output_dir = tmp_path / "figures"
        session = FakeSession([])
        failures = []

        result = generate_image_ai_horde(
            "a solar panel on a rooftop",
            output_dir=str(output_dir),
            session=session,
            on_failure=failures.append,
        )

        assert _is_fallback_path(result)
        assert len(session.calls) == 0, "must not submit a job with an unusable timeout"
        assert len(failures) == 1 and "AI_HORDE_TIMEOUT_SECONDS" in failures[0]

    def test_zero_or_negative_timeout_falls_back_to_local_placeholder(self, tmp_path):
        output_dir = tmp_path / "figures"
        session = FakeSession([])
        failures = []

        result = generate_image_ai_horde(
            "a solar panel on a rooftop",
            output_dir=str(output_dir),
            timeout=0,
            session=session,
            on_failure=failures.append,
        )

        assert _is_fallback_path(result)
        assert len(session.calls) == 0
        assert len(failures) == 1 and "greater than 0" in failures[0]


def test_non_image_download_is_rejected_not_reported_as_success(tmp_path):
    """A 200 response whose body is actually an HTML error page must not be
    treated as a successful generation."""
    output_dir = tmp_path / "figures"
    session = FakeSession([
        FakeResponse(202, {"id": "job-123"}),
        FakeResponse(200, {"done": True, "faulted": False}),
        FakeResponse(200, {"generations": [{"img": "https://cdn.example/x.webp"}]}),
        FakeResponse(200, content=b"<html>not an image</html>"),
    ])
    failures = []

    result = generate_image_ai_horde(
        "a solar panel on a rooftop",
        output_dir=str(output_dir),
        session=session,
        on_failure=failures.append,
    )

    assert _is_fallback_path(result)
    assert len(failures) == 1
    assert "image" in failures[0]


def test_default_generator_is_off_unless_env_var_set(monkeypatch):
    # Provider-preference logic (Cloudflare vs. AI Horde vs. None) has its
    # own dedicated tests in test_cloudflare_flux_client.py::TestProviderSelection.
    # This one just confirms AI Horde itself still needs an explicit opt-in.
    from role_c.diffusion import get_default_image_generator

    monkeypatch.delenv("USE_AI_HORDE", raising=False)
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    assert get_default_image_generator() is None

    monkeypatch.setenv("USE_AI_HORDE", "1")
    generator = get_default_image_generator()
    assert generator is not None
    assert generator.__name__ == "generate_image_ai_horde"


def test_illustration_agent_accepts_ai_horde_generator_unchanged(tmp_path):
    """IllustrationAgent's interface needs no change: any prompt->str callable
    works, including generate_image_ai_horde (network calls are mocked out by
    passing a FakeSession that short-circuits to the local fallback)."""
    from role_c.agents.illustration import IllustrationAgent

    output_dir = tmp_path / "figures"
    session = FakeSession([FakeResponse(403, {"message": "no workers"})])

    def generator(prompt: str) -> str:
        return generate_image_ai_horde(prompt, output_dir=str(output_dir), session=session)

    agent = IllustrationAgent(image_generator=generator)
    state = {
        "draft": "Solar energy is a growing source of electricity [1].",
        "research_topic": "SOLAR_ENERGY",
        "citations": ["[1] Example (2023)."],
        "critic_verdict": "APPROVE",
        "revision_count": 0,
    }
    result = agent.run(state)
    image_url = result["figures"][0]["image_url"]
    assert _is_fallback_path(image_url)
    assert (output_dir / Path(image_url).name).exists()
