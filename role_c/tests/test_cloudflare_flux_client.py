"""Tests for the Cloudflare Workers AI (FLUX.1 [schnell]) diffusion client.

These tests mock requests.Session entirely -- no real network call is made,
so the suite stays fast, deterministic, and runnable with no internet
access or credentials (consistent with the rest of role_c's test suite).
"""

import base64
from io import BytesIO
from pathlib import Path

from PIL import Image

from role_c.diffusion._common import FALLBACK_FILENAME_PREFIX, build_placeholder_png
from role_c.diffusion.cloudflare_flux import generate_image_cloudflare_flux

# Genuinely Pillow-decodable image bytes (not just the right magic header) --
# needed now that save_validated_image validates content by actually
# decoding it with Pillow, not by sniffing a header. Cloudflare's docs say
# FLUX returns JPEG, so that's the "normal" fixture; PNG bytes are used
# separately to prove the saved extension always matches the real format
# rather than being hardcoded.


def _encode_jpeg() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (4, 3), (200, 100, 50)).save(buf, format="JPEG")
    return buf.getvalue()


FAKE_JPEG_BYTES = _encode_jpeg()
FAKE_JPEG_B64 = base64.b64encode(FAKE_JPEG_BYTES).decode("ascii")
FAKE_PNG_BYTES = build_placeholder_png(width=4, height=3)
FAKE_PNG_B64 = base64.b64encode(FAKE_PNG_BYTES).decode("ascii")


class FakeResponse:
    def __init__(self, status_code=200, json_data=None):
        self.status_code = status_code
        self._json_data = json_data or {}
        self.text = str(json_data)

    def json(self):
        return self._json_data


class FakeSession:
    """Scripted responses for post() calls, in call order."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append(("POST", url, kwargs))
        return self._responses.pop(0) if self._responses else FakeResponse(200, {})


def _is_fallback_path(path: str) -> bool:
    return Path(path).name.startswith(FALLBACK_FILENAME_PREFIX)


def test_successful_generation_saves_jpg_and_returns_relative_path(tmp_path, monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct-123")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "token-abc")
    output_dir = tmp_path / "figures"
    session = FakeSession([
        FakeResponse(200, {"result": {"image": FAKE_JPEG_B64}, "success": True, "errors": []}),
    ])

    result = generate_image_cloudflare_flux(
        "a solar panel on a rooftop",
        output_dir=str(output_dir),
        session=session,
    )

    assert not _is_fallback_path(result)
    saved_files = list(output_dir.glob("*.jpg"))
    assert len(saved_files) == 1
    assert saved_files[0].read_bytes() == FAKE_JPEG_BYTES
    # Single synchronous call -- no polling, no cancellation.
    assert len(session.calls) == 1
    # The account id and model name must be in the request URL.
    assert "acct-123" in session.calls[0][1]
    assert "flux-1-schnell" in session.calls[0][1]
    # The token must be sent as a bearer header, never in the URL or body.
    assert session.calls[0][2]["headers"]["Authorization"] == "Bearer token-abc"


def test_saved_extension_matches_real_content_not_hardcoded_jpg(tmp_path, monkeypatch):
    """Cloudflare's docs say FLUX returns JPEG, but the saved file's
    extension must reflect what the decoded bytes actually are, not a
    hardcoded ".jpg" -- if the response were ever PNG instead, it must be
    saved (and detectable) as a .png file, not silently mislabeled."""
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct-123")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "token-abc")
    output_dir = tmp_path / "figures"
    session = FakeSession([
        FakeResponse(200, {"result": {"image": FAKE_PNG_B64}, "success": True, "errors": []}),
    ])

    result = generate_image_cloudflare_flux(
        "a solar panel on a rooftop",
        output_dir=str(output_dir),
        session=session,
    )

    assert not _is_fallback_path(result)
    assert result.endswith(".png"), f"expected a .png file (real content), got {result!r}"
    assert not list(output_dir.glob("*.jpg")), "must not save real PNG bytes under a .jpg name"


def test_missing_credentials_falls_back_without_any_request(tmp_path, monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    output_dir = tmp_path / "figures"
    session = FakeSession([])
    failures = []

    result = generate_image_cloudflare_flux(
        "a solar panel on a rooftop",
        output_dir=str(output_dir),
        session=session,
        on_failure=failures.append,
    )

    assert _is_fallback_path(result)
    assert (output_dir / Path(result).name).exists()
    assert len(session.calls) == 0, "must not call the API with no credentials"
    assert len(failures) == 1
    assert "CLOUDFLARE_ACCOUNT_ID" in failures[0] or "CLOUDFLARE_API_TOKEN" in failures[0]


def test_rejected_request_falls_back_to_local_placeholder(tmp_path, monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct-123")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "token-abc")
    output_dir = tmp_path / "figures"
    session = FakeSession([FakeResponse(401, {"errors": [{"message": "invalid token"}]})])
    failures = []

    result = generate_image_cloudflare_flux(
        "a solar panel on a rooftop",
        output_dir=str(output_dir),
        session=session,
        on_failure=failures.append,
    )

    assert _is_fallback_path(result)
    assert (output_dir / Path(result).name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert len(failures) == 1 and "401" in failures[0]


def test_success_false_envelope_falls_back_not_reported_as_success(tmp_path, monkeypatch):
    """Cloudflare can return HTTP 200 with success: false -- that must not
    be treated as a successful generation."""
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct-123")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "token-abc")
    output_dir = tmp_path / "figures"
    session = FakeSession([
        FakeResponse(200, {"success": False, "errors": [{"message": "rate limited"}]}),
    ])
    failures = []

    result = generate_image_cloudflare_flux(
        "a solar panel on a rooftop",
        output_dir=str(output_dir),
        session=session,
        on_failure=failures.append,
    )

    assert _is_fallback_path(result)
    assert len(failures) == 1


def test_non_image_payload_is_rejected_not_reported_as_success(tmp_path, monkeypatch):
    """A base64 payload that decodes fine but isn't actually image bytes
    must not be treated as a successful generation."""
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct-123")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "token-abc")
    output_dir = tmp_path / "figures"
    not_an_image_b64 = base64.b64encode(b"<html>not an image</html>").decode("ascii")
    session = FakeSession([
        FakeResponse(200, {"result": {"image": not_an_image_b64}, "success": True}),
    ])
    failures = []

    result = generate_image_cloudflare_flux(
        "a solar panel on a rooftop",
        output_dir=str(output_dir),
        session=session,
        on_failure=failures.append,
    )

    assert _is_fallback_path(result)
    assert len(failures) == 1 and "image" in failures[0]


def test_invalid_base64_falls_back_to_local_placeholder(tmp_path, monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct-123")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "token-abc")
    output_dir = tmp_path / "figures"
    session = FakeSession([
        FakeResponse(200, {"result": {"image": "not valid base64!!"}, "success": True}),
    ])

    result = generate_image_cloudflare_flux(
        "a solar panel on a rooftop",
        output_dir=str(output_dir),
        session=session,
    )

    assert _is_fallback_path(result)


def test_timeout_is_configurable_via_argument_and_env_var(monkeypatch):
    from role_c.diffusion.cloudflare_flux import _resolve_timeout, DEFAULT_TIMEOUT_SECONDS

    monkeypatch.delenv("CLOUDFLARE_TIMEOUT_SECONDS", raising=False)
    assert _resolve_timeout(None) == DEFAULT_TIMEOUT_SECONDS
    assert _resolve_timeout(12.5) == 12.5

    monkeypatch.setenv("CLOUDFLARE_TIMEOUT_SECONDS", "45")
    assert _resolve_timeout(None) == 45.0
    assert _resolve_timeout(12.5) == 12.5, "explicit argument must still win over the env var"


class TestInvalidTimeoutFallsBackInsteadOfCrashing:
    """A malformed CLOUDFLARE_TIMEOUT_SECONDS (or an invalid explicit
    argument) is a configuration failure like any other -- it must be
    handled by the same fallback mechanism, never raise out of
    generate_image_cloudflare_flux and crash the whole pipeline run."""

    def test_non_numeric_env_var_falls_back_to_local_placeholder(self, tmp_path, monkeypatch):
        monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct-123")
        monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "token-abc")
        monkeypatch.setenv("CLOUDFLARE_TIMEOUT_SECONDS", "not-a-number")
        output_dir = tmp_path / "figures"
        session = FakeSession([FakeResponse(200, {"result": {"image": FAKE_JPEG_B64}, "success": True})])
        failures = []

        result = generate_image_cloudflare_flux(
            "a solar panel on a rooftop",
            output_dir=str(output_dir),
            session=session,
            on_failure=failures.append,
        )

        assert _is_fallback_path(result)
        assert len(session.calls) == 0, "must not call the API with an unusable timeout"
        assert len(failures) == 1 and "CLOUDFLARE_TIMEOUT_SECONDS" in failures[0]

    def test_zero_or_negative_timeout_falls_back_to_local_placeholder(self, tmp_path, monkeypatch):
        monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct-123")
        monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "token-abc")
        output_dir = tmp_path / "figures"
        session = FakeSession([])
        failures = []

        result = generate_image_cloudflare_flux(
            "a solar panel on a rooftop",
            output_dir=str(output_dir),
            timeout=-5,
            session=session,
            on_failure=failures.append,
        )

        assert _is_fallback_path(result)
        assert len(session.calls) == 0
        assert len(failures) == 1 and "greater than 0" in failures[0]


def test_illustration_agent_accepts_cloudflare_generator_unchanged(tmp_path, monkeypatch):
    """IllustrationAgent's interface needs no change for this provider
    either: any prompt->str callable works."""
    from role_c.agents.illustration import IllustrationAgent

    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    output_dir = tmp_path / "figures"
    session = FakeSession([])

    def generator(prompt: str) -> str:
        return generate_image_cloudflare_flux(prompt, output_dir=str(output_dir), session=session)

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


class TestProviderSelection:
    """get_default_image_generator() must prefer Cloudflare when configured,
    and keep AI Horde as the alternative otherwise."""

    def _clear(self, monkeypatch):
        monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
        monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
        monkeypatch.delenv("USE_AI_HORDE", raising=False)

    def test_neither_configured_returns_none(self, monkeypatch):
        from role_c.diffusion import get_default_image_generator

        self._clear(monkeypatch)
        assert get_default_image_generator() is None

    def test_ai_horde_used_when_only_it_is_enabled(self, monkeypatch):
        from role_c.diffusion import get_default_image_generator

        self._clear(monkeypatch)
        monkeypatch.setenv("USE_AI_HORDE", "1")
        generator = get_default_image_generator()
        assert generator.__name__ == "generate_image_ai_horde"

    def test_cloudflare_preferred_when_both_configured(self, monkeypatch):
        from role_c.diffusion import get_default_image_generator

        self._clear(monkeypatch)
        monkeypatch.setenv("USE_AI_HORDE", "1")
        monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct-123")
        monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "token-abc")
        generator = get_default_image_generator()
        assert generator.__name__ == "generate_image_cloudflare_flux"

    def test_cloudflare_used_even_without_the_ai_horde_flag(self, monkeypatch):
        from role_c.diffusion import get_default_image_generator

        self._clear(monkeypatch)
        monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct-123")
        monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "token-abc")
        generator = get_default_image_generator()
        assert generator.__name__ == "generate_image_cloudflare_flux"
