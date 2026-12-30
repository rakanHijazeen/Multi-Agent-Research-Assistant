"""AI Horde (SDXL) image generator for the Illustration Agent.

AI Horde (https://aihorde.net) is a free, volunteer-powered image-generation
API. It needs no account: the anonymous key "0000000000" works immediately,
at the lowest queue priority. A registered (still free) key gets a higher
priority via "kudos". See AI_HORDE_API_KEY below.

The API is asynchronous: submit a job, poll until a worker finishes it, then
download the image. generate_image_ai_horde() hides all of that behind the
same "prompt in, image reference out" shape IllustrationAgent already expects
-- no change to illustration.py is needed.

Failure handling is explicit, not silent:
- Any failure (rejected submission, timeout, faulted job, or a downloaded
  file that isn't actually a recognizable image) is logged as a warning and,
  if `on_failure` is given, reported to the caller with a human-readable
  reason -- it is never treated as if it were a real generation.
- A failure still returns a *local* file under `output_dir`, so "every
  figure lives in figures/" stays true even when AI Horde itself fails.
  A fallback file's name always starts with "fallback_", so a caller can
  tell a real generation from a fallback one just by looking at the path
  (e.g. `Path(image_url).name.startswith("fallback_")`).
- On timeout, the in-progress job is cancelled server-side (best effort)
  so the volunteer worker isn't left generating something nobody will use.

Because the volunteer queue's wait time is not predictable (a live check of
AI Horde's model-status endpoint showed ETAs from a few seconds to several
minutes depending on which models currently have workers online), the
timeout is generous by default and configurable both as an argument and via
the AI_HORDE_TIMEOUT_SECONDS environment variable.

NOT independently verified end-to-end in this environment: the sandbox this
was written in has no network access to aihorde.net. The request/response
shapes below follow AI Horde's documented v2 API and a live query of its
model-status endpoint (SDXL 1.0 and AlbedoBase XL (SDXL) both had active
workers at the time of writing). Run one real smoke test (see
role_c/tests/test_ai_horde_client.py and the README) before relying on this
for the actual demo/report run.
"""

import logging
import math
import os
import time
from pathlib import Path
from typing import Callable, List, Optional

import requests

from role_c.diffusion._common import (
    FALLBACK_FILENAME_PREFIX,
    build_local_fallback,
    save_validated_image,
)

logger = logging.getLogger(__name__)

AI_HORDE_BASE_URL = "https://aihorde.net/api/v2"
ANONYMOUS_API_KEY = "0000000000"

# Models confirmed to have active workers when this was written (2026-12-30).
# Listing more than one lets AI Horde assign whichever has a free worker first.
DEFAULT_MODELS = ["SDXL 1.0", "AlbedoBase XL (SDXL)"]

DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 512
DEFAULT_STEPS = 20

# Volunteer queues can take minutes, not seconds -- a live check of AI
# Horde's own model-status endpoint showed ETAs up to several hundred
# seconds for busier SDXL variants, and real testing confirmed even that
# can be too short under anonymous-key priority. Override per call, or via
# AI_HORDE_TIMEOUT_SECONDS, without changing this default.
DEFAULT_TIMEOUT_SECONDS = 300.0

__all__ = ["FALLBACK_FILENAME_PREFIX", "AIHordeError", "generate_image_ai_horde"]


class AIHordeError(Exception):
    """Raised internally for request/response problems; always caught by
    generate_image_ai_horde so the caller never sees it."""


def _api_key() -> str:
    return os.environ.get("AI_HORDE_API_KEY") or ANONYMOUS_API_KEY


def _resolve_timeout(timeout: Optional[float]) -> float:
    """Resolves the effective timeout, rejecting anything that isn't a
    usable positive number -- a malformed or nonsensical
    AI_HORDE_TIMEOUT_SECONDS (unset is fine and uses the default) must be
    treated as a configuration failure, not crash the whole generation
    call. The caller (generate_image_ai_horde) runs this inside its
    try/except, so raising here still falls back to a local placeholder
    like any other failure -- it just never silently uses a broken value."""
    if timeout is None:
        raw = os.environ.get("AI_HORDE_TIMEOUT_SECONDS")
        if raw is None:
            return DEFAULT_TIMEOUT_SECONDS
        try:
            timeout = float(raw)
        except ValueError:
            raise AIHordeError(f"AI_HORDE_TIMEOUT_SECONDS={raw!r} is not a valid number.")
    if not math.isfinite(timeout) or timeout <= 0:
        raise AIHordeError(
            f"Configured timeout {timeout!r} must be a finite number greater than 0."
        )
    return timeout


def _submit_job(prompt: str, models: List[str], api_key: str, session: requests.Session) -> str:
    response = session.post(
        f"{AI_HORDE_BASE_URL}/generate/async",
        headers={"apikey": api_key, "Content-Type": "application/json"},
        json={
            "prompt": prompt,
            "params": {
                "sampler_name": "k_euler",
                "cfg_scale": 7,
                "width": DEFAULT_WIDTH,
                "height": DEFAULT_HEIGHT,
                "steps": DEFAULT_STEPS,
                "n": 1,
            },
            "models": models,
            "nsfw": False,
            "r2": True,  # ask for a downloadable URL instead of base64
        },
        timeout=30,
    )
    if response.status_code != 202:
        raise AIHordeError(
            f"AI Horde rejected the request ({response.status_code}): {response.text[:300]}"
        )
    data = response.json()
    job_id = data.get("id")
    if not job_id:
        raise AIHordeError(f"AI Horde response had no job id: {data}")
    return job_id


def _cancel_job(job_id: str, api_key: str, session: requests.Session) -> None:
    """Best-effort cancellation so an abandoned-on-timeout job doesn't tie up
    a volunteer worker. Never raises -- a failed cancel is not itself a
    reason to fail the already-failing request further."""
    try:
        session.delete(
            f"{AI_HORDE_BASE_URL}/generate/status/{job_id}",
            headers={"apikey": api_key},
            timeout=10,
        )
    except Exception:  # noqa: BLE001 - best effort only
        logger.debug("Could not cancel AI Horde job %s (ignored).", job_id, exc_info=True)


def _poll_until_done(
    job_id: str,
    api_key: str,
    session: requests.Session,
    timeout: float,
    poll_interval: float,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = session.get(
            f"{AI_HORDE_BASE_URL}/generate/check/{job_id}",
            headers={"apikey": api_key},
            timeout=15,
        )
        if response.status_code != 200:
            raise AIHordeError(
                f"AI Horde check failed ({response.status_code}): {response.text[:300]}"
            )
        data = response.json()
        if data.get("done"):
            return
        if data.get("faulted"):
            raise AIHordeError("AI Horde reported the job as faulted.")
        time.sleep(poll_interval)

    _cancel_job(job_id, api_key, session)
    raise AIHordeError(
        f"AI Horde job {job_id} did not finish within {timeout}s; job cancelled."
    )


def _fetch_result_url(job_id: str, api_key: str, session: requests.Session) -> str:
    response = session.get(
        f"{AI_HORDE_BASE_URL}/generate/status/{job_id}",
        headers={"apikey": api_key},
        timeout=15,
    )
    if response.status_code != 200:
        raise AIHordeError(
            f"AI Horde status fetch failed ({response.status_code}): {response.text[:300]}"
        )
    data = response.json()
    generations = data.get("generations") or []
    if not generations or not generations[0].get("img"):
        raise AIHordeError(f"AI Horde status had no generated image: {data}")
    return generations[0]["img"]


def _download_image(image_url: str, output_dir: Path, session: requests.Session) -> str:
    response = session.get(image_url, timeout=60)
    if response.status_code != 200:
        raise AIHordeError(f"Could not download generated image ({response.status_code}).")

    # save_validated_image both sniffs AND decodes the bytes, and picks the
    # file's extension from what the content actually is -- never from the
    # URL's own suffix, which can disagree with the real format (AI Horde's
    # R2 URLs don't reliably end in a suffix that matches the bytes served).
    # Returns a relative path so it works the same from any working
    # directory (e.g. "figures/<file>"), which is what Streamlit's
    # st.image() expects.
    try:
        return save_validated_image(response.content, output_dir)
    except ValueError as exc:
        raise AIHordeError(str(exc)) from exc


def generate_image_ai_horde(
    prompt: str,
    output_dir: str = "figures",
    models: Optional[List[str]] = None,
    timeout: Optional[float] = None,
    poll_interval: float = 4.0,
    session: Optional[requests.Session] = None,
    on_failure: Optional[Callable[[str], None]] = None,
) -> str:
    """prompt -> local image path (role_c/agents/illustration.py's image_generator shape).

    Submits the prompt to AI Horde, polls until a worker finishes it (and
    cancels it server-side if that takes longer than `timeout`), downloads
    the result into output_dir, validates it is actually image data, and
    returns its relative path.

    `timeout` defaults to DEFAULT_TIMEOUT_SECONDS (5 minutes), or the
    AI_HORDE_TIMEOUT_SECONDS environment variable when set and `timeout`
    is not passed explicitly -- volunteer queues can be slow, and this
    should be generous rather than cut a real generation short.

    On any failure -- rejected submission, timeout, faulted job, or a
    downloaded file that isn't actually a recognizable image -- this is
    logged as a warning, reported to `on_failure(reason)` if given, and
    NEVER treated as a successful generation. A local fallback PNG is still
    written to output_dir (filename prefixed "fallback_") and its path
    returned, so a figure always exists locally either way.
    """
    api_key = _api_key()
    session = session or requests.Session()
    try:
        # Resolved inside the try: an invalid timeout (bad env var, zero,
        # negative, NaN/inf) is a configuration failure like any other --
        # it must fall back to a local placeholder, never crash the call.
        resolved_timeout = _resolve_timeout(timeout)
        job_id = _submit_job(prompt, models or DEFAULT_MODELS, api_key, session)
        _poll_until_done(job_id, api_key, session, resolved_timeout, poll_interval)
        image_url = _fetch_result_url(job_id, api_key, session)
        return _download_image(image_url, Path(output_dir), session)
    except Exception as exc:  # noqa: BLE001 - deliberately broad: never break the run
        reason = str(exc)
        logger.warning(
            "AI Horde generation failed (%s); writing a local fallback figure instead.",
            reason,
        )
        if on_failure is not None:
            try:
                on_failure(reason)
            except Exception:  # noqa: BLE001 - a bad callback must not mask the real failure
                logger.debug("on_failure callback raised; ignoring.", exc_info=True)
        return build_local_fallback(Path(output_dir))
