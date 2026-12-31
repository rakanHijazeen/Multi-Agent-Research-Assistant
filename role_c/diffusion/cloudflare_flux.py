"""Cloudflare Workers AI -- FLUX.1 [schnell] image generator for the
Illustration Agent.

Cloudflare Workers AI runs `@cf/black-forest-labs/flux-1-schnell` as a
single synchronous HTTP call -- no submit/poll/download cycle like AI Horde
needs, which is exactly why this was chosen after AI Horde's anonymous-key
queue proved too unpredictable in real testing (two real attempts timed
out at 300s and 900s). Free tier: 10,000 Neurons/day, no credit card
required; one 512x512, 4-step image costs about 43.2 Neurons (~230 free
images/day) -- see the README for the full calculation and sources.

Architecture note: FLUX.1 [schnell] is documented by Cloudflare as "a 12
billion parameter rectified flow transformer," not a classic DDPM. This is
the same architectural family as Stable Diffusion 3/3.5 (also rectified
flow), and the literature commonly treats rectified-flow image models as
part of the diffusion-model family -- see the README for the full
reasoning and sources if this needs defending to the professor.

Setup: needs a free Cloudflare account, an API token (Workers AI
permission), and the account ID -- see the README's "Cloudflare FLUX
setup" section for exactly how to get these. Put them in `.env` as
CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN; never hold them in code or
chat.

Same contract as role_c/diffusion/ai_horde.py, and they share the local
fallback + image-validation helpers in role_c/diffusion/_common.py so both
providers fail the same honest way:
- prompt (str) -> local image path (role_c/agents/illustration.py's
  image_generator shape); no change needed there.
- A failure (missing credentials, a non-200 or success=false response, a
  response with no image field, or a decoded payload that isn't actually
  image data) is logged, reported to on_failure(reason) if given, and
  NEVER returned as if it were a success. A local fallback PNG is written
  under output_dir either way, so a figure is always present locally,
  prefixed "fallback_" so it's distinguishable from a real generation.

NOT independently verified end-to-end in this environment: the sandbox
this was written in has no network access to api.cloudflare.com. Run one
real call locally (see the README's exact PowerShell steps) before relying
on this for the actual demo/report run -- live generation is not reported
as working until that real test has actually been run and confirmed.
"""

import base64
import binascii
import logging
import math
import os
from pathlib import Path
from typing import Callable, Optional

import requests

from role_c.diffusion._common import build_local_fallback, save_validated_image

logger = logging.getLogger(__name__)

CLOUDFLARE_API_BASE = "https://api.cloudflare.com/client/v4/accounts"
MODEL_NAME = "@cf/black-forest-labs/flux-1-schnell"

DEFAULT_STEPS = 4  # Cloudflare's own default; max allowed is 8
# Synchronous call that normally finishes in a few seconds -- generous
# default timeout is still a safety margin, not a queue-wait allowance
# like AI Horde needs. Override per call, or via CLOUDFLARE_TIMEOUT_SECONDS.
DEFAULT_TIMEOUT_SECONDS = 60.0

__all__ = ["CloudflareFluxError", "generate_image_cloudflare_flux"]


class CloudflareFluxError(Exception):
    """Raised internally for request/response problems; always caught by
    generate_image_cloudflare_flux so the caller never sees it."""


def _credentials(account_id, api_token):
    resolved_account_id = account_id or os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    resolved_api_token = api_token or os.environ.get("CLOUDFLARE_API_TOKEN")
    if not resolved_account_id or not resolved_api_token:
        raise CloudflareFluxError(
            "CLOUDFLARE_ACCOUNT_ID and/or CLOUDFLARE_API_TOKEN is not set "
            "(set both in your .env file)."
        )
    return resolved_account_id, resolved_api_token


def _resolve_timeout(timeout):
    """Resolves the effective timeout, rejecting anything that isn't a
    usable positive number -- a malformed or nonsensical
    CLOUDFLARE_TIMEOUT_SECONDS (unset is fine and uses the default) must be
    treated as a configuration failure, not crash the whole generation
    call. The caller (generate_image_cloudflare_flux) runs this inside its
    try/except, so raising here still falls back to a local placeholder
    like any other failure -- it just never silently uses a broken value."""
    if timeout is None:
        raw = os.environ.get("CLOUDFLARE_TIMEOUT_SECONDS")
        if raw is None:
            return DEFAULT_TIMEOUT_SECONDS
        try:
            timeout = float(raw)
        except ValueError:
            raise CloudflareFluxError(
                f"CLOUDFLARE_TIMEOUT_SECONDS={raw!r} is not a valid number."
            )
    if not math.isfinite(timeout) or timeout <= 0:
        raise CloudflareFluxError(
            f"Configured timeout {timeout!r} must be a finite number greater than 0."
        )
    return timeout


def _request_image_b64(prompt, steps, account_id, api_token, timeout, session):
    url = f"{CLOUDFLARE_API_BASE}/{account_id}/ai/run/{MODEL_NAME}"
    response = session.post(
        url,
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        },
        json={"prompt": prompt, "steps": steps},
        timeout=timeout,
    )
    if response.status_code != 200:
        raise CloudflareFluxError(
            f"Cloudflare rejected the request ({response.status_code}): {response.text[:300]}"
        )
    data = response.json()
    if data.get("success") is False:
        raise CloudflareFluxError(f"Cloudflare reported failure: {data.get('errors')}")

    result = data.get("result") or {}
    image_b64 = result.get("image")
    if not image_b64:
        raise CloudflareFluxError(f"Cloudflare response had no image field: {data}")
    return image_b64


def _decode_and_save(image_b64: str, output_dir: Path) -> str:
    try:
        content = base64.b64decode(image_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise CloudflareFluxError(
            f"Could not base64-decode the response image: {exc}"
        ) from exc

    # save_validated_image both sniffs AND structurally decodes the bytes,
    # and names the file by the format it actually detects -- Cloudflare's
    # docs say FLUX returns a JPEG, but trusting that blindly with a
    # hardcoded ".jpg" would mismatch the real bytes if that ever changes;
    # the extension always matches what was actually decoded.
    try:
        return save_validated_image(content, output_dir)
    except ValueError as exc:
        raise CloudflareFluxError(str(exc)) from exc


def generate_image_cloudflare_flux(
    prompt: str,
    output_dir: str = "figures",
    account_id: Optional[str] = None,
    api_token: Optional[str] = None,
    steps: int = DEFAULT_STEPS,
    timeout: Optional[float] = None,
    session: Optional[requests.Session] = None,
    on_failure: Optional[Callable[[str], None]] = None,
) -> str:
    """prompt -> local image path (role_c/agents/illustration.py's image_generator shape).

    One synchronous POST to Cloudflare Workers AI's FLUX.1 [schnell] --
    no polling or cancellation needed, unlike AI Horde. On any failure
    (missing credentials, a rejected/failed response, a response with no
    image, or a decoded payload that isn't actually image data), logs a
    warning, reports to on_failure(reason) if given, and returns a local
    fallback PNG under output_dir instead of ever claiming success.
    """
    session = session or requests.Session()
    try:
        # Resolved inside the try: an invalid timeout (bad env var, zero,
        # negative, NaN/inf) is a configuration failure like any other --
        # it must fall back to a local placeholder, never crash the call.
        resolved_timeout = _resolve_timeout(timeout)
        resolved_account_id, resolved_api_token = _credentials(account_id, api_token)
        image_b64 = _request_image_b64(
            prompt, steps, resolved_account_id, resolved_api_token, resolved_timeout, session
        )
        return _decode_and_save(image_b64, Path(output_dir))
    except Exception as exc:  # noqa: BLE001 - deliberately broad: never break the run
        reason = str(exc)
        logger.warning(
            "Cloudflare FLUX generation failed (%s); writing a local fallback figure instead.",
            reason,
        )
        if on_failure is not None:
            try:
                on_failure(reason)
            except Exception:  # noqa: BLE001 - a bad callback must not mask the real failure
                logger.debug("on_failure callback raised; ignoring.", exc_info=True)
        return build_local_fallback(Path(output_dir))
