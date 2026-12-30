"""Pluggable diffusion-API generators for the Illustration Agent.

Nothing here is wired in automatically: IllustrationAgent still defaults to
its own stub placeholder unless you explicitly pass an image_generator.
get_default_image_generator() is an opt-in convenience for whoever builds the
graph (today: role_c/graph.py for standalone runs; eventually Aya's
orchestration/graph.py for the real pipeline) to turn a real provider on
through .env alone, with no code change needed either here or in
orchestration/graph.py.
"""

import os
from typing import Callable, Optional

from role_c.diffusion.ai_horde import generate_image_ai_horde
from role_c.diffusion.cloudflare_flux import generate_image_cloudflare_flux

__all__ = [
    "generate_image_ai_horde",
    "generate_image_cloudflare_flux",
    "get_default_image_generator",
]


def get_default_image_generator() -> Optional[Callable[[str], str]]:
    """Return the real image generator to use, else None (IllustrationAgent
    then falls back to its own stub placeholder, exactly as it does today).

    Preference order:
    1. Cloudflare FLUX -- preferred provider -- used whenever it's
       "configured": CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN are both
       set in the environment (.env). Both are required for Cloudflare to
       work at all, so their presence is what "configured" means here; no
       separate on/off flag is needed.
    2. AI Horde -- kept as an optional alternative -- used when
       USE_AI_HORDE is set truthy and Cloudflare isn't configured. AI Horde
       needs no credentials (the anonymous key works with nothing set), so
       it has its own explicit opt-in flag instead.
    3. None if neither is configured/enabled.
    """
    if os.environ.get("CLOUDFLARE_ACCOUNT_ID") and os.environ.get("CLOUDFLARE_API_TOKEN"):
        return generate_image_cloudflare_flux
    if os.environ.get("USE_AI_HORDE", "").strip().lower() in ("1", "true", "yes"):
        return generate_image_ai_horde
    return None
