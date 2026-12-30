"""Shared helpers for role_c/diffusion providers (AI Horde, Cloudflare FLUX, ...).

Kept in one place so every provider validates downloaded/decoded bytes and
builds its local fallback figure the same way, instead of each provider
reimplementing it slightly differently. Internal to role_c/diffusion --
not part of the public interface other roles import.

Validation uses Pillow (see §10 Dependencies in the README) to actually
decode image content, not a hand-rolled magic-byte sniff: a response that
merely *starts* with a plausible header but is truncated, corrupted, or
not really decodable as that format (something a bespoke sniff can miss)
is rejected the same way Streamlit's own st.image() would reject it. A
provider that passes gets its extension chosen from the format Pillow
actually identified -- never from a URL's or caller's suffix, which can
lie about what the bytes really are.
"""

import struct
import uuid
import zlib
from io import BytesIO
from pathlib import Path
from typing import Optional

from PIL import Image

FALLBACK_FILENAME_PREFIX = "fallback_"

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

_PIL_FORMAT_TO_NAME = {"PNG": "png", "JPEG": "jpeg", "GIF": "gif", "WEBP": "webp"}
_EXTENSION_FOR_FORMAT = {"png": ".png", "jpeg": ".jpg", "gif": ".gif", "webp": ".webp"}


def detect_image_format(content: bytes) -> Optional[str]:
    """Best-effort format name for building error messages only -- a quick
    header identification via Pillow, without forcing a full decode. May
    return a format name for content that validate_image_bytes would still
    reject (e.g. a truncated file whose header is intact); use
    validate_image_bytes for the actual accept/reject decision."""
    if not content:
        return None
    try:
        with Image.open(BytesIO(content)) as img:
            return _PIL_FORMAT_TO_NAME.get(img.format)
    except Exception:  # noqa: BLE001 - any failure to even open it means "unknown"
        return None


def validate_image_bytes(content: bytes) -> Optional[str]:
    """Full validation: actually decodes `content` with Pillow (not just a
    magic-byte sniff), so a response that merely starts with a plausible
    header but is truncated or corrupted is still rejected -- the same
    failure mode a real viewer (or Streamlit's st.image()) would hit.
    Returns the detected format ("png"/"jpeg"/"gif"/"webp") only when
    Pillow can both identify AND fully decode the content; None for
    anything else, including a recognizable header glued to garbage."""
    if not content:
        return None
    try:
        with Image.open(BytesIO(content)) as img:
            img.load()  # forces a full decode; raises on truncated/corrupt data
            fmt = img.format
    except Exception:  # noqa: BLE001 - any decode failure means "not a real image"
        return None
    return _PIL_FORMAT_TO_NAME.get(fmt)


def looks_like_image(content: bytes) -> bool:
    """Kept for backwards compatibility with existing call sites/tests:
    True iff validate_image_bytes would accept it (identify + full decode)."""
    return validate_image_bytes(content) is not None


def extension_for_format(image_format: str) -> str:
    return _EXTENSION_FOR_FORMAT[image_format]


def save_validated_image(
    content: bytes,
    output_dir: Path,
    basename: Optional[str] = None,
) -> str:
    """Validates `content` is real, decodable image data (via Pillow), then
    writes it with the extension that matches its *actual* detected
    format -- never an extension merely copied from a source URL or
    guessed by the caller, since those can disagree with what the bytes
    really are (e.g. a server that serves PNG bytes from a
    ".webp"-suffixed URL).

    Raises ValueError if the content doesn't validate, so a caller can
    catch that alongside its other failure modes and fall back exactly as
    it would for a rejected request or a timeout -- never save invalid
    bytes "successfully" under an extension that doesn't match them.
    """
    image_format = validate_image_bytes(content)
    if image_format is None:
        detected = detect_image_format(content)
        reason = (
            f"looked like {detected} by its header but failed to decode as one"
            if detected
            else f"does not look like a real image (first bytes: {content[:16]!r})"
        )
        raise ValueError(f"Refusing to save: content {reason}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{basename or uuid.uuid4().hex}{extension_for_format(image_format)}"
    file_path = output_dir / filename
    file_path.write_bytes(content)
    return str(Path(output_dir.name) / filename)


def build_placeholder_png(width: int = 512, height: int = 512, color=(222, 222, 222)) -> bytes:
    """A flat-color PNG built with the standard library only (struct + zlib)
    -- no Pillow dependency needed just for the fallback image itself, even
    though Pillow is now a dependency for validating real downloads (see
    README §10)."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit depth, RGB
    raw_row = bytes([0]) + bytes(color) * width  # filter byte 0 (none) + pixels
    raw = raw_row * height
    idat = zlib.compress(raw, level=6)
    return _PNG_SIGNATURE + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def build_local_fallback(output_dir: Path) -> str:
    """Writes a local placeholder PNG so a figure is always present under
    output_dir, even when the real provider failed -- "local storage" holds
    either way. The "fallback_" filename prefix makes a fallback figure
    distinguishable from a real generation at a glance, whichever provider
    (AI Horde, Cloudflare FLUX, ...) was in use."""
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{FALLBACK_FILENAME_PREFIX}{uuid.uuid4().hex}.png"
    file_path = output_dir / filename
    file_path.write_bytes(build_placeholder_png())
    return str(Path(output_dir.name) / filename)
