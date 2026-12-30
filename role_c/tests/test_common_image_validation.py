"""Tests for role_c/diffusion/_common.py's image validation and saving.

Validation is done via Pillow (see README §10 Dependencies), so these
tests build genuinely Pillow-decodable fixtures (not hand-rolled magic
bytes glued to filler data) and then corrupt them in ways that keep the
header identifiable but break the real decode -- the exact distinction
validate_image_bytes exists to catch. Shared by both the AI Horde and
Cloudflare FLUX providers, so covering it here avoids duplicating the
same checks in both provider test files.
"""

import struct
from io import BytesIO

import pytest
from PIL import Image

from role_c.diffusion._common import (
    build_placeholder_png,
    detect_image_format,
    save_validated_image,
    validate_image_bytes,
)

# A reasonably sized image (not a tiny 1x1-ish one) so that corrupting
# bytes near, but not at, the very end lands inside real pixel/compressed
# data rather than inside a trailer Pillow can tolerate losing.
_SIZE = (64, 48)


def _encode(fmt: str, size=_SIZE, color=(200, 100, 50)) -> bytes:
    """A genuinely Pillow-decodable image in the given format -- not a
    synthetic byte string that merely starts with the right magic bytes."""
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


def _corrupt_body(content: bytes, offset_from_end: int, count: int) -> bytes:
    """Flips bytes well inside the compressed body (not the header, and
    not the final few trailer bytes some decoders tolerate losing)."""
    mutated = bytearray(content)
    start = len(content) - offset_from_end
    for i in range(start, start + count):
        mutated[i] ^= 0xFF
    return bytes(mutated)


# Each format's compressed layout differs, so the offset that lands inside
# real pixel/entropy-coded data (not the header, and not a trailing region
# a decoder tolerates losing) differs too -- each pair below was verified
# empirically against this exact fixture size/content to still identify
# (header intact) but fail Pillow's real decode.
_CORRUPT_PARAMS = {
    "png": (40, 15),
    "jpeg": (60, 10),
    "gif": (40, 15),
    "webp": (40, 15),
}

VALID_PNG = _encode("PNG")
VALID_JPEG = _encode("JPEG")
VALID_GIF = _encode("GIF")
VALID_WEBP = _encode("WEBP")


def test_valid_png_passes_full_validation():
    assert detect_image_format(VALID_PNG) == "png"
    assert validate_image_bytes(VALID_PNG) == "png"


def test_valid_jpeg_passes_full_validation():
    assert detect_image_format(VALID_JPEG) == "jpeg"
    assert validate_image_bytes(VALID_JPEG) == "jpeg"


def test_valid_gif_passes_full_validation():
    assert detect_image_format(VALID_GIF) == "gif"
    assert validate_image_bytes(VALID_GIF) == "gif"


def test_valid_webp_passes_full_validation():
    assert detect_image_format(VALID_WEBP) == "webp"
    assert validate_image_bytes(VALID_WEBP) == "webp"


@pytest.mark.parametrize(
    "fmt, fixture",
    [("png", VALID_PNG), ("jpeg", VALID_JPEG), ("gif", VALID_GIF), ("webp", VALID_WEBP)],
)
def test_header_intact_but_corrupted_body_fails_real_decode(fmt, fixture):
    """Magic bytes/header alone would pass this -- it must still be
    rejected once Pillow actually decodes the pixel data, proving
    validate_image_bytes is a real decode check and not just a sniff a
    doctored header could fool."""
    corrupted = _corrupt_body(fixture, *_CORRUPT_PARAMS[fmt])
    assert detect_image_format(corrupted) == fmt, "header/identification is untouched by this corruption"
    assert validate_image_bytes(corrupted) is None, "but the corrupted body must fail Pillow's real decode"


@pytest.mark.parametrize(
    "fixture", [VALID_PNG, VALID_JPEG, VALID_GIF, VALID_WEBP], ids=["png", "jpeg", "gif", "webp"]
)
def test_truncated_file_fails_decode(fixture):
    truncated = fixture[: len(fixture) - 30]
    assert validate_image_bytes(truncated) is None


def test_webp_with_corrupted_riff_size_field_fails_even_identification():
    """Corrupting WEBP's declared RIFF chunk size breaks Pillow's WEBP
    plugin at the point of opening the container, not merely at decode --
    still correctly rejected by validate_image_bytes either way."""
    corrupted = bytearray(VALID_WEBP)
    corrupted[4:8] = struct.pack("<I", 999)  # size that doesn't match the real length
    assert validate_image_bytes(bytes(corrupted)) is None


def test_html_error_page_is_not_mistaken_for_any_image_format():
    content = b"<html><body>502 Bad Gateway</body></html>"
    assert detect_image_format(content) is None
    assert validate_image_bytes(content) is None


def test_empty_content_is_rejected():
    assert validate_image_bytes(b"") is None


def test_save_validated_image_picks_extension_from_real_format(tmp_path):
    output_dir = tmp_path / "figures"

    png_path = save_validated_image(VALID_PNG, output_dir)
    assert png_path.endswith(".png")

    jpeg_path = save_validated_image(VALID_JPEG, output_dir, basename="shot")
    assert jpeg_path.endswith(".jpg")
    assert "shot" in jpeg_path


def test_save_validated_image_raises_on_invalid_content(tmp_path):
    output_dir = tmp_path / "figures"
    with pytest.raises(ValueError):
        save_validated_image(b"not an image at all", output_dir)
    # Nothing should have been written for a rejected save.
    assert not output_dir.exists() or not list(output_dir.iterdir())


def test_save_validated_image_raises_on_structurally_broken_content(tmp_path):
    """A payload with an intact, identifiable header but a corrupted body
    -- caught by Pillow's real decode, not just the header check -- must
    also raise, not save."""
    output_dir = tmp_path / "figures"
    corrupted = _corrupt_body(VALID_PNG, *_CORRUPT_PARAMS["png"])
    with pytest.raises(ValueError):
        save_validated_image(corrupted, output_dir)


def test_build_placeholder_png_is_itself_pillow_decodable():
    """The stdlib-only fallback encoder (no Pillow needed to build it) must
    still produce output Pillow itself can decode -- confirms the
    fallback figure would actually render for the user, not just pass our
    own magic-byte idea of a PNG."""
    placeholder = build_placeholder_png(width=16, height=12)
    assert validate_image_bytes(placeholder) == "png"
