"""Image-path facts for a border trace: model families and output frames.

No prompt text (that is :mod:`langslice.core.fits.trace.prompts`): which model
family a name belongs to, the aspect-ratio envelope an image path accepts, and
the fixed output frame each lane hands back for a given canvas, so
:func:`~langslice.core.fits.trace.canvas.prepare_canvas` can build the working
canvas AT that frame instead of resampling into or out of the model.
"""

from __future__ import annotations

import math

NANO_BANANA_3 = "gemini-nano-banana-3"


def image_model_family(image_model: str | None) -> str:
    """Coarse family of an image model, for image-path capability lookups."""
    model = (image_model or "").lower()
    if "nano-banana" in model or "gemini" in model or "imagen" in model:
        return "nano-banana"
    return "gpt-image"


def is_nano_banana_3(image_model: str | None) -> bool:
    """Whether *image_model* is Gemini Nano Banana 3 (transparent replies,
    masked edits, layered SVG, the Interactions API's 1K to 8K frames)."""
    return (image_model or "").lower().startswith(NANO_BANANA_3)


def aspect_ratio_limits(
    image_model: str | None, provider: str | None = None
) -> tuple[float, float] | None:
    """(min, max) output aspect ratio (w/h) the image path supports, or None.

    Outside the range the working canvas is padded (never cropped) to the
    nearest bound: in edit mode the model paints on ITS canvas, and
    resampling a mismatched ratio back onto the slice would undo the pixel
    alignment.

    gpt-image via the OpenAI API accepts any WIDTHxHEIGHT within 1:3..3:1;
    via openai-oauth (Codex backend) the size parameter is ignored and the
    output matches the input image's aspect exactly (probed up to 2.35:1),
    so the same range is a safe envelope.
    """
    if image_model_family(image_model) == "gpt-image":
        return (1.0 / 3.0, 3.0)
    return None


_CODEX_OUTPUT_BUDGET_PX = 1024 * 1536

_GEMINI_FRAMES: dict[str, dict[str, tuple[int, int]]] = {
    "1K": {"1:1": (1024, 1024), "4:3": (1200, 896), "3:2": (1264, 848), "5:4": (1152, 928)},
    "512": {"3:2": (624, 416)},
}
_GEMINI_TIER_ALIASES = {"1K": "1K", "512": "512", "512P": "512", "512PX": "512", "0.5K": "512"}

_NANO_BANANA_3_FRAMES: dict[str, dict[str, tuple[int, int]]] = {
    "1K": {
        "1:1": (1024, 1024),
        "3:2": (1248, 832),
        "4:3": (1152, 864),
        "5:4": (1120, 895),
        "16:9": (1344, 756),
        "21:9": (1493, 640),
        "4:1": (2048, 512),
        "8:1": (2816, 352),
    },
    "2K": {
        "1:1": (2048, 2048),
        "3:2": (2496, 1664),
        "4:3": (2336, 1752),
        "5:4": (2272, 1817),
        "16:9": (2720, 1530),
        "21:9": (3061, 1312),
        "4:1": (4096, 1024),
        "8:1": (5632, 704),
    },
    "4K": {
        "1:1": (4096, 4096),
        "3:2": (4992, 3328),
        "4:3": (4672, 3504),
        "5:4": (4544, 3634),
        "16:9": (5440, 3060),
        "21:9": (6122, 2624),
        "4:1": (8192, 2048),
        "8:1": (11264, 1408),
    },
}


def _frames(image_model: str | None, tier: str) -> dict[str, tuple[int, int]] | None:
    """The landscape frames a Gemini image model hands back at *tier*: Nano
    Banana 3's are the documented table (1K, 2K, 4K), an older model's the
    measured ones (1K, 512). None for a tier with no known frames."""
    if is_nano_banana_3(image_model):
        return _NANO_BANANA_3_FRAMES.get(tier.upper())
    alias = _GEMINI_TIER_ALIASES.get(tier.upper())
    return None if alias is None else _GEMINI_FRAMES[alias]


def _nearest_gemini_frame(
    aspect: float, tier: str, image_model: str | None = None
) -> tuple[str, tuple[int, int]]:
    landscape = _frames(image_model, tier) or _GEMINI_FRAMES["1K"]
    frames = dict(landscape)
    for key, (w, h) in landscape.items():
        a, b = key.split(":")
        if a != b:
            frames[f"{b}:{a}"] = (h, w)
    return min(frames.items(), key=lambda kv: abs(math.log((kv[1][0] / kv[1][1]) / aspect)))


def gemini_aspect_for(
    aspect: float, size_tier: str | None = None, image_model: str | None = None
) -> str:
    """The Gemini ``aspect_ratio`` string nearest a canvas aspect (w/h) at a
    size tier (``1K``, the default; ``512`` on the older models; ``2K`` and
    ``4K`` on Nano Banana 3)."""
    return _nearest_gemini_frame(aspect, size_tier or "1K", image_model)[0]


def native_output_size(
    image_model: str | None,
    provider: str | None,
    canvas_size: tuple[int, int],
    size_tier: str | None = None,
) -> tuple[int, int] | None:
    """The frame the image path will hand back for a canvas of this size.

    The working canvas is built AT this size so the edited image and the
    output share one pixel grid: no resample into the model, none out of it,
    and no input tokens spent on pixels the output cannot carry. None when
    the lane's frame is not known (the canvas then keeps the long-edge rule).

    - openai-oauth (Codex): the fixed budget at the canvas aspect.
    - openai-api: the same budget on the endpoint's 16-px grid (the request
      size then equals the canvas; ``_api_edit_size`` sends it verbatim).
    - gemini-api: the model's fixed frame for the nearest legal aspect at the
      requested tier (*size_tier* 1K | 512 on the older models, whose 2K
      and 4K frames were not measured; 1K | 2K | 4K on Nano Banana 3).
    """
    from langslice.core.connections import canonical_provider

    w, h = canvas_size
    aspect = w / h
    canon = canonical_provider(provider) if provider else None
    family = image_model_family(image_model)
    if canon == "openai-oauth" or (canon is None and family == "gpt-image"):
        out_w = math.floor(math.sqrt(_CODEX_OUTPUT_BUDGET_PX * aspect))
        return out_w, round(_CODEX_OUTPUT_BUDGET_PX / out_w)
    if canon == "openai-api":
        out_w = max(16, round(math.sqrt(_CODEX_OUTPUT_BUDGET_PX * aspect) / 16) * 16)
        return out_w, max(16, round(_CODEX_OUTPUT_BUDGET_PX / out_w / 16) * 16)
    if canon == "gemini-api" or family == "nano-banana":
        tier = size_tier or "1K"
        if _frames(image_model, tier) is None:
            return None
        return _nearest_gemini_frame(aspect, tier, image_model)[1]
    return None
