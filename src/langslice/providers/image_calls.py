"""The image-edit transport: one request in, the model's pictures out.

:func:`generate_warped_segmentation_image` sends a
:class:`~langslice.core.fits.trace.request.BorderTraceRequest` to the Gemini
Interactions API (``gemini-api``): the slice image is Image 1, the references
follow in prompt order, the prompt comes last. Everything Nano Banana 3 adds
(a transparent reply, a hard mask, a layered SVG, a reply that continues an
earlier one) is a field of the request.
"""

from __future__ import annotations

import base64
import io
import time
from typing import Any, cast

import numpy as np
from PIL import Image

from langslice.core.fits.trace.frames import gemini_aspect_for, is_nano_banana_3
from langslice.core.fits.trace.request import (
    BorderTraceRequest,
    GeneratedSegmentation,
)
from langslice.providers import gemini_api
from langslice.providers.table import canonical_provider

DEFAULT_IMAGE_MODEL = "gemini-nano-banana-3"

ROUTE = "google_genai_interactions"

MASK_WHITE = 127


def _png(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _picture(image: Image.Image, reference_type: str | None = None) -> dict[str, Any]:
    part: dict[str, Any] = {"type": "image", "mime_type": "image/png", "data": _png(image)}
    if reference_type is not None:
        part["annotations"] = [{"type": "image_metadata", "reference_type": reference_type}]
    return part


def request_body(request: BorderTraceRequest) -> dict[str, Any]:
    """The Interactions API body of *request*.

    The reply's frame is the canvas's nearest legal aspect at the request's
    size tier, so a canvas built at that frame
    (:func:`langslice.core.fits.trace.canvas.prepare_canvas`) comes back on its
    own pixel grid. A masked edit names the slice image ``base_image`` and the
    mask ``mask``; a continued reply (``continue_only``) sends the prompt
    alone.

    Parameters
    ----------
    request
        The edit to make.

    Returns
    -------
    dict
        The keyword arguments of ``client.interactions.create``.
    """
    model = request.model or DEFAULT_IMAGE_MODEL
    width, height = request.slice_image.size
    parts: list[dict[str, Any]] = []
    if not (request.previous and request.continue_only):
        masked = request.mask is not None
        opaque = request.slice_image.convert("RGB") if masked else request.slice_image
        parts.append(_picture(opaque, "base_image" if masked else None))
        if request.mask is not None:
            opaque_mask = np.asarray(request.mask.convert("L")) > MASK_WHITE
            binary = Image.fromarray(opaque_mask.astype(np.uint8) * 255)
            parts.append(_picture(binary, "mask"))
        parts.extend(_picture(reference) for reference in request.reference_images)
    if request.svg_text:
        parts.append({"type": "text", "text": request.svg_text})
    parts.append({"type": "text", "text": request.prompt})

    picture: dict[str, Any] = {
        "type": "image",
        "mime_type": "image/png",
        "aspect_ratio": gemini_aspect_for(width / height, request.size_tier, model),
    }
    if request.size_tier:
        picture["image_size"] = request.size_tier.upper()
    if request.background:
        picture["background"] = request.background
    body: dict[str, Any] = {
        "model": model,
        "input": parts,
        "response_format": [{"type": "text"}, picture] if request.want_text else picture,
    }
    config: dict[str, Any] = {}
    if request.thinking_level:
        config["thinking_level"] = request.thinking_level
    if request.task:
        config["image_config"] = {"task": request.task}
        body["response_modalities"] = ["text", "image"]
    if config:
        body["generation_config"] = config
    if request.previous:
        body["previous_interaction_id"] = request.previous
    return body


def reply_contents(interaction: Any) -> tuple[list[Image.Image], str | None, str]:
    """The pictures, the SVG document and the text of an interaction's reply.

    Parameters
    ----------
    interaction
        What ``client.interactions.create`` returned.

    Returns
    -------
    tuple
        ``(images, svg, text)``: every raster picture of the model's output in
        order (RGBA kept), the layered SVG or None, and the text blocks joined.
    """
    images: list[Image.Image] = []
    svg: str | None = None
    texts: list[str] = []
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) != "model_output":
            continue
        for block in getattr(step, "content", None) or []:
            kind = getattr(block, "type", None)
            if kind == "text" and getattr(block, "text", None):
                texts.append(str(block.text))
            elif kind == "image" and getattr(block, "data", None):
                data = base64.b64decode(block.data)
                if "svg" in str(getattr(block, "mime_type", "") or ""):
                    svg = data.decode("utf-8", errors="replace")
                else:
                    image = Image.open(io.BytesIO(data))
                    image.load()
                    images.append(image)
    return images, svg, "\n".join(texts)


def _usage(interaction: Any) -> dict[str, Any] | None:
    usage = getattr(interaction, "usage", None)
    dump = getattr(usage, "model_dump", None)
    if not callable(dump):
        return None
    return dict(cast("dict[str, Any]", dump(exclude_none=True)))


def generate_warped_segmentation_image(request: BorderTraceRequest) -> GeneratedSegmentation:
    """Send *request* to its Gemini image model.

    Parameters
    ----------
    request
        The edit to make.

    Returns
    -------
    GeneratedSegmentation
        The reply: its last picture as ``image``, all of them as ``images``,
        a layered SVG as ``svg``, its text and its id.

    Raises
    ------
    ValueError
        For a provider other than ``gemini-api``, or a Nano Banana 3 field on
        another model.
    RuntimeError
        When the reply holds no picture and no SVG.
    """
    provider = canonical_provider(request.provider)
    if provider != "gemini-api":
        raise ValueError(f"Unknown image-model provider: {request.provider}")
    body = request_body(request)
    model = body["model"]
    extras = [name for name in ("background", "mask", "task") if getattr(request, name) is not None]
    if extras and not is_nano_banana_3(model):
        raise ValueError(f"{model} has no {', '.join(extras)}: only Nano Banana 3 does")
    started = time.monotonic()
    interaction = gemini_api.get_client().interactions.create(**body)
    seconds = time.monotonic() - started
    images, svg, text = reply_contents(interaction)
    if not images and svg is None:
        status = getattr(interaction, "status", None)
        raise RuntimeError(
            f"{model} returned no picture (status {status}); its text: {text[:500] or 'none'}"
        )
    metadata = dict(request.metadata)
    metadata.update(
        {
            "provider": provider,
            "route": ROUTE,
            "seconds": round(seconds, 2),
            "status": getattr(interaction, "status", None),
            "usage": _usage(interaction),
            "request": {
                "model": model,
                "size_tier": request.size_tier,
                "prompt": request.prompt,
                "response_format": body["response_format"],
                "generation_config": body.get("generation_config"),
                "previous": request.previous,
                "masked": request.mask is not None,
            },
        }
    )
    blank = Image.new("RGBA", request.slice_image.size, (0, 0, 0, 0))
    return GeneratedSegmentation(
        image=images[-1] if images else blank,
        provider=provider,
        model=model,
        route=ROUTE,
        metadata=metadata,
        images=images,
        svg=svg,
        text=text,
        reply_id=getattr(interaction, "id", None),
    )
