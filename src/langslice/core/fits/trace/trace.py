"""What an image model is shown of one placed section, and its reply read back.

:func:`trace_canvas` builds, from a section's written linear placement, the
canvas the model edits (the section turned upright and cropped to the placed
atlas), the same canvas with the placed region borders in thin yellow, and the
map from the atlas plane to the canvas that the reply's lines are read back
through. :func:`border_trace` makes one edit and extracts its lines.

The image model is an argument
(:class:`langslice.core.fits.trace.request.ImageModel`), so this module
imports no provider.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image

from langslice.core.atlas.borders import annotation_slice
from langslice.core.atlas.levels import MODEL_DEPTH, labels_at
from langslice.core.fits.frame import LinearRegistrationInput, prepare_linear_registration
from langslice.core.fits.trace.canvas import prepare_canvas, upright
from langslice.core.fits.trace.lines import extract_thinned_lines, smooth_border_overlay
from langslice.core.fits.trace.prompts import border_layer_prompt, border_refinement_prompt
from langslice.core.fits.trace.request import (
    BorderTraceRequest,
    GeneratedSegmentation,
    ImageModel,
)
from langslice.core.space import Plane
from langslice.core.workspace import Workspace

if TYPE_CHECKING:
    from langslice.core.stack.stack import Stack

BORDER_WIDTH_PX = 2.0

_RENDER_LONG_EDGE = {"1K": 2048, "2K": 2048, "4K": 4096}


@dataclass(frozen=True)
class TraceCanvas:
    """One placed section as an image model is shown it.

    Attributes
    ----------
    canvas
        The section's ``preprocessed`` image, turned upright, cropped to the
        placed atlas and sized to the model's output frame.
    rough
        ``canvas`` with the placed region borders in thin yellow.
    labels
        The native atlas plane's region map at ``MODEL_DEPTH``.
    atlas_to_canvas
        3x3 from native plane pixel centres to canvas pixel centres.
    render_to_canvas
        3x3 from the section render's pixel centres to the canvas's.
    prepared
        The linear placement the canvas was built from.
    """

    canvas: Image.Image
    rough: Image.Image
    labels: np.ndarray
    atlas_to_canvas: np.ndarray
    render_to_canvas: np.ndarray
    prepared: LinearRegistrationInput

    @property
    def plane(self) -> Plane:
        """The section plane."""
        return self.prepared.plane


def footprint(labels: np.ndarray, atlas_to_render: np.ndarray) -> np.ndarray:
    """The placed atlas plane's outline on the render: ``(N, 2)`` x, y points,
    the outer corners of every non-background native pixel on the outline
    (empty for an empty plane)."""
    mask = (np.asarray(labels) != 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros((0, 2))
    centres = np.concatenate([c.reshape(-1, 2) for c in contours]).astype(np.float64)
    corners = (
        centres[:, None, :] + np.array([[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]])
    ).reshape(-1, 2)
    matrix = np.asarray(atlas_to_render, dtype=np.float64)
    return corners @ matrix[:2, :2].T + matrix[:2, 2]


def trace_canvas(
    state: Stack,
    ctx: Workspace,
    section_id: str,
    *,
    image_model: str | None,
    provider: str = "gemini-api",
    size_tier: str = "2K",
) -> TraceCanvas:
    """Build what the image model is shown of *section_id*.

    Parameters
    ----------
    state
        The stack; the section has a written linear transform.
    ctx
        The job's workspace.
    section_id
        The section.
    image_model
        The image model's name: it decides the canvas's frame.
    provider
        The model's provider.
    size_tier
        The model's output size (``1K``, ``2K``, ``4K``).

    Returns
    -------
    TraceCanvas

    Raises
    ------
    ValueError
        When the section has no usable placement, or the placed atlas lies
        outside the image.
    """
    prepared = prepare_linear_registration(
        state, ctx, section_id, long_edge=_RENDER_LONG_EDGE.get(size_tier.upper(), 2048)
    )
    stance = upright(
        ctx.atlas,
        prepared.plane,
        prepared.position_mm,
        prepared.pitch_deg,
        prepared.yaw_deg,
        prepared.atlas_to_slice,
    )
    native = np.asarray(
        annotation_slice(
            ctx.atlas,
            prepared.position_mm,
            plane=prepared.plane,
            pitch_deg=prepared.pitch_deg,
            yaw_deg=prepared.yaw_deg,
        )
    )
    canvas, render_to_canvas = prepare_canvas(
        prepared.image,
        provider=provider,
        image_model=image_model,
        upright=stance,
        footprint=footprint(native, prepared.atlas_to_slice),
        size_tier=size_tier,
    )
    placement = render_to_canvas @ prepared.atlas_to_slice
    labels = labels_at(native, ctx.atlas, MODEL_DEPTH)
    rough = smooth_border_overlay(
        canvas, labels, placement, width_px=BORDER_WIDTH_PX * max(canvas.size) / 1536
    )
    return TraceCanvas(canvas, rough, labels, placement, render_to_canvas, prepared)


def border_trace(
    shown: TraceCanvas,
    image_model: ImageModel,
    *,
    layer: bool = False,
    size_tier: str = "2K",
    thinking_level: str | None = None,
    prompt: str | None = None,
) -> tuple[GeneratedSegmentation, np.ndarray]:
    """Make one border correction and read its lines.

    Parameters
    ----------
    shown
        The section as the model is shown it.
    image_model
        The model to call.
    layer
        True asks for the corrected lines as a transparent layer (Image 1 the
        clean photograph); False for the photograph with the lines on it
        (Image 1 the placed borders).
    size_tier
        The reply's size; the one *shown* was built for.
    thinking_level
        The model's thinking level, None for its default.
    prompt
        The prompt to send in place of LangSlice's own.

    Returns
    -------
    tuple
        The reply, and its lines thinned on the canvas (bool, canvas shape).
    """
    if layer:
        first, second = shown.canvas, shown.rough
        text = prompt or border_layer_prompt(shown.plane)
    else:
        first, second = shown.rough, shown.canvas
        text = prompt or image_model.prompt or border_refinement_prompt(shown.plane)
    reply = image_model.call(
        BorderTraceRequest(
            slice_image=first,
            reference_images=[second],
            prompt=text,
            provider=image_model.provider,
            model=image_model.model,
            size_tier=size_tier,
            background="transparent" if layer else None,
            thinking_level=thinking_level,
        )
    )
    return reply, extract_thinned_lines(reply.image, shown.canvas.size)
