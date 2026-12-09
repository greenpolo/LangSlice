"""In-plane transforms: their calibration and the arithmetic every route shares.

A transform comes from the Elastix affine (:mod:`langslice.engines._elastix`)
or the agent's own hand (``interactive_transform``,
:mod:`langslice.tools.changing.transforms`); its calibration and the
decomposition it reports live here.

Parameters are ABBA's: rotation about the canvas centre (or a chosen pivot),
per-axis scales, translations in MILLIMETRES, which only mean anything once
the canvas is calibrated, so every transform carries the calibration and
where it came from.

Everything here is a PROPOSAL: six normalized numbers recorded on the state,
never applied to the user's images (see :mod:`langslice.core.geometry.affine`
for the convention).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from PIL import Image

from langslice.core.atlas.borders import atlas_um_per_px
from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.atlas.sampling import ANNOTATION
from langslice.core.geometry.affine import (
    decompose_affine,
)
from langslice.core.sections.renders import (
    PREVIEW_LONG_EDGE,
    canvas_um_per_px,
)
from langslice.core.stack.section import Section
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace

logger = logging.getLogger(__name__)


def calibrate(
    state: Stack, ctx: Workspace, record: Section, section: Image.Image
) -> tuple[float, str]:
    """``(canvas micrometres per pixel, source)``, never failing.

    The file's tags or the host answer first (``"file"`` / ``"host"``). With
    neither, the section image's width is mapped onto the width of the atlas
    plane's native grid at the section's position and angles,
    reported as ``"uncalibrated"``.
    """
    known, source = canvas_um_per_px(ctx, record, long_edge=PREVIEW_LONG_EDGE)
    if known is not None:
        return known, source
    plane = AtlasPlanes.at(
        ctx.atlas, state.plane, record.position_mm, record.pitch_deg, record.yaw_deg
    ).sample(ANNOTATION)
    return plane.shape[1] * atlas_um_per_px(ctx.atlas) / float(section.width), "uncalibrated"


def conjugate(matrix: np.ndarray, offset: tuple[float, float]) -> np.ndarray:
    """The same map read on a frame shifted by *offset*.

    The section sits at ``geometry.section_offset`` on the canvas, so a 2x3
    written on one frame becomes the other's by conjugating with that shift —
    which is all that separates the fit's canvas answer from the six numbers,
    which live on the section.
    """
    ox, oy = float(offset[0]), float(offset[1])
    shift = np.array([[1.0, 0.0, ox], [0.0, 1.0, oy], [0.0, 0.0, 1.0]])
    inverse = np.array([[1.0, 0.0, -ox], [0.0, 1.0, -oy], [0.0, 0.0, 1.0]])
    square = np.vstack([np.asarray(matrix, dtype=np.float64), [0.0, 0.0, 1.0]])
    return (shift @ square @ inverse)[:2]


def physical_decomposition(params: Any, size: tuple[int, int]) -> dict[str, Any]:
    """decompose_affine without its translation fractions.

    In the alignment loop the shift IS the entered millimetres; the matrix's
    fractional offsets also absorb the pivot-based scale and rotation, so
    they would read as a contradiction ("+0.04 mm entered, negative fraction
    reported"). Rotation, scales, shear and mirrored stay.
    """
    out = decompose_affine(params, size)
    out.pop("translate_x_frac", None)
    out.pop("translate_y_frac", None)
    return out


def physical_params(
    matrix: np.ndarray, *, pivot: tuple[float, float], um_per_px: float
) -> dict[str, float]:
    """A 2x3 in canvas pixels as the knobs, about *pivot*.

    The inverse of
    :func:`langslice.core.geometry.affine.physical_affine_matrix`: rotation,
    scales and ``shear`` come out of the linear part
    (:func:`langslice.core.geometry.affine.decompose_affine`'s convention, the
    one the ``shear`` knob of ``interactive_transform`` takes), and the shift
    is what is left of the translation once the pivot's own displacement is
    taken out.
    """
    values = np.asarray(matrix, dtype=np.float64).reshape(2, 3)
    linear, offset = values[:, :2], values[:, 2]
    centre = np.asarray(pivot, dtype=np.float64)
    shift = offset - centre + linear @ centre
    parts = decompose_affine(values)
    return {
        "rotation_deg": round(float(parts["rotation_deg"]), 3),
        "scale_x": round(float(parts["scale_x"]), 4),
        "scale_y": round(float(parts["scale_y"]), 4),
        "translate_x_mm": round(float(shift[0]) * um_per_px / 1000.0, 4),
        "translate_y_mm": round(float(shift[1]) * um_per_px / 1000.0, 4),
        "shear": round(float(parts["shear"]), 4),
    }
