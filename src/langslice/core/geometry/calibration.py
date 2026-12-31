"""A section's pixel size on the canvas, measured or mapped from the atlas plane's width."""

from __future__ import annotations

from PIL import Image

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.pictures.borders import atlas_um_per_px
from langslice.core.sections.renders import PREVIEW_LONG_EDGE, canvas_um_per_px
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace


def calibrate(
    state: Stack, ctx: Workspace, record: SectionRecord, section: Image.Image
) -> tuple[float, str]:
    """``(canvas micrometres per pixel, source)``, never failing.

    The file's tags or the supplied pixel size first (``"file"`` / ``"host"``). Without
    either, the section image's width is mapped onto the width of the atlas plane's
    native grid at the section's position and angles, reported as ``"uncalibrated"``.
    """
    known, source = canvas_um_per_px(ctx, record, long_edge=PREVIEW_LONG_EDGE)
    if known is not None:
        return known, source
    width = AtlasPlanes.at(
        ctx.atlas, state.plane, record.position_mm, record.pitch_deg, record.yaw_deg
    ).grid_shape[1]
    return width * atlas_um_per_px(ctx.atlas) / float(section.width), "uncalibrated"
