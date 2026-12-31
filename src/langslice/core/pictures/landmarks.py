"""Contextual template / preprocessed-section comparisons for saved pairs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from langslice.core.geometry.landmarks import glyph
from langslice.core.pictures import look
from langslice.core.pictures.frame import Frame, frames_of
from langslice.core.pictures.picture import Picture
from langslice.core.pictures.requests import AtlasRequest, SectionRequest
from langslice.core.pictures.sizes import picture_edge
from langslice.core.stack.landmarks import Pair
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace

if TYPE_CHECKING:
    from langslice.core.stack.record_store import RecordStore


def pair_picture(
    ws: Workspace,
    state: Stack,
    record: SectionRecord,
    pair: Pair,
    *,
    store: RecordStore | None = None,
) -> Picture:
    """One crop per endpoint, retaining at least half the full anatomical extent."""
    edge = picture_edge(ws)
    requests: tuple[tuple[str, AtlasRequest | SectionRequest], ...] = (
        (
            "atlas",
            AtlasRequest(
                position_mm=record.position_mm,
                section=record.id,
                atlas_layers=("template", "borders"),
                long_edge=edge,
            ),
        ),
        ("section", SectionRequest(section=record.id, images=("preprocessed",), long_edge=edge)),
    )
    pictures: list[Picture] = []
    for role, request in requests:
        whole = look.look(ws, state, request, store=store)
        point = _endpoint(frames_of(whole.recipe)[0], role, pair)
        width, height = (whole.recipe or {})["shown"]
        centre = point / np.array([width, height])
        lower = np.clip(centre - 0.3, 0, 0.4)
        upper = lower + 0.6
        window = (float(lower[0]), float(lower[1]), float(upper[0]), float(upper[1]))
        zoomed = request.model_copy(update={"zoom": window})
        pictures.append(look.look(ws, state, zoomed, store=store))
    for role, picture in zip(("atlas", "section"), pictures, strict=True):
        point = _endpoint(frames_of(picture.recipe)[0], role, pair)
        glyph(picture.image, point, f"{pair.id} selected", role)
    left, right = pictures
    gap = 24
    image = Image.new(
        "RGB",
        (left.image.width + gap + right.image.width, max(left.image.height, right.image.height)),
        "#333333",
    )
    image.paste(left.image, (0, 0))
    offset = left.image.width + gap
    image.paste(right.image, (offset, 0))
    frames = [
        *frames_of(left.recipe),
        *(frame.shifted(offset, 0) for frame in frames_of(right.recipe)),
    ]
    text = f"{record.id} {pair.id}: atlas template (diamond), preprocessed section (circle)"
    recipe = {
        "renderer": "landmark_pair",
        "frames": [frame.to_json() for frame in frames],
        "registration_context": (left.recipe or {})["registration_context"],
        "shown": list(image.size),
    }
    from langslice.core.pictures.captions import caption

    image = caption(image, text)
    return Picture(
        image=image,
        caption=text,
        recipe=recipe,
        sections=(record.id,),
        mode="landmarks",
        um_per_px=0,
    )


def _endpoint(frame: Frame, role: str, pair: Pair) -> np.ndarray:
    """Where *pair*'s *role* endpoint is on a picture whose content is *frame*."""
    if role == "atlas":
        return frame.from_native(pair.atlas_native_xy)
    return frame.from_section(pair.section_fraction_xy)[0]
