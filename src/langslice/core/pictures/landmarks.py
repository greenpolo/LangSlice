"""Contextual template / preprocessed-section comparisons for saved pairs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from langslice.core.geometry.landmarks import glyph
from langslice.core.pictures import look
from langslice.core.pictures.frame import Frame, frames_of
from langslice.core.pictures.options import Look
from langslice.core.pictures.picture import Picture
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
    pictures = []
    for role, mode in (("atlas", "atlas"), ("section", "section")):
        request = Look(
            mode=mode,
            sections=(record.id,),
            images=("preprocessed",) if role == "section" else (),
            atlas_layers=("template", "borders") if role == "atlas" else ("template",),
            long_edge=picture_edge(ws),
        )
        whole = look.look(ws, state, request, store=store)[0]
        point = _endpoint(frames_of(whole.recipe)[0], role, pair)
        width, height = (whole.recipe or {})["shown"]
        centre = point / np.array([width, height])
        lower = np.clip(centre - 0.3, 0, 0.4)
        upper = lower + 0.6
        pictures.append(
            look.look(
                ws,
                state,
                Look.from_args({**request.args(), "zoom": [*lower, *upper]}),
                store=store,
            )[0]
        )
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
        "registration_context": left.recipe["registration_context"],
        "shown": list(image.size),
        "state": left.recipe["state"],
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
