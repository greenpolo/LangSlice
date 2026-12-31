"""Landmark pairs drawn: the endpoints and folds layer of every picture (:class:`Landmarks`)
and the side-by-side picture of one pair (:func:`pair_picture`)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
from PIL import Image, ImageDraw

from langslice.core.geometry.landmarks import landmark_warp, section_pairs, stale
from langslice.core.jsonable import JsonObject
from langslice.core.pictures.frame import Frame, FrameModel, Recipe, frames_of
from langslice.core.pictures.picture import Picture
from langslice.core.pictures.requests import AtlasRequest, SectionRequest
from langslice.core.stack.landmarks import Pair
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace

if TYPE_CHECKING:
    from langslice.core.stack.deformable_record import DeformableRecord
    from langslice.core.stack.record_store import RecordStore

Role = Literal["section", "atlas"]
"""Which endpoint of a pair: on the section (a circle) or on the atlas plane (a diamond)."""

MERGE_PX = 12.0
"""Endpoints of one role nearer than this (picture pixels) are drawn under one label."""

FOLD_COLOUR = "#ff2bd6"
"""The colour of a folded triangle's outline."""


def glyph(
    image: Image.Image,
    xy: Sequence[float] | np.ndarray,
    label: str,
    role: Role,
    *,
    old: bool = False,
    taken: list[tuple[float, float, float, float]] | None = None,
) -> None:
    """Open-centre circle (section) / diamond (atlas), dual contrast outlines.

    *taken* lists the label boxes already drawn: a label that would cover one
    is moved down until free, and its box is added.
    """
    x, y = (float(v) for v in xy)
    draw = ImageDraw.Draw(image)
    radius = 7
    for colour, width in (("black", 5), ("white", 3), ("#ffaa00" if old else "#00ffff", 1)):
        if role == "atlas":
            draw.line(
                [
                    (x, y - radius),
                    (x + radius, y),
                    (x, y + radius),
                    (x - radius, y),
                    (x, y - radius),
                ],
                fill=colour,
                width=width,
            )
        else:
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius), outline=colour, width=width
            )
    if not label:
        return
    text = label + (" stale" if old else "")
    top = y - 7
    box = draw.textbbox((x + 10, top), text)
    for _ in range(12):
        padded = (box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2)
        if taken is None or not any(
            padded[0] < t[2] and t[0] < padded[2] and padded[1] < t[3] and t[1] < padded[3]
            for t in taken
        ):
            break
        top += box[3] - box[1] + 4
        box = draw.textbbox((x + 10, top), text)
    padded = (box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2)
    if taken is not None:
        taken.append(padded)
    draw.rectangle(padded, fill="black", outline="white")
    draw.text((x + 10, top), text, fill="white")


def draw_folds(
    image: Image.Image,
    frame: Frame,
    section: SectionRecord,
    *,
    warp: DeformableRecord | None = None,
) -> None:
    """Outline the folded triangles of the applied warp between the pairs' section endpoints."""
    warp_facts = landmark_warp(section)
    folds: JsonObject = {} if warp_facts is None else warp_facts.folds
    triangles = cast("list[list[str]]", folds.get("triangles", []))
    by_id = {pair.id: pair.section_fraction_xy for pair in section_pairs(section)}
    draw = ImageDraw.Draw(image)
    for ids in triangles:
        points = [
            tuple(float(v) for v in frame.from_section(by_id[i], warp)[0])
            for i in ids
            if i in by_id
        ]
        if len(points) < 2:
            continue
        path = points + ([points[0]] if len(points) > 2 else [])
        draw.line(path, fill="black", width=5)
        draw.line(path, fill=FOLD_COLOUR, width=3)


@dataclass(frozen=True, eq=False)
class Mark:
    """One endpoint of a pair where a picture shows it: *xy* in picture pixels."""

    role: Role
    xy: np.ndarray
    pair_id: str
    stale: bool


def _near(group: list[Mark], other: list[Mark]) -> bool:
    """Whether some endpoint of *group* is within :data:`MERGE_PX` of one of *other*."""
    return any(np.hypot(*(a.xy - b.xy)) <= MERGE_PX for a in other for b in group)


@dataclass(frozen=True, eq=False)
class Landmarks:
    """*section*'s landmark endpoints as a picture layer
    (painted through the picture's frame): the section endpoints
    where the frame shows the section (through *warp* where it shows the
    deformation drawn), the atlas ones where it shows the atlas plane, and
    the folds of the applied landmark warp."""

    state: Stack
    section: SectionRecord
    warp: DeformableRecord | None = None

    def marks(self, frame: Frame) -> list[Mark]:
        """The endpoints *frame* shows, each pair's section endpoint before its atlas one."""
        state, section = self.state, self.section
        marks: list[Mark] = []
        for pair in section_pairs(section):
            if frame.section is not None:
                drawn = self.warp if frame.section.warp_key else None
                xy = frame.from_section(pair.section_fraction_xy, drawn)[0]
                if frame.contains(xy):
                    old = stale(state, section, pair)
                    marks.append(Mark("section", np.asarray(xy, dtype=float), pair.id, old))
            if frame.atlas is not None:
                xy = frame.from_native(pair.atlas_native_xy)
                if frame.contains(xy):
                    old = stale(state, section, pair)
                    marks.append(Mark("atlas", np.asarray(xy, dtype=float), pair.id, old))
        return marks

    def paint(self, image: Image.Image, frame: Frame) -> None:
        if frame.section is not None and frame.section.warp_key:
            draw_folds(image, frame, self.section, warp=self.warp)
        groups: list[list[Mark]] = []
        for mark in self.marks(frame):
            group = next((g for g in groups if g[0].role == mark.role and _near(g, [mark])), None)
            if group is None:
                groups.append([mark])
            else:
                group.append(mark)
        taken: list[tuple[float, float, float, float]] = []
        labelled: list[list[Mark]] = []
        for group in groups:
            first = group[0]
            ids = {mark.pair_id for mark in group}
            label = ", ".join(mark.pair_id for mark in group)
            if any(
                other[0].role != first.role
                and {mark.pair_id for mark in other} == ids
                and _near(group, other)
                for other in labelled
            ):
                label = ""
            else:
                labelled.append(group)
            for mark in group[1:]:
                glyph(image, mark.xy, "", mark.role, old=mark.stale)
            old = all(mark.stale for mark in group)
            glyph(image, first.xy, label, first.role, old=old, taken=taken)


def pair_picture(
    ws: Workspace,
    state: Stack,
    record: SectionRecord,
    pair: Pair,
    *,
    store: RecordStore | None = None,
    long_edge: int,
) -> Picture:
    """One crop per endpoint at *long_edge*, retaining at least half the full anatomical
    extent."""
    from langslice.core.pictures import look

    edge = long_edge
    requests: tuple[tuple[Role, AtlasRequest | SectionRequest], ...] = (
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
        width, height = whole.recipe.shown if whole.recipe and whole.recipe.shown else (1, 1)
        centre = point / np.array([width, height])
        lower = np.clip(centre - 0.3, 0, 0.4)
        upper = lower + 0.6
        window = (float(lower[0]), float(lower[1]), float(upper[0]), float(upper[1]))
        zoomed = request.model_copy(update={"zoom": window})
        pictures.append(look.look(ws, state, zoomed, store=store))
    for (role, _request), picture in zip(requests, pictures, strict=True):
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
    recipe = Recipe(
        renderer="landmark_pair",
        frames=tuple(FrameModel.of(frame) for frame in frames),
        registration_context=left.recipe.registration_context if left.recipe else {},
        shown=image.size,
    )
    from langslice.core.pictures.captions import caption

    image = caption(image, text)
    return Picture(
        image=image,
        caption=text,
        recipe=recipe,
        sections=(record.id,),
        mode="landmarks",
    )


def _endpoint(frame: Frame, role: Role, pair: Pair) -> np.ndarray:
    """Where *pair*'s *role* endpoint is on a picture whose content is *frame*."""
    if role == "atlas":
        return frame.from_native(pair.atlas_native_xy)
    return frame.from_section(pair.section_fraction_xy)[0]
