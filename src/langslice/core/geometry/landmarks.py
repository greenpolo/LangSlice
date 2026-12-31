"""Persistent landmark geometry and display annotations, independent of the image drawn."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from PIL import Image, ImageDraw

from langslice.core.jsonable import JsonObject
from langslice.core.stack.deformable_record import DeformableRecord
from langslice.core.stack.deformation import LandmarkWarp
from langslice.core.stack.landmarks import Pair
from langslice.core.stack.record_store import linear_key
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import Stack

if TYPE_CHECKING:
    from langslice.core.pictures.frame import Frame
    from langslice.core.stack.status import LandmarkCounts


def transform(matrix: Any, points: Any) -> np.ndarray:
    """*points* ``(..., 2)`` through the 2-D affine *matrix* (2x3 or 3x3 on ``[x, y, 1]``)."""
    p = np.asarray(points, dtype=float)
    return (
        np.concatenate([p, np.ones((*p.shape[:-1], 1))], axis=-1)
        @ np.asarray(matrix, dtype=float).T
    )[..., :2]


def plane_context(state: Stack, section: SectionRecord) -> dict[str, Any]:
    """The atlas plane *section* is drawn at, as a pair records it (``Pair.plane``)."""
    return {
        "atlas": state.atlas,
        "plane": state.plane,
        "position_mm": section.position_mm,
        "angles": list(section.angles),
    }


def stale(state: Stack, section: SectionRecord, pair: Pair) -> bool:
    """Whether the atlas plane *pair* (of *section* in *state*) was placed against
    is not the section's now.
    """
    return pair.plane != plane_context(state, section)


def pair_key(pair: Pair) -> str:
    """What of a pair the landmark warp is made from: its two endpoints."""
    from langslice.core.geometry.linear_placement import digest

    return digest({"atlas": pair.atlas_native_xy, "section": pair.section_fraction_xy})


def section_pairs(section: SectionRecord) -> tuple[Pair, ...]:
    """A section's landmark pairs, in the order of its list; none before its first write."""
    return () if section.landmarks is None else section.landmarks.pairs


def landmark_warp(section: SectionRecord) -> LandmarkWarp | None:
    """The pairs and baseline of the landmark warp *section* holds; None when its
    deformation is not a landmark warp.
    """
    if section.deformation is None:
        return None
    return section.deformation.landmark


def landmark_counts(state: Stack, section: SectionRecord) -> LandmarkCounts | None:
    """``{"total", "stale"}`` of the section's pairs (``stale``: placed against another atlas
    plane than the section's now); None when it has none."""
    pairs = section_pairs(section)
    if not pairs:
        return None
    return {"total": len(pairs), "stale": sum(stale(state, section, pair) for pair in pairs)}


def glyph(
    image: Image.Image,
    xy: Any,
    label: str,
    role: str,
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


MERGE_PX = 12.0


FOLD_COLOUR = "#ff2bd6"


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
class Landmarks:
    """*section*'s landmark endpoints as a picture layer
    (:class:`~langslice.core.pictures.layer.PaintLayer`): the section endpoints
    where the frame shows the section (through *warp* where it shows the
    deformation drawn), the atlas ones where it shows the atlas plane, and
    the folds of the applied landmark warp."""

    state: Stack
    section: SectionRecord
    warp: DeformableRecord | None = None

    def paint(self, image: Image.Image, frame: Frame) -> None:
        state, section, warp = self.state, self.section, self.warp
        if frame.section is not None and frame.section.warp_key:
            draw_folds(image, frame, section, warp=warp)
        placed: list[tuple[str, np.ndarray, str, bool]] = []
        for pair in section_pairs(section):
            for role in ("section", "atlas"):
                if role == "section" and frame.section is not None:
                    drawn = warp if frame.section.warp_key else None
                    xy = frame.from_section(pair.section_fraction_xy, drawn)[0]
                elif role == "atlas" and frame.atlas is not None:
                    xy = frame.from_native(pair.atlas_native_xy)
                else:
                    continue
                if frame.contains(xy):
                    placed.append(
                        (role, np.asarray(xy, dtype=float), pair.id, stale(state, section, pair))
                    )
        groups: list[list[tuple[str, np.ndarray, str, bool]]] = []
        for item in placed:
            for group in groups:
                if group[0][0] == item[0] and any(
                    np.hypot(*(member[1] - item[1])) <= MERGE_PX for member in group
                ):
                    group.append(item)
                    break
            else:
                groups.append([item])
        taken: list[tuple[float, float, float, float]] = []
        labelled: list[list[tuple[str, np.ndarray, str, bool]]] = []
        for group in groups:
            first = group[0]
            label = ", ".join(member[2] for member in group)
            if any(
                other[0][0] != first[0]
                and {m[2] for m in other} == {m[2] for m in group}
                and any(np.hypot(*(a[1] - b[1])) <= MERGE_PX for a in other for b in group)
                for other in labelled
            ):
                label = ""
            else:
                labelled.append(group)
            for member in group[1:]:
                glyph(image, member[1], "", member[0], old=member[3])
            glyph(image, first[1], label, first[0], old=all(m[3] for m in group), taken=taken)


def context(state: Stack, section: SectionRecord) -> dict[str, Any]:
    """The registration a picture of *section* is drawn under (its ``registration_context``):
    the atlas plane, the linear placement's key, the orientation and the deformation's key."""
    return {
        "plane": plane_context(state, section),
        "linear_key": linear_key(state, section),
        "orientation": {"rotate_quarter": section.rotation_deg, "flip": section.flip},
        "deformation_key": section.deformation_key,
    }
