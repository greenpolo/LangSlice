"""The opening pictures: the stack as strips of sections, the atlas beneath each."""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw

from langslice.core.geometry.calibration import calibrate
from langslice.core.pictures.atlas_plane import atlas_section, resized
from langslice.core.pictures.borders import atlas_um_per_px
from langslice.core.pictures.captions import angles_label, caption
from langslice.core.pictures.look import framed_um_per_px
from langslice.core.pictures.picture import encode_jpeg
from langslice.core.sections.renders import PREVIEW_LONG_EDGE, render_scale, render_slice
from langslice.core.stack.section import INITIAL, SectionRecord
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace
from langslice.runtime.machine import io_threads

CLAUDE_MAX_IMAGE_EDGE = 1568
CLAUDE_IMAGE_LIMIT = (CLAUDE_MAX_IMAGE_EDGE, 1_200_000 // (32 * 32))
"""A Claude image's ``(long edge, 32-pixel patches)``."""
CLAUDE_MAX_VIEW_EDGE = 2000
OPENING_EDGE_PX = 512
COLUMN_GAP = 6
SEPARATOR_PX = 2
SEPARATOR_COLOR = (110, 110, 110)
ROW_GAP = 4
ANGLES_WORDS = " (pitch {:.1f}, yaw {:.1f} degrees)"


def patches(size: tuple[int, int]) -> int:
    """32-px patches an image of *size* costs: ceil(w/32) * ceil(h/32)."""
    return math.ceil(size[0] / 32) * math.ceil(size[1] / 32)


def _tile_label(record: SectionRecord) -> str:
    flags = [f"rot {record.rotation_deg}"] if record.rotation_deg else []
    flags += ["flipped"] * record.flip + ["damaged"] * record.damaged
    return record.id + (f" [{', '.join(flags)}]" if flags else "")


def _stored_scale(section: SectionRecord) -> float:
    held = section.transform
    shape = None if held is None else held.physical
    if held is not None and held.params is not None and len(held.params) == 6:
        a, b, _tx, c, d, _ty = (float(v) for v in held.params)
        det = abs(a * d - b * c)
    elif shape is not None and shape.scale_x is not None and shape.scale_y is not None:
        det = abs(float(shape.scale_x) * float(shape.scale_y))
    else:
        return 1.0
    return math.sqrt(det) if det > 0 and math.isfinite(det) else 1.0


def _pair_tiles(
    ws: Workspace, state: Stack, record: SectionRecord, tile: int
) -> tuple[Image.Image, Image.Image]:
    """``(section, atlas)`` at one micrometres per pixel, the larger at most *tile*, never
    finer than the section's working copy."""
    working_copy = render_slice(ws, record, long_edge=PREVIEW_LONG_EDGE)
    working_um = calibrate(state, ws, record, working_copy)[0] * _stored_scale(record)
    preview_um = framed_um_per_px(ws, record, working_um, long_edge=PREVIEW_LONG_EDGE)
    atlas = atlas_section(ws, state, record.position_mm, frame=True, angles=record.angles)
    voxel_um = atlas_um_per_px(ws.atlas)
    file_px_per_px = ws.working_size(record.id)[1]
    finest = (
        float(working_um) * float(file_px_per_px) / render_scale(ws, record.id, PREVIEW_LONG_EDGE)
    )
    extent = max(max(working_copy.size) * preview_um, max(atlas.size) * voxel_um)
    shown = max(extent / max(1, tile), finest)
    section = render_slice(ws, record, long_edge=tile)
    have = framed_um_per_px(ws, record, working_um, long_edge=tile)
    return resized(section, have / shown), resized(atlas, voxel_um / shown)


def _cell(image: Image.Image, label: str, width: int) -> Image.Image:
    """*image* centred in a *width*-wide cell, *label* burned below it."""
    body = Image.new("RGB", (width, image.height), (0, 0, 0))
    picture = image.convert("RGB")
    if picture.width > width:
        height = max(1, round(picture.height * width / picture.width))
        picture = picture.resize((width, height), Image.Resampling.LANCZOS)
    body.paste(picture, ((width - picture.width) // 2, 0))
    return caption(body, label)


def _strip(columns: Sequence[Sequence[Image.Image]], tile: int) -> Image.Image:
    """Columns of cells side by side, separators between."""
    heights = [max(column[row].height for column in columns) for row in range(len(columns[0]))]
    width = len(columns) * tile + (len(columns) - 1) * COLUMN_GAP
    height = sum(heights) + (len(heights) - 1) * ROW_GAP
    out = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(out)
    for index, column in enumerate(columns):
        x = index * (tile + COLUMN_GAP)
        y = 0
        for row, cell in enumerate(column):
            out.paste(cell, (x, y))
            y += heights[row] + ROW_GAP
        if index:
            line = x - (COLUMN_GAP + SEPARATOR_PX) // 2
            draw.rectangle((line, 0, line + SEPARATOR_PX - 1, height - 1), fill=SEPARATOR_COLOR)
    return out


def opening_items(
    state: Stack,
    ws: Workspace,
    *,
    limit: tuple[int, int] = CLAUDE_IMAGE_LIMIT,
    max_bytes: int | None = None,
) -> list[str | Image.Image]:
    """The stack's opening as strips, each after a short text, in reading order. *limit* is
    one image's ``(long edge, patch budget)``; a strip past it or past *max_bytes* encoded
    holds fewer sections."""
    edge, budget = limit
    count = max(1, edge // OPENING_EDGE_PX)
    tile = max(16, min(OPENING_EDGE_PX, (edge - (count - 1) * COLUMN_GAP) // count))
    ordered = list(state.in_order())

    def column(record: SectionRecord) -> list[Image.Image]:
        section, atlas = _pair_tiles(ws, state, record, tile)
        atlas_label = f"atlas {record.position_mm:.2f} mm"
        return [_cell(section, _tile_label(record), tile), _cell(atlas, atlas_label, tile)]

    def over(strip: Image.Image) -> bool:
        too_big = max_bytes is not None and len(encode_jpeg(strip)) > max_bytes
        return patches(strip.size) > budget or too_big

    columns = [column(record) for record in ordered[:1]]
    with ThreadPoolExecutor(io_threads()) as pool:
        columns += pool.map(column, ordered[1:])
    strips: list[tuple[int, Image.Image]] = []
    start = 0
    while start < len(columns):
        end = min(len(columns), start + count)
        strip = _strip(columns[start:end], tile)
        while end - start > 1 and over(strip):
            end -= 1
            strip = _strip(columns[start:end], tile)
        strips.append((start, strip))
        start = end
    planes = (
        "at that section's own cutting angles (they differ between sections)"
        if state.mixed_angles
        else f"at the stack's cutting angles{angles_label(state.stack_angles, ANGLES_WORDS)}"
    )
    beneath = (
        " Beneath each section is the atlas at that section's current position "
        f"{planes}, labelled 'atlas <position> mm'."
    )
    initial = sum(record.position_source == INITIAL for record in ordered)
    if initial:
        beneath += (
            f" {initial} of the {len(ordered)} sections are still at their initial "
            "position (the job's start and spacing), set by no one."
        )
    items: list[str | Image.Image] = [
        (
            f"The {len(ordered)} sections of the stack follow in {len(strips)} "
            f"strip{'s' if len(strips) != 1 else ''}, in their current order, "
            "left to right and strip after strip. Each section is labelled "
            "by its filename below it and drawn with any rotation and flip "
            f"already applied.{beneath}"
        )
    ]
    bounds = [first for first, _strip in strips] + [len(ordered)]
    for number, (first, strip) in enumerate(strips):
        names = ", ".join(record.id for record in ordered[first : bounds[number + 1]])
        items += [f"Strip {number + 1} of {len(strips)}: {names}", strip]
    return items
