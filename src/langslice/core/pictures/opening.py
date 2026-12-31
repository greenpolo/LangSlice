"""The opening images: the stack as ABBA-style strips of sections with the atlas beneath each."""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw

from langslice.core.atlas.borders import atlas_um_per_px
from langslice.core.geometry.calibration import calibrate
from langslice.core.pictures.atlas_plane import atlas_section, resized
from langslice.core.pictures.captions import angles_label, caption
from langslice.core.pictures.panels import framed_um_per_px
from langslice.core.pictures.requests import OPENING_EDGE_PX
from langslice.core.sections.renders import PREVIEW_LONG_EDGE, render_scale, render_slice
from langslice.core.stack.section import INITIAL, SectionRecord
from langslice.core.stack.stack import Stack
from langslice.core.workspace import Workspace
from langslice.runtime.machine import io_threads

OPENAI_MAX_IMAGE_EDGE = 2048
OPENAI_MAX_IMAGE_PATCHES = 2500
CLAUDE_MAX_IMAGE_EDGE = 1568
CLAUDE_MAX_IMAGE_PATCHES = 1_200_000 // (32 * 32)
CLAUDE_MAX_VIEW_EDGE = 2000

CLAUDE_IMAGE_LIMIT = (CLAUDE_MAX_IMAGE_EDGE, CLAUDE_MAX_IMAGE_PATCHES)
IMAGE_LIMITS: dict[str, tuple[int, int]] = {
    "openai-api": (OPENAI_MAX_IMAGE_EDGE, OPENAI_MAX_IMAGE_PATCHES),
    "anthropic-api": CLAUDE_IMAGE_LIMIT,
}
DEFAULT_IMAGE_LIMIT = (OPENAI_MAX_IMAGE_EDGE, OPENAI_MAX_IMAGE_PATCHES)
VIEW_EDGES: dict[str, int] = {"anthropic-api": CLAUDE_MAX_VIEW_EDGE}

COLUMN_GAP = 6
SEPARATOR_PX = 2
SEPARATOR_COLOR = (110, 110, 110)
ROW_GAP = 4


def patches(size: tuple[int, int]) -> int:
    """32-px patches an image of *size* costs: ceil(w/32) * ceil(h/32)."""
    return math.ceil(size[0] / 32) * math.ceil(size[1] / 32)


def strip_layout(edge: int, tile_edge: int) -> tuple[int, int]:
    """``(tiles per strip, tile edge)``: as many tiles as fit along *edge*."""
    count = max(1, int(edge) // int(tile_edge))
    tile = min(int(tile_edge), (int(edge) - (count - 1) * COLUMN_GAP) // count)
    return count, max(16, tile)


def tile_label(record: SectionRecord) -> str:
    """The section's filename plus short correction flags (no damage note)."""
    flags = []
    if record.rotation_deg:
        flags.append(f"rot {record.rotation_deg}")
    if record.flip:
        flags.append("flipped")
    if record.damaged:
        flags.append("damaged")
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


def pair_tiles(
    ctx: Workspace, state: Stack, record: SectionRecord, position_mm: float, tile: int
) -> tuple[Image.Image, Image.Image]:
    """``(section, atlas)`` tiles drawn at one micrometres per pixel, the larger at most *tile*,
    never finer than the section's working copy."""
    working_copy = render_slice(ctx, record, long_edge=PREVIEW_LONG_EDGE)
    working_um = calibrate(state, ctx, record, working_copy)[0] * _stored_scale(record)
    preview_um = framed_um_per_px(ctx, record, working_um, long_edge=PREVIEW_LONG_EDGE)
    atlas = atlas_section(ctx, state, position_mm, frame=True, angles=record.angles)
    _size, file_px_per_px = ctx.working_size(record.id)
    finest = (
        float(working_um) * float(file_px_per_px) / render_scale(ctx, record.id, PREVIEW_LONG_EDGE)
    )
    extents = (max(working_copy.size) * preview_um, max(atlas.size) * atlas_um_per_px(ctx.atlas))
    shown = max(max(extents) / max(1, int(tile)), finest)
    section = render_slice(ctx, record, long_edge=int(tile))
    have = framed_um_per_px(ctx, record, working_um, long_edge=int(tile))
    return resized(section, have / shown), resized(atlas, atlas_um_per_px(ctx.atlas) / shown)


def _cell(image: Image.Image | None, label: str, width: int) -> Image.Image:
    """*image* centred in a *width*-wide cell, *label* burned below it."""
    height = image.height if image is not None else 1
    body = Image.new("RGB", (width, height), (0, 0, 0))
    if image is not None:
        picture = image.convert("RGB")
        if picture.width > width:
            picture = picture.resize(
                (width, max(1, round(picture.height * width / picture.width))),
                Image.Resampling.LANCZOS,
            )
        body.paste(picture, ((width - picture.width) // 2, 0))
    return caption(body, label)


def compose_strip(columns: Sequence[Sequence[Image.Image]], tile: int) -> Image.Image:
    """Columns of cells (top to bottom) side by side, separators between."""
    rows = max(len(column) for column in columns)
    heights = [
        max((column[r].height for column in columns if len(column) > r), default=0)
        for r in range(rows)
    ]
    width = len(columns) * tile + (len(columns) - 1) * COLUMN_GAP
    height = sum(heights) + (rows - 1) * ROW_GAP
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


def jpeg_bytes(image: Image.Image) -> int:
    """The size of *image* in the doors' JPEG encoding."""
    from langslice.core.pictures.picture import encode_jpeg

    return len(encode_jpeg(image))


def pack_strips(
    columns: Sequence[Sequence[Image.Image]],
    tile: int,
    count: int,
    budget: int,
    max_bytes: int | None = None,
) -> list[tuple[int, Image.Image]]:
    """Columns into strips within *count*, *budget* patches and *max_bytes*."""

    def over(strip: Image.Image) -> bool:
        return patches(strip.size) > budget or (
            max_bytes is not None and jpeg_bytes(strip) > max_bytes
        )

    strips: list[tuple[int, Image.Image]] = []
    start = 0
    while start < len(columns):
        end = min(len(columns), start + count)
        strip = compose_strip(columns[start:end], tile)
        while end - start > 1 and over(strip):
            end -= 1
            strip = compose_strip(columns[start:end], tile)
        strips.append((start, strip))
        start = end
    return strips


ANGLES_WORDS = " (pitch {:.1f}, yaw {:.1f} degrees)"


def _angles(state: Stack) -> str:
    return angles_label(state.stack_angles, ANGLES_WORDS)


def opening_items(
    state: Stack,
    ctx: Workspace,
    *,
    limit: tuple[int, int] = DEFAULT_IMAGE_LIMIT,
    max_bytes: int | None = None,
) -> list[str | Image.Image]:
    """The stack's opening as strips, each preceded by a short text, in reading order.

    *limit* is the model lane's ``(long edge, patch budget)`` of one image. *max_bytes* caps each
    strip's encoded size: a strip that would pass it holds fewer sections instead of being shrunk.
    """
    edge, budget = limit
    count, tile = strip_layout(edge, OPENING_EDGE_PX)
    ordered = list(state.in_order())

    def column(record: SectionRecord) -> list[Image.Image]:
        position = record.position_mm
        section, atlas = pair_tiles(ctx, state, record, position, tile)
        return [
            _cell(section, tile_label(record), tile),
            _cell(atlas, f"atlas {position:.2f} mm", tile),
        ]

    columns = [column(record) for record in ordered[:1]]
    with ThreadPoolExecutor(io_threads()) as pool:
        columns += pool.map(column, ordered[1:])
    strips = pack_strips(columns, tile, count, budget, max_bytes)

    planes = (
        "at that section's own cutting angles (they differ between sections)"
        if state.mixed_angles
        else f"at the stack's cutting angles{_angles(state)}"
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
    bounds = [start for start, _strip in strips] + [len(ordered)]
    for number, (start, strip) in enumerate(strips):
        members = ordered[start : bounds[number + 1]]
        items.append(
            f"Strip {number + 1} of {len(strips)}: " + ", ".join(record.id for record in members)
        )
        items.append(strip)
    return items
