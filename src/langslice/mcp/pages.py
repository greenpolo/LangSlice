"""The MCP door's replies within the host's reply budget: a tool's answer and pictures, and the
opening pages."""

from __future__ import annotations

import base64
import io
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mcp.types import ContentBlock, ImageContent, TextContent
from PIL import Image
from pydantic import JsonValue

from langslice.core.pictures.frame import resized_recipe
from langslice.core.pictures.jpeg import JPEG_QUALITY, encode_jpeg
from langslice.core.pictures.opening import CLAUDE_IMAGE_LIMIT, opening_items
from langslice.core.pictures.picture import Picture
from langslice.job.folder.layout import JobLayout
from langslice.job.job import Job

if TYPE_CHECKING:
    from langslice.mcp.server import Session

logger = logging.getLogger(__name__)

REPLY_BYTES = 680_000
TEXT_ROOM = 8_000
REPLIES_DIR = "replies"

Item = str | bytes


@dataclass(frozen=True)
class Shrinking:
    """How :func:`fit_reply` shrinks the pictures of a reply past its budget: all together, each
    round to ``scale_per_round`` of their size; a long edge of ``min_edge_px`` or less stays."""

    scale_per_round: float = 0.8
    min_edge_px: int = 32


SHRINKING = Shrinking()


def strip_bytes(reply_bytes: int = REPLY_BYTES) -> int:
    """The largest JPEG one opening strip may encode to on a page of *reply_bytes* (base64 grows
    bytes by 4/3)."""
    return (reply_bytes - TEXT_ROOM) * 3 // 4


def blocks_of(items: Sequence[Item]) -> list[ContentBlock]:
    """Texts and JPEG bytes as MCP blocks."""
    return [
        TextContent(type="text", text=item)
        if isinstance(item, str)
        else ImageContent(
            type="image", data=base64.b64encode(item).decode("ascii"), mimeType="image/jpeg"
        )
        for item in items
    ]


def reply_bytes(items: Sequence[Item]) -> int:
    """*items* serialized as the MCP content blocks they become."""
    return len(
        json.dumps([block.model_dump(exclude_none=True) for block in blocks_of(items)]).encode()
    )


def _edge(item: bytes) -> int:
    with Image.open(io.BytesIO(item)) as image:
        return max(image.size)


def fit_reply(
    items: Sequence[Item], budget: int = REPLY_BYTES
) -> tuple[list[Item], tuple[int, int] | None]:
    """*items* within *budget* bytes: as they are when they fit, else every picture shrunk
    together (:class:`Shrinking`) until they do; with ``(largest long edge before, after)`` when
    shrunk. ``ValueError`` when the texts alone pass the budget."""
    out = list(items)
    if reply_bytes(out) <= budget:
        return out, None
    before = max((_edge(item) for item in out if isinstance(item, bytes)), default=0)
    while reply_bytes(out) > budget:
        changed = False
        for index, item in enumerate(out):
            if isinstance(item, str):
                continue
            with Image.open(io.BytesIO(item)) as image:
                if max(image.size) <= SHRINKING.min_edge_px:
                    continue
                picture = image.convert("RGB")
            scale = SHRINKING.scale_per_round
            picture.thumbnail(
                (max(1, int(picture.width * scale)), max(1, int(picture.height * scale)))
            )
            out[index] = encode_jpeg(picture)
            changed = True
        if not changed:
            raise ValueError("The reply's texts alone exceed the host's reply budget")
    after = max((_edge(item) for item in out if isinstance(item, bytes)), default=0)
    return out, (before, after)


def shrunk_note(count: int, edges: tuple[int, int], budget: int = REPLY_BYTES) -> str:
    """What a reply whose pictures :func:`fit_reply` shrank says about it."""
    return (
        f"The {count} picture{'s' if count != 1 else ''} above were shrunk together to fit "
        f"the host's reply limit ({budget // 1000} KB): the largest went from "
        f"{edges[0]} to {edges[1]} px on its long edge. For full-size pictures, ask for "
        "fewer sections per call or a smaller resolution."
    )


def paged(items: Sequence[Item], budget: int = REPLY_BYTES) -> list[list[Item]]:
    """*items* on pages of at most *budget* bytes. A picture and the texts before it stay on one
    page; a group past the budget alone is shrunk (:func:`fit_reply`)."""
    pages: list[list[Item]] = []
    page: list[Item] = []
    pending: list[Item] = []
    for item in items:
        pending.append(item)
        if isinstance(item, str):
            continue
        group, _shrunk = fit_reply(pending, budget)
        if page and reply_bytes(page + group) > budget:
            pages.append(page)
            page = []
        page.extend(group)
        pending = []
    if page or pending:
        pages.append(page + pending)
    return pages


def save_reply(layout: JobLayout, tool: str, text: str) -> None:
    """Keep one call's full answer as ``logs/replies/<n>_<tool>.json``; never raises."""
    folder = layout.logs_dir / REPLIES_DIR
    try:
        folder.mkdir(parents=True, exist_ok=True)
        number = sum(1 for _ in folder.iterdir()) + 1
        while True:
            try:
                with (folder / f"{number:06d}_{tool}.json").open("x", encoding="utf-8") as out:
                    out.write(text + "\n")
                return
            except FileExistsError:
                number += 1
    except OSError:
        logger.warning("Could not keep the reply of %s in %s", tool, folder, exc_info=True)


def result_blocks(
    job: Job,
    body: dict[str, JsonValue],
    pictures: Sequence[Picture] = (),
    *,
    quality: int = JPEG_QUALITY,
) -> list[ContentBlock]:
    """A tool's answer as MCP content: *body* as JSON, then the *pictures* (saved, numbered in
    ``body["pictures"]``), within the host's budget. Past it every picture is shrunk together,
    saved again as the host got it and renumbered, and a last text says so."""
    items: list[Item] = [json.dumps(body, default=str)]
    items += [encode_jpeg(picture.image, quality=quality) for picture in pictures]
    fitted, shrunk = fit_reply(items)
    if shrunk is not None:
        body["pictures"] = [
            {"id": _saved_shrunk(job, picture, items[place], fitted[place])}
            for place, picture in enumerate(pictures, start=1)
        ]
        fitted[0] = json.dumps(body, default=str)
        fitted.append(shrunk_note(len(pictures), shrunk))
    return blocks_of(fitted)


def _saved_shrunk(job: Job, picture: Picture, original: Item, delivered: Item) -> int | None:
    """The number of *picture* saved again as the host got it (*delivered*)."""
    old = None if picture.number is None else job.views.lookup(picture.number)
    if old is None or not isinstance(original, bytes) or not isinstance(delivered, bytes):
        return picture.number
    with Image.open(io.BytesIO(original)) as source:
        shrunk = _decoded(delivered)
        recipe = resized_recipe(old.recipe, source.size, shrunk.size)
    held = Picture(
        shrunk,
        sections=old.sections,
        mode=old.mode,
        recipe=recipe,
        caption=old.caption or "",
        noted={"transport_source_picture": old.seq},
    )
    saved = job.views.write(
        tool=old.tool, pictures=[held], arguments={"transport_source_picture": old.seq}
    )
    return saved[0].number or old.seq


def _decoded(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as opened:
        return opened.convert("RGB")


def opening_pages(session: Session, quality: int = JPEG_QUALITY) -> list[list[ContentBlock]]:
    """The opening strips at Claude's image size, paged under :data:`REPLY_BYTES`; a strip and its
    text stay together."""
    handle = session.handle
    items = opening_items(
        handle.job.state, handle.workspace, limit=CLAUDE_IMAGE_LIMIT, max_bytes=strip_bytes()
    )
    encoded: list[Item] = [
        item if isinstance(item, str) else encode_jpeg(item, quality=quality) for item in items
    ]
    return [blocks_of(page) for page in paged(encoded, REPLY_BYTES)]


def save_page(session: Session, page: int, blocks: Sequence[ContentBlock]) -> list[str]:
    """Save the page's pictures in the job folder, as the host got them; their paths."""
    data = [base64.b64decode(block.data) for block in blocks if isinstance(block, ImageContent)]
    try:
        saved = session.handle.job.views.write(
            tool="show_stack",
            arguments={"page": page},
            pictures=[Picture(_decoded(item)) for item in data],
        )
    except OSError:
        logger.warning("Could not save the pictures of show_stack page %s", page, exc_info=True)
        return []
    return [str(picture.path) for picture in saved if picture.path is not None]
