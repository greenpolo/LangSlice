"""The MCP door's replies within the host's reply budget: a tool's answer and pictures, and the
opening pages."""

from __future__ import annotations

import base64
import io
import json
import logging
from collections.abc import Sequence

from mcp.types import ContentBlock, ImageContent, TextContent
from PIL import Image
from pydantic import JsonValue

from langslice.core.pictures.frame import resized_recipe
from langslice.core.pictures.opening import CLAUDE_IMAGE_LIMIT, opening_items
from langslice.core.pictures.picture import JPEG_QUALITY, Picture, encode_jpeg
from langslice.job.job import Job
from langslice.verbs.handle import JobHandle

logger = logging.getLogger(__name__)

REPLY_BYTES = 680_000
TEXT_ROOM = 8_000
SHRINK_PER_ROUND = 0.8
"""Each round past the budget, every picture shrinks to this share of its size together."""
MIN_EDGE_PX = 32
"""A picture whose long edge is this or less is not shrunk."""

Item = str | bytes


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
    blocks = [block.model_dump(exclude_none=True) for block in blocks_of(items)]
    return len(json.dumps(blocks).encode())


def _decoded(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as opened:
        return opened.convert("RGB")


def _edge(items: Sequence[Item]) -> int:
    return max((max(_decoded(item).size) for item in items if isinstance(item, bytes)), default=0)


def fit_reply(
    items: Sequence[Item], budget: int = REPLY_BYTES
) -> tuple[list[Item], tuple[int, int] | None]:
    """*items* within *budget* bytes: as they are when they fit, else every picture shrunk
    together until they do, with ``(largest long edge before, after)``. ``ValueError`` when the
    texts alone pass the budget."""
    out = list(items)
    if reply_bytes(out) <= budget:
        return out, None
    before = _edge(out)
    while reply_bytes(out) > budget:
        shrinking = [
            (index, picture)
            for index, item in enumerate(out)
            if isinstance(item, bytes) and max((picture := _decoded(item)).size) > MIN_EDGE_PX
        ]
        if not shrinking:
            raise ValueError("The reply's texts alone exceed the host's reply budget")
        for index, picture in shrinking:
            size = (picture.width * SHRINK_PER_ROUND, picture.height * SHRINK_PER_ROUND)
            picture.thumbnail((max(1, int(size[0])), max(1, int(size[1]))))
            out[index] = encode_jpeg(picture)
    return out, (before, _edge(out))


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


def result_blocks(
    job: Job, body: dict[str, JsonValue], pictures: Sequence[Picture] = (), *, quality: int
) -> list[ContentBlock]:
    """A tool's answer as MCP content: *body* as JSON, then the *pictures* (saved, numbered in
    ``body["pictures"]``), within the host's budget. Past it every picture is shrunk together,
    saved again as the host got it and renumbered, and a last text says so."""
    items: list[Item] = [json.dumps(body, default=str)]
    items += [encode_jpeg(picture.image, quality=quality) for picture in pictures]
    fitted, shrunk = fit_reply(items)
    if shrunk is None:
        return blocks_of(fitted)
    numbers: list[JsonValue] = []
    for picture, delivered in zip(pictures, fitted[1:], strict=True):
        old = None if picture.number is None else job.views.lookup(picture.number)
        if old is None or not isinstance(delivered, bytes):
            numbers.append({"id": picture.number})
            continue
        held = _decoded(delivered)
        recipe = resized_recipe(old.recipe, picture.image.size, held.size)
        noted: dict[str, JsonValue] = {"transport_source_picture": old.seq}
        again = Picture(
            held,
            sections=old.sections,
            mode=old.mode,
            recipe=recipe,
            caption=old.caption or "",
            noted=noted,
        )
        saved = job.views.write(tool=old.tool, pictures=[again], arguments=noted)
        numbers.append({"id": saved[0].number or old.seq})
    body["pictures"] = numbers
    fitted[0] = json.dumps(body, default=str)
    count = len(pictures)
    fitted.append(
        f"The {count} picture{'s' if count != 1 else ''} above were shrunk together to fit "
        f"the host's reply limit ({REPLY_BYTES // 1000} KB): the largest went from "
        f"{shrunk[0]} to {shrunk[1]} px on its long edge. For full-size pictures, ask for "
        "fewer sections per call or a smaller resolution."
    )
    return blocks_of(fitted)


def opening_pages(handle: JobHandle, quality: int = JPEG_QUALITY) -> list[list[ContentBlock]]:
    """The opening strips at Claude's image size, paged under :data:`REPLY_BYTES`; a strip and
    its text stay together."""
    most = (REPLY_BYTES - TEXT_ROOM) * 3 // 4
    items = opening_items(
        handle.job.state, handle.workspace, limit=CLAUDE_IMAGE_LIMIT, max_bytes=most
    )
    encoded: list[Item] = [
        item if isinstance(item, str) else encode_jpeg(item, quality=quality) for item in items
    ]
    return [blocks_of(page) for page in paged(encoded)]


def save_page(job: Job, page: int, blocks: Sequence[ContentBlock]) -> None:
    """Save the page's pictures in the job folder, as the host got them."""
    data = [base64.b64decode(block.data) for block in blocks if isinstance(block, ImageContent)]
    try:
        job.views.write(
            tool="show_stack",
            arguments={"page": page},
            pictures=[Picture(_decoded(item)) for item in data],
        )
    except OSError:
        logger.warning("Could not save the pictures of show_stack page %s", page, exc_info=True)
