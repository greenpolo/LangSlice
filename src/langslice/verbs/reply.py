"""The reply byte budget of a host that caps one reply, and pictures fitted to it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from PIL import Image

from langslice.core.pictures.picture import encode_jpeg

REPLY_BYTES = 680_000
TEXT_ROOM = 8_000

Item = str | bytes


@dataclass(frozen=True)
class Shrinking:
    """How :func:`fit_reply` shrinks the pictures of a reply past its budget: all together, each
    round to ``scale_per_round`` of their size and re-encoded; a picture whose long edge is
    ``min_edge_px`` or less is left as it is."""

    scale_per_round: float = 0.8
    min_edge_px: int = 32


SHRINKING = Shrinking()


def strip_bytes(reply_bytes: int = REPLY_BYTES) -> int:
    """The largest JPEG one opening strip may encode to on a page of *reply_bytes* (base64 grows
    bytes by 4/3).
    """
    return (reply_bytes - TEXT_ROOM) * 3 // 4


def reply_bytes(items: Sequence[Item]) -> int:
    """*items* serialized as MCP content blocks are (texts, base64 JPEGs)."""
    import base64
    import json

    blocks = [
        {"type": "text", "text": item}
        if isinstance(item, str)
        else {
            "type": "image",
            "data": base64.b64encode(item).decode("ascii"),
            "mimeType": "image/jpeg",
        }
        for item in items
    ]
    return len(json.dumps(blocks).encode())


def fit_reply(
    items: Sequence[Item],
    budget: int = REPLY_BYTES,
) -> tuple[list[Item], tuple[int, int] | None]:
    """*items* within *budget* bytes: as they are when they fit, else every picture shrunk
    together (:class:`Shrinking`) until they do. Returns the items and, when shrunk,
    ``(largest long edge before, after)``. ``ValueError`` when the texts alone pass the budget.
    """
    import io

    out = list(items)
    if reply_bytes(out) <= budget:
        return out, None

    def edge(item: bytes) -> int:
        with Image.open(io.BytesIO(item)) as image:
            return max(image.size)

    before = max((edge(item) for item in out if isinstance(item, bytes)), default=0)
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
    after = max((edge(item) for item in out if isinstance(item, bytes)), default=0)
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
    """*items* on pages of at most *budget* bytes. A picture and its texts stay on one page; a
    group past the budget alone is shrunk (:func:`fit_reply`); texts after the last picture end
    the last page.
    """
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
