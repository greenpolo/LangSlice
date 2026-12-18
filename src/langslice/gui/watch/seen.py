"""The pictures an agent saw, as its transcript holds them: every image a call's result gave
back to the model (a picture it opened, one a LangSlice tool drew, one its script saved), kept
in memory by number for the window's stage."""

from __future__ import annotations

import base64
import binascii
import threading
from collections import OrderedDict
from dataclasses import dataclass

MAX_KEPT = 400
IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/webp", "image/gif"})
DATA_PREFIX = "data:"


@dataclass(frozen=True)
class Seen:
    """One picture the agent saw: its bytes and their media type."""

    data: bytes
    media_type: str


def from_data_url(url: str) -> Seen | None:
    """A ``data:image/...;base64,...`` address's picture; None for anything else."""
    if not url.startswith(DATA_PREFIX):
        return None
    head, _, body = url[len(DATA_PREFIX) :].partition(",")
    media_type, _, encoding = head.partition(";")
    return from_base64(body, media_type) if encoding == "base64" else None


def from_base64(body: str, media_type: str) -> Seen | None:
    """A base64 picture of *media_type*; None when it is not an image or does not decode."""
    if media_type not in IMAGE_TYPES:
        return None
    try:
        return Seen(base64.b64decode(body, validate=False), media_type)
    except (binascii.Error, ValueError):
        return None


class SeenPictures:
    """The pictures of one transcript, numbered from 1 in the order the agent saw them; the
    newest :data:`MAX_KEPT` are kept."""

    def __init__(self) -> None:
        self._kept: OrderedDict[int, Seen] = OrderedDict()
        self._count = 0
        self._lock = threading.Lock()

    def add(self, seen: Seen) -> int:
        """Keep *seen*; its number."""
        with self._lock:
            self._count += 1
            self._kept[self._count] = seen
            while len(self._kept) > MAX_KEPT:
                self._kept.popitem(last=False)
            return self._count

    def get(self, number: int) -> Seen | None:
        """Picture *number*, None when there is none or it is no longer kept."""
        with self._lock:
            return self._kept.get(number)
