"""Thumbnails of image files, for the window's brain organizer.

A project lists its images where they are (:mod:`langslice.job.project`), so
the organizer shows each file as it is on disk, before any registration: read
small (a whole-slide scan at its smallest pyramid level still long enough, a
JPEG by draft decode, :func:`langslice.core.sections.reading.read_working_image`),
its tones stretched for display only (:class:`Display`) and encoded as a JPEG.
:class:`FileThumbs` keeps the encoded thumbnails in a bounded LRU keyed by the
file's path, size, modification time and the edge asked for, and reads at most
:data:`READERS` files at once, so a folder of large scans does not fill memory.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from PIL import Image

from langslice.core.failures import IMAGE_FAILURES
from langslice.core.pictures.jpeg import encode_jpeg
from langslice.core.sections.reading import read_working_image

READERS = 3
KEPT = 800
MIN_EDGE = 48
MAX_EDGE = 640


@dataclass(frozen=True)
class Display:
    """How a thumbnail's tones are lifted to be seen: the darkest
    ``low_percent`` of its pixels go to black and the brightest
    ``high_percent`` to ``high_level`` (of 255), the same for every channel,
    with a gain of at most ``max_gain``. A dim fluorescence scan becomes
    visible, a well-exposed one stays as it is, and colours keep their balance."""

    low_percent: float = 0.5
    high_percent: float = 0.2
    high_level: float = 210.0
    max_gain: float = 8.0


DISPLAY = Display()


class ThumbError(Exception):
    """An image file that cannot be read, with the reason."""


def file_thumb(path: str, edge: int, display: Display = DISPLAY) -> Image.Image:
    """The image file at *path* at most *edge* pixels on its long side.

    Raises
    ------
    ThumbError
        When the file cannot be read as an image.
    """
    try:
        image, _ = read_working_image(path, min_edge=edge, max_edge=max(edge, MIN_EDGE))
    except IMAGE_FAILURES as exc:
        raise ThumbError(f"{os.path.basename(path)} cannot be read: {exc}") from exc
    image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    low, high = np.percentile(pixels, [display.low_percent, 100.0 - display.high_percent])
    if high - low < 1.0:
        return image.convert("RGB")
    gain = min(display.max_gain, max(1.0, display.high_level / (high - low)))
    stretched = np.clip((pixels - low) * gain, 0.0, 255.0)
    return Image.fromarray(stretched.astype(np.uint8), "RGB")


def edge_of(asked: int) -> int:
    """*asked* within the edges a thumbnail is drawn at."""
    return max(MIN_EDGE, min(MAX_EDGE, asked))


class FileThumbs:
    """Encoded thumbnails of image files, kept and read a few at a time (see
    the module text)."""

    def __init__(self) -> None:
        self._kept: OrderedDict[tuple[str, int, int, int], bytes] = OrderedDict()
        self._lock = threading.Lock()
        self._readers = threading.BoundedSemaphore(READERS)

    def jpeg(self, path: str, edge: int) -> bytes:
        """A JPEG of the file at *path*, *edge* pixels on its long side.

        Raises
        ------
        ThumbError
            When the file is missing or cannot be read as an image.
        """
        try:
            info = os.stat(path)
        except OSError as exc:
            raise ThumbError(f"{path} is missing") from exc
        key = (os.path.normcase(path), info.st_size, info.st_mtime_ns, edge)
        with self._lock:
            held = self._kept.get(key)
            if held is not None:
                self._kept.move_to_end(key)
                return held
        with self._readers:
            data = encode_jpeg(file_thumb(path, edge), quality=82)
        with self._lock:
            self._kept[key] = data
            while len(self._kept) > KEPT:
                self._kept.popitem(last=False)
        return data
