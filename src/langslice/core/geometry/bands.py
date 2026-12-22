"""Work on an image a band of rows at a time, on several threads.

NumPy and SciPy let go of Python's lock while they compute, and a band's temporaries fit the
processor's cache where a whole image's do not, so arithmetic that takes each pixel by itself is
quicker in bands and gives the same values.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

from langslice.runtime.machine import io_threads

_R = TypeVar("_R")
_T = TypeVar("_T")


@dataclass(frozen=True)
class _Bands:
    """When an image is split: from *least_pixels* pixels on, into as many bands as the machine
    opens images on."""

    least_pixels: int = 1 << 17


BANDS = _Bands()
_pools: dict[int, ThreadPoolExecutor] = {}


def _pool() -> ThreadPoolExecutor:
    """This process's band threads (a forked child makes its own)."""
    pid = os.getpid()
    pool = _pools.get(pid)
    if pool is None:
        _pools.clear()
        pool = _pools.setdefault(pid, ThreadPoolExecutor(io_threads(), thread_name_prefix="band"))
    return pool


def at_once(work: Callable[[_T], _R], items: Sequence[_T]) -> list[_R]:
    """*work* on each of *items* on the band threads, in their order; it must not come back here."""
    if len(items) <= 1:
        return [work(item) for item in items]
    return list(_pool().map(work, items))


def in_bands(work: Callable[[slice], _R], shape: tuple[int, int]) -> list[_R]:
    """*work* on every band of rows of a ``(height, width)`` image, in the rows' order. *work* takes
    the band's rows and must not call this itself."""
    height, width = shape
    count = min(io_threads(), height) if height * width >= BANDS.least_pixels else 1
    bounds = np.linspace(0, height, max(1, count) + 1).astype(int).tolist()
    return at_once(work, [slice(a, b) for a, b in zip(bounds[:-1], bounds[1:], strict=True)])


def joined(work: Callable[[slice], np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """The arrays *work* gives for the bands of a ``(height, width)`` image, as one."""
    held = in_bands(work, shape)
    return held[0] if len(held) == 1 else np.concatenate(held, axis=0)
