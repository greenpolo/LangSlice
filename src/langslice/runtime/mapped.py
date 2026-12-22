"""Hold large arrays in files instead of memory while the machine is short of it."""

from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import dataclass

import numpy as np

from langslice.runtime.machine import free_memory_gib, memory_gib

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Short:
    """When memory is short: less than *free_share* of the machine's is free, which leaves the
    rest to the fits. An array of at least *least_bytes* then goes to a file, where the disk has
    *disk_times* its size free."""

    free_share: float = 0.25
    least_bytes: int = 1 << 20
    disk_times: int = 20


SHORT = _Short()


def memory_is_short() -> bool:
    """Whether the machine has little memory free now (:class:`_Short`)."""
    free, whole = free_memory_gib(), memory_gib()
    return free is not None and whole is not None and free < SHORT.free_share * whole


def on_disk(array: np.ndarray) -> np.ndarray:
    """*array*'s values in an array mapped from a temporary file, which the system reads back as
    they are used and may drop from memory in between; *array* itself when it is small or the disk
    has no room. The file goes with the last array that reads it."""
    if array.nbytes < SHORT.least_bytes:
        return array
    try:
        if shutil.disk_usage(tempfile.gettempdir()).free < SHORT.disk_times * array.nbytes:
            return array
        with tempfile.TemporaryFile(prefix="langslice-") as handle:
            held = np.memmap(handle, dtype=array.dtype, mode="w+", shape=array.shape)
        held[...] = array
        return np.asarray(held)
    except (OSError, ValueError) as error:
        logger.info("an array stays in memory: %s", error)
        return array
