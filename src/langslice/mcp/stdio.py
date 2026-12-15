"""The host's input, read by a door's protocol away from the process's stdin."""

from __future__ import annotations

import os
from collections.abc import Generator
from contextlib import contextmanager
from typing import BinaryIO

STDIN = 0


@contextmanager
def protocol_input() -> Generator[BinaryIO]:
    """Hold the host's input for the protocol alone while the block runs; yields it, unbuffered.

    The process's standard input (file descriptor 0 and ``sys.stdin``) reads the null device
    meanwhile."""
    saved = os.dup(STDIN)
    wire = os.fdopen(os.dup(saved), "rb", buffering=0)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, STDIN)
    os.close(null)
    try:
        yield wire
    finally:
        os.dup2(saved, STDIN)
        os.close(saved)
