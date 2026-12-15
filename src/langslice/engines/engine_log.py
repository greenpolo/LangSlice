"""What the registration engines print, kept in a log file instead of the caller's stderr."""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

_LOCK = threading.Lock()
_HELD: dict[str, int | None] = {"depth": 0, "saved": None}


def _flush() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (AttributeError, OSError, ValueError):
            pass


@contextlib.contextmanager
def engine_output(path: str | Path | None, label: str = "") -> Iterator[None]:
    """Inside the block, file descriptor 2 writes to *path* (appended, folder made), headed by
    *label*.

    None, or a log that cannot be opened, leaves standard error as it is.
    """
    if path is None:
        yield
        return
    with _LOCK:
        if _HELD["depth"] == 0:
            try:
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            except OSError:
                fd = -1
            if fd >= 0:
                _flush()
                try:
                    _HELD["saved"] = os.dup(2)
                    os.dup2(fd, 2)
                except OSError:
                    _HELD["saved"] = None
                finally:
                    os.close(fd)
        _HELD["depth"] = int(_HELD["depth"] or 0) + 1
        if _HELD["saved"] is not None and label:
            os.write(2, f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {label}\n".encode())
    try:
        yield
    finally:
        with _LOCK:
            _HELD["depth"] = int(_HELD["depth"] or 1) - 1
            saved = _HELD["saved"]
            if _HELD["depth"] == 0 and saved is not None:
                _flush()
                os.dup2(saved, 2)
                os.close(saved)
                _HELD["saved"] = None


FAILURE_CHARS = 240


def failure_message(text: str, path: str | Path | None, label: str = "") -> str:
    """What a reply says of an engine that failed: the first line of its error *text* (at most
    :data:`FAILURE_CHARS` characters), and, when the whole error was appended to *path* (headed by
    *label*), that the log holds it. A GPU out of memory is said in words: another fit held it,
    and the call can run again.
    """
    whole = str(text or "").strip() or "no error text"
    first = whole.splitlines()[0].strip()
    if len(first) > FAILURE_CHARS:
        first = first[: FAILURE_CHARS - 3].rstrip() + "..."
    kept = False
    if path is not None:
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8", newline="\n") as stream:
                stream.write(
                    f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {label or 'failed'}\n{whole}\n"
                )
            kept = True
        except OSError:
            kept = False
    words = first
    if "out of memory" in whole.lower():
        words += (
            ". The GPU ran out of memory, most likely while another fit held it; "
            "running the call again fits it from the start"
        )
    if kept:
        words += ". logs/engine.log holds the whole error"
    return words + ("" if words.endswith(".") else ".")
