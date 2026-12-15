"""Where the engines keep the weights they download, and the one fetch that fills it.

Every engine keeps its weights in a folder of its own under :data:`CACHE_ROOT`
(``~/.cache/langslice/<engine>``), or in the folder a job's ``cache_folder`` option names.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import urllib.request
from pathlib import Path
from typing import IO, cast

logger = logging.getLogger(__name__)

CACHE_ROOT = Path("~/.cache/langslice")


def weights_folder(engine: str, given: str = "") -> Path:
    """The folder that keeps an engine's weights: *given* (a job's ``cache_folder``, ``~``
    expanded), else the engine's own under :data:`CACHE_ROOT`.
    """
    return Path(given).expanduser() if given else CACHE_ROOT.expanduser() / engine


def sha256_of(path: Path) -> str:
    """Return a file's SHA-256 as hexadecimal text."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url: str, sha256: str, path: Path, *, timeout_s: float) -> Path:
    """Fetch *url* to *path*, once: downloaded beside it, checked against *sha256*, then renamed
    into place, so a file that is there is whole (one already there with that digest is returned as
    it is). ``ValueError`` for another digest, ``OSError`` when it cannot be fetched or written.
    """
    if path.is_file() and sha256_of(path) == sha256:
        return path
    logger.info("Fetching %s", url)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.part")
    opened = cast("IO[bytes]", urllib.request.urlopen(url, timeout=timeout_s))
    with opened as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out, 1 << 20)
    fetched = sha256_of(partial)
    if fetched != sha256:
        partial.unlink()
        raise ValueError(f"the file fetched from {url} has SHA-256 {fetched}, not {sha256}")
    partial.replace(path)
    return path
