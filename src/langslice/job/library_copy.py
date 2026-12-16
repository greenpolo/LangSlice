"""A registering agent's own copy of LangSlice's library.

Every agent a launch starts gets a full, editable copy of the library, made from the release
LangSlice runs from: ``<the agent's own folder>/library/langslice/``. The copy holds whole
subpackages (:data:`COPIED`) and the package's own files; its ``__init__.py`` ends by adding the
release's package folder to ``__path__``, so the subpackages it lacks (the doors, the runtime)
load from the release. An agent's edits stay in its copy: another agent's copy and a later
launch start from the release again.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import shutil
from pathlib import Path

import langslice.runtime
from langslice.job.folder.layout import LOGS_DIR
from langslice.runtime.files import remove_tree, write_json_atomic

COPIED = ("core", "job", "engines", "verbs")
"""The subpackages an agent's copy holds; every other one loads from the release."""
PACKAGE_FILES = ("__init__.py", "__main__.py")
LIBRARY_DIR = "library"
PACKAGE = "langslice"
ENV_VARIABLE = "LANGSLICE_LIBRARY"
"""Names the copy's parent folder in the agent's Python and the processes it starts."""
RECORD_FILE = "library_copy.json"
"""In a brain's ``logs/``: the copy of the agent last launched on the brain."""
SKIPPED = shutil.ignore_patterns("__pycache__", "*.pyc")


def release_folder() -> Path:
    """The release's ``langslice`` folder, also when this runs from a copy (``runtime`` is never
    copied)."""
    return Path(langslice.runtime.__file__).resolve().parent.parent


def library_folder(own: str | os.PathLike[str]) -> Path:
    """The folder an agent's Python puts first on its path: the parent of its ``langslice``."""
    return Path(own) / LIBRARY_DIR


def package_folder(own: str | os.PathLike[str]) -> Path:
    """The agent's copy itself: its ``langslice`` folder."""
    return library_folder(own) / PACKAGE


def make_copy(own: str | os.PathLike[str]) -> Path:
    """Make the agent's copy in its own folder *own* from the release, any earlier copy deleted;
    the copy itself (its ``langslice`` folder)."""
    package = package_folder(own)
    if package.exists():
        remove_tree(package)
    release = release_folder()
    package.mkdir(parents=True)
    for name in COPIED:
        shutil.copytree(release / name, package / name, ignore=SKIPPED)
    for name in PACKAGE_FILES:
        shutil.copy2(release / name, package / name)
    init = package / "__init__.py"
    text = init.read_text(encoding="utf-8").rstrip("\n")
    init.write_text(f"{text}\n\n__path__.append({str(release)!r})\n", encoding="utf-8")
    return package


def copy_hash(parent: str | os.PathLike[str]) -> str:
    """SHA-256 of the copy in *parent*: each file's path within it and its bytes, bytecode left
    out. Files are read again only when a name, size or time changed, since every write of a job
    records it."""
    package = Path(parent) / PACKAGE
    files = sorted(
        path
        for path in package.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )
    stats = [(path, path.stat()) for path in files]
    seen = tuple(
        (path.relative_to(package).as_posix(), held.st_size, held.st_mtime_ns)
        for path, held in stats
    )
    return _hashed(str(package), seen)


@functools.lru_cache(maxsize=8)
def _hashed(package: str, seen: tuple[tuple[str, int, int], ...]) -> str:
    digest = hashlib.sha256()
    for name, _size, _time in seen:
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update((Path(package) / name).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def provenance(job_folder: str | os.PathLike[str]) -> dict[str, str]:
    """What a job's provenance adds for the copy its agent works with: its folder and
    ``library_copy_hash``; nothing when the job names no copy."""
    parent = recorded_copy(job_folder)
    if parent is None:
        return {}
    return {"library_copy": str(parent / PACKAGE), "library_copy_hash": copy_hash(parent)}


def record_copy(job_folder: str | os.PathLike[str], parent: str | os.PathLike[str]) -> None:
    """Note in the brain's job folder which copy its agent works with."""
    path = Path(job_folder) / LOGS_DIR / RECORD_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, {"library": str(Path(parent).resolve())})


def recorded_copy(job_folder: str | os.PathLike[str]) -> Path | None:
    """The copy's parent folder the brain's job folder names, when it is there; else None."""
    path = Path(job_folder) / LOGS_DIR / RECORD_FILE
    try:
        parent = Path(json.loads(path.read_text(encoding="utf-8"))["library"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return parent if (parent / PACKAGE / "__init__.py").is_file() else None
