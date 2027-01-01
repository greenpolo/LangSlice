"""A registering agent's own copy of LangSlice's library, and its diff written at submit.

Every agent a launch starts gets a full, editable copy of the library, made from the release
LangSlice runs from: ``<the agent's own folder>/library/langslice/``. The copy holds whole
subpackages (:data:`COPIED`) and the package's own files; its ``__init__.py`` ends by adding the
release's package folder to ``__path__``, so the subpackages it lacks (the doors, the runtime)
load from the release. An agent's edits stay in its copy: another agent's copy and a later
launch start from the release again. At submit, ``logs/library.patch`` holds what the agent
changed.
"""

from __future__ import annotations

import difflib
import json
import logging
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
PATCH_NAME = "library.patch"
SKIPPED = shutil.ignore_patterns("__pycache__", "*.pyc")

logger = logging.getLogger(__name__)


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


def _files_under(root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for name in COPIED:
        base = root / name
        if base.is_dir():
            for path in sorted(base.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                    found[path.relative_to(root).as_posix()] = path
    return found


def _lines_of(path: Path | None) -> list[str]:
    if path is None:
        return []
    return path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)


def library_patch(copy: Path, release: Path) -> str:
    """A unified diff of every file under *copy*'s subpackages against *release*'s; a last line
    without a newline is marked as git marks it, so the patch applies."""
    mine = _files_under(copy)
    theirs = _files_under(release)
    parts: list[str] = []
    for name in sorted(set(mine) | set(theirs)):
        old, new = _lines_of(theirs.get(name)), _lines_of(mine.get(name))
        if old == new:
            continue
        lines = difflib.unified_diff(
            old,
            new,
            fromfile="/dev/null" if name not in theirs else f"a/langslice/{name}",
            tofile="/dev/null" if name not in mine else f"b/langslice/{name}",
        )
        parts.extend(
            line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n"
            for line in lines
        )
    return "".join(parts)


def write_library_patch(logs_dir: Path, job_folder: Path | None = None) -> Path | None:
    """Write ``library.patch`` in *logs_dir* when the run has an agent's copy: the one
    ``LANGSLICE_LIBRARY`` names, else the one recorded for *job_folder* at launch (a submit
    through the MCP server, which runs the release). Never raises."""
    folder = os.environ.get(ENV_VARIABLE)
    if not folder and job_folder is not None:
        recorded = recorded_copy(job_folder)
        folder = str(recorded) if recorded is not None else None
    if not folder:
        return None
    try:
        text = library_patch(Path(folder) / PACKAGE, release_folder())
        logs_dir.mkdir(parents=True, exist_ok=True)
        target = logs_dir / PATCH_NAME
        target.write_text(text, encoding="utf-8")
    except OSError:
        logger.warning("Could not write the library patch at submit", exc_info=True)
        return None
    return target
