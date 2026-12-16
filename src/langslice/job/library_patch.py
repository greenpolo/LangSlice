"""The diff of an agent's own library copy against the release, written at submit."""

from __future__ import annotations

import difflib
import importlib.util
import logging
import os
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LibraryPatch:
    """The patch written at submit: ``env`` names the agent's own copy of the library (the folder
    holding its ``langslice`` package), ``name`` is the file in the job's logs, ``subpackages``
    are the parts compared, and ``no_newline`` is the line git writes after a last line without
    a newline, so the patch applies as git and ``patch`` read it."""

    env: str = "LANGSLICE_LIBRARY"
    name: str = "library.patch"
    subpackages: tuple[str, ...] = ("core", "job", "engines", "verbs")
    no_newline: str = "\\ No newline at end of file"


PATCH = LibraryPatch()


def release_root() -> Path:
    """The folder of the release's ``langslice`` package."""
    spec = importlib.util.find_spec("langslice.runtime")
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError("langslice.runtime")
    return Path(next(iter(spec.submodule_search_locations))).parent


def files_under(root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for name in PATCH.subpackages:
        base = root / name
        if base.is_dir():
            for path in sorted(base.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                    found[path.relative_to(root).as_posix()] = path
    return found


def lines_of(path: Path | None) -> list[str]:
    if path is None:
        return []
    return path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)


def library_patch(copy: Path, release: Path) -> str:
    """A unified diff of every file under *copy*'s subpackages against *release*'s."""
    mine = files_under(copy)
    theirs = files_under(release)
    parts: list[str] = []
    for name in sorted(set(mine) | set(theirs)):
        old, new = lines_of(theirs.get(name)), lines_of(mine.get(name))
        if old == new:
            continue
        for line in difflib.unified_diff(
            old,
            new,
            fromfile="/dev/null" if name not in theirs else f"a/langslice/{name}",
            tofile="/dev/null" if name not in mine else f"b/langslice/{name}",
        ):
            parts.append(line if line.endswith("\n") else f"{line}\n{PATCH.no_newline}\n")
    return "".join(parts)


def write_library_patch(logs_dir: Path) -> Path | None:
    """Write ``library.patch`` in *logs_dir* when ``LANGSLICE_LIBRARY`` is set; never raises."""
    folder = os.environ.get(PATCH.env)
    if not folder:
        return None
    try:
        text = library_patch(Path(folder) / "langslice", release_root())
        logs_dir.mkdir(parents=True, exist_ok=True)
        target = logs_dir / PATCH.name
        target.write_text(text, encoding="utf-8")
    except Exception:
        logger.warning("Could not write the library patch at submit", exc_info=True)
        return None
    return target
