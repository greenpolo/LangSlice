"""``langslice job FOLDER env editable`` and ``env diff``: the job's own copy of
LangSlice, for test rounds where the agent may change the library itself.

``editable`` copies the LangSlice package the job's environment runs into
``library_copy/langslice`` in the job folder, a git repository with the copy
as its first commit, and puts it first on the environment's path: the
agent's scripts and its ``langslice job`` commands import the copy. Its
engines run in the agent's own process (``LANGSLICE_SERVICE`` off), so an
edit never starts another engine service. The MCP server the harness runs
(``look``, ``zoom``, ``submit``) keeps LangSlice's own install, so submit's
checks and the exports' geometry are the real ones. ``diff`` writes what the
agent changed, as ``git diff`` against that first commit, to
``logs/library.patch``. The launch prompt tells the agent about the copy
when the job has one (:mod:`langslice.cli.job.launch`).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from langslice.job.folder.layout import JobLayout

COPY_DIR = "library_copy"
PTH = "_langslice_editable.pth"
PATCH = Path("logs") / "library.patch"
SKIPPED = ("__pycache__", "node_modules", "*.pyc")


def copy_root(layout: JobLayout) -> Path:
    """The folder whose ``langslice`` package is the job's copy."""
    return layout.folder / COPY_DIR


def has_copy(layout: JobLayout) -> bool:
    """Whether the job holds its own copy of LangSlice."""
    return (copy_root(layout) / "langslice" / "__init__.py").is_file()


def _git(root: Path, *arguments: str) -> str:
    done = subprocess.run(
        [
            "git",
            "-c",
            "user.name=LangSlice",
            "-c",
            "user.email=langslice@localhost",
            "-c",
            "core.autocrlf=false",
            *arguments,
        ],
        cwd=root,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        check=True,
    )
    return done.stdout


def path_line(layout: JobLayout) -> str:
    """The ``.pth`` line that puts the copy first and runs its engines here."""
    root = str(copy_root(layout))
    return (
        f"import sys, os; sys.path.insert(0, {root!r}); "
        "os.environ.setdefault('LANGSLICE_SERVICE', 'off')\n"
    )


def make_copy(layout: JobLayout, site_packages: Path) -> dict[str, Any]:
    """Copy the running LangSlice into the job (once) and put it on the path of
    the environment whose packages are in *site_packages*."""
    import langslice

    root = copy_root(layout)
    if not has_copy(layout):
        source = Path(langslice.__file__).resolve().parent
        shutil.copytree(source, root / "langslice", ignore=shutil.ignore_patterns(*SKIPPED))
        _git(root, "init", "--quiet")
        _git(root, "add", "--all")
        _git(root, "commit", "--quiet", "-m", "LangSlice as the job was given it")
    (site_packages / PTH).write_text(path_line(layout), encoding="utf-8", newline="\n")
    return {"copy": str(root / "langslice"), "diff": f"langslice job {layout.folder} env diff"}


def write_diff(layout: JobLayout) -> dict[str, Any]:
    """What the agent changed in its copy since it was made (against the
    copy's first commit, so commits of the agent's own are in it), written to
    :data:`PATCH`."""
    root = copy_root(layout)
    if not has_copy(layout):
        return {"copy": None, "patch": None, "files": []}
    _git(root, "add", "--all")
    first = _git(root, "rev-list", "--max-parents=0", "HEAD").split()[0]
    patch = _git(root, "diff", "--cached", first)
    files = [line for line in _git(root, "diff", "--cached", "--name-only", first).splitlines()]
    path = layout.folder / PATCH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(patch, encoding="utf-8", newline="\n")
    return {"copy": str(root / "langslice"), "patch": str(path), "files": files}
