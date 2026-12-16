"""The operating system's own dialogs for choosing files and folders.

The window has no file browser of its own. In LangSlice's window the page asks the window's
process, which opens the dialog through pywebview (``app.Picker``). A page in a browser asks the
server (``POST dialogs/pick``), which runs tkinter's dialog in a process of its own
(``python -m langslice.gui.dialogs KIND START``: macOS draws a dialog only from its process's
main thread) and answers with the paths chosen. A dialog the person cancels gives no paths.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from langslice.core.sections.cells import TABLE_SUFFIXES
from langslice.core.sections.discovery import IMAGE_EXTENSIONS
from langslice.core.sections.slides import SLIDE_SUFFIXES
from langslice.job.imports.qupath import QUPATH_PROJECT_FILE

EXIT_NO_DIALOG = 2
BUSY = "A file dialog is already open: finish it first."
_OPEN = threading.Lock()


class DialogError(Exception):
    """A dialog that could not be opened, with its sentence for the person."""


@dataclass(frozen=True)
class Pick:
    """What one dialog asks for: a *title*, a folder or files, one or *many*, and the files'
    *label* and *suffixes* (a dialog of a folder has none)."""

    title: str
    folder: bool = False
    many: bool = False
    label: str = ""
    suffixes: tuple[str, ...] = ()

    def extensions(self) -> list[str]:
        """The last extension of each suffix, sorted (a dialog matches one extension)."""
        return sorted({"." + suffix.rsplit(".", 1)[-1] for suffix in self.suffixes})

    def web_types(self) -> tuple[str, ...]:
        """The files shown, as pywebview's ``file_types`` words them."""
        if not self.suffixes:
            return ()
        patterns = ";".join(f"*{extension}" for extension in self.extensions())
        return (f"{self.label} ({patterns})", "All files (*.*)")


PICKS: dict[str, Pick] = {
    "project-folder": Pick("Choose a new, empty folder for the project", folder=True),
    "image-files": Pick(
        "Add images",
        many=True,
        label="Images, slides and QuPath projects",
        suffixes=tuple(sorted({*IMAGE_EXTENSIONS, *SLIDE_SUFFIXES, QUPATH_PROJECT_FILE})),
    ),
    "image-folder": Pick("Add a folder of images", folder=True),
    "cell-table": Pick("Choose a cell table", label="Cell tables", suffixes=TABLE_SUFFIXES),
    "cell-folder": Pick("Choose the folder of cell files", folder=True),
}


def choose(
    kind: str,
    start: str = "",
    *,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[str]:
    """Open the dialog *kind* (a key of :data:`PICKS`) beginning in *start* and wait for it;
    the paths chosen, none when it was cancelled. ``DialogError`` when it cannot be opened."""
    if kind not in PICKS:
        raise DialogError(f"There is no dialog {kind!r}.")
    if not _OPEN.acquire(blocking=False):
        raise DialogError(BUSY)
    try:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        done = run(
            [sys.executable, "-m", __name__, kind, start],
            capture_output=True,
            text=True,
            check=False,
            creationflags=flags,
        )
    except OSError as exc:
        raise DialogError(f"The file dialog could not be started ({exc.strerror}).") from exc
    finally:
        _OPEN.release()
    if done.returncode != 0:
        said = done.stderr.strip().splitlines()
        raise DialogError(said[-1] if said else "The file dialog could not be opened.")
    try:
        paths = json.loads(done.stdout)
    except ValueError as exc:
        raise DialogError("The file dialog gave no answer.") from exc
    return [str(Path(path)) for path in paths if isinstance(path, str)]


def _tk_paths(pick: Pick, start: str) -> list[str]:
    """Show *pick* with tkinter's dialog; the paths chosen."""
    from tkinter import TclError, Tk, filedialog

    try:
        root = Tk()
    except TclError as exc:
        raise DialogError("This computer has no display to open a file dialog on.") from exc
    root.withdraw()
    root.attributes("-topmost", True)
    where = start if os.path.isdir(start) else ""
    try:
        if pick.folder:
            chosen = filedialog.askdirectory(
                parent=root, title=pick.title, initialdir=where, mustexist=True
            )
            return [chosen] if chosen else []
        types = [(pick.label, [f"*{extension}" for extension in pick.extensions()])]
        types.append(("All files", ["*.*"]))
        found = filedialog.askopenfilenames(
            parent=root, title=pick.title, initialdir=where, filetypes=types
        )
        return [str(path) for path in found]
    finally:
        root.destroy()


def main(argv: list[str]) -> int:
    """``python -m langslice.gui.dialogs KIND START``: print the paths chosen as a JSON list."""
    kind = argv[0] if argv else ""
    if kind not in PICKS:
        sys.stderr.write(f"There is no dialog {kind!r}.\n")
        return EXIT_NO_DIALOG
    try:
        paths = _tk_paths(PICKS[kind], argv[1] if len(argv) > 1 else "")
    except ImportError:
        sys.stderr.write("This Python has no tkinter, so it cannot open a file dialog.\n")
        return EXIT_NO_DIALOG
    except DialogError as exc:
        sys.stderr.write(f"{exc}\n")
        return EXIT_NO_DIALOG
    sys.stdout.write(json.dumps(paths))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
