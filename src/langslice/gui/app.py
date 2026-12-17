"""The LangSlice window as a desktop app of its own."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Protocol, cast

TITLE = "LangSlice"
APP_ID = "LangSlice.Window"
ICON = Path(__file__).parent / "static" / "langslice.ico"
DARK_TITLE_BAR = 20
DEFAULT_SIZE = (1440, 960)
MIN_SIZE = (960, 640)
GROUND = "#121213"
SIZED_ARGUMENTS = 3
WINDOWS = "nt"
USAGE = "usage: python -m langslice.gui.app URL [WIDTH HEIGHT]"


class _Handle(Protocol):
    def ToInt64(self) -> int: ...


class _Native(Protocol):
    Handle: _Handle


class _Window(Protocol):
    native: _Native


class _Shell(Protocol):
    def SetCurrentProcessExplicitAppUserModelID(self, app_id: str) -> int: ...


class _Dwm(Protocol):
    def DwmSetWindowAttribute(
        self, window: int, attribute: int, value: object, size: int
    ) -> int: ...


class Picker:
    """What the page calls through pywebview (``window.pywebview.api``): the system's own
    dialogs, opened on this window."""

    def pick(self, kind: str, start: str = "") -> list[str]:
        """Open the dialog *kind* (:data:`langslice.gui.dialogs.PICKS`) beginning in *start*;
        the paths chosen, none when it was cancelled."""
        import webview

        from langslice.gui.dialogs import PICKS

        wanted = PICKS[kind]
        found = webview.windows[0].create_file_dialog(
            webview.FileDialog.FOLDER if wanted.folder else webview.FileDialog.OPEN,
            directory=start if os.path.isdir(start) else "",
            allow_multiple=wanted.many,
            file_types=wanted.web_types(),
        )
        return [str(path) for path in found or ()]


def _library(name: str) -> object:
    """Load one of Windows' libraries by name."""
    if sys.platform != "win32":
        raise OSError(f"{name} is a library of Windows")
    return ctypes.WinDLL(name)


def own_taskbar_identity() -> None:
    """Give this process its own taskbar identity (Windows only)."""
    if os.name == WINDOWS:
        shell = cast("_Shell", _library("shell32"))
        shell.SetCurrentProcessExplicitAppUserModelID(APP_ID)


def dark_title_bar(window: _Window) -> None:
    """Draw the window's title bar dark, as the page is (Windows only)."""
    if os.name == WINDOWS:
        on = ctypes.c_int(1)
        dwm = cast("_Dwm", _library("dwmapi"))
        dwm.DwmSetWindowAttribute(
            window.native.Handle.ToInt64(),
            DARK_TITLE_BAR,
            ctypes.byref(on),
            ctypes.sizeof(on),
        )


def main() -> int:
    """Show the command line's address in LangSlice's own window; 0 once the window was closed.

    The arguments are the address, then optionally the window's width and height."""
    args = sys.argv[1:]
    if not args:
        raise SystemExit(USAGE)
    sized = len(args) >= SIZED_ARGUMENTS
    width, height = (int(args[1]), int(args[2])) if sized else DEFAULT_SIZE
    import webview

    own_taskbar_identity()
    window = webview.create_window(
        TITLE,
        args[0],
        width=width,
        height=height,
        min_size=MIN_SIZE,
        background_color=GROUND,
        js_api=Picker(),
    )
    if window is None:
        raise RuntimeError("pywebview opened no window")
    window.events.before_show += dark_title_bar
    webview.start(icon=str(ICON))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
