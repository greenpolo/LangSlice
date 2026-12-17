"""``langslice gui``: the LangSlice window, its projects and the agent viewer
(:mod:`langslice.gui`)."""

from __future__ import annotations

import argparse
from typing import cast

from langslice.gui.window import TABS


def add_gui_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = subparsers.add_parser(
        "gui",
        help="Open the LangSlice window: projects, their setup, and the agent viewer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "folders",
        nargs="*",
        metavar="FOLDER",
        help="Project folders, or job folders (or image folders with a langslice/ "
        "job folder), to show besides the recent projects and jobs",
    )
    p.add_argument(
        "--port", type=int, default=0, help="Serve on this local port (0: any free port)"
    )
    p.add_argument(
        "--no-window",
        action="store_true",
        help="Do not open a window; print the address and keep serving",
    )
    p.add_argument(
        "--tab",
        choices=TABS,
        default=None,
        help="The tab the window opens on: projects, start (Setup) or viewer (Run); "
        "default: the first project's Setup, else the first job's Run, else Projects",
    )


def run_gui(args: argparse.Namespace) -> None:
    from pathlib import Path

    from langslice.gui import serve
    from langslice.job.folder.layout import JOB_DIRNAME, JOB_FILE
    from langslice.job.project import project_file

    folders = []
    projects = []
    for given in args.folders:
        folder = Path(given).expanduser().resolve()
        if project_file(folder).exists():
            projects.append(folder)
            continue
        if not (folder / JOB_FILE).exists() and (folder / JOB_DIRNAME / JOB_FILE).exists():
            folder = folder / JOB_DIRNAME
        folders.append(folder)
    tab = cast("str | None", args.tab)
    serve(folders, projects=projects, port=args.port, window=not args.no_window, tab=tab)
