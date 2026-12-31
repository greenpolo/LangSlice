"""The ``langslice`` command: ``version``, ``job``, ``project``, ``gui``, ``window``, ``mcp`` and
``session-end``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import cast

import langslice


def build_parser() -> argparse.ArgumentParser:
    from langslice.cli import project, transcripts
    from langslice.cli.job import calls
    from langslice.gui.window import TABS

    parser = argparse.ArgumentParser(
        prog="langslice", description="Register histology sections to BrainGlobe atlases"
    )
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("version", help="Print version info")
    raw = argparse.RawDescriptionHelpFormatter
    calls.add_job_parser(commands.add_parser("job", help=calls.HELP, formatter_class=raw))
    project.add_project_parser(
        commands.add_parser("project", help=project.HELP, formatter_class=raw)
    )
    gui = commands.add_parser(
        "gui",
        help="Open the LangSlice window: projects, their setup, and the agent viewer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    gui.add_argument(
        "folders",
        nargs="*",
        metavar="FOLDER",
        help="Project folders, or job folders (or image folders with a langslice/ "
        "job folder), to show besides the recent projects and jobs",
    )
    gui.add_argument("--port", type=int, default=0, help="Serve on this local port (0: any)")
    gui.add_argument(
        "--no-window",
        action="store_true",
        help="Do not open a window; print the address and keep serving",
    )
    gui.add_argument(
        "--tab",
        choices=TABS,
        default=None,
        help="The tab the window opens on (default: the first project's Start "
        "page, else the first job's viewer, else the Projects page)",
    )
    commands.add_parser(
        "window", help="What the LangSlice window shows now, JSON on stdout (for a coding agent)"
    )
    mcp = commands.add_parser(
        "mcp",
        help="Serve the registration tools over MCP (stdio) to an AI app: Claude Code, "
        "Codex or Antigravity",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    mcp.add_argument(
        "--harness",
        default="",
        help="The host that starts this server, when it needs pictures of its own "
        "(antigravity: smaller JPEGs and a picture budget)",
    )
    transcripts.add_parser(commands.add_parser("session-end", help=transcripts.HELP))
    return parser


def run_gui(args: argparse.Namespace) -> None:
    from langslice.gui import serve
    from langslice.job.folder.layout import JOB_DIRNAME, JOB_FILE
    from langslice.job.project import project_file

    folders: list[Path] = []
    projects: list[Path] = []
    for given in cast("list[str]", args.folders):
        folder = Path(given).expanduser().resolve()
        if project_file(folder).exists():
            projects.append(folder)
            continue
        if not (folder / JOB_FILE).exists() and (folder / JOB_DIRNAME / JOB_FILE).exists():
            folder = folder / JOB_DIRNAME
        folders.append(folder)
    tab = cast("str | None", args.tab)
    serve(folders, projects=projects, port=args.port, window=not args.no_window, tab=tab)


def main(argv: list[str] | None = None) -> int | None:
    """Run one ``langslice`` command; ``job``, ``project`` and ``window`` return their exit code
    (a script's own under ``job FOLDER python``)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    match cast("str | None", args.command):
        case "version":
            print(f"langslice {langslice.__version__}")
        case "gui":
            run_gui(args)
        case "job":
            from langslice.cli.job.calls import run

            return run(args)
        case "project":
            from langslice.cli.project import run

            return run(args)
        case "window":
            from langslice.cli.job.envelope import Ok, emit
            from langslice.cli.project import shown

            logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
            return emit(Ok(result=shown()))
        case "mcp":
            from langslice.mcp.server import serve

            serve(harness=cast("str", args.harness))
        case "session-end":
            from langslice.cli.transcripts import run

            run(args)
        case _:
            parser.print_help()
            sys.exit(1)
    return None
