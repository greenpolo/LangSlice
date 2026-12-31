"""The ``langslice`` command, one module per command group."""

from __future__ import annotations

import argparse
import sys

import langslice


def build_parser() -> argparse.ArgumentParser:
    from langslice.cli.gui import add_gui_parser
    from langslice.cli.job.calls import add_job_parser
    from langslice.cli.mcp import add_mcp_parser
    from langslice.cli.project import add_project_parser
    from langslice.cli.transcripts import (
        add_parser as add_session_end_parser,
    )
    from langslice.cli.window import add_window_parser

    parser = argparse.ArgumentParser(
        prog="langslice",
        description="Register histology sections to BrainGlobe atlases",
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("version", help="Print version info")

    add_job_parser(subparsers)

    add_project_parser(subparsers)

    add_gui_parser(subparsers)

    add_window_parser(subparsers)

    add_mcp_parser(subparsers)

    add_session_end_parser(subparsers)

    return parser


def main(argv: list[str] | None = None) -> int | None:
    """Run one ``langslice`` command; ``job`` returns its exit code (a script's own under
    ``python``)."""
    parser = build_parser()
    args = parser.parse_args(argv)

    command = args.command

    if command == "version":
        print(f"langslice {langslice.__version__}")
    elif command == "gui":
        from langslice.cli.gui import run_gui

        run_gui(args)
    elif command == "job":
        from langslice.cli.job.calls import run as run_job

        return run_job(args)
    elif command == "project":
        from langslice.cli.project import run as run_project

        return run_project(args)
    elif command == "window":
        from langslice.cli.window import run as run_window

        return run_window(args)
    elif command == "mcp":
        from langslice.cli.mcp import run_mcp

        run_mcp(args)
    elif command == "session-end":
        from langslice.cli.transcripts import run as run_session_end

        run_session_end(args)
    else:
        parser.print_help()
        sys.exit(1)
    return None
