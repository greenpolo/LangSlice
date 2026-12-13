"""The ``langslice`` command, one module per command group.

``langslice.cli:main`` (the installed entry point) is :func:`main` here.
Groups: :mod:`~langslice.cli.linear` (``linear run`` and the shared
job flags), :mod:`~langslice.cli.project` (``project FOLDER COMMAND``: a
project as the main agent edits it), :mod:`~langslice.cli.job.calls` (``job FOLDER COMMAND``:
the commands of a coding agent that sets a job up and checks it, one JSON
envelope on stdout and an exit code), :mod:`~langslice.cli.mcp` (``mcp``),
:mod:`~langslice.cli.transcripts` (``session-end``, the harness
plugins' hook) and :mod:`~langslice.cli.gui` (``gui``, the LangSlice
window). ``job`` starts no agent, server or host and
signs nobody in, so a coding agent allowed to run ``langslice job`` can
register a brain without being able to start another agent.
"""

from __future__ import annotations

import argparse
import sys

import langslice


def build_parser() -> argparse.ArgumentParser:
    from langslice.cli.gui import add_gui_parser
    from langslice.cli.job.calls import add_job_parser
    from langslice.cli.linear import add_run_parser
    from langslice.cli.mcp import add_mcp_parser
    from langslice.cli.project import add_project_parser
    from langslice.cli.transcripts import (
        add_parser as add_session_end_parser,
    )

    parser = argparse.ArgumentParser(
        prog="langslice",
        description="Register histology sections to BrainGlobe atlases",
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("version", help="Print version info")

    subparsers.add_parser(
        "login",
        help="Sign in with ChatGPT (OAuth) so LangSlice can use your subscription",
    )

    linear = subparsers.add_parser(
        "linear",
        help="Linear methods: section order, position and in-plane alignment",
    )
    linear_sub = linear.add_subparsers(dest="subcommand", required=True)
    add_run_parser(linear_sub)

    add_job_parser(subparsers)

    add_project_parser(subparsers)

    add_gui_parser(subparsers)

    add_mcp_parser(subparsers)

    add_session_end_parser(subparsers)

    return parser


def main(argv: list[str] | None = None) -> int | None:
    """Run one ``langslice`` command; ``job`` returns its exit code (0, 2, 3
    or 4; a script's own under ``python``)."""
    parser = build_parser()
    args = parser.parse_args(argv)

    command = getattr(args, "subcommand", None) or args.command

    if command == "version":
        print(f"langslice {langslice.__version__}")
    elif command == "login":
        from langslice.providers.oauth.login import login

        print(f"Signed in. Credentials saved to {login()}")
    elif command == "gui":
        from langslice.cli.gui import run_gui

        run_gui(args)
    elif command == "run":
        from langslice.cli.linear import run_linear
        from langslice.providers.credentials import load_credentials

        load_credentials()
        run_linear(args)
    elif command == "job":
        from langslice.cli.job.calls import run as run_job

        return run_job(args)
    elif command == "project":
        from langslice.cli.project import run as run_project

        return run_project(args)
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
