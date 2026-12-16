"""``langslice mcp``: the job's tools over MCP, for a host that brings its own model."""

from __future__ import annotations

import argparse

from langslice.cli.linear import build_job_spec, spec_from_args
from langslice.job.settings.flags import add_flags


def add_mcp_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p = subparsers.add_parser(
        "mcp",
        help="Serve the registration tools over MCP (stdio) to a host that brings its "
        "own model, such as Claude Desktop",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "image_folder",
        nargs="?",
        default=None,
        help="Open this folder at startup: its job (langslice job FOLDER init) "
        "as saved, else a new one. Without it the host names the folder "
        "through the start_job tool",
    )
    p.add_argument(
        "--harness",
        default="",
        help="The host that starts this server, when it needs pictures of its own "
        "(antigravity: smaller JPEGs and a picture budget)",
    )
    add_flags(p, "job")
    p.set_defaults(resume=True)


def run_mcp(args: argparse.Namespace) -> None:
    from langslice.mcp.server import serve

    try:
        spec_from_args(args, args.image_folder or ".")
    except ValueError as exc:
        raise SystemExit(f"langslice mcp: {exc}") from exc
    serve(lambda folder: build_job_spec(args, folder)[0], args.image_folder, args.harness)
