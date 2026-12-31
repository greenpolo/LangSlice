"""``langslice mcp``: the job's tools over MCP, for a host that brings its own model."""

from __future__ import annotations

import argparse


def add_mcp_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p = subparsers.add_parser(
        "mcp",
        help="Serve the registration tools over MCP (stdio) to an AI app: Claude Code, "
        "Codex or Antigravity",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "image_folder",
        nargs="?",
        default=None,
        help="Open this folder at startup: its job as saved, else a new one. Without it "
        "the host names the folder through the start_job tool",
    )
    p.add_argument(
        "--harness",
        default="",
        help="The host that starts this server, when it needs pictures of its own "
        "(antigravity: smaller JPEGs and a picture budget)",
    )


def run_mcp(args: argparse.Namespace) -> None:
    from langslice.cli.converting import ConvertingLines
    from langslice.job.settings.spec import JobSpec
    from langslice.mcp.server import serve

    serve(
        lambda folder: JobSpec.make(folder, progress=ConvertingLines()),
        args.image_folder,
        args.harness,
    )
