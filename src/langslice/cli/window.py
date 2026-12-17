"""``langslice window``: what the LangSlice window shows now, for a coding agent."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any

from langslice.cli.job.envelope import Envelope, emit
from langslice.job.folder.window import current_view


def add_window_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """``langslice window`` (:func:`run`)."""
    subparsers.add_parser(
        "window",
        help="What the LangSlice window shows now, JSON on stdout (for a coding agent)",
    )


def shown() -> dict[str, Any]:
    """What the window shows: ``open`` false when no window is open, else the window file's
    fields (:class:`~langslice.job.folder.window.WindowView`)."""
    view = current_view()
    if view is None or not view.open:
        return {"open": False}
    return view.model_dump(mode="json")


def run(_args: argparse.Namespace) -> int:
    """``langslice window``: the window's view as one envelope on stdout; the exit code."""
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    return emit(Envelope(result=shown()))
