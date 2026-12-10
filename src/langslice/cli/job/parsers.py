"""The flags of the ``langslice job`` commands that take them.

``init``, ``launch`` and ``wait`` each take the flags of their group in
:mod:`langslice.job.settings.flags`, added to a parser that raises
:class:`Refusal` (the envelope answers it) instead of exiting; ``schema``
lists the same flags as data (:func:`flag_rows_of`). The three tools a
command runs (``status``, ``review-comments``, ``export-maps``) take their
own flags (:func:`verb_parser`): ``export-maps`` its ``--sections NAME ...``
and ``--full-resolution``, every one ``--dry-run``, ``--background`` and
``--verbose``.
"""

from __future__ import annotations

import argparse
import typing
from collections.abc import Mapping, Sequence
from typing import Any

from langslice.cli.job.envelope import Envelope
from langslice.core.refusal import RefusalCode
from langslice.job.settings.flags import FlagGroup, add_flags, flag_rows

FLAG_GROUPS: dict[str, tuple[FlagGroup, ...]] = {
    "init": ("job", "resume", "init"),
    "launch": (),
    "wait": ("wait",),
}


class Refusal(Exception):
    """Carry a command's own refusal out of a call, its envelope made.

    The envelope is made where the refusal is raised and
    :func:`langslice.cli.job.calls.execute` answers it as it stands.
    """

    def __init__(self, envelope: Envelope) -> None:
        super().__init__(envelope.error)
        self.envelope = envelope


class JobParser(argparse.ArgumentParser):
    """argparse that raises instead of exiting (the envelope reports it)."""

    def error(self, message: str) -> typing.NoReturn:
        raise Refusal(
            Envelope.failure(RefusalCode.BAD_ARGUMENT, f"{message}. Usage: {usage(self)}")
        )


def choices_of(command: str) -> Mapping[str, Sequence[str]]:
    """The values of the flags of *command* that the command knows and the
    spec does not (``--viewer``'s viewers belong to the pictures)."""
    from langslice.core.pictures.opening import VIEWER_LIMITS

    if command == "init":
        return {"--viewer": sorted(VIEWER_LIMITS)}
    return {}


def flag_parser(command: str) -> JobParser:
    """The parser of the flags of *command* (``init``, ``launch`` or ``wait``)."""
    parser = JobParser(prog=f"langslice job FOLDER {command}", add_help=False)
    for group in FLAG_GROUPS[command]:
        add_flags(parser, group, choices=choices_of(command))
    return parser


def flag_rows_of(command: str) -> list[dict[str, Any]]:
    """The flags of *command* as data, the ones :func:`flag_parser` adds."""
    return flag_rows(FLAG_GROUPS[command], choices=choices_of(command))


def verb_parser(verb: str) -> JobParser:
    """The parser of a tool verb run as a command (``status``,
    ``review_comments``, ``export_maps``): its own arguments as flags, and
    the options every one takes (``--run-id`` is a background run's own)."""
    parser = JobParser(prog=f"langslice job FOLDER {verb.replace('_', '-')}", add_help=False)
    if verb == "export_maps":
        parser.add_argument("--sections", nargs="+", action="extend", default=[], metavar="NAME")
        parser.add_argument("--full-resolution", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--run-id", default=None, help=argparse.SUPPRESS)
    return parser


def verb_arguments(verb: str, parsed: argparse.Namespace) -> dict[str, Any]:
    """The tool arguments the parsed flags of *verb* give."""
    if verb == "export_maps":
        return {"sections": list(parsed.sections), "full_resolution": bool(parsed.full_resolution)}
    return {}


def verb_flags(verb: str, arguments: Mapping[str, Any]) -> list[str]:
    """The flags that give *verb* its *arguments* again (a background run's
    command, a dry run's next call)."""
    if verb != "export_maps":
        return []
    sections = [str(name) for name in arguments.get("sections") or ()]
    return [
        *(["--sections", *sections] if sections else []),
        *(["--full-resolution"] if arguments.get("full_resolution") else []),
    ]


def usage(parser: argparse.ArgumentParser) -> str:
    """*parser*'s usage on one line, without argparse's ``usage:``."""
    return " ".join(parser.format_usage().removeprefix("usage:").split())
