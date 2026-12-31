"""The agent CLI's answer: one JSON envelope on stdout, an exit code.

Every ``langslice job FOLDER COMMAND`` prints exactly one JSON object on stdout and nothing else;
progress and logs go to stderr. Exit codes: 0 ok, 2 an invalid command, argument, section or
path (:func:`invalid`), 3 refused by the job, 4 internal error. Files a call writes are listed
under ``artifacts``."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import typing
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

ArtifactKind = Literal["launch", "picture"]
EXIT_OK = 0
EXIT_ARGUMENTS = 2
EXIT_REFUSED = 3
EXIT_INTERNAL = 4
FailedExit = Literal[2, 3, 4]


@dataclass(frozen=True)
class Artifact:
    """A file a call wrote: its absolute *path* and what it is."""

    path: str
    kind: ArtifactKind


@dataclass(frozen=True, kw_only=True)
class Ok:
    """An answered call: its *result* (the JSON it prints), the files it wrote and its
    warnings."""

    ok: ClassVar[bool] = True
    result: Any = None
    artifacts: tuple[Artifact, ...] = ()
    warnings: tuple[str, ...] = ()
    exit: Literal[0] = EXIT_OK


@dataclass(frozen=True, kw_only=True)
class Failed:
    """A refused or failed call: what was wrong and what to do next, its exit code, and what
    it found (*result*)."""

    ok: ClassVar[bool] = False
    message: str
    exit: FailedExit = EXIT_REFUSED
    result: Any = None


Envelope = Ok | Failed
"""One answer (see the module text)."""


def failure(message: str, *, exit: FailedExit = EXIT_REFUSED, result: object = None) -> Failed:
    """A refused or failed call."""
    return Failed(message=message, exit=exit, result=result)


def invalid(message: str, *, result: object = None) -> Failed:
    """A call with an invalid command, argument, section or path."""
    return Failed(message=message, exit=EXIT_ARGUMENTS, result=result)


def to_json(envelope: Envelope) -> dict[str, Any]:
    """The envelope as printed: ``ok``, ``result``, ``artifacts``, ``warnings`` and, for a failed
    call, ``error``."""
    match envelope:
        case Ok(result=result, artifacts=artifacts, warnings=warnings):
            return {
                "ok": True,
                "result": result,
                "artifacts": [{"path": item.path, "kind": item.kind} for item in artifacts],
                "warnings": list(warnings),
            }
        case Failed(message=message, result=result):
            return {
                "ok": False,
                "result": result,
                "artifacts": [],
                "warnings": [],
                "error": {"message": message},
            }


def dumps(envelope: Envelope) -> str:
    """The envelope as one line of JSON."""
    return json.dumps(to_json(envelope), default=str, ensure_ascii=True)


def emit(envelope: Envelope) -> int:
    """Print the envelope on stdout; its exit code."""
    sys.stdout.write(dumps(envelope) + "\n")
    sys.stdout.flush()
    return envelope.exit


@contextlib.contextmanager
def stdout_to_stderr() -> Iterator[None]:
    """Everything printed to stdout in the block lands on stderr, so stdout holds the envelope
    alone."""
    sys.stdout.flush()
    saved: int | None = None
    try:
        fd = sys.stdout.fileno()
        saved = os.dup(fd)
        os.dup2(sys.stderr.fileno(), fd)
    except (AttributeError, OSError, io.UnsupportedOperation):
        saved = None
    try:
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        sys.stdout.flush()
        if saved is not None:
            os.dup2(saved, sys.stdout.fileno())
            os.close(saved)


class Refusal(Exception):
    """Carry a command's own refusal out of a call, its envelope made where it is raised."""

    def __init__(self, envelope: Failed) -> None:
        super().__init__(envelope.message)
        self.envelope = envelope


class JobParser(argparse.ArgumentParser):
    """argparse that raises instead of exiting (the envelope reports it)."""

    def error(self, message: str) -> typing.NoReturn:
        usage = " ".join(self.format_usage().removeprefix("usage:").split())
        raise Refusal(invalid(f"{message}. Usage: {usage}"))
