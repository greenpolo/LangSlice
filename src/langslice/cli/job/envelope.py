"""The agent CLI's answer: one JSON envelope on stdout and nothing else (progress goes to
stderr), and an exit code: 0 ok, 2 an invalid command, argument, section or path, 3 refused by
the job, 4 internal error. Files a call writes are its ``artifacts``."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import typing
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

EXIT_ARGUMENTS = 2
EXIT_REFUSED = 3
EXIT_INTERNAL = 4
FailedExit = Literal[2, 3, 4]


@dataclass(frozen=True)
class Artifact:
    """A file a call wrote: its absolute *path* and what it is."""

    path: str
    kind: Literal["launch", "picture"]


@dataclass(frozen=True, kw_only=True)
class Ok:
    """An answered call: the JSON it prints (*result*), the files it wrote, its warnings."""

    ok: ClassVar[bool] = True
    result: Any = None
    artifacts: tuple[Artifact, ...] = ()
    warnings: tuple[str, ...] = ()
    exit: Literal[0] = 0


@dataclass(frozen=True, kw_only=True)
class Failed:
    """A refused or failed call: what was wrong and what to do next, and what it found."""

    ok: ClassVar[bool] = False
    message: str
    exit: FailedExit = EXIT_REFUSED
    result: Any = None


Envelope = Ok | Failed


def invalid(message: str, *, result: object = None) -> Failed:
    """A call with an invalid command, argument, section or path."""
    return Failed(message=message, exit=EXIT_ARGUMENTS, result=result)


def to_json(envelope: Envelope) -> dict[str, Any]:
    """The envelope as printed: ``ok``, ``result``, ``artifacts``, ``warnings`` and, failed,
    ``error``."""
    match envelope:
        case Ok(result=result, artifacts=artifacts, warnings=warnings):
            listed = [{"path": item.path, "kind": item.kind} for item in artifacts]
            return {"ok": True, "result": result, "artifacts": listed, "warnings": list(warnings)}
        case Failed(message=message, result=result):
            said = {"message": message}
            return {"ok": False, "result": result, "artifacts": [], "warnings": [], "error": said}


def emit(envelope: Envelope) -> int:
    """Print the envelope as one line of JSON on stdout; its exit code."""
    sys.stdout.write(json.dumps(to_json(envelope), default=str, ensure_ascii=True) + "\n")
    sys.stdout.flush()
    return envelope.exit


@contextlib.contextmanager
def stdout_to_stderr() -> Generator[None]:
    """Send what the block prints to stdout to stderr, so stdout holds the envelope alone."""
    sys.stdout.flush()
    try:
        fd = sys.stdout.fileno()
        saved: int | None = os.dup(fd)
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


class RefusalError(Exception):
    """A command's own refusal carried out of a call, its envelope made where it is raised."""

    def __init__(self, envelope: Failed) -> None:
        super().__init__(envelope.message)
        self.envelope = envelope


class JobParser(argparse.ArgumentParser):
    """argparse that raises :class:`RefusalError` instead of exiting."""

    def error(self, message: str) -> typing.NoReturn:
        usage = " ".join(self.format_usage().removeprefix("usage:").split())
        raise RefusalError(invalid(f"{message}. Usage: {usage}"))
